"""One private, on-demand Mac Qwen worker. Only filtered shortlists cross the socket."""

from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import cached_property
from pathlib import Path

from .hybrid_search import HybridSearchHit
from .index_storage import IndexLockTimeout, atomic_write_text, index_file_lock
from .path_safety import assert_no_linklike_components
from .qwen_cache import PassageCache, model_identity
from .qwen_retrieval import EMBEDDING, MLX_INT8, RERANKER, QwenRetrieval

MAX_BYTES = 1024 * 1024
QUEUE_SECONDS = 20
SHARED_IDLE = 20
EMBEDDING_IDLE = 6


def _ollama_resident() -> bool | None:
    """Read only local runtime metadata. Never follow redirects or send queries."""
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=0.15)
    try:
        conn.request("GET", "/api/ps")
        response = conn.getresponse()
        if response.status != 200:
            return None
        models = json.loads(response.read(65536))["models"]
        return bool(models) if isinstance(models, list) else None
    except ConnectionRefusedError:
        return False
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
        return None
    finally:
        conn.close()


def _drop_embedding(model):
    encoder = model.__dict__.pop("embedding", None)
    if encoder is not None:
        mx = encoder.mx
        del encoder
        mx.clear_cache()


def _idle_policy(model, elapsed, idle, resident):
    """Retain a short burst window, then yield memory to local generation."""
    if resident is not False:
        idle = min(idle, SHARED_IDLE)
        if elapsed >= EMBEDDING_IDLE:
            _drop_embedding(model)
    return idle - elapsed


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError("Qwen queue deadline exceeded while waiting for worker or memory pressure")
    return remaining


def _wait_for_normal(deadline, payload=None):
    while True:
        remaining = _remaining(deadline)
        level = _pressure()
        if level == 1:
            return
        if level != 2:
            raise RuntimeError("Mac memory pressure prevents Qwen startup")
        if payload is not None:
            payload["saw_warning"] = True
        time.sleep(min(0.15, remaining))


def _pressure() -> int:
    """Darwin pressure flags: normal 1, warning 2, critical 4. Unknown retires."""
    value = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    rc = ctypes.CDLL(None).sysctlbyname(
        b"kern.memorystatus_vm_pressure_level", ctypes.byref(value),
        ctypes.byref(size), None, 0,
    )
    return value.value if rc == 0 else 2


def _directory() -> Path:
    folder = assert_no_linklike_components(Path.home() / ".local/state/afs/qwen")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Qwen worker requires a private directory owned by this user")
    return folder


def _pair(precision: str) -> Path:
    if precision not in {"float16", "int8"}:
        raise ValueError("Qwen worker precision must be float16 or int8")
    return Path.home() / "models" / (
        "qwen-retrieval-int8" if precision == "int8" else "qwen-retrieval"
    )


def _worker_root() -> Path:
    # Relay uses a clean environment. The shared preference affects shortlists
    # only, never the embedding provider for persistent full-vector indexes.
    if os.getenv("AFS_QWEN_ROOT"):
        return QwenRetrieval().root.resolve()
    pref = assert_no_linklike_components(_directory() / "precision")
    try:
        precision = pref.read_text().strip()
    except FileNotFoundError:
        try:
            _validate_pair("int8")
            precision = "int8"
        except (OSError, ValueError):
            precision = "float16"
    return _pair(precision).resolve()


def _validate_pair(precision: str) -> None:
    root = _pair(precision)
    for name in (EMBEDDING, RERANKER):
        folder = root / name
        for file in ("config.json", "tokenizer.json", "model.safetensors"):
            if not (folder / file).is_file():
                raise ValueError(f"Missing Qwen model file: {folder / file}")
        config = json.loads((folder / "config.json").read_text())
        if config.get("quantization") != (MLX_INT8 if precision == "int8" else None):
            raise ValueError(f"Unexpected precision in {folder}")


def _select(precision: str) -> None:
    _validate_pair(precision)
    atomic_write_text(_directory() / "precision", precision + "\n")


def _settings() -> tuple[str, int]:
    idle = int(os.getenv("AFS_QWEN_IDLE_SECONDS", "120"))
    if not 1 <= idle <= 3600:
        raise ValueError("AFS_QWEN_IDLE_SECONDS must be between 1 and 3600")
    root = _worker_root()
    files = [Path(__file__), Path(__file__).with_name("qwen_retrieval.py")]
    files.append(Path(__file__).with_name("qwen_cache.py"))
    for model in (EMBEDDING, RERANKER):
        files.extend(root / model / f for f in ("config.json", "tokenizer.json", "model.safetensors"))
    signature = [sys.executable, os.getenv("AFS_QWEN_DEVICE", "auto"), idle]
    for path in files:
        info = path.stat()
        signature.append((str(path), info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest(), idle


def _send(conn, data):
    line = json.dumps(data, allow_nan=False).encode() + b"\n"
    if len(line) > MAX_BYTES:
        raise ValueError("Oversized Qwen worker request")
    conn.sendall(line)


def _read(stream):
    line = stream.readline(MAX_BYTES + 1)
    if not line:
        raise ConnectionResetError("Qwen worker retired before replying")
    if len(line) > MAX_BYTES or not line.endswith(b"\n"):
        raise RuntimeError("Qwen worker closed or exceeded its message limit")
    return json.loads(line)


def _request(path, payload):
    with socket.socket(socket.AF_UNIX) as conn:
        deadline = payload.get("deadline") if isinstance(payload, dict) else None
        conn.settimeout(_remaining(deadline) if deadline else 120)
        conn.connect(str(path))
        _send(conn, payload)
        with conn.makefile("rb") as stream:
            if deadline:
                conn.settimeout(_remaining(deadline))
            response = _read(stream)
            if response.get("accepted"):
                conn.settimeout(_remaining(deadline) if payload.get("preload") else 120)
                return _read(stream)
            return response


def _launch():
    env = {
        "HOME": str(Path.home()), "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "AFS_QWEN_ROOT": str(_worker_root()),
        "AFS_QWEN_DEVICE": os.getenv("AFS_QWEN_DEVICE", "auto"),
        "AFS_QWEN_IDLE_SECONDS": os.getenv("AFS_QWEN_IDLE_SECONDS", "120"),
    }
    return subprocess.Popen(
        [sys.executable, "-P", "-m", "afs.qwen_worker", "serve"],
        env=env, cwd="/", start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def preload():
    """Race explicit search preparation without passing a query or blocking callers."""
    def start():
        try:
            folder = _directory()
            if _pressure() != 1 or (folder / "worker.sock").exists():
                return
            key, _ = _settings()
            _exchange(folder, {"key": key, "preload": True})
        except (OSError, RuntimeError, ValueError):
            # The real request handles unavailable weights, contention and pressure.
            return

    threading.Thread(target=start, daemon=True, name="qwen-preload").start()


@contextmanager
def _admission(folder, deadline, speculative, payload):
    # Poll the cross-process lock so critical pressure interrupts queued clients.
    with ExitStack() as stack:
        while True:
            if speculative:
                if _pressure() != 1:
                    raise RuntimeError("Skipping preload under pressure")
            else:
                _wait_for_normal(deadline, payload)
            try:
                stack.enter_context(index_file_lock(folder / "client.lock", timeout=0))
            except IndexLockTimeout:
                if speculative:
                    raise
                time.sleep(min(0.05, _remaining(deadline)))
            else:
                break
        yield


def _exchange(folder, request):
    path = folder / "worker.sock"
    started = time.monotonic()
    deadline = started + QUEUE_SECONDS
    speculative = request.get("preload", False)
    payload = {**request, "deadline": deadline, "queued": started}
    with _admission(folder, deadline, speculative, payload):
        child = None
        retried = False
        while True:
            if speculative:
                if _pressure() != 1:
                    return {}
            else:
                _wait_for_normal(deadline, payload)
            try:
                response = _request(path, payload)
            except (ConnectionResetError, BrokenPipeError):
                if retried:
                    raise
                retried = True
                child = None
            except (FileNotFoundError, ConnectionRefusedError):
                if child is None:
                    level = _pressure()
                    if level == 1:
                        child = _launch()
                    elif level == 2:
                        payload["saw_warning"] = True
                    else:
                        raise RuntimeError("Mac memory pressure prevents Qwen startup") from None
                elif child.poll() is not None:
                    if child.returncode:
                        raise RuntimeError("Local Qwen worker failed to start") from None
                    child = None
            else:
                if response.get("retry_pressure"):
                    payload["saw_warning"] = True
                if response.get("retry_pressure") or response.get("restart"):
                    if speculative:
                        return {}
                    child = None
                else:
                    return response
            time.sleep(min(0.05, _remaining(deadline)))


def rank_remote(
    query: str,
    candidates: list[HybridSearchHit],
    limit: int,
) -> list[HybridSearchHit]:
    try:
        key, _ = _settings()
    except FileNotFoundError as exc:
        raise RuntimeError(f"Missing local Qwen file: {exc.filename}") from exc
    response = _exchange(_directory(), {
        "key": key, "query": query, "limit": limit,
        "docs": [[h.relative_path, h.text_preview, h.score] for h in candidates],
    })
    if "error" in response:
        raise RuntimeError(response["error"])
    return [
        replace(candidates[i], score=score, signals={**candidates[i].signals, **signals})
        for i, score, signals in response["results"]
    ]


def _check_critical():
    if _pressure() == 4:
        raise MemoryError("Mac memory pressure is critical")


class WorkerRetrieval(QwenRetrieval):
    @cached_property
    def passage_cache(self) -> PassageCache | None:
        try:
            identity = model_identity(self.root / EMBEDDING, str(self.embedding.device))
            return PassageCache(_directory(), identity)
        except (OSError, ValueError, sqlite3.Error, RuntimeError):
            return None

    def passage_vector(self, text: str) -> list[float]:
        cache = self.passage_cache
        return cache.vector(text, self) if cache else self(text)


def _rank(model, data, *, shared=False, reranker_only=False):
    docs, query, limit = data["docs"], data["query"], data["limit"]
    if not isinstance(query, str) or not 1 <= len(docs) <= 12 or not 1 <= limit <= 10:
        raise ValueError("Invalid shortlist")
    hits = [
        HybridSearchHit(str(i), score, "", path, "", None, text, 0, 0, 0)
        for i, (path, text, score) in enumerate(docs)
    ]

    def release_if_needed():
        # All dot products are complete. No vectors are needed by the reranker.
        if shared and _pressure() != 1:
            _drop_embedding(model)

    ranked = model._rank_candidates(
        query, hits, limit, indexed=False, reranker_only=reranker_only,
        check_pressure=_check_critical,
        before_rerank=release_if_needed,
    )
    return [[int(hit.doc_id), hit.score, hit.signals] for hit in ranked]


def _handle(conn, model, key, count, resident, idle):
    conn.settimeout(5)
    with conn.makefile("rb") as stream:
        data = _read(stream)
    if data == "status":
        status = {"running": True, "pid": os.getpid(), "completed": count}
        status.update(
            ollama_resident=resident,
            idle_seconds=min(idle, SHARED_IDLE) if resident is not False else idle,
            embedding_loaded="embedding" in model.__dict__,
            reranker_loaded="reranker" in model.__dict__,
        )
        cache = vars(model).get("passage_cache")
        if cache:
            status["passage_cache"] = {"hits": cache.hits, "misses": cache.misses, "errors": cache.errors}
        status["mode"] = getattr(model, "shortlist_mode", None)
        status["preloaded"] = getattr(model, "preloaded", False)
        status["queue_ms"] = getattr(model, "queue_ms", None)
        if count:
            status["precision"] = getattr(model.reranker, "precision", None)
            status["mlx_active_bytes"] = model.reranker.mx.get_active_memory()
        return status, False
    if data == "stop":
        return {"stopped": True}, True
    if not isinstance(data, dict) or data.get("key") != key:
        return {"restart": True}, True
    level = _pressure()
    if level == 2:
        return {"retry_pressure": True}, True
    if level != 1:
        return {"error": "Qwen released due to Mac memory pressure"}, True
    try:
        if "deadline" in data:
            if time.monotonic() >= data["deadline"]:
                return {"error": "Qwen queue deadline exceeded"}, False
            _send(conn, {"accepted": True})
        # Treat an unreachable residency probe conservatively. A queued warning
        # stays attached to this search even after normal pressure returns.
        shared = resident is not False
        lean = shared or bool(data.get("saw_warning"))
        if lean:
            _drop_embedding(model)
        model.shortlist_mode = "reranker-only" if lean else "full"
        if data.get("preload"):
            _ = model.reranker if lean else model.embedding
            model.preloaded = True
            return {"preloaded": True}, _pressure() != 1
        if "queued" in data:
            model.queue_ms = round((time.monotonic() - data["queued"]) * 1000, 1)
        results = _rank(model, data, shared=shared, reranker_only=lean)
        if shared and _pressure() != 1:
            _drop_embedding(model)
        model.reranker.mx.clear_cache()
        # A warning can reflect scratch allocations that were just freed.
        # Check again on the next idle tick, or before accepting more work.
        return {"results": results}, _pressure() == 4
    except MemoryError:
        return {"error": "Qwen released due to Mac memory pressure"}, True
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, AttributeError):
        return {"error": "Local Qwen inference failed. Check weights and device."}, True


def _serve(folder, model, key, idle):
    path = folder / "worker.sock"
    with index_file_lock(folder / "server.lock", timeout=5), socket.socket(socket.AF_UNIX) as server:
        if path.exists():
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise RuntimeError("Unexpected Qwen socket path")
            path.unlink()
        server.bind(str(path))
        try:
            path.chmod(0o600)
            server.listen(4)
            count = 0
            last_use = time.monotonic()
            next_poll = 0.0
            resident = None
            while True:
                now = time.monotonic()
                if now >= next_poll:
                    if _pressure() != 1:
                        return
                    resident = _ollama_resident()
                    next_poll = time.monotonic() + 2
                now = time.monotonic()
                remaining = _idle_policy(model, now - last_use, idle, resident)
                if remaining <= 0:
                    return
                server.settimeout(min(remaining, max(0.001, next_poll - now)))
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                with conn:
                    try:
                        response, retire = _handle(conn, model, key, count, resident, idle)
                        if response.get("preloaded"):
                            last_use = time.monotonic()
                        if "results" in response:
                            count += 1
                            last_use = time.monotonic()
                            # Refresh even in a continuous burst of requests.
                            if last_use >= next_poll:
                                resident = _ollama_resident()
                                next_poll = last_use + 2
                        if retire:
                            path.unlink(missing_ok=True)
                        _send(conn, response)
                        if retire:
                            return
                    except (OSError, ValueError, RuntimeError):
                        if not path.exists():
                            return
        finally:
            path.unlink(missing_ok=True)


def main():
    folder = _directory()
    if sys.argv[1:] == ["serve"]:
        _serve(folder, WorkerRetrieval(compact=True), *_settings())
    elif len(sys.argv) == 3 and sys.argv[1] == "precision":
        _select(sys.argv[2])
        print(json.dumps({"preference": sys.argv[2], "effective_root": str(_worker_root())}))
    elif sys.argv[1:] in (["status"], ["stop"]):
        try:
            print(json.dumps(_request(folder / "worker.sock", sys.argv[1])))
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
            print('{"running": false}')
    else:
        raise SystemExit("Use status, stop, or precision float16|int8")


if __name__ == "__main__":
    main()
