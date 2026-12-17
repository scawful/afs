import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from afs import qwen_worker as worker
from afs.hybrid_search import HybridSearchHit
from afs.qwen_retrieval import QwenRetrieval


def hit():
    return HybridSearchHit(
        "id", 0.5, "/private/source.py", "source.py", "scope", "project", "body",
        3, 12, 15, {"text": {"rank": 1}},
    )


def test_worker_keeps_paths_and_existing_signals_local(monkeypatch):
    monkeypatch.setattr(worker, "_settings", lambda: ("k", 10))
    monkeypatch.setattr(worker, "_directory", lambda: None)

    def exchange(folder, data):
        assert data["docs"] == [["source.py", "body", 0.5]]
        return {"results": [[0, 0.4, {"qwen_reranker": {"score": 0.9}}]]}

    monkeypatch.setattr(worker, "_exchange", exchange)
    result = worker.rank_remote("q", [hit()], 1)[0]
    assert result.source_path == hit().source_path and result.line_start == 12
    assert result.signals == {"text": {"rank": 1}, "qwen_reranker": {"score": 0.9}}


@pytest.mark.parametrize("level", [2, 4])
def test_pressure_prevents_start(monkeypatch, tmp_path, level):
    monkeypatch.setattr(worker, "_ollama_resident", lambda: False)
    monkeypatch.setattr(worker, "_pressure", lambda: level)
    monkeypatch.setattr(worker, "QUEUE_SECONDS", 0.02)
    monkeypatch.setattr(worker, "_launch", lambda: pytest.fail("started under pressure"))
    with pytest.raises(RuntimeError, match="pressure"):
        worker._exchange(tmp_path, {})


def test_critical_pressure_interrupts_ranking(monkeypatch):
    monkeypatch.setattr(worker, "_pressure", lambda: 4)
    model = QwenRetrieval()
    monkeypatch.setattr(model, "query_vector", lambda _: [1])
    with pytest.raises(MemoryError):
        worker._rank(model, {"docs": [["p", "body", 1]], "query": "q", "limit": 1})


@pytest.mark.parametrize("reason", ["idle", "pressure", "rotation", "stop"])
def test_socket_lifecycle(tmp_path, monkeypatch, reason):
    if not hasattr(socket, "AF_UNIX") or os.name != "posix":
        pytest.skip("Unix socket required")
    # Avoid the small Darwin sockaddr_un path limit on long pytest paths.
    monkeypatch.chdir(tmp_path)
    folder = worker.Path(".")
    path = folder / "worker.sock"
    monkeypatch.setattr(worker, "_ollama_resident", lambda: False)
    level = [1]
    monkeypatch.setattr(worker, "_pressure", lambda: level[0])
    model = QwenRetrieval()
    model.__dict__["embedding"] = SimpleNamespace(vector=lambda text: [1.0])
    model.__dict__["reranker"] = SimpleNamespace(
        relevance=lambda q, d: 0.7,
        mx=SimpleNamespace(clear_cache=lambda: None, get_active_memory=lambda: 100),
    )
    server = threading.Thread(target=worker._serve, args=(folder, model, "k", 0.5 if reason == "idle" else 10), daemon=True)
    server.start()
    for _ in range(100):
        try:
            if worker._request(path, "status")["running"]:
                break
        except (ConnectionRefusedError, FileNotFoundError):
            time.sleep(0.005)
    assert path.stat().st_mode & 0o777 == 0o600
    req = {"key": "k", "query": "question", "docs": [["p", "hello", 1]], "limit": 1}
    for _ in range(2):
        row = worker._request(path, req)["results"][0]
        assert row[2]["qwen_reranker"]["score"] == 0.7
    assert worker._request(path, "status")["completed"] == 2
    if reason == "pressure":
        level[0] = 2
        # Pressure should retire an idle worker without another query.
    elif reason == "rotation":
        assert worker._request(path, dict(req, key="new"))["restart"]
    elif reason == "stop":
        assert worker._request(path, "stop")["stopped"]
    server.join(4)
    assert not server.is_alive() and not path.exists()


def test_settings_rotate_on_weight_or_device_change(monkeypatch, tmp_path):
    monkeypatch.setenv("AFS_QWEN_ROOT", str(tmp_path))
    monkeypatch.setenv("AFS_QWEN_DEVICE", "cpu")
    for name in (worker.EMBEDDING, worker.RERANKER):
        directory = tmp_path / name
        directory.mkdir()
        for file in ("config.json", "tokenizer.json", "model.safetensors"):
            (directory / file).touch()
    key, _ = worker._settings()
    (directory / file).write_bytes(b"changed")
    new, _ = worker._settings()
    assert new != key
    monkeypatch.setenv("AFS_QWEN_DEVICE", "auto")
    assert worker._settings()[0] != new
    monkeypatch.setenv("AFS_QWEN_IDLE_SECONDS", "0")
    with pytest.raises(ValueError):
        worker._settings()


def test_launcher_routes_shortlist_only(monkeypatch):
    monkeypatch.setattr(worker.sys, "platform", "darwin")
    monkeypatch.setenv("AFS_ROOT", "/test/afs")
    monkeypatch.delenv("AFS_QWEN_WORKER", raising=False)
    monkeypatch.setattr(worker, "rank_remote", lambda *args: ["remote"])
    model = QwenRetrieval()
    monkeypatch.setattr(model, "_rank_candidates", lambda *a, **kw: ["local"])
    assert model.rank("q", [], 1, indexed=False) == []
    assert model.rank("q", [hit()], 1, indexed=False) == ["remote"]
    assert model.rank("q", [hit()], 1, indexed=True) == ["local"]
    monkeypatch.setenv("AFS_QWEN_WORKER", "0")
    assert model.rank("q", [hit()], 1, indexed=False) == ["local"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_worker_refuses_shared_directory(monkeypatch, tmp_path):
    home = tmp_path.resolve()
    monkeypatch.setattr(worker.Path, "home", lambda: home)
    directory = worker._directory()
    directory.chmod(0o755)
    with pytest.raises(RuntimeError, match="private directory"):
        worker._directory()


@pytest.mark.parametrize("resident", [True, None, False])
def test_idle_policy_yields_only_embedding_then_exits(resident):
    model = QwenRetrieval()
    clears = []
    model.__dict__["embedding"] = SimpleNamespace(mx=SimpleNamespace(clear_cache=lambda: clears.append(1)))
    model.__dict__["reranker"] = object()
    assert worker._idle_policy(model, 1, 120, resident) > 0
    assert "embedding" in vars(model)
    assert worker._idle_policy(model, 7, 120, resident) > 0
    assert "reranker" in vars(model)
    assert ("embedding" in vars(model)) == (resident is False)
    assert (worker._idle_policy(model, 20, 120, resident) <= 0) == (resident is not False)
    assert clears == ([] if resident is False else [1])
    assert worker._idle_policy(model, 4, 4, resident) <= 0


@pytest.mark.parametrize(("payload", "expected"), [
    (b'{"models":[]}', False), (b'{"models":[{"name":"gemma3:4b"}]}', True),
    (b'{"models":1}', None), (b'not json', None),
])
def test_ollama_probe_is_read_only(monkeypatch, payload, expected):
    calls = []
    def connect(host, port, timeout):
        assert (host, port) == ("127.0.0.1", 11434)
        assert timeout <= 0.2
        return SimpleNamespace(
            request=lambda *args: calls.append(args),
            getresponse=lambda: SimpleNamespace(status=200, read=lambda size: payload[:size]),
            close=lambda: calls.append("closed"),
        )
    monkeypatch.setattr(worker.http.client, "HTTPConnection", connect)
    assert worker._ollama_resident() is expected
    assert calls == [("GET", "/api/ps"), "closed"]


def test_warning_recovery_and_critical_cutoff(monkeypatch):
    monkeypatch.setattr(worker, "_ollama_resident", lambda: True)
    levels = iter([2, 1, 2, 4])
    monkeypatch.setattr(worker, "_pressure", lambda: next(levels))
    worker._wait_for_normal(time.monotonic() + 1)
    with pytest.raises(RuntimeError, match="pressure"):
        worker._wait_for_normal(time.monotonic() + 1)


def test_warning_drops_embedding_before_rerank(monkeypatch):
    monkeypatch.setattr(worker, "_pressure", lambda: 2)
    model = QwenRetrieval()
    events = []
    model.__dict__["embedding"] = SimpleNamespace(
        vector=lambda _: [1.0], mx=SimpleNamespace(clear_cache=lambda: events.append("released")),
    )

    def score(q, d):
        assert "embedding" not in vars(model)
        events.append("reranked")
        return 0.75

    model.__dict__["reranker"] = SimpleNamespace(relevance=score)
    result = worker._rank(model, {"docs": [["p", "body", 1]], "query": "q", "limit": 1}, shared=True)
    assert result[0][2]["qwen_reranker"]["score"] == 0.75
    assert events == ["released", "reranked"]


@pytest.mark.parametrize(("error", "expected"), [
    (ConnectionRefusedError, False), (TimeoutError, None),
])
def test_ollama_offline_or_slow(monkeypatch, error, expected):
    def fail(*args):
        raise error

    monkeypatch.setattr(worker.http.client.HTTPConnection, "request", fail)
    assert worker._ollama_resident() is expected


def test_retiring_worker_status_and_retry(monkeypatch, tmp_path, capsys):
    import io

    def retiring(*args):
        return worker._read(io.BytesIO())

    monkeypatch.setattr(worker, "_directory", lambda: tmp_path)
    monkeypatch.setattr(worker.sys, "argv", ["worker", "status"])
    monkeypatch.setattr(worker, "_request", retiring)
    worker.main()
    assert worker.json.loads(capsys.readouterr().out) == {"running": False}
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    replies = iter([retiring, lambda: {"results": []}])
    monkeypatch.setattr(worker, "_request", lambda *args: next(replies)())
    assert worker._exchange(tmp_path, {}) == {"results": []}


def test_precision_selection_requires_both_models(monkeypatch, tmp_path):
    home = tmp_path.resolve()
    monkeypatch.setattr(worker.Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("AFS_QWEN_ROOT", raising=False)
    assert worker._worker_root() == home / "models/qwen-retrieval"
    for name in (worker.EMBEDDING, worker.RERANKER):
        folder = home / "models/qwen-retrieval-int8" / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(worker.json.dumps({"quantization": worker.MLX_INT8}))
        for file in ("tokenizer.json", "model.safetensors"):
            (folder / file).touch()
        if name == worker.EMBEDDING:
            with pytest.raises(ValueError, match="Missing"):
                worker._select("int8")
            assert worker._worker_root() == home / "models/qwen-retrieval"
    assert worker._worker_root() == home / "models/qwen-retrieval-int8"
    (worker._directory() / "precision").write_text("float16")
    assert worker._worker_root() == home / "models/qwen-retrieval"
    worker._select("int8")
    assert worker._worker_root() == home / "models/qwen-retrieval-int8"
    assert QwenRetrieval().root == home / "models/qwen-retrieval"
    monkeypatch.setenv("AFS_QWEN_ROOT", str(home / "custom"))
    assert worker._worker_root() == home / "custom"
    with pytest.raises(ValueError, match="precision"):
        worker._select("int4")


def test_lock_wait_bounded_and_interruptible(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "QUEUE_SECONDS", 0.06)
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    with worker.index_file_lock(tmp_path / "client.lock"):
        with pytest.raises(RuntimeError, match="deadline"):
            worker._exchange(tmp_path, {})
        monkeypatch.setattr(worker, "_pressure", lambda: 4)
        with pytest.raises(RuntimeError, match="pressure"):
            worker._exchange(tmp_path, {})


def test_retry_warning_shares_deadline(tmp_path, monkeypatch):
    deadlines = []

    def request(path, payload):
        deadlines.append(payload["deadline"])
        if len(deadlines) == 1:
            return {"retry_pressure": True}
        return {"results": []}

    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    monkeypatch.setattr(worker, "_request", request)
    assert worker._exchange(tmp_path, {}) == {"results": []}
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1]


def test_preload_control_has_no_query(tmp_path, monkeypatch):
    done = threading.Event()
    requests = []
    monkeypatch.setattr(worker, "_directory", lambda: tmp_path)
    monkeypatch.setattr(worker, "_settings", lambda: ("test", 20))
    monkeypatch.setattr(worker, "_pressure", lambda: 1)

    def exchange(folder, payload):
        requests.append(payload)
        done.set()

    monkeypatch.setattr(worker, "_exchange", exchange)
    worker.preload()
    assert done.wait(2)
    assert requests == [{"key": "test", "preload": True}]


def test_preload_and_expired_admission(monkeypatch):
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    model = QwenRetrieval()
    model.__dict__["embedding"] = object()
    for delta in (-1, 10):
        server, client = socket.socketpair()
        with server, client:
            worker._send(client, {"key": "k", "deadline": time.monotonic() + delta, "preload": True})
            response, retire = worker._handle(server, model, "k", 0, False, 20)
            assert not retire
            if delta < 0:
                assert "deadline" in response["error"]
                assert not hasattr(model, "preloaded")
            else:
                with client.makefile("rb") as stream:
                    assert worker._read(stream) == {"accepted": True}
                assert response["preloaded"] and model.preloaded
                assert "reranker" not in vars(model)


def test_two_clients_serialize_while_preload_skips(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()
    calls = []

    def request(path, payload):
        calls.append(payload["key"])
        if payload["key"] == "first":
            entered.set()
            assert release.wait(2)
        return {"results": []}

    monkeypatch.setattr(worker, "_request", request)
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(worker._exchange, tmp_path, {"key": "first"})
        assert entered.wait(2)
        try:
            with pytest.raises(worker.IndexLockTimeout):
                worker._exchange(tmp_path, {"key": "speculative", "preload": True})
            second = pool.submit(worker._exchange, tmp_path, {"key": "second"})
            assert calls == ["first"]
        finally:
            release.set()
        assert first.result() == second.result() == {"results": []}
    assert calls == ["first", "second"]


@pytest.mark.parametrize("resident,warning", [(True, False), (None, False), (False, True)])
def test_lean_uses_lexical_order_without_embeddings(monkeypatch, resident, warning):
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    model = worker.WorkerRetrieval(compact=True)
    seen = []
    clears = []
    model.__dict__.update(
        embedding=SimpleNamespace(mx=SimpleNamespace(clear_cache=lambda: clears.append(True))),
        reranker=SimpleNamespace(
            relevance=lambda q, d: seen.append(d) or 0.6,
            mx=SimpleNamespace(clear_cache=lambda: None, get_active_memory=lambda: 1),
        ),
    )
    monkeypatch.setattr(model, "query_vector", lambda q: pytest.fail("embedded query"))

    def send(payload):
        server, client = socket.socketpair()
        with server, client:
            worker._send(client, payload)
            response, retire = worker._handle(server, model, "k", 1, resident, 20)
            assert not retire
            return response

    data = {"key": "k", "saw_warning": warning}
    assert send({**data, "preload": True})["preloaded"]
    docs = [[str(i), "body", i] for i in range(12)]
    result = send({**data, "docs": docs, "query": "q", "limit": 5})
    assert seen == [f"{i}\nbody" for i in range(6)]
    assert len(result["results"]) == 5
    assert clears == [True] and "passage_cache" not in vars(model)
    for _, _, signals in result["results"]:
        assert "qwen_embedding" not in signals
        assert signals["qwen_reranker"]["mode"] == "reranker-only"
    status = send("status")
    assert status["mode"] == "reranker-only" and not status["embedding_loaded"]


def test_warning_survives_admission(monkeypatch, tmp_path):
    levels = iter([2, 1, 1])
    monkeypatch.setattr(worker, "_pressure", lambda: next(levels))
    monkeypatch.setattr(worker, "_request", lambda path, payload: payload)
    assert worker._exchange(tmp_path, {})["saw_warning"]


def test_normal_residency_recovers_full_mode(monkeypatch):
    monkeypatch.setattr(worker, "_pressure", lambda: 1)
    model = QwenRetrieval()
    model.__dict__.update(
        reranker=SimpleNamespace(
            relevance=lambda q, d: 0.5,
            mx=SimpleNamespace(clear_cache=lambda: None),
        ),
    )
    for resident in (True, False):
        if not resident:
            model.__dict__["embedding"] = SimpleNamespace(vector=lambda text: [1.0])
        server, client = socket.socketpair()
        with server, client:
            worker._send(client, {"key": "k", "query": "q", "docs": [["p", "body", 1]], "limit": 1})
            response, retire = worker._handle(server, model, "k", 0, resident, 20)
            assert not retire
            assert ("qwen_embedding" in response["results"][0][2]) == (not resident)
            assert model.shortlist_mode == ("reranker-only" if resident else "full")
