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
    monkeypatch.setattr(worker, "_pressure", lambda: level)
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
        if path.exists():
            break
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
