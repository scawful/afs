import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from afs import qwen_cache, qwen_worker


def test_cache_restart_edit_corruption_and_bound(monkeypatch, tmp_path):
    folder = tmp_path.resolve()
    monkeypatch.setattr(qwen_cache, "MAX_ROWS", 2)
    calls = []

    def encode(text):
        calls.append(text)
        return [0.25] * 1024

    passage = "private_path\nprivate_content"
    first = qwen_cache.PassageCache(folder, b"one")
    first.vector(passage, encode)
    cache = qwen_cache.PassageCache(folder, b"one")
    assert cache.vector(passage, encode) == [0.25] * 1024
    assert calls == [passage]
    assert cache.path.stat().st_mode & 0o777 == 0o600
    assert b"private_" not in cache.path.read_bytes()
    with closing(sqlite3.connect(cache.path)) as db, db:
        db.execute("UPDATE passages SET data=zeroblob(4128)")
    cache.vector(passage, encode)
    assert cache.errors == 1
    cache.vector(passage + "!", encode)
    qwen_cache.PassageCache(folder, b"two").vector(passage, encode)
    cache.vector(passage, encode)
    assert calls == [passage, passage, passage + "!", passage, passage]


def test_model_identity(tmp_path):
    names = ["model.safetensors", "tokenizer.json", "config.json"]
    for name in names:
        (tmp_path / name).write_text("a")
    original = qwen_cache.model_identity(tmp_path, "gpu")
    assert original != qwen_cache.model_identity(tmp_path, "cpu")
    for name in names:
        (tmp_path / name).write_text("b")
        assert original != qwen_cache.model_identity(tmp_path, "gpu")
        (tmp_path / name).write_text("a")


def test_worker_reuses_passages_only(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen_worker, "_pressure", lambda: 1)
    monkeypatch.setattr(qwen_worker, "_directory", lambda: tmp_path.resolve())
    monkeypatch.setattr(qwen_worker, "model_identity", lambda *args: b"id")
    encoded, reranked = [], []
    for query in ("first", "second"):
        model = qwen_worker.WorkerRetrieval(compact=True)
        model.__dict__.update(
            embedding=SimpleNamespace(
                device="gpu", vector=lambda t: encoded.append(t) or [1.0] * 1024
            ),
            reranker=SimpleNamespace(relevance=lambda q, d: reranked.append(q) or 0.8),
        )
        qwen_worker._rank(model, {"query": query, "docs": [["p", "body", 1]], "limit": 1})
    assert len(encoded) == 3 and encoded.count("p\nbody") == 1
    assert reranked == ["first", "second"]


def test_reject_link(tmp_path):
    (tmp_path / "passages.sqlite3").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError):
        qwen_cache.PassageCache(tmp_path.resolve(), b"id")
    assert not (tmp_path / "other").exists()


def test_database_failure_preserves_inference(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    (folder / "passages.sqlite3").write_bytes(b"broken database")
    monkeypatch.setattr(qwen_worker, "_directory", lambda: folder)
    monkeypatch.setattr(qwen_worker, "model_identity", lambda *args: b"id")
    model = qwen_worker.WorkerRetrieval(compact=True)
    model.__dict__["embedding"] = SimpleNamespace(device="cpu", vector=lambda _: [1.0] * 1024)
    assert model.passage_vector("body") == [1.0] * 1024
    assert model.passage_cache is None
