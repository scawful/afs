"""Tests for shared SQLite helper and MessageStore indexes/batching."""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from afs.message_store import SCHEMA_VERSION as MESSAGE_SCHEMA_VERSION
from afs.message_store import MessageStore
from afs.sqlite_store import open_sqlite, set_wal_mode


def test_open_sqlite_sets_writable_pragmas_and_wal(tmp_path: Path) -> None:
    db_path = tmp_path / "state.sqlite3"
    with closing(open_sqlite(db_path, enable_wal=True, busy_timeout_ms=2500)) as conn:
        assert conn.row_factory is sqlite3.Row
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 2500
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        # synchronous=NORMAL is 1 in SQLite.
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        # temp_store=MEMORY is 2 in SQLite.
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2


def test_open_sqlite_readonly_never_creates_or_enables_wal(tmp_path: Path) -> None:
    missing = tmp_path / "missing_dir" / "state.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        open_sqlite(missing, read_only=True, enable_wal=True)
    assert not missing.parent.exists()
    assert not missing.exists()

    db_path = tmp_path / "ro.sqlite3"
    with closing(sqlite3.connect(str(db_path))) as seed:
        seed.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        seed.execute("INSERT INTO items (name) VALUES ('ok')")
        seed.commit()

    db_path.chmod(0o444)
    tmp_path.chmod(0o555)
    try:
        with closing(
            open_sqlite(db_path, read_only=True, enable_wal=True, immutable_if_no_wal=True)
        ) as conn:
            row = conn.execute("SELECT name FROM items").fetchone()
            assert row["name"] == "ok"
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal"
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO items (name) VALUES ('nope')")
    finally:
        tmp_path.chmod(0o755)
        db_path.chmod(0o644)
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_open_sqlite_readonly_handles_active_wal_sidecar(tmp_path: Path) -> None:
    db_path = tmp_path / "live.sqlite3"
    with closing(open_sqlite(db_path, enable_wal=True)) as writer:
        writer.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        writer.execute("INSERT INTO kv VALUES ('a', '1')")
        writer.commit()
        with closing(
            open_sqlite(db_path, read_only=True, immutable_if_no_wal=True)
        ) as reader:
            assert reader.execute("SELECT v FROM kv WHERE k='a'").fetchone()[0] == "1"


def test_open_sqlite_closes_connection_on_corrupt_file(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.sqlite3"
    bad.write_bytes(b"not a valid sqlite database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        open_sqlite(bad, enable_wal=True)
    assert os.path.exists(bad)


def test_message_store_indexes_and_chunked_states_for(tmp_path: Path) -> None:
    root = tmp_path / "bus"
    store = MessageStore(root)
    ids = [f"msg-{i:04d}" for i in range(1150)]
    with closing(store._connect()) as conn:
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_messages_reply_to" in indexes
        assert "idx_messages_expires_at" in indexes
        assert "idx_acks_by_norm_status" in indexes
        assert conn.execute("PRAGMA user_version").fetchone()[0] == MESSAGE_SCHEMA_VERSION
        conn.executemany(
            "INSERT INTO message_acks (message_id, by_norm, status, at) "
            "VALUES (?, 'worker', ?, '2026-01-01T00:00:00+00:00')",
            [(ids[0], "read"), (ids[0], "done"), (ids[750], "read"), (ids[-1], "done")],
        )
    states = store.states_for(ids, "worker")
    assert states[ids[0]] == "done"
    assert states[ids[750]] == "read"
    assert states[ids[-1]] == "done"
    assert len(states) == 3


def test_message_store_reads_v2_readonly_and_upgrades_on_write(tmp_path: Path) -> None:
    root = tmp_path / "bus"
    store = MessageStore(root)
    msg = SimpleNamespace(
        id="m-legacy",
        from_agent="alice",
        to="bob",
        msg_type="note",
        topic="sync",
        payload={"text": "hello"},
        timestamp="2026-01-01T00:00:00+00:00",
        expires_at=None,
        scope_id="",
        reply_to=None,
    )
    store.insert(msg)
    with closing(sqlite3.connect(str(store.path))) as conn:
        conn.execute("DROP INDEX idx_messages_reply_to")
        conn.execute("DROP INDEX idx_messages_expires_at")
        conn.execute("DROP INDEX idx_acks_by_norm_status")
        conn.execute("PRAGMA user_version=2")
        conn.commit()

    # Read-only access still sees existing v2 message without rewriting user_version.
    fetched = store.get("m-legacy")
    assert fetched is not None
    assert fetched["id"] == "m-legacy"
    with closing(sqlite3.connect(str(store.path))) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2

    # Next write upgrades to v3 and adds the missing indexes.
    store.update_fields("m-legacy", timestamp="2026-01-01T00:01:00+00:00")
    with closing(sqlite3.connect(str(store.path))) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == MESSAGE_SCHEMA_VERSION
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_messages_reply_to" in indexes
        assert "idx_messages_expires_at" in indexes
        assert "idx_acks_by_norm_status" in indexes


def _hold_exclusive_lock(db_path: Path) -> sqlite3.Connection:
    holder = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
    holder.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
    holder.execute("BEGIN EXCLUSIVE")
    return holder


def test_set_wal_mode_retries_until_lock_is_released(tmp_path: Path) -> None:
    db_path = tmp_path / "state.sqlite3"
    holder = _hold_exclusive_lock(db_path)
    release = threading.Timer(0.2, lambda: holder.execute("COMMIT"))
    with closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
        conn.execute("PRAGMA busy_timeout=0")
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
        release.start()
        try:
            set_wal_mode(conn, timeout_seconds=5.0)
        finally:
            release.join()
            holder.close()
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_set_wal_mode_raises_on_persistent_lock_and_other_errors(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state.sqlite3"
    holder = _hold_exclusive_lock(db_path)
    try:
        with closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
            conn.execute("PRAGMA busy_timeout=0")
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                set_wal_mode(conn, timeout_seconds=0.05)
    finally:
        holder.close()

    calls: list[str] = []

    class _Broken:
        def execute(self, sql: str) -> None:
            calls.append(sql)
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        set_wal_mode(_Broken(), timeout_seconds=5.0)  # type: ignore[arg-type]
    assert calls == ["PRAGMA journal_mode=WAL"]
