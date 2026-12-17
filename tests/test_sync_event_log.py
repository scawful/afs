"""Tests for sync-safe per-host ULID event log and idempotent SQLite folder."""

from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import stat
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from afs.sync_event_log import (
    DEFAULT_DB_FILENAME,
    DEFAULT_EVENTS_SUBDIR,
    EVENT_SCHEMA_VERSION,
    ULID_LENGTH,
    MonotonicUlidGenerator,
    SyncEvent,
    SyncEventFolder,
    SyncEventKind,
    SyncEventLog,
    SyncEventStoreError,
    default_events_root,
    default_host_id,
    default_projection_db_path,
    generate_ulid,
    is_valid_ulid,
    normalize_ulid,
    parse_ulid_timestamp_ms,
    rebuild_projection,
    sanitize_host_id,
    summarize_sync_events,
)

MAX_TS_MS = (1 << 48) - 1
BASE_TS_MS = 1_700_000_000_000  # 2023-11-14T22:13:20Z


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _rsync_no_delete(src: Path, dst: Path) -> None:
    """Simulate newer-wins, no-delete rsync between two event roots."""
    if not src.exists():
        return
    for root, _dirs, files in os.walk(src):
        rel_dir = Path(root).relative_to(src)
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name.startswith("."):
                continue
            src_file = Path(root) / name
            dst_file = target_dir / name
            if not dst_file.exists() or (
                src_file.stat().st_mtime_ns,
                src_file.stat().st_size,
            ) >= (
                dst_file.stat().st_mtime_ns,
                dst_file.stat().st_size,
            ):
                shutil.copy2(src_file, dst_file)


def _applied_event_keys(db_path: Path) -> list[tuple[str, str, int, str]]:
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = conn.execute(
            "SELECT event_id, host_id, ts_ms, kind FROM applied_events ORDER BY event_id"
        ).fetchall()
    return [(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows]


def _build_full_scenario_events() -> list[SyncEvent]:
    """Build a deterministic cross-host event stream covering all event kinds."""
    gen_a = MonotonicUlidGenerator(
        randbytes=lambda n: bytes([0x10 + i for i in range(n)])
    )
    gen_b = MonotonicUlidGenerator(
        randbytes=lambda n: bytes([0x20 + i for i in range(n)])
    )

    def ev(
        host: str,
        gen: MonotonicUlidGenerator,
        ts_offset: int,
        kind: SyncEventKind,
        entity_id: str,
        actor: str,
        payload: dict[str, Any],
    ) -> SyncEvent:
        ts_ms = BASE_TS_MS + ts_offset
        return SyncEvent(
            event_id=gen.generate(ts_ms=ts_ms),
            host_id=host,
            ts_ms=ts_ms,
            kind=kind,
            entity_id=entity_id,
            actor=actor,
            payload=payload,
        )

    return [
        ev(
            "host-a",
            gen_a,
            10,
            SyncEventKind.MESSAGE_CREATED,
            "msg-1",
            "alice",
            {"body": "hello world", "topic": "build"},
        ),
        ev(
            "host-a",
            gen_a,
            20,
            SyncEventKind.MESSAGE_ACKED,
            "msg-1",
            "bob",
            {"status": "read"},
        ),
        ev(
            "host-b",
            gen_b,
            30,
            SyncEventKind.MESSAGE_ACKED,
            "msg-1",
            "bob",
            {"status": "done"},
        ),
        ev(
            "host-b",
            gen_b,
            35,
            SyncEventKind.MESSAGE_ACKED,
            "msg-1",
            "carol",
            {"status": "read"},
        ),
        ev(
            "host-a",
            gen_a,
            40,
            SyncEventKind.HANDOFF_CREATED,
            "ho-1",
            "alice",
            {"title": "Shift 1", "metadata": {"branch": "main"}},
        ),
        ev(
            "host-b",
            gen_b,
            50,
            SyncEventKind.HANDOFF_ACKED,
            "ho-1",
            "bob",
            {},
        ),
        ev(
            "host-a",
            gen_a,
            60,
            SyncEventKind.HANDOFF_CLOSED,
            "ho-1",
            "alice",
            {},
        ),
        ev(
            "host-b",
            gen_b,
            70,
            SyncEventKind.HANDOFF_ACKED,
            "ho-1",
            "carol",
            {},
        ),
        ev(
            "host-a",
            gen_a,
            80,
            SyncEventKind.WORK_CREATED,
            "work-1",
            "alice",
            {"title": "Initial", "status": "pending", "priority": 1, "owner": "alice"},
        ),
        ev(
            "host-b",
            gen_b,
            90,
            SyncEventKind.WORK_UPDATED,
            "work-1",
            "bob",
            {"priority": 2, "tag": "sync"},
        ),
        ev(
            "host-a",
            gen_a,
            95,
            SyncEventKind.WORK_UPDATED,
            "work-1",
            "alice",
            {"title": "Renamed", "notes": "check edge cases"},
        ),
        ev(
            "host-b",
            gen_b,
            100,
            SyncEventKind.WORK_STATUS_CHANGED,
            "work-1",
            "bob",
            {"status": "in_progress"},
        ),
        ev(
            "host-a",
            gen_a,
            110,
            SyncEventKind.WORK_CREATED,
            "work-2",
            "alice",
            {"title": "Soon archived", "status": "open"},
        ),
        ev(
            "host-a",
            gen_a,
            120,
            SyncEventKind.WORK_ARCHIVED,
            "work-2",
            "alice",
            {},
        ),
        ev(
            "host-b",
            gen_b,
            130,
            SyncEventKind.WORK_STATUS_CHANGED,
            "work-2",
            "bob",
            {"status": "in_progress"},
        ),
        ev(
            "host-a",
            gen_a,
            140,
            SyncEventKind.CLAIM_ACQUIRED,
            "repo:alpha",
            "alice",
            {},
        ),
        ev(
            "host-a",
            gen_a,
            150,
            SyncEventKind.CLAIM_RELEASED,
            "repo:alpha",
            "alice",
            {},
        ),
        ev(
            "host-b",
            gen_b,
            160,
            SyncEventKind.CLAIM_ACQUIRED,
            "repo:alpha",
            "bob",
            {},
        ),
        ev(
            "host-b",
            gen_b,
            170,
            SyncEventKind.CLAIM_ACQUIRED,
            "repo:alpha",
            "carol",
            {"holder": "carol"},
        ),
    ]


# ---------------------------------------------------------------------------
# ULID tests
# ---------------------------------------------------------------------------


def test_ulid_format_validation_and_timestamp_roundtrip() -> None:
    assert is_valid_ulid("0" * ULID_LENGTH)
    assert is_valid_ulid("7" + "Z" * (ULID_LENGTH - 1))
    assert parse_ulid_timestamp_ms("0" * ULID_LENGTH) == 0
    assert parse_ulid_timestamp_ms("7" + "Z" * (ULID_LENGTH - 1)) == MAX_TS_MS

    for sample_ts in (0, 1, BASE_TS_MS, MAX_TS_MS):
        uid = generate_ulid(ts_ms=sample_ts)
        assert len(uid) == ULID_LENGTH
        assert uid == uid.upper()
        assert is_valid_ulid(uid)
        assert not set(uid) & {"I", "L", "O", "U"}
        assert parse_ulid_timestamp_ms(uid) == sample_ts

    invalid_values: list[Any] = [
        "",
        "0" * 25,
        "0" * 27,
        "8" + "0" * 25,  # overflows 48-bit timestamp
        "01ar3n5ek4" + "0" * 16,  # lowercase
        "0" * 25 + "I",
        "0" * 25 + "L",
        "0" * 25 + "O",
        "0" * 25 + "U",
        "0" * 26 + "\n",
        12345,
        None,
    ]
    for bad in invalid_values:
        assert not is_valid_ulid(bad)
        with pytest.raises(ValueError):
            parse_ulid_timestamp_ms(bad)

    lowered = "  01hf7k9abc" + "defghjkmnpqrstvw" + "  "
    assert normalize_ulid(lowered) == lowered.strip().upper()
    with pytest.raises(ValueError):
        normalize_ulid("not-a-ulid")
    with pytest.raises(ValueError):
        normalize_ulid(123)  # type: ignore[arg-type]  # verify runtime non-str guard


def test_generate_ulid_explicit_ts_honored_after_wall_clock_and_is_monotonic() -> None:
    current = generate_ulid()
    assert is_valid_ulid(current)

    older = generate_ulid(ts_ms=BASE_TS_MS)
    assert parse_ulid_timestamp_ms(older) == BASE_TS_MS

    burst = [generate_ulid(ts_ms=BASE_TS_MS + 42) for _ in range(250)]
    assert all(parse_ulid_timestamp_ms(u) == BASE_TS_MS + 42 for u in burst)
    assert burst == sorted(burst)
    assert len(set(burst)) == len(burst)

    # Explicit max timestamp must not poison default wall-clock generator.
    at_max = generate_ulid(ts_ms=MAX_TS_MS)
    assert parse_ulid_timestamp_ms(at_max) == MAX_TS_MS
    after_max = generate_ulid()
    assert parse_ulid_timestamp_ms(after_max) < MAX_TS_MS
    assert after_max > current


def test_monotonic_ulid_generator_burst_clock_regression_and_overflow() -> None:
    gen = MonotonicUlidGenerator(
        clock_ms=lambda: BASE_TS_MS,
        randbytes=lambda n: b"\x00" * n,
    )
    burst = [gen.generate() for _ in range(1_500)]
    assert len(set(burst)) == 1_500
    assert all(burst[i] < burst[i + 1] for i in range(len(burst) - 1))
    assert all(parse_ulid_timestamp_ms(u) == BASE_TS_MS for u in burst)

    # Backward clock step stays strictly monotonic and holds last timestamp.
    regressed = gen.generate(ts_ms=BASE_TS_MS - 500)
    assert regressed > burst[-1]
    assert parse_ulid_timestamp_ms(regressed) == BASE_TS_MS

    # Overflowing 80-bit randomness advances timestamp by 1 ms.
    overflow_gen = MonotonicUlidGenerator(randbytes=lambda n: b"\xff" * n)
    first = overflow_gen.generate(ts_ms=BASE_TS_MS)
    second = overflow_gen.generate(ts_ms=BASE_TS_MS)
    assert second > first
    assert parse_ulid_timestamp_ms(first) == BASE_TS_MS
    assert parse_ulid_timestamp_ms(second) == BASE_TS_MS + 1
    assert second[10:] == "0" * 16

    # Exhausting both timestamp and randomness raises OverflowError.
    exhausted = MonotonicUlidGenerator(randbytes=lambda n: b"\xff" * n)
    exhausted.generate(ts_ms=MAX_TS_MS)
    with pytest.raises(OverflowError):
        exhausted.generate(ts_ms=MAX_TS_MS)

    for bad_ts in (-1, MAX_TS_MS + 1, True, False):
        with pytest.raises(ValueError):
            gen.generate(ts_ms=bad_ts)  # type: ignore[arg-type]  # verify bool/range guard


def test_monotonic_ulid_generator_thread_safety() -> None:
    gen = MonotonicUlidGenerator(clock_ms=lambda: BASE_TS_MS)
    threads_count = 8
    per_thread = 250
    buckets: list[list[str]] = [[] for _ in range(threads_count)]
    barrier = threading.Barrier(threads_count)

    def worker(idx: int) -> None:
        barrier.wait()
        buckets[idx] = [gen.generate() for _ in range(per_thread)]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for bucket in buckets:
        assert all(bucket[i] < bucket[i + 1] for i in range(len(bucket) - 1))
    all_ids = [uid for bucket in buckets for uid in bucket]
    assert len(set(all_ids)) == threads_count * per_thread


# ---------------------------------------------------------------------------
# Host ID & event envelope tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("host-a", "host-a"),
        ("Node_01", "Node_01"),
        ("workstation.local", "workstation.local"),
        ("  host-b  ", "host-b"),
        ("a", "a"),
    ],
)
def test_sanitize_host_id_accepts_valid(raw: str, expected: str) -> None:
    assert sanitize_host_id(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        ".",
        "..",
        "../etc",
        "a/b",
        "a\\b",
        "host..name",
        ".hidden",
        "-leading",
        "_leading",
        "host name",
        "host:8080",
        "host\x00a",
        "a" * 129,
        123,
        None,
    ],
)
def test_sanitize_host_id_rejects_invalid_and_traversal(bad: Any) -> None:
    with pytest.raises(ValueError):
        sanitize_host_id(bad)


def test_default_host_id_normalizes_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("socket.gethostname", lambda: "My Laptop! (01).local")
    assert default_host_id() == "My-Laptop-01-.local"

    monkeypatch.setattr("socket.gethostname", lambda: "...")
    assert default_host_id() == "unknown-host"

    monkeypatch.setattr("socket.gethostname", lambda: "")
    assert default_host_id() == "unknown-host"


def test_sync_event_json_roundtrip_and_validation() -> None:
    uid = generate_ulid(ts_ms=BASE_TS_MS)
    event = SyncEvent(
        event_id=uid,
        host_id="host-a",
        ts_ms=BASE_TS_MS,
        kind=SyncEventKind.MESSAGE_CREATED,
        entity_id="msg-1",
        actor="alice",
        payload={"body": "line1\nline2\r\nunicode-\u00e9", "nested": [1, True, None]},
    )
    line = event.to_json_line()
    assert line.endswith("\n")
    assert line.count("\n") == 1
    assert SyncEvent.from_json_line(line) == event
    assert SyncEvent.from_json_line(line.encode("utf-8")) == event

    base = event.to_dict()
    assert base["v"] == EVENT_SCHEMA_VERSION

    bad_overrides: list[dict[str, Any]] = [
        {"v": 2},
        {"v": True},
        {"event_id": "invalid"},
        {"host_id": "../evil"},
        {"host_id": " host-a "},
        {"ts_ms": -1},
        {"ts_ms": False},
        {"kind": "unknown.event"},
        {"entity_id": ""},
        {"entity_id": "bad\x00id"},
        {"actor": "   "},
        {"payload": ["not", "a", "dict"]},
        {"payload": None},
    ]
    for override in bad_overrides:
        candidate = dict(base)
        candidate.update(override)
        with pytest.raises(ValueError):
            SyncEvent.from_dict(candidate)

    with pytest.raises(ValueError):
        SyncEvent(
            event_id=uid,
            host_id="host-a",
            ts_ms=BASE_TS_MS,
            kind=SyncEventKind.WORK_UPDATED,
            entity_id="w1",
            actor="alice",
            payload={"score": float("nan")},
        )
    with pytest.raises(ValueError):
        SyncEvent.from_json_line(
            json.dumps({**base, "payload": {"x": float("inf")}}) + "\n"
        )
    with pytest.raises(ValueError):
        SyncEvent.from_json_line(b"\xff\xfe\n")
    with pytest.raises(ValueError):
        SyncEvent.from_json_line("[1, 2, 3]\n")


# ---------------------------------------------------------------------------
# Storage, rotation, permissions, symlinks, concurrency
# ---------------------------------------------------------------------------


def test_default_paths_rotation_permissions_and_cross_host_guard(tmp_path: Path) -> None:
    context = tmp_path / "ctx"
    assert default_events_root(context) == context / ".afs" / DEFAULT_EVENTS_SUBDIR
    assert default_projection_db_path(context) == context / ".afs" / DEFAULT_DB_FILENAME

    for bad_max in (0, -10, True):
        with pytest.raises(ValueError):
            SyncEventLog(tmp_path / "ev", host_id="host-a", rotate_max_bytes=bad_max)

    log = SyncEventLog.for_context(context, host_id="host-a", rotate_max_bytes=260)
    # __init__ creates nothing.
    assert not context.exists()

    e1 = log.append(
        SyncEventKind.WORK_CREATED,
        entity_id="w1",
        actor="alice",
        payload={"title": "first item with some text"},
        ts_ms=BASE_TS_MS,
    )
    e2 = log.append(
        SyncEventKind.WORK_UPDATED,
        entity_id="w1",
        actor="alice",
        payload={"notes": "second item forces rotation to a new segment"},
        ts_ms=BASE_TS_MS + 1,
    )
    # Increase limit on a second writer pointing at the same root to confirm a
    # later same-day append stays in the latest rotated segment when it fits.
    log_roomy = SyncEventLog.for_context(context, host_id="host-a", rotate_max_bytes=1024)
    e2b = log_roomy.append(
        SyncEventKind.WORK_UPDATED,
        entity_id="w1",
        actor="alice",
        payload={"extra": "fits"},
        ts_ms=BASE_TS_MS + 2,
    )
    next_day_ms = BASE_TS_MS + 86_400_000
    e3 = log.append(
        SyncEventKind.WORK_UPDATED,
        entity_id="w1",
        actor="alice",
        payload={"notes": "next utc day"},
        ts_ms=next_day_ms,
    )

    host_dir = log.host_dir
    files = sorted(p.name for p in host_dir.iterdir())
    assert files == sorted(
        [
            "2023-11-14.jsonl",
            f"2023-11-14-{e2.event_id}.jsonl",
            "2023-11-15.jsonl",
        ]
    )
    # No stray .lock files in synced directory.
    assert not any(name.endswith(".lock") for name in files)
    assert stat.S_IMODE(host_dir.stat().st_mode) == 0o700
    for name in files:
        assert stat.S_IMODE((host_dir / name).stat().st_mode) == 0o600

    # Cross-host write is refused.
    foreign = SyncEvent(
        event_id=generate_ulid(ts_ms=BASE_TS_MS + 3),
        host_id="host-b",
        ts_ms=BASE_TS_MS + 3,
        kind=SyncEventKind.WORK_ARCHIVED,
        entity_id="w1",
        actor="bob",
    )
    with pytest.raises(ValueError, match="cross-host"):
        log.append_event(foreign)

    folder = SyncEventFolder.for_context(context)
    result = folder.fold()
    assert result.files_scanned == 3
    assert result.events_applied == 4
    assert stat.S_IMODE(folder.db_path.stat().st_mode) == 0o600
    items = folder.read_work_items()
    assert len(items) == 1
    assert items[0]["last_event_id"] == e3.event_id
    assert json.loads(items[0]["payload_json"]) == {"extra": "fits", "notes": "next utc day"}
    assert e1.event_id < e2.event_id < e2b.event_id < e3.event_id


def test_durable_append_propagates_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = SyncEventLog(tmp_path / "events", host_id="host-a", durable=True)
    log.append(SyncEventKind.WORK_CREATED, entity_id="w1", actor="alice", ts_ms=BASE_TS_MS)

    def fail_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="simulated fsync failure"):
        log.append(
            SyncEventKind.WORK_UPDATED, entity_id="w1", actor="alice", ts_ms=BASE_TS_MS + 1
        )


def test_concurrent_thread_appends_stay_valid_and_complete(tmp_path: Path) -> None:
    events_root = tmp_path / "events"
    log = SyncEventLog(events_root, host_id="host-a")
    threads_count = 6
    per_thread = 50
    barrier = threading.Barrier(threads_count)
    written: list[str] = []
    written_lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        local_ids = []
        for step in range(per_thread):
            ev = log.append(
                SyncEventKind.MESSAGE_CREATED,
                entity_id=f"m-{idx}-{step}",
                actor=f"worker-{idx}",
                payload={"body": f"payload-{idx}-{step}"},
                ts_ms=BASE_TS_MS + idx * 1000 + step,
            )
            local_ids.append(ev.event_id)
        with written_lock:
            written.extend(local_ids)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    folder = SyncEventFolder(events_root, tmp_path / "proj.sqlite3")
    res = folder.fold()
    assert res.events_applied == threads_count * per_thread
    assert res.corrupt_lines_skipped == 0
    assert res.incomplete_trailing_lines == 0
    assert len(set(written)) == threads_count * per_thread
    assert len(folder.read_messages()) == threads_count * per_thread


def test_symlinks_are_skipped_or_rejected(tmp_path: Path) -> None:
    events_root = tmp_path / "events"
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "2023-11-14.jsonl"
    secret_event = SyncEvent(
        event_id=generate_ulid(ts_ms=BASE_TS_MS),
        host_id="host-x",
        ts_ms=BASE_TS_MS,
        kind=SyncEventKind.WORK_CREATED,
        entity_id="secret",
        actor="mallory",
    )
    secret_file.write_text(secret_event.to_json_line(), encoding="utf-8")

    real_host = events_root / "host-a"
    real_host.mkdir(parents=True)
    os.symlink(secret_file, real_host / "2023-11-14.jsonl")
    os.symlink(outside, events_root / "host-link")
    # Also ensure hidden rsync temp files are ignored.
    (real_host / ".2023-11-14.jsonl.tmp123").write_text("garbage", encoding="utf-8")

    folder = SyncEventFolder(events_root, tmp_path / "proj.sqlite3")
    res = folder.fold()
    assert res.files_scanned == 0
    assert res.events_applied == 0
    assert folder.read_work_items() == []

    summary = summarize_sync_events(events_root)
    assert summary["file_count"] == 0
    assert summary["total_events"] == 0

    # Appending into a symlinked host directory is rejected.
    with pytest.raises(ValueError, match="symbolic link"):
        SyncEventLog(events_root, host_id="host-link").append(
            SyncEventKind.WORK_CREATED, entity_id="w1", actor="alice", ts_ms=BASE_TS_MS
        )

    # Symlinked (dangling) projection DB path is rejected.
    dangling_db = tmp_path / "dangling.sqlite3"
    os.symlink(tmp_path / "does-not-exist.sqlite3", dangling_db)
    with pytest.raises(ValueError, match="symbolic link"):
        SyncEventFolder(events_root, dangling_db).fold()
    with pytest.raises(ValueError, match="symbolic link"):
        SyncEventFolder(events_root, dangling_db).read_messages()


# ---------------------------------------------------------------------------
# Dual-host sync, commutativity, anti-resurrection, out-of-order
# ---------------------------------------------------------------------------


def test_offline_dual_host_concurrent_sync_converges_without_loss(
    tmp_path: Path,
) -> None:
    root_a = tmp_path / "host_a" / "events"
    root_b = tmp_path / "host_b" / "events"
    db_a = tmp_path / "host_a" / "state.sqlite3"
    db_b = tmp_path / "host_b" / "state.sqlite3"

    log_a = SyncEventLog(root_a, host_id="host-a")
    log_b = SyncEventLog(root_b, host_id="host-b")

    # Initial shared message created on host A, then both go offline after sync.
    log_a.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="msg-shared",
        actor="alice",
        payload={"body": "deploy ready"},
        ts_ms=BASE_TS_MS,
    )
    _rsync_no_delete(root_a, root_b)

    # Concurrent offline writes on host A and host B.
    log_a.append(
        SyncEventKind.MESSAGE_ACKED,
        entity_id="msg-shared",
        actor="alice",
        payload={"status": "done"},
        ts_ms=BASE_TS_MS + 10,
    )
    log_a.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="msg-from-a",
        actor="alice",
        payload={"body": "offline A"},
        ts_ms=BASE_TS_MS + 20,
    )
    log_a.append(
        SyncEventKind.WORK_CREATED,
        entity_id="w-1",
        actor="alice",
        payload={"title": "Sync task", "owner": "alice"},
        ts_ms=BASE_TS_MS + 30,
    )

    log_b.append(
        SyncEventKind.MESSAGE_ACKED,
        entity_id="msg-shared",
        actor="bob",
        payload={"status": "read"},
        ts_ms=BASE_TS_MS + 12,
    )
    log_b.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="msg-from-b",
        actor="bob",
        payload={"body": "offline B"},
        ts_ms=BASE_TS_MS + 22,
    )
    log_b.append(
        SyncEventKind.WORK_UPDATED,
        entity_id="w-1",
        actor="bob",
        payload={"priority": "high"},
        ts_ms=BASE_TS_MS + 35,
    )

    # Bidirectional rsync (no delete).
    _rsync_no_delete(root_a, root_b)
    _rsync_no_delete(root_b, root_a)

    folder_a = SyncEventFolder(root_a, db_a)
    folder_b = SyncEventFolder(root_b, db_b)
    folder_a.fold()
    folder_b.fold()

    assert _canonical_bytes(folder_a.snapshot()) == _canonical_bytes(folder_b.snapshot())
    assert _applied_event_keys(db_a) == _applied_event_keys(db_b)
    assert {m["message_id"] for m in folder_a.read_messages()} == {
        "msg-shared",
        "msg-from-a",
        "msg-from-b",
    }
    acks = {(r["actor"], r["status"]) for r in folder_a.read_message_acks("msg-shared")}
    assert acks == {("alice", "done"), ("bob", "read")}
    work = folder_a.read_work_items()[0]
    assert work["title"] == "Sync task"
    assert json.loads(work["payload_json"]) == {"owner": "alice", "priority": "high"}

    # Second round: both hosts append more offline events, then re-sync.
    log_a.append(
        SyncEventKind.CLAIM_ACQUIRED,
        entity_id="res-1",
        actor="alice",
        ts_ms=BASE_TS_MS + 100,
    )
    log_b.append(
        SyncEventKind.MESSAGE_ACKED,
        entity_id="msg-shared",
        actor="bob",
        payload={"status": "done"},
        ts_ms=BASE_TS_MS + 105,
    )
    _rsync_no_delete(root_a, root_b)
    _rsync_no_delete(root_b, root_a)

    folder_a.fold()
    folder_b.fold()
    assert _canonical_bytes(folder_a.snapshot()) == _canonical_bytes(folder_b.snapshot())
    assert _applied_event_keys(db_a) == _applied_event_keys(db_b)


def test_out_of_order_and_shuffled_replay_converges_identically(
    tmp_path: Path,
) -> None:
    events = _build_full_scenario_events()
    host_a_first = [e for e in events if e.host_id == "host-a"] + [
        e for e in events if e.host_id == "host-b"
    ]
    host_b_first = [e for e in events if e.host_id == "host-b"] + [
        e for e in events if e.host_id == "host-a"
    ]

    orderings: list[tuple[str, list[SyncEvent]]] = [
        ("forward", sorted(events, key=lambda e: e.event_id)),
        ("reverse", sorted(events, key=lambda e: e.event_id, reverse=True)),
        ("a-then-b", host_a_first),
        ("b-then-a", host_b_first),
    ]
    for seed in range(15):
        shuffled = list(events)
        random.Random(seed).shuffle(shuffled)
        orderings.append((f"perm-{seed}", shuffled))

    expected_bytes: bytes | None = None
    expected_snapshot: dict[str, list[dict[str, Any]]] | None = None

    for label, ordered in orderings:
        run_root = tmp_path / label / "events"
        run_db = tmp_path / label / "proj.sqlite3"
        folder = SyncEventFolder(run_root, run_db)
        # Feed one event per fold() call so internal batch sorting cannot mask
        # non-commutative SQL upsert rules.
        for idx, event in enumerate(ordered):
            host_dir = run_root / event.host_id
            host_dir.mkdir(parents=True, exist_ok=True)
            seg = host_dir / f"step-{idx:03d}.jsonl"
            seg.write_text(event.to_json_line(), encoding="utf-8")
            step_res = folder.fold()
            assert step_res.events_applied == 1

        snap = folder.snapshot()
        snap_bytes = _canonical_bytes(snap)
        if expected_bytes is None:
            expected_bytes = snap_bytes
            expected_snapshot = snap
        else:
            assert snap == expected_snapshot, f"divergence for ordering {label}"
            assert snap_bytes == expected_bytes

    assert expected_snapshot is not None
    # Verify claim fencing_token equals exact count of distinct claim.acquired events (3).
    assert len(expected_snapshot["claims"]) == 1
    claim = expected_snapshot["claims"][0]
    assert claim["resource_id"] == "repo:alpha"
    assert claim["holder"] == "carol"
    assert claim["active"] == 1
    assert claim["fencing_token"] == 3

    # Verify work-1 merged disjoint fields and kept latest title/status.
    work_by_id = {row["work_id"]: row for row in expected_snapshot["work_items"]}
    assert work_by_id["work-1"]["title"] == "Renamed"
    assert work_by_id["work-1"]["status"] == "in_progress"
    assert work_by_id["work-1"]["archived"] == 0
    assert json.loads(work_by_id["work-1"]["payload_json"]) == {
        "notes": "check edge cases",
        "owner": "alice",
        "priority": 2,
        "tag": "sync",
    }
    # Verify work-2 stayed archived despite newer status_changed.
    assert work_by_id["work-2"]["archived"] == 1
    assert work_by_id["work-2"]["status"] == "archived"


def test_anti_resurrection_for_work_items_and_handoffs(tmp_path: Path) -> None:
    created_id = generate_ulid(ts_ms=BASE_TS_MS + 10)
    archived_id = generate_ulid(ts_ms=BASE_TS_MS + 20)
    earlier_update_id = generate_ulid(ts_ms=BASE_TS_MS + 15)
    skewed_future_update_id = generate_ulid(ts_ms=BASE_TS_MS + 500)
    skewed_future_status_id = generate_ulid(ts_ms=BASE_TS_MS + 600)

    ho_closed_id = generate_ulid(ts_ms=BASE_TS_MS + 20)
    ho_created_earlier_id = generate_ulid(ts_ms=BASE_TS_MS + 10)
    ho_created_skewed_id = generate_ulid(ts_ms=BASE_TS_MS + 700)

    work_events = [
        SyncEvent(
            archived_id, "host-a", BASE_TS_MS + 20, SyncEventKind.WORK_ARCHIVED, "w1", "alice"
        ),
        SyncEvent(
            earlier_update_id,
            "host-b",
            BASE_TS_MS + 15,
            SyncEventKind.WORK_UPDATED,
            "w1",
            "bob",
            {"status": "open", "note": "old"},
        ),
        SyncEvent(
            skewed_future_update_id,
            "host-b",
            BASE_TS_MS + 500,
            SyncEventKind.WORK_UPDATED,
            "w1",
            "bob",
            {"status": "open", "note": "skewed"},
        ),
        SyncEvent(
            skewed_future_status_id,
            "host-b",
            BASE_TS_MS + 600,
            SyncEventKind.WORK_STATUS_CHANGED,
            "w1",
            "bob",
            {"status": "in_progress"},
        ),
        SyncEvent(
            created_id,
            "host-a",
            BASE_TS_MS + 10,
            SyncEventKind.WORK_CREATED,
            "w1",
            "alice",
            {"title": "Original title", "status": "open"},
        ),
    ]
    handoff_events = [
        SyncEvent(
            ho_closed_id, "host-a", BASE_TS_MS + 20, SyncEventKind.HANDOFF_CLOSED, "h1", "alice"
        ),
        SyncEvent(
            ho_created_skewed_id,
            "host-b",
            BASE_TS_MS + 700,
            SyncEventKind.HANDOFF_CREATED,
            "h1",
            "bob",
            {"title": "Late duplicate", "status": "open"},
        ),
        SyncEvent(
            ho_created_earlier_id,
            "host-a",
            BASE_TS_MS + 10,
            SyncEventKind.HANDOFF_CREATED,
            "h1",
            "alice",
            {"title": "First handoff", "status": "open", "stream": "main"},
        ),
    ]

    # Archive/close arrives FIRST, then all updates/creates arrive one-by-one.
    root = tmp_path / "events"
    folder = SyncEventFolder(root, tmp_path / "proj.sqlite3")
    for idx, event in enumerate(work_events + handoff_events):
        seg = root / event.host_id / f"e-{idx:02d}.jsonl"
        seg.parent.mkdir(parents=True, exist_ok=True)
        seg.write_text(event.to_json_line(), encoding="utf-8")
        folder.fold()

    assert folder.read_work_items(include_archived=False) == []
    work = folder.read_work_items(include_archived=True)[0]
    assert work["archived"] == 1
    assert work["status"] == "archived"
    assert work["archived_event_id"] == archived_id
    assert work["title"] == "Original title"
    assert json.loads(work["payload_json"]) == {"note": "skewed"}

    handoff = folder.read_handoffs()[0]
    assert handoff["archived"] == 1
    assert handoff["status"] == "closed"
    assert handoff["closed_event_id"] == ho_closed_id
    assert handoff["title"] == "First handoff"
    assert json.loads(handoff["metadata_json"]) == {"stream": "main"}


def test_ack_arriving_before_created_converges(tmp_path: Path) -> None:
    msg_created = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 1),
        "host-a",
        BASE_TS_MS + 1,
        SyncEventKind.MESSAGE_CREATED,
        "m1",
        "alice",
        {"body": "hi"},
    )
    msg_acked = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 2),
        "host-b",
        BASE_TS_MS + 2,
        SyncEventKind.MESSAGE_ACKED,
        "m1",
        "bob",
        {"status": "done"},
    )
    ho_created = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 3),
        "host-a",
        BASE_TS_MS + 3,
        SyncEventKind.HANDOFF_CREATED,
        "h1",
        "alice",
        {"title": "Handoff"},
    )
    ho_acked = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 4),
        "host-b",
        BASE_TS_MS + 4,
        SyncEventKind.HANDOFF_ACKED,
        "h1",
        "bob",
        {},
    )

    root_oo = tmp_path / "out_of_order"
    folder_oo = SyncEventFolder(root_oo, tmp_path / "oo.sqlite3")
    SyncEventLog(root_oo, host_id="host-b").append_event(msg_acked)
    SyncEventLog(root_oo, host_id="host-b").append_event(ho_acked)
    folder_oo.fold()
    assert folder_oo.read_messages() == []
    assert len(folder_oo.read_message_acks("m1")) == 1
    assert folder_oo.read_handoffs() == []
    assert len(folder_oo.read_handoff_acks("h1")) == 1

    SyncEventLog(root_oo, host_id="host-a").append_event(msg_created)
    SyncEventLog(root_oo, host_id="host-a").append_event(ho_created)
    folder_oo.fold()

    root_in = tmp_path / "in_order"
    folder_in = SyncEventFolder(root_in, tmp_path / "in.sqlite3")
    SyncEventLog(root_in, host_id="host-a").append_event(msg_created)
    SyncEventLog(root_in, host_id="host-a").append_event(ho_created)
    folder_in.fold()
    SyncEventLog(root_in, host_id="host-b").append_event(msg_acked)
    SyncEventLog(root_in, host_id="host-b").append_event(ho_acked)
    folder_in.fold()

    assert folder_oo.snapshot() == folder_in.snapshot()


# ---------------------------------------------------------------------------
# Incremental cursor, idempotency, truncation, partial/corrupt lines
# ---------------------------------------------------------------------------


def test_incremental_cursor_idempotency_duplication_and_truncation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "events"
    db = tmp_path / "proj.sqlite3"
    log = SyncEventLog(root, host_id="host-a")
    e1 = log.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="m1",
        actor="alice",
        payload={"body": "one"},
        ts_ms=BASE_TS_MS,
    )
    e2 = log.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="m2",
        actor="alice",
        payload={"body": "two"},
        ts_ms=BASE_TS_MS + 1,
    )

    folder = SyncEventFolder(root, db)
    r1 = folder.fold()
    assert r1.files_scanned == 1
    assert r1.events_read == 2
    assert r1.events_applied == 2
    assert r1.bytes_read > 0
    assert r1.to_dict()["events_applied"] == 2

    # Second fold reads zero bytes and skips the unchanged file.
    r2 = folder.fold()
    assert r2.files_scanned == 0
    assert r2.files_skipped_unchanged == 1
    assert r2.bytes_read == 0
    assert r2.events_read == 0
    assert r2.events_applied == 0

    # Appending one event reads only the newly appended bytes.
    e3 = log.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="m3",
        actor="alice",
        payload={"body": "three"},
        ts_ms=BASE_TS_MS + 2,
    )
    r3 = folder.fold()
    assert r3.files_scanned == 1
    assert r3.bytes_read == len(e3.to_json_line().encode("utf-8"))
    assert r3.events_read == 1
    assert r3.events_applied == 1
    assert r3.events_skipped_duplicate == 0

    # Duplicating the entire file under another name yields 100% duplicate skips.
    seg = root / "host-a" / "2023-11-14.jsonl"
    dup = root / "host-a" / "2023-11-14-copy.jsonl"
    shutil.copy2(seg, dup)
    r4 = folder.fold()
    assert r4.events_read == 3
    assert r4.events_applied == 0
    assert r4.events_skipped_duplicate == 3

    # Truncating a file (file_size < byte_offset) resets cursor to 0 safely.
    dup.unlink()
    e4 = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 3),
        "host-a",
        BASE_TS_MS + 3,
        SyncEventKind.MESSAGE_CREATED,
        "m4",
        "alice",
        {"body": "4"},
    )
    seg.write_text(e1.to_json_line() + e4.to_json_line(), encoding="utf-8")
    r5 = folder.fold()
    assert r5.events_read == 2
    assert r5.events_applied == 1
    assert r5.events_skipped_duplicate == 1
    assert {m["message_id"] for m in folder.read_messages()} == {"m1", "m2", "m3", "m4"}

    # Rebuilding matches the exact contents currently on disk (e1 + e4) and does
    # not mutate events_root.
    before_events = sorted(
        (str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    )
    rebuild_db = tmp_path / "rebuilt.sqlite3"
    rb = rebuild_projection(root, rebuild_db)
    after_events = sorted(
        (str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    )
    assert before_events == after_events
    assert rb.events_applied == 2
    assert {m["message_id"] for m in SyncEventFolder(root, rebuild_db).read_messages()} == {
        "m1",
        "m4",
    }

    # Rebuild on the exact same files as incremental fold produces identical snapshot.
    assert e2.event_id != e1.event_id
    inc_db = tmp_path / "inc.sqlite3"
    SyncEventFolder(root, inc_db).fold()
    assert SyncEventFolder(root, rebuild_db).snapshot() == SyncEventFolder(
        root, inc_db
    ).snapshot()


def test_partial_trailing_line_and_corrupt_middle_lines_recover(
    tmp_path: Path,
) -> None:
    root = tmp_path / "events"
    seg = root / "host-a" / "2023-11-14.jsonl"
    seg.parent.mkdir(parents=True)

    e1 = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 1),
        "host-a",
        BASE_TS_MS + 1,
        SyncEventKind.MESSAGE_CREATED,
        "m1",
        "alice",
        {"body": "first"},
    )
    e2 = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 2),
        "host-a",
        BASE_TS_MS + 2,
        SyncEventKind.MESSAGE_CREATED,
        "m2",
        "alice",
        {"body": "second"},
    )
    e3 = SyncEvent(
        generate_ulid(ts_ms=BASE_TS_MS + 3),
        "host-a",
        BASE_TS_MS + 3,
        SyncEventKind.MESSAGE_CREATED,
        "m3",
        "alice",
        {"body": "third"},
    )

    e3_bytes = e3.to_json_line().encode("utf-8")
    split_at = len(e3_bytes) // 2
    prefix = (
        e1.to_json_line().encode("utf-8")
        + b"{not valid json\n"
        + b'{"v":99,"event_id":"01"}\n'
        + b"\n"
        + e2.to_json_line().encode("utf-8")
    )
    seg.write_bytes(prefix + e3_bytes[:split_at])

    folder = SyncEventFolder(root, tmp_path / "proj.sqlite3")
    r1 = folder.fold()
    assert r1.events_applied == 2
    assert r1.corrupt_lines_skipped == 2
    assert r1.incomplete_trailing_lines == 1
    assert {m["message_id"] for m in folder.read_messages()} == {"m1", "m2"}

    # Cursor byte_offset stops strictly before the incomplete trailing line.
    cursors = folder.read_cursors()
    assert len(cursors) == 1
    assert cursors[0]["byte_offset"] == len(prefix)
    assert cursors[0]["file_size"] == len(prefix) + split_at

    # Later sync completes the trailing line (including its terminating newline).
    with seg.open("ab") as handle:
        handle.write(e3_bytes[split_at:])

    r2 = folder.fold()
    assert r2.files_scanned == 1
    assert r2.bytes_read == len(e3_bytes)
    assert r2.events_read == 1
    assert r2.events_applied == 1
    assert r2.corrupt_lines_skipped == 0
    assert r2.incomplete_trailing_lines == 0
    assert {m["message_id"] for m in folder.read_messages()} == {"m1", "m2", "m3"}
    assert folder.read_cursors()[0]["byte_offset"] == len(prefix) + len(e3_bytes)


# ---------------------------------------------------------------------------
# Read-only contract, dry_run, schema version, summary
# ---------------------------------------------------------------------------


def test_readonly_and_dry_run_do_not_create_or_modify_files(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing_events"
    missing_db_dir = tmp_path / "missing_db_dir"
    missing_db = missing_db_dir / "state.sqlite3"
    folder = SyncEventFolder(missing_root, missing_db)

    dry_empty = folder.fold(dry_run=True)
    assert dry_empty.dry_run is True
    assert dry_empty.events_read == 0
    assert folder.read_messages() == []
    assert folder.read_message_acks() == []
    assert folder.read_handoffs() == []
    assert folder.read_handoff_acks() == []
    assert folder.read_work_items() == []
    assert folder.read_claims() == []
    assert folder.read_claims(active_only=True) == []
    assert folder.read_cursors() == []
    assert all(rows == [] for rows in folder.snapshot().values())
    assert summarize_sync_events(missing_root)["exists"] is False
    assert not missing_root.exists()
    assert not missing_db_dir.exists()

    # Populate events (with a duplicate across two files) and run dry_run.
    events_root = tmp_path / "events"
    log = SyncEventLog(events_root, host_id="host-a")
    e1 = log.append(
        SyncEventKind.CLAIM_ACQUIRED, entity_id="r1", actor="alice", ts_ms=BASE_TS_MS
    )
    (events_root / "host-a" / "2023-11-14-dup.jsonl").write_text(
        e1.to_json_line(), encoding="utf-8"
    )
    folder2 = SyncEventFolder(events_root, missing_db)
    dry_res = folder2.fold(dry_run=True)
    assert dry_res.events_read == 2
    assert dry_res.events_applied == 1
    assert dry_res.events_skipped_duplicate == 1
    assert not missing_db_dir.exists()

    # Real fold, then verify dry_run and snapshot leave DB untouched.
    folder2.fold()
    db_before = (missing_db.stat().st_size, missing_db.stat().st_mtime_ns)
    entries_before = sorted(p.name for p in missing_db_dir.iterdir())
    assert folder2.fold(dry_run=True).events_applied == 0
    assert folder2.fold(dry_run=True, full_rebuild=True).events_applied == 1
    assert len(folder2.snapshot()["claims"]) == 1
    assert len(folder2.read_claims(active_only=True)) == 1
    assert (missing_db.stat().st_size, missing_db.stat().st_mtime_ns) == db_before
    assert sorted(p.name for p in missing_db_dir.iterdir()) == entries_before

    # Release clears active_only while preserving fencing_token=1; rebuild matches.
    log.append(
        SyncEventKind.CLAIM_RELEASED, entity_id="r1", actor="alice", ts_ms=BASE_TS_MS + 1
    )
    folder2.fold()
    assert folder2.read_claims(active_only=True) == []
    released = folder2.read_claims()
    assert len(released) == 1 and released[0]["holder"] is None
    assert released[0]["fencing_token"] == 1
    before_rebuild = folder2.snapshot()
    folder2.rebuild()
    assert folder2.snapshot() == before_rebuild

    # Future schema version is rejected on both read and fold.
    future_db = tmp_path / "future.sqlite3"
    with closing(sqlite3.connect(str(future_db))) as conn:
        conn.execute("PRAGMA user_version=999")
    future_folder = SyncEventFolder(events_root, future_db)
    with pytest.raises(SyncEventStoreError, match="schema v999"):
        future_folder.read_messages()
    with pytest.raises(SyncEventStoreError, match="schema v999"):
        future_folder.fold()


def test_summarize_sync_events_reports_multi_host_diagnostics(tmp_path: Path) -> None:
    root = tmp_path / "events"
    log_a = SyncEventLog(root, host_id="host-a")
    log_b = SyncEventLog(root, host_id="host-b")

    e1 = log_a.append(
        SyncEventKind.MESSAGE_CREATED,
        entity_id="m1",
        actor="alice",
        payload={"body": "hi"},
        ts_ms=BASE_TS_MS,
    )
    e2 = log_b.append(
        SyncEventKind.MESSAGE_ACKED,
        entity_id="m1",
        actor="bob",
        payload={"status": "done"},
        ts_ms=BASE_TS_MS + 50,
    )
    # Add duplicate + corrupt + incomplete trailing line to host-b.
    seg_b = root / "host-b" / "2023-11-14.jsonl"
    with seg_b.open("ab") as handle:
        handle.write(e1.to_json_line().encode("utf-8"))
        handle.write(b"corrupt-line\n")
        handle.write(b'{"v":1,"partial":true')

    summary = summarize_sync_events(root)
    assert summary["exists"] is True
    assert summary["host_count"] == 2
    assert summary["file_count"] == 2
    assert summary["total_events"] == 3
    assert summary["unique_events"] == 2
    assert summary["duplicate_events"] == 1
    assert summary["corrupt_lines"] == 1
    assert summary["incomplete_trailing_lines"] == 1
    assert summary["oldest_event_id"] == e1.event_id
    assert summary["newest_event_id"] == e2.event_id
    assert summary["oldest_ts_ms"] == BASE_TS_MS
    assert summary["newest_ts_ms"] == BASE_TS_MS + 50
    assert summary["kinds"] == {"message.acked": 1, "message.created": 1}
    assert summary["hosts"]["host-a"]["events"] == 1
    assert summary["hosts"]["host-b"]["events"] == 2
    assert summary["hosts"]["host-b"]["corrupt_lines"] == 1
    assert summary["hosts"]["host-b"]["incomplete_trailing_lines"] == 1
