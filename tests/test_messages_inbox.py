from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from afs.hivemind import HivemindBus, normalize_agent_name, recipient_matches
from afs.messages import MessageBus
from afs.schema import AFSConfig, HivemindConfig


def _context(tmp_path: Path) -> Path:
    root = tmp_path / ".context"
    (root / "hivemind").mkdir(parents=True)
    return root


@pytest.mark.parametrize(
    ("to", "recipient", "expected"),
    [
        (None, "cursor", True),
        ("cursor", "cursor", True),
        ("Cursor", "cursor", True),
        ("claude/cursor", "cursor", True),
        ("codex, claude", "claude", True),
        ("all", "codex", True),
        ("claude-kydrog", "claude", True),
        ("claude", "claude-kydrog", True),
        ("Codex RC Planning", "codex-rc-planning", True),
        ("codex-lyra", "codex-docks", False),
        ("codex", "cursor", False),
        ("claude/cursor", "codex", False),
    ],
)
def test_recipient_matches(to: str | None, recipient: str, expected: bool) -> None:
    assert recipient_matches(to, recipient) is expected


def test_normalize_agent_name() -> None:
    assert normalize_agent_name("  Codex RC_Planning ") == "codex-rc-planning"


def test_directed_messages_do_not_get_default_ttl(tmp_path: Path) -> None:
    bus = HivemindBus(
        _context(tmp_path), config=AFSConfig(hivemind=HivemindConfig(default_ttl_hours=24))
    )
    assert bus.send("codex", "request", {}, to="cursor").expires_at is None
    assert bus.send("codex", "status", {}).expires_at is not None
    assert bus.send("codex", "request", {}, to="cursor", ttl_hours=2).expires_at is not None


def test_inbox_tracks_read_and_done_per_recipient(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="project:alpha")
    ask = bus.send("codex", "request", {"text": "add test flag"}, to="cursor/claude")
    bus.send("cursor", "status", {"text": "own message"})
    bus.send("codex", "request", {"text": "not for cursor"}, to="claude")

    inbox = bus.inbox("cursor")
    assert [(entry["id"], entry["state"]) for entry in inbox] == [(ask.id, "unread")]

    bus.ack(ask.id, "Cursor")
    assert bus.inbox("cursor")[0]["state"] == "read"

    bus.ack(ask.id, "cursor", status="done", note="landed")
    assert bus.inbox("cursor") == []
    assert bus.inbox("cursor", include_done=True)[0]["state"] == "done"
    assert bus.inbox("claude")[0]["state"] == "unread"


def test_inbox_applies_sender_type_and_topic_before_limit(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="project:alpha")
    coordinator = "Codex-Sequence-Coordinator"
    first = bus.send("codex-asm", "request", {}, to=coordinator, topic="asm-review")
    second = bus.send("codex-lyra", "status", {}, to=coordinator, topic="asm-review")
    bus.send("codex-asm", "request", {}, to="cursor", topic="asm-review")
    bus.send("codex-wrap", "status", {}, to=coordinator, topic="wrap")
    bus.send("codex-wrap", "status", {}, to=coordinator)

    def ids(entries: list[dict]) -> list[str]:
        return [entry["id"] for entry in entries]

    assert ids(bus.inbox(coordinator, topic="asm-review", limit=2)) == [first.id, second.id]
    assert ids(bus.inbox(coordinator, topic="asm-review", agent_name="codex-asm")) == [first.id]
    assert ids(bus.inbox(coordinator, topic="asm-review", msg_type="status")) == [second.id]
    assert bus.inbox(coordinator, topic="missing") == []

    bus.ack(first.id, coordinator, status="done")
    assert ids(bus.inbox(coordinator, topic="asm-review")) == [second.id]
    assert [
        (entry["id"], entry["state"])
        for entry in bus.inbox(coordinator, topic="asm-review", include_done=True)
    ] == [(first.id, "done"), (second.id, "unread")]


def test_reply_to_round_trips(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="project:alpha")
    ask = bus.send("codex", "request", {"text": "?"}, to="cursor")
    reply = bus.send("cursor", "status", {"text": "done"}, to="codex", reply_to=ask.id)
    assert bus.inbox("codex")[0]["reply_to"] == ask.id
    assert reply.to_dict()["reply_to"] == ask.id


def test_ack_rejects_unknown_and_out_of_scope_messages(tmp_path: Path) -> None:
    root = _context(tmp_path)
    other = MessageBus(root, scope_id="project:beta").send("codex", "request", {}, to="cursor")
    bus = MessageBus(root, scope_id="project:alpha")
    with pytest.raises(KeyError):
        bus.ack(other.id, "cursor")
    with pytest.raises(KeyError):
        bus.ack("20260101T000000-deadbeef", "cursor")
    with pytest.raises(ValueError):
        bus.ack(other.id, "cursor", status="maybe")


def test_reap_keeps_unfinished_directed_messages(tmp_path: Path) -> None:
    bus = HivemindBus(_context(tmp_path))
    open_ask = bus.send("codex", "request", {}, to="cursor")
    finished = bus.send("codex", "request", {}, to="cursor")
    bus.ack(finished.id, "cursor", status="done")
    old = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
    for msg in (open_ask, finished):
        bus._store().update_fields(msg.id, timestamp=old)

    stats = bus.cleanup_stats(max_age_hours=24)

    assert stats["removed_count"] == 1
    assert bus._store().get(open_ask.id) is not None
    assert bus._store().get(finished.id) is None


def test_message_store_add_ack_validates_status_and_deduplicates(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="project:alpha")
    msg = bus.send("codex", "request", {"text": "check"}, to="cursor")
    store = bus._store()

    with pytest.raises(ValueError, match="status must be one of"):
        store.add_ack(msg.id, "cursor", status="invalid", note="", at="2026-01-01T00:00:00+00:00")

    first = store.add_ack(msg.id, "cursor", status="read", note="", at="2026-01-01T00:00:01+00:00")
    dup = store.add_ack(msg.id, "cursor", status="read", note="", at="2026-01-01T00:00:02+00:00")
    assert len(first) == 1
    assert len(dup) == 1

    done = store.add_ack(msg.id, "cursor", status="done", note="ok", at="2026-01-01T00:00:03+00:00")
    done_dup = store.add_ack(msg.id, "cursor", status="done", note="ok", at="2026-01-01T00:00:04+00:00")
    downgrade = store.add_ack(msg.id, "cursor", status="read", note="", at="2026-01-01T00:00:05+00:00")
    assert len(done) == 2
    assert len(done_dup) == 2
    assert len(downgrade) == 2


def test_inbox_preview_counts_filtered_rows_but_loads_only_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from afs import message_store

    bus = MessageBus(_context(tmp_path), scope_id="project:alpha")
    assert bus.inbox("cursor", limit=2, include_total=True) == []
    for i in range(8):
        bus.send("codex", "request", {"n": i}, to="cursor")
    done = bus.send("codex", "request", {}, to="cursor")
    bus.ack(done.id, "cursor", status="done")
    bus.send("cursor", "status", {})
    bus.send("codex", "request", {}, to="claude")
    full = bus.inbox("cursor", limit=0)
    assert len(full) == 8
    assert all("total" not in entry for entry in full)
    bus.ack(full[-1]["id"], "cursor")
    full[-1]["state"] = "read"

    decoded = []
    decode = message_store._row_to_dict

    def track(row):
        decoded.append(row["id"])
        return decode(row)

    monkeypatch.setattr(message_store, "_row_to_dict", track)
    preview = bus.inbox("cursor", limit=2, include_total=True)
    assert preview == [dict(entry, total=8) for entry in full[-2:]]
    assert decoded == [entry["id"] for entry in preview]


def test_archive_is_scoped_reversible_and_rejects_stale_preview(tmp_path: Path) -> None:
    context = _context(tmp_path)
    bus = MessageBus(context, scope_id="project:alpha")
    other = MessageBus(context, scope_id="project:beta")
    ask = bus.send("claude", "request", {}, to="codex-dev,cursor")
    other.send("claude", "status", {}, to="codex")
    bus.ack(ask.id, "codex")
    before = bus.inbox("codex")
    preview = bus.archive_inbox("Codex")
    assert preview["count"] == 1
    assert before == bus.inbox("codex")
    bus.send("claude", "status", {}, to="all")
    with pytest.raises(ValueError, match="changed"):
        bus.archive_inbox("codex", apply=preview["selection"])
    before = bus.inbox("codex")
    batch = bus.archive_inbox("codex", apply=bus.archive_inbox("codex")["selection"])
    assert batch["count"] == 2
    assert bus.inbox("codex") == []
    assert bus.inbox("codex", include_done=True) == before
    assert bus.ack_state(ask.id, "codex") == "read"
    assert len(other.inbox("codex")) == 1
    assert len(bus.inbox("codex-dev")) == len(bus.inbox("cursor")) == 2
    with pytest.raises(ValueError, match="no visible"):
        other.archive_inbox("codex", restore=batch["batch"])
    new = bus.send("claude", "request", {}, to="codex")
    assert [row["id"] for row in bus.inbox("codex")] == [new.id]
    assert bus.archive_inbox("codex", restore=batch["batch"])["count"] == 2
    assert len(bus.inbox("codex")) == 3


def test_categories_filter_before_limit_and_protect_routed_actions(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="common")
    old = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
    ask = bus.send("peer", "request", {}, to="codex-task,cursor")
    handoff = bus.send("peer", "handoff", {}, to="all")
    direct = bus.send("peer", "status", {"ask": "review"}, to="codex,all")
    for msg in (ask, handoff, direct):
        bus._store().update_fields(msg.id, timestamp=old)
    bus.ack(ask.id, "cursor", status="done")
    bus.ack(ask.id, "codex", status="done")
    assert bus.cleanup_stats(max_age_hours=1)["removed_count"] == 0
    assert bus.inbox("codex-task", category="direct")[0]["id"] == ask.id
    assert bus.inbox("codex", category="broadcast")[0]["id"] == handoff.id
    assert bus.inbox("codex", category="direct")[0]["id"] == direct.id
    assert bus.inbox("codex", mailbox="automatic") == []
    assert bus.inbox("codex", category="inherited", include_done=True)[0]["id"] == ask.id
    assert bus.inbox("codex", category="broadcast", include_broadcasts=False) == []
    for _ in range(7):
        bus.send("peer", "status", {}, to="all")
    page = bus.inbox("codex", include_total=True, limit=2, prioritize=True)
    assert {row["id"] for row in page} == {handoff.id, direct.id}
    assert page[0]["total"] == 9


def test_automatic_archive_is_recoverable_without_ack(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="common")
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    for kind in ("status", "info", "claim", "release", "custom", "blocker"):
        msg = bus.send("peer", kind, {}, to="codex-task")
        bus._store().update_fields(msg.id, timestamp=old)
    assert len(bus.inbox("codex")) == 5
    archived = bus.inbox("codex", category="inherited", mailbox="automatic")
    assert [(row["type"], row["state"]) for row in archived] == [("status", "unread")]
    assert len(bus.inbox("codex", include_done=True)) == 6
    assert bus.inbox("codex", mailbox="archived") == []
    assert bus.archive_inbox("codex")["count"] == 5
    assert not bus.acks(archived[0]["id"])
    assert len(bus.inbox("codex-task")) == 6
    bus.ack(archived[0]["id"], "codex-task")
    assert len(bus.inbox("codex-task")) == 5


def test_timestamp_order_handles_compact_imports(tmp_path: Path) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="common")
    for stamp in ("20261114T17:35:33+00:00", "2026-12-01T10:00:00Z"):
        msg = bus.send("peer", "request", {}, to="codex")
        bus._store().update_fields(msg.id, timestamp=stamp)
    for total in (True, False):
        assert bus.inbox("codex", limit=1, include_total=total)[0]["id"] == msg.id
    assert bus._store().coordination_counts("common", legacy=False)[0]["sample"] == msg.id


@pytest.mark.parametrize("kind", ["task", "review_request", "custody-request", "justin-ask", "handoff"])
def test_open_action_survives_broadcast_expiry_and_cleanup(tmp_path: Path, kind: str) -> None:
    bus = MessageBus(_context(tmp_path), scope_id="common")
    msg = bus.send("peer", kind, {})
    bus._store().update_fields(msg.id, expires_at="2001-01-01T00:00:00Z")
    assert bus.cleanup_stats(max_age_hours=0)["removed_count"] == 0
    assert bus.inbox("codex") == []
    assert bus.inbox("codex", mailbox="expired")[0]["id"] == msg.id
