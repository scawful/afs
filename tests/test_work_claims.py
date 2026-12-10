"""Tests for atomic work claiming."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from afs.manager import AFSManager
from afs.schema import AFSConfig, GeneralConfig
from afs.tasks import TaskQueue
from afs.work_claims import WorkClaimConflict, WorkClaimStore


def _context(tmp_path: Path) -> Path:
    context_root = tmp_path / "context"
    project = tmp_path / "project"
    project.mkdir()
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    manager.ensure(path=project, context_root=context_root)
    return context_root


def test_claim_work_conflict_and_renew(tmp_path: Path) -> None:
    store = WorkClaimStore(_context(tmp_path))
    first = store.claim_work("cursor", "task", "abc123", lease_seconds=60)
    assert first.status == "claimed"
    with pytest.raises(WorkClaimConflict):
        store.claim_work("codex", "task", "abc123")
    renewed = store.renew("task", "abc123", agent="cursor", lease_seconds=120)
    assert renewed.claimant == "cursor"
    released = store.release("task", "abc123", agent="cursor")
    assert released.status == "open"
    second = store.claim_work("codex", "task", "abc123")
    assert second.claimant == "codex"


def test_claim_work_expires(tmp_path: Path) -> None:
    store = WorkClaimStore(_context(tmp_path))
    claim = store.claim_work("cursor", "agent_job", "job-1", lease_seconds=60)
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    import sqlite3

    conn = sqlite3.connect(str(store.path))
    conn.execute(
        "UPDATE work_claims SET lease_until=? WHERE kind=? AND work_id=?",
        (past, "agent_job", claim.work_id),
    )
    conn.commit()
    conn.close()
    taken = store.claim_work("codex", "agent_job", "job-1")
    assert taken.claimant == "codex"


def test_two_thread_race_only_one_wins(tmp_path: Path) -> None:
    store = WorkClaimStore(_context(tmp_path))
    winners: list[str] = []
    errors: list[str] = []

    def attempt(agent: str) -> None:
        try:
            store.claim_work(agent, "task", "race-id", lease_seconds=60)
            winners.append(agent)
        except WorkClaimConflict:
            errors.append(agent)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(attempt, [f"agent-{i}" for i in range(8)]))
    assert len(winners) == 1
    assert len(errors) == 7


def test_failed_retry_keeps_the_original_lease(tmp_path: Path) -> None:
    store = WorkClaimStore(_context(tmp_path))
    original = store.claim_work("cursor", "task", "existing")
    with pytest.raises(ValueError, match="queue rejected"):
        with store.claiming("cursor", "task", "existing"):
            raise ValueError("queue rejected")
    assert store.get("task", "existing") == original


def test_tasks_claim_cli_uses_gate(tmp_path: Path, capsys) -> None:
    from afs.cli import main

    context_root = _context(tmp_path)
    task = TaskQueue(context_root).create("gate me", created_by="tester")
    project = tmp_path / "project"
    code = main(
        [
            "tasks",
            "claim",
            task.id,
            "--agent",
            "cursor",
            "--path",
            str(project),
            "--context-root",
            str(context_root),
            "--json",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "work_claim" in out
    code = main(
        [
            "tasks",
            "claim",
            task.id,
            "--agent",
            "codex",
            "--path",
            str(project),
            "--context-root",
            str(context_root),
            "--json",
        ]
    )
    assert code == 1
