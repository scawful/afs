"""Tests for atomic work claiming."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from afs.manager import AFSManager
from afs.schema import AFSConfig, GeneralConfig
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


def test_get_is_readonly_and_does_not_create_db(tmp_path: Path) -> None:
    store = WorkClaimStore(_context(tmp_path))
    assert not store.path.exists()
    assert store.get("task", "missing") is None
    assert not store.path.exists()


def test_task_complete_and_job_move_release_work_claims(tmp_path: Path) -> None:
    from afs.agent_job_inbox import archive_agent_job
    from afs.agent_jobs import AgentJobQueue
    from afs.tasks import TaskQueue

    ctx = _context(tmp_path)
    store = WorkClaimStore(ctx)

    tasks = TaskQueue(ctx)
    task = tasks.create("finish work", created_by="tester")
    with store.claiming("alice", "task", task.id):
        tasks.claim(task.id, "alice")
    assert store.get("task", task.id).status == "claimed"  # type: ignore[union-attr]
    tasks.complete(task.id)
    assert store.get("task", task.id).status == "open"  # type: ignore[union-attr]

    jobs = AgentJobQueue(ctx)
    job = jobs.create("run build", "echo ok", created_by="tester")
    with store.claiming("alice", "agent_job", job.id):
        jobs.claim(job.id, "alice")
    assert store.get("agent_job", job.id).status == "claimed"  # type: ignore[union-attr]
    jobs.move(job.id, "done")
    assert store.get("agent_job", job.id).status == "open"  # type: ignore[union-attr]

    job2 = jobs.create("archive me", "echo ok", created_by="tester")
    with store.claiming("bob", "agent_job", job2.id):
        jobs.claim(job2.id, "bob")
    archive_agent_job(ctx, job2.id)
    assert store.get("agent_job", job2.id).status == "open"  # type: ignore[union-attr]


def test_worker_skips_claimed_job_without_writing_prompt_and_releases_on_finish(
    tmp_path: Path,
) -> None:
    import sys

    from afs.agent_job_worker import run_agent_job_worker
    from afs.agent_jobs import AgentJobQueue

    ctx = _context(tmp_path)
    store = WorkClaimStore(ctx)
    jobs = AgentJobQueue(ctx)
    blocked = jobs.create("held elsewhere", "echo nope", created_by="tester")
    runnable = jobs.create("run this", "echo ok", created_by="tester")
    store.claim_work("other-worker", "agent_job", blocked.id, lease_seconds=300)

    results = run_agent_job_worker(
        ctx,
        agent_name="worker-a",
        command=f"{sys.executable} -c \"print('ok')\"",
        workspace=tmp_path,
        limit=2,
    )
    assert [r.job_id for r in results] == [runnable.id]
    assert results[0].status == "done"
    assert not (ctx / "scratchpad" / "agent_job_prompts" / f"{blocked.id}.md").exists()
    assert (ctx / "scratchpad" / "agent_job_prompts" / f"{runnable.id}.md").is_file()
    assert store.get("agent_job", runnable.id).status == "open"  # type: ignore[union-attr]


def test_work_claim_fencing_token_and_renew_rejects_missing_or_expired(
    tmp_path: Path,
) -> None:
    import sqlite3

    store = WorkClaimStore(_context(tmp_path))
    with pytest.raises(LookupError):
        store.renew("task", "missing", agent="alice")
    assert not store.path.exists()

    first = store.claim_work("alice", "task", "t-1", lease_seconds=60)
    assert first.fencing_token == 1
    assert first.to_dict()["fencing_token"] == 1

    renewed = store.renew(
        "task", "t-1", agent="alice", lease_seconds=120, fencing_token=first.fencing_token
    )
    assert renewed.fencing_token == first.fencing_token

    with pytest.raises(WorkClaimConflict):
        store.renew("task", "t-1", agent="alice", fencing_token=999)
    with pytest.raises(WorkClaimConflict):
        store.release("task", "t-1", agent="alice", fencing_token=999)

    released = store.release(
        "task", "t-1", agent="alice", fencing_token=first.fencing_token
    )
    assert released.status == "open"
    assert released.fencing_token == first.fencing_token

    # Stale token cannot release an already-open claim.
    with pytest.raises(WorkClaimConflict):
        store.release("task", "t-1", agent="alice", fencing_token=first.fencing_token)

    reclaimed = store.claim_work("bob", "task", "t-1", lease_seconds=60)
    assert reclaimed.fencing_token > first.fencing_token

    # Expire bob's claim and verify renew does not silently recreate it.
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    conn = sqlite3.connect(str(store.path))
    conn.execute(
        "UPDATE work_claims SET lease_until=? WHERE kind='task' AND work_id='t-1'",
        (past,),
    )
    conn.commit()
    conn.close()
    with pytest.raises(LookupError):
        store.renew("task", "t-1", agent="bob")


def test_work_claim_v1_readonly_and_migration(tmp_path: Path) -> None:
    import sqlite3

    store = WorkClaimStore(_context(tmp_path))
    store.state_dir.mkdir(parents=True, exist_ok=True)
    future = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    conn = sqlite3.connect(str(store.path))
    conn.executescript(
        f"""
        CREATE TABLE work_claims (
            kind TEXT NOT NULL,
            work_id TEXT NOT NULL,
            claimant TEXT NOT NULL DEFAULT '',
            lease_until TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (kind, work_id)
        );
        INSERT INTO work_claims VALUES (
            'task', 'legacy', 'alice', '{future}', 'claimed', '{future}', '{future}'
        );
        PRAGMA user_version = 1;
        """
    )
    conn.close()

    # Read-only lookup sees legacy v1 row without mutating user_version.
    loaded = store.get("task", "legacy")
    assert loaded is not None
    assert loaded.claimant == "alice"
    assert loaded.fencing_token == 0

    # Write migrates to v2 and enables WAL.
    created = store.claim_work("bob", "task", "fresh")
    assert created.fencing_token == 1
    conn = sqlite3.connect(str(store.path))
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    conn.close()
