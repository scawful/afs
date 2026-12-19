"""Unit & CLI tests for read-only `afs pickup`."""

from __future__ import annotations

import json
from pathlib import Path

from afs.cli import main as cli_main
from afs.pickup import build_pickup_snapshot, render_pickup_text

SAMPLE_INBOX = """Fetched commit: 8ca043f9c55ce924c682b12c11eca9832a6e132b
State: FETCHED ONLY (not claimed, tested, or adopted)

===== ACTIVE QUEUE =====

## Live Requests

| Request ID | Repo | Kind | Status | Base SHA | Owner | Summary |
| --- | --- | --- | --- | --- | --- | --- |
| [`20261217-agent-tools-tests-ci`](requests/a.md) | `scawful/agent-tools` | `patch` | `OPEN` | `cb155b5035` | mac-owner | Add full unit tests |
| [`20261217-cartograph-go-cpp`](requests/b.md) | `scawful/cartograph` | `patch` | `OPEN` | `58bcc6466e` | mac-owner | Add Go and C++ parsers |

===== PICKUP GUIDE =====
"""


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.lstat().st_size, p.lstat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
    }


def test_pickup_snapshot_strictly_read_only_and_parses_queue_and_tasks(tmp_path: Path) -> None:
    ctx = tmp_path / ".context"
    ctx.mkdir()
    inbox = tmp_path / "latest.md"
    inbox.write_text(SAMPLE_INBOX, encoding="utf-8")
    tasks = tmp_path / "active.md"
    tasks.write_text(
        "# Active\n- [ ] Wire MAGI telemetry\n- [x] Finished item\n## Next\n- [~] Eval Glimmer 1.5\n",
        encoding="utf-8",
    )

    before = _snapshot_tree(tmp_path)
    snap = build_pickup_snapshot(context_root=ctx, inbox_path=inbox, tasks_file=tasks)
    after = _snapshot_tree(tmp_path)

    assert before == after
    assert snap.read_only is True
    assert snap.authority == "data_only"
    assert snap.inbox_present is True
    assert snap.fetched_commit == "8ca043f9c55ce924c682b12c11eca9832a6e132b"
    assert len(snap.queue_requests) == 2
    assert snap.queue_requests[0].request_id == "20261217-agent-tools-tests-ci"
    assert snap.queue_requests[0].repo == "scawful/agent-tools"
    assert snap.queue_requests[0].base_sha == "cb155b5035"
    assert len(snap.open_tasks) == 2
    assert snap.open_tasks[0].title == "Wire MAGI telemetry"
    assert snap.open_tasks[1].state == "ACTIVE"
    text = render_pickup_text(snap)
    assert "FETCHED ONLY" in text
    assert "20261217-agent-tools-tests-ci" in text


def test_pickup_cli_json_handles_missing_inbox(tmp_path: Path, capsys) -> None:
    ctx = tmp_path / ".context"
    ctx.mkdir()
    rc = cli_main(
        [
            "pickup",
            "--context",
            str(ctx),
            "--inbox",
            str(tmp_path / "missing.md"),
            "--tasks-file",
            str(tmp_path / "missing_tasks.md"),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["read_only"] is True
    assert payload["authority"] == "data_only"
    assert payload["inbox_present"] is False
    assert payload["counts"]["queue_requests"] == 0


def test_pickup_reads_real_populated_job_queue_without_creating_lockfile(tmp_path: Path) -> None:
    from afs.agent_jobs import AgentJobQueue
    from afs.digest import DigestRequest, build_activity_digest

    ctx = tmp_path / ".context"
    ctx.mkdir()
    queue = AgentJobQueue(ctx)
    j_queue = queue.create("Queued task", prompt="check queue")
    j_run = queue.create("Running task", prompt="check running")
    queue.move(j_run.id, "running")
    j_fail = queue.create("Failed task", prompt="check failed")
    queue.move(j_fail.id, "failed")

    # Control 1: preexisting lock file — pickup sees all 3 states and mutates nothing.
    lock_file = ctx / "items" / "agent_jobs" / ".queue-state.lock"
    assert lock_file.exists()
    before_with_lock = _snapshot_tree(ctx)
    snap_with_lock = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=tmp_path / "missing.md",
        tasks_file=tmp_path / "missing_tasks.md",
    )
    assert _snapshot_tree(ctx) == before_with_lock
    assert not snap_with_lock.warnings
    assert {j["id"] for j in snap_with_lock.active_jobs} == {j_queue.id, j_run.id, j_fail.id}
    assert {j["state"] for j in snap_with_lock.active_jobs} == {"queue", "running", "failed"}

    # Control 2: populated queue root with NO lock file — first read must NOT create .queue-state.lock!
    lock_file.unlink()
    assert not lock_file.exists()
    before_no_lock = _snapshot_tree(ctx)
    snap_no_lock = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=tmp_path / "missing.md",
        tasks_file=tmp_path / "missing_tasks.md",
    )
    digest_no_lock = build_activity_digest(DigestRequest(context_root=ctx, days=7))
    after_no_lock = _snapshot_tree(ctx)

    assert not lock_file.exists()
    assert after_no_lock == before_no_lock
    assert not snap_no_lock.warnings
    assert {j["id"] for j in snap_no_lock.active_jobs} == {j_queue.id, j_run.id, j_fail.id}
    assert digest_no_lock.jobs["counts"].get("queue") == 1
    assert digest_no_lock.jobs["counts"].get("running") == 1
    assert digest_no_lock.jobs["counts"].get("failed") == 1


def test_pickup_escaped_pipe_and_incomplete_row_filtering(tmp_path: Path) -> None:
    ctx = tmp_path / ".context"
    ctx.mkdir()
    inbox = tmp_path / "latest.md"
    inbox.write_text(
        """Fetched commit: 11223344556677889900aabbccddeeff00112233
State: FETCHED ONLY

## Live Requests

| Request ID | Repo | Kind | Status | Base SHA | Owner | Summary |
| --- | --- | --- | --- | --- | --- | --- |
| [`20261218-escaped`](requests/e.md) | `scawful/afs` | `patch` | `OPEN` | `5f7508c9` | mac-owner | Keep a \\| b and path\\\\x intact |
| `20261218-blank-repo` |  | `patch` | `OPEN` | `5f7508c9` | mac-owner | Missing repo should be ignored |
| `20261218-blank-sha` | `scawful/afs` | `patch` | `OPEN` |  | mac-owner | Missing base SHA should be ignored |
| `20261218-blank-owner` | `scawful/afs` | `patch` | `OPEN` | `5f7508c9` |  | Missing owner should be ignored |
""",
        encoding="utf-8",
    )

    before = _snapshot_tree(tmp_path)
    snap = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=inbox,
        tasks_file=tmp_path / "missing_tasks.md",
    )
    assert _snapshot_tree(tmp_path) == before
    assert len(snap.queue_requests) == 1
    req = snap.queue_requests[0]
    assert req.request_id == "20261218-escaped"
    assert req.summary == r"Keep a | b and path\x intact"


def test_pickup_v2_multi_scope_isolation_and_zero_mutation(tmp_path: Path) -> None:
    from afs.context_layout import scaffold_v2
    from afs.handoff import HandoffStore
    from afs.project_registry import ProjectRegistry

    ctx = tmp_path / "central_context"
    scaffold_v2(ctx)

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    registry = ProjectRegistry(ctx)
    rec_a = registry.register(proj_a)
    rec_b = registry.register(proj_b)

    HandoffStore(ctx, scope_id="common").create(
        agent_name="mac-owner",
        title="Common Shared Handoff",
        stream_id="common-stream",
    )
    HandoffStore(ctx, scope_id=rec_a.scope_id).create(
        agent_name="mac-owner",
        title="Project A Handoff",
        stream_id="proj-a-stream",
    )
    HandoffStore(ctx, scope_id=rec_b.scope_id).create(
        agent_name="mac-owner",
        title="Project B Secret Handoff",
        stream_id="proj-b-stream",
    )

    before = _snapshot_tree(ctx)
    snap_a = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=tmp_path / "missing.md",
        tasks_file=tmp_path / "missing_tasks.md",
        project_path=proj_a,
    )
    snap_common = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=tmp_path / "missing.md",
        tasks_file=tmp_path / "missing_tasks.md",
    )
    after = _snapshot_tree(ctx)

    assert before == after
    assert not snap_a.warnings
    assert not snap_common.warnings

    a_titles = {h.title for h in snap_a.open_handoffs}
    assert "Project A Handoff" in a_titles
    assert "Common Shared Handoff" in a_titles
    assert "Project B Secret Handoff" not in a_titles

    common_titles = {h.title for h in snap_common.open_handoffs}
    assert common_titles == {"Common Shared Handoff"}

