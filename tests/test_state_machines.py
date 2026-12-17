"""Tests for shared StrEnum state machines and store transition enforcement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from afs import agent_jobs as agent_jobs_module
from afs.agent_jobs import AgentJobQueue
from afs.agent_runs import AgentRunStore
from afs.missions import MissionStore
from afs.state_machines import (
    AGENT_JOB_TRANSITIONS,
    AGENT_RUN_TRANSITIONS,
    CLAIM_TRANSITIONS,
    MISSION_TRANSITIONS,
    TASK_TRANSITIONS,
    WORK_CLAIM_TRANSITIONS,
    AgentJobStatus,
    AgentRunStatus,
    ClaimStatus,
    InvalidStateTransition,
    MissionStatus,
    TaskStatus,
    WorkClaimStatus,
    validate_transition,
)
from afs.tasks import TaskQueue


def test_str_enums_are_string_and_json_compatible() -> None:
    samples = [
        (TaskStatus.PENDING, "pending"),
        (AgentJobStatus.QUEUE, "queue"),
        (MissionStatus.ACTIVE, "active"),
        (AgentRunStatus.RUNNING, "running"),
        (ClaimStatus.ACTIVE, "active"),
        (WorkClaimStatus.OPEN, "open"),
    ]
    for member, expected in samples:
        assert member == expected
        assert str(member) == expected
        assert f"{member}" == expected
        assert json.dumps({"status": member}) == json.dumps({"status": expected})


def test_validate_transition_tables_cover_all_enum_members() -> None:
    assert set(TASK_TRANSITIONS) == {s.value for s in TaskStatus}
    assert set(AGENT_JOB_TRANSITIONS) == {s.value for s in AgentJobStatus}
    assert set(MISSION_TRANSITIONS) == {s.value for s in MissionStatus}
    assert set(AGENT_RUN_TRANSITIONS) == {s.value for s in AgentRunStatus}
    assert set(CLAIM_TRANSITIONS) == {s.value for s in ClaimStatus}
    assert set(WORK_CLAIM_TRANSITIONS) == {s.value for s in WorkClaimStatus}


def test_validate_transition_idempotent_and_invalid() -> None:
    assert validate_transition("pending", "pending", TASK_TRANSITIONS) == "pending"
    assert validate_transition("failed", "pending", TASK_TRANSITIONS) == "pending"
    assert validate_transition("claimed", "pending", TASK_TRANSITIONS) == "pending"
    with pytest.raises(InvalidStateTransition):
        validate_transition("done", "pending", TASK_TRANSITIONS)
    with pytest.raises(InvalidStateTransition):
        validate_transition("done", "done", TASK_TRANSITIONS, allow_same=False)
    with pytest.raises(ValueError, match="invalid task status"):
        validate_transition("pending", "bogus", TASK_TRANSITIONS, entity="task")


def test_task_queue_transition_enforcement(tmp_path: Path) -> None:
    ctx = tmp_path / ".context"
    (ctx / "items").mkdir(parents=True)
    queue = TaskQueue(ctx)
    task = queue.create("Ship feature")
    queue.claim(task.id, "worker-1")
    # Requeue and retry are permitted.
    assert queue.update_status(task.id, "pending").status == "pending"
    assert queue.update_status(task.id, "failed").status == "failed"
    assert queue.update_status(task.id, "pending").status == "pending"
    assert queue.update_status(task.id, "done").status == "done"
    # Idempotent same-state update is allowed; reopening done is rejected.
    assert queue.update_status(task.id, "done").status == "done"
    with pytest.raises(InvalidStateTransition):
        queue.update_status(task.id, "pending")


def test_agent_job_requeue_clears_fields_and_skips_redundant_mkdir_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = tmp_path / ".context"
    (ctx / "items").mkdir(parents=True)
    queue = AgentJobQueue(ctx)
    job = queue.create("Run checks", "pytest")
    queue.move(job.id, "running", assigned_to="worker-1", run_id="run-7", result="wip")

    mkdir_calls = 0
    original_mkdir = agent_jobs_module._mkdir_durable

    def _counting_mkdir(path: Path, *, durable_base: Path) -> None:
        nonlocal mkdir_calls
        mkdir_calls += 1
        original_mkdir(path, durable_base=durable_base)

    monkeypatch.setattr(agent_jobs_module, "_mkdir_durable", _counting_mkdir)
    requeued = queue.move(job.id, "queue")
    assert mkdir_calls == 0
    assert requeued.status == "queue"
    assert requeued.assigned_to == ""
    assert requeued.result == ""
    assert requeued.run_id == ""

    queue.move(job.id, "done", result="ok")
    queue.move(job.id, "archived")
    with pytest.raises(InvalidStateTransition):
        queue.move(job.id, "running")


def test_mission_and_agent_run_terminal_transitions_rejected(tmp_path: Path) -> None:
    ctx = tmp_path / ".context"
    (ctx / "items").mkdir(parents=True)
    (ctx / "scratchpad").mkdir(parents=True)
    missions = MissionStore(ctx)
    mission = missions.create(title="Stabilize queue")
    missions.update(mission.mission_id, status="blocked")
    missions.update(mission.mission_id, status="active")
    missions.update(mission.mission_id, status="done")
    assert missions.update(mission.mission_id, status="done").status == "done"
    with pytest.raises(InvalidStateTransition):
        missions.update(mission.mission_id, status="active")

    runs = AgentRunStore(ctx)
    run = runs.start("check")
    runs.finish(run.id, status="done")
    with pytest.raises(InvalidStateTransition):
        runs.finish(run.id, status="done")
