"""Shared string-enum state machines and transition validation for AFS stores."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from enum import Enum

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        """Python 3.10 fallback matching ``enum.StrEnum`` string formatting."""

        def __str__(self) -> str:
            return str(self.value)

        def __format__(self, format_spec: str) -> str:
            return format(str(self.value), format_spec)


class InvalidStateTransition(ValueError):
    """Raised when an entity attempts a disallowed state transition."""

    def __init__(
        self,
        current: str,
        target: str,
        *,
        entity: str = "state",
        allowed: frozenset[str] | set[str] | None = None,
        message: str | None = None,
    ) -> None:
        self.current = str(current)
        self.target = str(target)
        self.entity = entity
        self.allowed = frozenset(str(item) for item in (allowed or ()))
        if message is None:
            if self.allowed:
                allowed_text = ", ".join(sorted(self.allowed))
                message = (
                    f"invalid {entity} transition: {self.current!r} -> {self.target!r} "
                    f"(allowed: {allowed_text})"
                )
            else:
                message = (
                    f"invalid {entity} transition: {entity} is already {self.current} "
                    f"(cannot transition to {self.target!r})"
                )
        super().__init__(message)


class TaskStatus(StrEnum):
    PENDING = "pending"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"


class AgentJobStatus(StrEnum):
    QUEUE = "queue"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    ARCHIVED = "archived"


class MissionStatus(StrEnum):
    ACTIVE = "active"
    BLOCKED = "blocked"
    DONE = "done"
    ABANDONED = "abandoned"


class AgentRunStatus(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    ABANDONED = "abandoned"


class ClaimStatus(StrEnum):
    ACTIVE = "active"
    EXPIRED = "expired"
    RELEASED = "released"


class WorkClaimStatus(StrEnum):
    OPEN = "open"
    CLAIMED = "claimed"


TASK_TRANSITIONS: Mapping[str, frozenset[str]] = {
    TaskStatus.PENDING: frozenset(
        {
            TaskStatus.CLAIMED,
            TaskStatus.IN_PROGRESS,
            TaskStatus.DONE,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.CLAIMED: frozenset(
        {
            TaskStatus.PENDING,
            TaskStatus.IN_PROGRESS,
            TaskStatus.DONE,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.IN_PROGRESS: frozenset(
        {
            TaskStatus.PENDING,
            TaskStatus.CLAIMED,
            TaskStatus.DONE,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.DONE: frozenset(),
    TaskStatus.FAILED: frozenset({TaskStatus.PENDING, TaskStatus.CLAIMED}),
}

AGENT_JOB_TRANSITIONS: Mapping[str, frozenset[str]] = {
    AgentJobStatus.QUEUE: frozenset(
        {
            AgentJobStatus.RUNNING,
            AgentJobStatus.DONE,
            AgentJobStatus.FAILED,
            AgentJobStatus.ARCHIVED,
        }
    ),
    AgentJobStatus.RUNNING: frozenset(
        {
            AgentJobStatus.QUEUE,
            AgentJobStatus.DONE,
            AgentJobStatus.FAILED,
            AgentJobStatus.ARCHIVED,
        }
    ),
    AgentJobStatus.DONE: frozenset({AgentJobStatus.ARCHIVED}),
    AgentJobStatus.FAILED: frozenset({AgentJobStatus.QUEUE, AgentJobStatus.ARCHIVED}),
    AgentJobStatus.ARCHIVED: frozenset(),
}

MISSION_TRANSITIONS: Mapping[str, frozenset[str]] = {
    MissionStatus.ACTIVE: frozenset(
        {MissionStatus.BLOCKED, MissionStatus.DONE, MissionStatus.ABANDONED}
    ),
    MissionStatus.BLOCKED: frozenset(
        {MissionStatus.ACTIVE, MissionStatus.DONE, MissionStatus.ABANDONED}
    ),
    MissionStatus.DONE: frozenset(),
    MissionStatus.ABANDONED: frozenset(),
}

AGENT_RUN_TRANSITIONS: Mapping[str, frozenset[str]] = {
    AgentRunStatus.RUNNING: frozenset(
        {AgentRunStatus.DONE, AgentRunStatus.FAILED, AgentRunStatus.ABANDONED}
    ),
    AgentRunStatus.DONE: frozenset(),
    AgentRunStatus.FAILED: frozenset(),
    AgentRunStatus.ABANDONED: frozenset(),
}

CLAIM_TRANSITIONS: Mapping[str, frozenset[str]] = {
    ClaimStatus.ACTIVE: frozenset({ClaimStatus.EXPIRED, ClaimStatus.RELEASED}),
    ClaimStatus.EXPIRED: frozenset(),
    ClaimStatus.RELEASED: frozenset(),
}

WORK_CLAIM_TRANSITIONS: Mapping[str, frozenset[str]] = {
    WorkClaimStatus.OPEN: frozenset({WorkClaimStatus.CLAIMED}),
    WorkClaimStatus.CLAIMED: frozenset({WorkClaimStatus.OPEN}),
}


def validate_transition(
    current: str,
    target: str,
    transitions: Mapping[str, frozenset[str]],
    *,
    entity: str = "state",
    allow_same: bool = True,
) -> str:
    """Validate transitioning *current* -> *target* against *transitions*."""
    current_value = str(current)
    target_value = str(target)
    if target_value not in transitions:
        valid = ", ".join(sorted(str(state) for state in transitions))
        raise ValueError(f"invalid {entity} status {target_value!r}; valid: {valid}")
    if current_value not in transitions:
        raise InvalidStateTransition(current_value, target_value, entity=entity)
    if allow_same and current_value == target_value:
        return target_value
    allowed = transitions[current_value]
    if target_value not in allowed:
        raise InvalidStateTransition(
            current_value,
            target_value,
            entity=entity,
            allowed=allowed,
        )
    return target_value
