"""Task queue backed by the items mount directory."""

from __future__ import annotations

import builtins
import json
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .agent_scope import assert_mount_allowed
from .atomic_io import atomic_write_text
from .context_layout import LAYOUT_VERSION, detect_layout_version
from .context_paths import resolve_mount_root
from .file_io import _write_lock
from .models import MountType
from .path_safety import assert_no_linklike_components
from .state_machines import TASK_TRANSITIONS, TaskStatus, validate_transition

VALID_STATUSES = tuple(status.value for status in TaskStatus)
VALID_EDGE_TYPES = frozenset({"blocks", "parent-child", "related", "discovered-from"})
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_task_id(task_id: str) -> str:
    normalized = str(task_id).strip()
    if not _TASK_ID_PATTERN.fullmatch(normalized):
        raise ValueError("task id must be one safe path segment")
    return normalized


def _normalize_dependencies(
    raw: Any, *, strict: bool = True
) -> list[dict[str, str]]:
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        if strict:
            raise ValueError("dependencies must be a list of {type, target} objects")
        return []
    edges: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            if strict:
                raise ValueError("each dependency must be a {type, target} object")
            continue
        edge_type = str(item.get("type", "") or "").strip()
        raw_target = item.get("target", "")
        if edge_type not in VALID_EDGE_TYPES:
            if strict:
                raise ValueError(
                    f"invalid dependency type {edge_type!r}; "
                    f"valid: {', '.join(sorted(VALID_EDGE_TYPES))}"
                )
            continue
        try:
            target = _validate_task_id(str(raw_target))
        except ValueError:
            if strict:
                raise
            continue
        key = (edge_type, target)
        if key in seen:
            continue
        seen.add(key)
        edges.append({"type": edge_type, "target": target})
    return edges


@dataclass
class Task:
    id: str
    title: str
    status: str = "pending"
    assigned_to: str = ""
    created_by: str = ""
    priority: int = 5
    context: dict[str, Any] = field(default_factory=dict)
    dependencies: list[dict[str, str]] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    @property
    def due(self) -> str:
        value = self.context.get("due")
        if not isinstance(value, str):
            return ""
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "assigned_to": self.assigned_to,
            "created_by": self.created_by,
            "priority": self.priority,
            "context": self.context,
            "dependencies": [dict(edge) for edge in self.dependencies],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        return cls(
            id=str(data.get("id", "")),
            title=str(data.get("title", "")),
            status=str(data.get("status", "pending")),
            assigned_to=str(data.get("assigned_to", "")),
            created_by=str(data.get("created_by", "")),
            priority=int(data.get("priority", 5)),
            context=data["context"] if isinstance(data.get("context"), dict) else {},
            dependencies=_normalize_dependencies(
                data.get("dependencies"), strict=False
            ),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
        )


class TaskQueue:
    """File-based task queue using the items mount directory."""

    def __init__(self, context_path: Path, *, scope_id: str | None = None) -> None:
        assert_mount_allowed(MountType.ITEMS, operation="access")
        self._context_path = context_path.expanduser().resolve()
        self._harden_paths = (
            detect_layout_version(self._context_path) == LAYOUT_VERSION
        )
        self._scope_id = scope_id if self._harden_paths else None
        self._root = resolve_mount_root(self._context_path, MountType.ITEMS)
        self._safe_path(self._root)

    def _safe_path(self, path: Path, *, allow_missing: bool = True) -> Path:
        """Reject link-like v2 queue paths without changing v1 mount behavior."""

        if not self._harden_paths:
            return path
        assert_no_linklike_components(
            self._root,
            boundary=self._context_path,
            allow_missing=allow_missing,
        )
        return assert_no_linklike_components(
            path,
            boundary=self._root,
            allow_missing=allow_missing,
        )

    def _ensure_root(self) -> None:
        self._safe_path(self._root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._safe_path(self._root, allow_missing=False)

    def _write(self, task: Task) -> None:
        task.id = _validate_task_id(task.id)
        self._ensure_root()
        path = self._task_path(task.id)
        self._safe_path(path)
        atomic_write_text(path, json.dumps(task.to_dict(), indent=2))

    def _task_path(self, task_id: str) -> Path:
        safe_id = _validate_task_id(task_id)
        return self._safe_path(self._root / f"task-{safe_id}.json")

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def create(
        self,
        title: str,
        *,
        created_by: str = "",
        priority: int = 5,
        context: dict[str, Any] | None = None,
        due: date | None = None,
        dependencies: list[dict[str, str]] | None = None,
    ) -> Task:
        if not title.strip():
            raise ValueError("task title is required")
        normalized_deps = _normalize_dependencies(dependencies, strict=True)
        task_id = uuid.uuid4().hex[:12]
        now = self._now_iso()
        details = dict(context or {})
        if self._scope_id is not None:
            details["scope_id"] = self._scope_id
        if due is not None:
            details["due"] = due.isoformat()
        task = Task(
            id=task_id,
            title=title,
            status="pending",
            created_by=created_by,
            priority=priority,
            context=details,
            dependencies=normalized_deps,
            created_at=now,
            updated_at=now,
        )
        self._write(task)
        return task

    def _contains(self, task: Task) -> bool:
        return self._scope_id is None or task.context.get("scope_id", "common") == self._scope_id

    def get(self, task_id: str) -> Task | None:
        path = self._task_path(task_id)
        if not path.exists():
            return None
        self._safe_path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            task = Task.from_dict(data)
            if not self._contains(task) or _validate_task_id(task.id) != _validate_task_id(task_id):
                return None
            return task
        except (json.JSONDecodeError, OSError, ValueError):
            return None

    def list(
        self,
        *,
        status: str | None = None,
        due_by: date | None = None,
        assigned_to: str | None = None,
    ) -> list[Task]:
        tasks: list[Task] = []
        self._safe_path(self._root)
        if not self._root.exists():
            return tasks
        self._safe_path(self._root)
        for path in sorted(self._root.glob("task-*.json")):
            self._safe_path(path)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                task = Task.from_dict(data)
                filename_id = path.stem.removeprefix("task-")
                if _validate_task_id(task.id) != _validate_task_id(filename_id):
                    continue
            except (json.JSONDecodeError, OSError, ValueError):
                continue
            if not self._contains(task) or (status and task.status != status):
                continue
            if assigned_to is not None and task.assigned_to != assigned_to:
                continue
            if due_by is not None and (
                not task.due or task.due > due_by.isoformat() or task.status in {"done", "failed"}
            ):
                continue
            tasks.append(task)
        if due_by is not None:
            tasks.sort(key=lambda t: (t.due, t.priority, t.created_at))
        else:
            tasks.sort(key=lambda t: (t.priority, t.created_at))
        return tasks

    def ready(self, *, include_claimed: bool = False) -> builtins.list[Task]:
        """Return pending tasks with zero unfinished ``blocks`` deps and no active claim."""
        all_tasks = self.list()
        done_ids = {task.id for task in all_tasks if task.status == TaskStatus.DONE}
        claimed_ids: set[str] = set()
        if not include_claimed:
            from .work_claims import WorkClaimStore

            claimed_ids = {
                claim.work_id
                for claim in WorkClaimStore(self._context_path).list_claimed(kind="task")
            }
        ready_tasks: list[Task] = []
        for task in all_tasks:
            if task.status != TaskStatus.PENDING or task.id in claimed_ids:
                continue
            blocked = any(
                edge.get("type") == "blocks" and edge.get("target") not in done_ids
                for edge in task.dependencies
            )
            if not blocked:
                ready_tasks.append(task)
        return ready_tasks

    @contextmanager
    def transaction(self, task_id: str) -> Iterator[None]:
        """Serialize task/opt-in agreement writers through the existing AFS lock."""
        self._ensure_root()
        with _write_lock(self._task_path(task_id)):
            yield

    def _assert_legacy_mutation_allowed(self, task: Task) -> None:
        from .commitments import assert_legacy_task_mutation_allowed

        assert_legacy_task_mutation_allowed(
            self._context_path, task.id, scope_id=task.context.get("scope_id", "common")
        )

    def claim(self, task_id: str, agent_name: str) -> Task:
        with self.transaction(task_id):
            return self._claim(task_id, agent_name)

    def _claim(self, task_id: str, agent_name: str) -> Task:
        task = self.get(task_id)
        if task is None:
            raise FileNotFoundError(f"Task not found: {task_id}")
        self._assert_legacy_mutation_allowed(task)
        if task.status not in ("pending",):
            raise ValueError(f"Cannot claim task in status: {task.status}")
        task.status = "claimed"
        task.assigned_to = agent_name
        task.updated_at = self._now_iso()
        self._write(task)
        return task

    def update_status(
        self,
        task_id: str,
        status: str,
        *,
        result: dict[str, Any] | None = None,
    ) -> Task:
        with self.transaction(task_id):
            task = self._update_status(task_id, status, result=result)
        if status in {"pending", "done", "failed"}:
            from .work_claims import WorkClaimStore

            WorkClaimStore(self._context_path).clear("task", task.id)
        return task

    def _update_status(
        self, task_id: str, status: str, *, result: dict[str, Any] | None = None
    ) -> Task:
        task = self.get(task_id)
        if task is None:
            raise FileNotFoundError(f"Task not found: {task_id}")
        self._assert_legacy_mutation_allowed(task)
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        validate_transition(
            task.status,
            status,
            TASK_TRANSITIONS,
            entity="task",
            allow_same=True,
        )
        task.status = status
        task.updated_at = self._now_iso()
        if result:
            task.context["result"] = result
        self._write(task)
        return task

    def complete(self, task_id: str, result: dict[str, Any] | None = None) -> Task:
        return self.update_status(task_id, "done", result=result)
