"""Single-poll swarm coordination status for agents and CLI."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from .manager import AFSManager
from .session_brief import build_session_brief

logger = logging.getLogger(__name__)

MAX_JOBS = 12
MAX_TASKS = 12
MAX_APPROVALS = 12


def _open_agent_jobs(context_path: Path) -> dict[str, Any]:
    from .agent_jobs import AgentJobQueue

    queue = AgentJobQueue(context_path)
    try:
        jobs = queue.list(status="queue") + queue.list(status="running")
    except (OSError, ValueError, FileNotFoundError) as exc:
        return {"total": 0, "items": [], "error": str(exc)}
    items = [
        {
            "id": job.id,
            "status": job.status,
            "title": job.title,
            "assigned_to": job.assigned_to or "",
        }
        for job in jobs[:MAX_JOBS]
    ]
    return {
        "total": len(jobs),
        "items": items,
        "claim_command": "afs jobs claim <id> --agent <agent>",
    }


def _open_tasks(context_path: Path, *, scope_id: str) -> dict[str, Any]:
    from .tasks import TaskQueue

    queue = TaskQueue(context_path, scope_id=scope_id)
    try:
        tasks = [task for task in queue.list() if task.status in {"pending", "claimed", "in_progress"}]
    except (OSError, ValueError, FileNotFoundError) as exc:
        return {"total": 0, "items": [], "error": str(exc)}
    items = [
        {
            "id": task.id,
            "status": task.status,
            "title": task.title,
            "assigned_to": task.assigned_to or "",
            "due": task.due,
        }
        for task in tasks[:MAX_TASKS]
    ]
    return {
        "total": len(tasks),
        "items": items,
        "claim_command": "afs tasks claim <id> --agent NAME",
    }


def _work_claims(context_path: Path, *, scope_id: str) -> dict[str, Any]:
    from .agent_jobs import AgentJobQueue
    from .tasks import TaskQueue
    from .work_claims import WorkClaim, WorkClaimStore

    def active(claim: WorkClaim) -> bool:
        if claim.kind == "task":
            task = TaskQueue(context_path, scope_id=scope_id).get(claim.work_id)
            return bool(
                task and task.status in {"claimed", "in_progress"} and task.assigned_to == claim.claimant
            )
        if scope_id != "common":
            return False
        job = AgentJobQueue(context_path).get(claim.work_id)
        return bool(job and job.status == "running" and job.assigned_to == claim.claimant)

    try:
        claimed = [claim for claim in WorkClaimStore(context_path).list_claimed() if active(claim)]
    except (OSError, ValueError, RuntimeError) as exc:
        return {"total": 0, "items": [], "error": str(exc)}
    items = [claim.to_dict() for claim in claimed[:12]]
    return {
        "total": len(claimed),
        "items": items,
        "claim_command": "afs jobs claim <id> --agent NAME | afs tasks claim <id> --agent NAME",
    }


def _active_claims(context_path: Path, *, agent: str = "") -> dict[str, Any]:
    from .claims import ClaimStore

    try:
        store = ClaimStore(context_path)
        claims = store.list_active()
    except (OSError, ValueError, RuntimeError) as exc:
        return {"total": 0, "items": [], "conflicts": [], "error": str(exc)}
    items = [claim.to_dict() for claim in claims]
    own = [c for c in items if agent and c.get("agent") == agent]
    others = [c for c in items if not agent or c.get("agent") != agent]
    return {
        "total": len(items),
        "items": items[:12],
        "own": own[:6],
        "others": others[:6],
        "claim_command": "afs claims claim --agent NAME path...",
    }


def _pending_approvals(*, agent: str = "") -> dict[str, Any]:
    from .agents.approvals import default_db_path, pending_snapshot

    try:
        snapshot = pending_snapshot(default_db_path())
        requests = snapshot if snapshot is not None else []
    except (OSError, ValueError, RuntimeError) as exc:
        return {"total": 0, "items": [], "error": str(exc)}
    if agent:
        requests = [r for r in requests if r.agent == agent]
    items = [
        {
            "request_id": req.request_id,
            "agent": req.agent,
            "action": req.action,
            "source": req.source,
            "created_at": req.timestamp,
        }
        for req in requests[-MAX_APPROVALS:]
    ]
    return {
        "total": len(requests),
        "items": items,
        "decide_command": "afs approvals approve|reject <request_id>",
    }


def build_coord_status(
    manager: AFSManager,
    context_path: Path,
    *,
    project_path: Path | None = None,
    agent_name: str = "",
) -> dict[str, Any]:
    """Aggregate pending coordination surfaces into one JSON-friendly object."""

    brief = build_session_brief(
        manager,
        context_path,
        project_path=project_path,
        agent_name=agent_name,
    )
    agent = (agent_name or "").strip()
    if agent == "cli":
        agent = ""

    scope_id = str(brief["scope_id"])
    collectors = [
        ("tasks", lambda: _open_tasks(context_path, scope_id=scope_id)),
        ("work_claims", lambda: _work_claims(context_path, scope_id=scope_id)),
    ]
    if scope_id == "common":
        collectors.extend([
            ("agent_jobs", lambda: _open_agent_jobs(context_path)),
            ("approvals", lambda: _pending_approvals(agent=agent)),
            ("claims", lambda: _active_claims(context_path, agent=agent)),
        ])
    pending = dict(brief.get("pending") or {})
    for key, collect in collectors:
        try:
            pending[key] = collect()
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            logger.warning("coord status: %s unavailable: %s", key, exc)
            pending[key] = {"total": 0, "items": [], "error": str(exc)}

    from .swarm_profile import agreements_default_enabled, is_swarm_mode, read_swarm_session

    swarm_on = is_swarm_mode(config=manager.config)
    session = read_swarm_session(context_path) if swarm_on else {
        "registered": False,
        "session_path": "",
        "doorbell_path": "",
        "last_doorbell_at": "",
    }

    return {
        "context_path": brief.get("context_path"),
        "scope_id": brief.get("scope_id"),
        "layout_version": brief.get("layout_version"),
        "profile": brief.get("profile"),
        "agent": agent,
        "swarm": {
            "enabled": swarm_on,
            "agreements_default": agreements_default_enabled(config=manager.config),
        },
        "session": {
            "registered": bool(session.get("registered")),
            "registered_at": session.get("registered_at") or "",
            "last_doorbell_at": session.get("last_doorbell_at") or "",
            "session_path": session.get("session_path") or "",
            "doorbell_path": session.get("doorbell_path") or "",
        },
        "pending": pending,
        "notes": brief.get("notes") or [],
        "next_commands": [
            "afs coord status --json",
            *(brief.get("next_commands") or []),
        ],
        "guidance": (
            "Poll `afs coord status --json` first. Ack messages/handoffs you take, "
            "claim open tasks or agent-jobs before editing, then update board/holds. "
            "Use slim MCP `approvals.list` / `task.list` / `handoff.ack` when "
            "operating over MCP."
            + (
                " Swarm profile: prefer `afs handoff agree` / `afs board accepted`."
                if swarm_on
                else ""
            )
        ),
    }


def render_coord_status(status: dict[str, Any]) -> str:
    lines = [
        f"AFS coord: {status.get('context_path')}",
        f"Scope: {status.get('scope_id')}  profile={status.get('profile')}",
    ]
    agent = status.get("agent") or "any"
    pending = status.get("pending") or {}
    for key, label in (
        ("messages", "Messages"),
        ("handoffs", "Handoffs"),
        ("agent_jobs", "Agent jobs"),
        ("tasks", "Tasks"),
        ("approvals", "Approvals"),
    ):
        block = pending.get(key) or {}
        total = block.get("total") or 0
        if block.get("error"):
            lines.append(f"{label} unavailable: {block['error']}")
        elif total:
            lines.append(f"{label} for {agent}: {total}")
            for item in block.get("items") or []:
                if "id" in item:
                    owner = f" → {item['assigned_to']}" if item.get("assigned_to") else ""
                    due = f" (due {item['due']})" if item.get("due") else ""
                    lines.append(
                        f"  - {item.get('id')} [{item.get('status', '')}] "
                        f"{item.get('title') or item.get('action') or ''}"
                        f"{owner}{due}"
                    )
                elif "revision_id" in item:
                    lines.append(
                        f"  - {item.get('revision_id')} {item.get('title', '')}"
                    )
                elif "request_id" in item:
                    lines.append(
                        f"  - {item.get('request_id')} {item.get('action', '')} "
                        f"({item.get('agent', '')})"
                    )
    for lease in pending.get("leases") or []:
        lines.append(f"Lease: {lease}")
    lines.extend(["", status.get("guidance") or ""])
    return "\n".join(lines)
