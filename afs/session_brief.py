"""Bounded startup context for agents with native reasoning and skill loading."""

from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .context_layout import LAYOUT_VERSION
from .manager import AFSManager
from .models import MountType
from .profiles import resolve_active_profile
from .scopes import ResolvedScope, resolve_scope, visible_mount_roots
from .skills import resolve_skill_roots

logger = logging.getLogger(__name__)

MAX_PENDING_MESSAGES = 5
MAX_PENDING_HANDOFFS = 3
MAX_INBOX_LINES = 6
MAX_BOARD_HOLDS = 6
MAX_CONTRIBUTED_SECTIONS = 8
MAX_CONTRIBUTED_SECTION_LINES = 8
MAX_CONTRIBUTED_SECTION_CHARS = 1200
INBOX_RECENT_HOURS = 72
LINE_CHARS = 240
NOTE_CHARS = 1200
NOTE_READ_LIMIT = 1_000_000
NO_AGENT_HINT = (
    "No agent name, so messages and handoffs are not shown. Pass --agent-name NAME "
    "or set AFS_AGENT_NAME; a bare name such as 'reviewer' also receives mail sent "
    "to 'reviewer-<id>'."
)
_LOCK_PATH = re.compile(r"(/\S+?\.lock)\b")
_NO_HOLDS = re.compile(r"^(none|no\b|-|all claims released)", re.IGNORECASE)


@dataclass(frozen=True)
class BriefContributorContext:
    """Read-only startup context passed to registered brief contributors."""

    context_path: Path
    scope_id: str
    layout_version: int
    project_path: Path | None
    agent_name: str
    profile_name: str


@dataclass(frozen=True)
class BriefSection:
    """One bounded external section appended to a compact session brief."""

    name: str
    title: str = ""
    lines: tuple[str, ...] = ()
    data: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "title": self.title or self.name,
            "lines": list(self.lines),
        }
        if self.data:
            payload["data"] = dict(self.data)
        if self.truncated:
            payload["truncated"] = True
        return payload


@runtime_checkable
class BriefContributor(Protocol):
    """Protocol for read-only extension startup brief contributors."""

    name: str

    def contribute(
        self, context: BriefContributorContext
    ) -> BriefSection | dict[str, Any] | None: ...


BriefContributorCallable = Callable[
    [BriefContributorContext],
    BriefSection | dict[str, Any] | None,
]


@dataclass(frozen=True)
class _RegisteredBriefContributor:
    name: str
    contributor: BriefContributor | BriefContributorCallable
    priority: int = 100


_BRIEF_CONTRIBUTOR_LOCK = threading.Lock()
_BRIEF_CONTRIBUTORS: dict[str, _RegisteredBriefContributor] = {}


def register_brief_contributor(
    name: str,
    contributor: BriefContributor | BriefContributorCallable,
    *,
    priority: int = 100,
    replace: bool = True,
) -> None:
    """Register a read-only contributor for bounded startup brief sections."""
    normalized = str(name).strip()
    if not normalized:
        raise ValueError("brief contributor name must be non-empty")
    if not isinstance(contributor, BriefContributor) and not callable(contributor):
        raise TypeError("brief contributor must implement BriefContributor or be callable")
    with _BRIEF_CONTRIBUTOR_LOCK:
        if not replace and normalized in _BRIEF_CONTRIBUTORS:
            raise ValueError(f"brief contributor already registered: {normalized}")
        _BRIEF_CONTRIBUTORS[normalized] = _RegisteredBriefContributor(
            name=normalized,
            contributor=contributor,
            priority=priority,
        )


def unregister_brief_contributor(name: str) -> bool:
    """Remove a registered brief contributor by name."""
    normalized = str(name).strip()
    with _BRIEF_CONTRIBUTOR_LOCK:
        return _BRIEF_CONTRIBUTORS.pop(normalized, None) is not None


def registered_brief_contributors() -> tuple[str, ...]:
    """Return registered brief contributor names in dispatch order."""
    with _BRIEF_CONTRIBUTOR_LOCK:
        ordered = sorted(
            _BRIEF_CONTRIBUTORS.values(),
            key=lambda entry: (entry.priority, entry.name),
        )
    return tuple(entry.name for entry in ordered)


def clear_brief_contributors() -> None:
    """Remove all registered brief contributors (test helper)."""
    with _BRIEF_CONTRIBUTOR_LOCK:
        _BRIEF_CONTRIBUTORS.clear()


def _normalize_brief_section(
    name: str,
    raw: BriefSection | dict[str, Any] | None,
) -> BriefSection | None:
    if raw is None:
        return None
    if isinstance(raw, BriefSection):
        section_name = raw.name.strip() or name
        title = _clip(raw.title or section_name, LINE_CHARS)
        raw_lines = list(raw.lines)
        data = dict(raw.data)
        truncated = bool(raw.truncated)
    elif isinstance(raw, dict):
        section_name = str(raw.get("name") or name).strip() or name
        title = _clip(str(raw.get("title") or section_name), LINE_CHARS)
        raw_lines_val = raw.get("lines")
        if isinstance(raw_lines_val, (list, tuple)):
            raw_lines = [str(item) for item in raw_lines_val if str(item).strip()]
        elif isinstance(raw.get("summary"), str) and raw["summary"].strip():
            raw_lines = [raw["summary"]]
        else:
            raw_lines = []
        raw_data = raw.get("data")
        data = dict(raw_data) if isinstance(raw_data, dict) else {}
        truncated = bool(raw.get("truncated", False))
    else:
        raise TypeError("brief contributor must return BriefSection, dict, or None")

    if not raw_lines and not data:
        return None

    bounded_lines: list[str] = []
    used_chars = 0
    for idx, item in enumerate(raw_lines):
        if idx >= MAX_CONTRIBUTED_SECTION_LINES:
            truncated = True
            break
        clipped = _clip(item, LINE_CHARS)
        if not clipped:
            continue
        if used_chars + len(clipped) > MAX_CONTRIBUTED_SECTION_CHARS:
            remaining = MAX_CONTRIBUTED_SECTION_CHARS - used_chars
            if remaining > 16:
                bounded_lines.append(_clip(clipped, remaining))
            truncated = True
            break
        bounded_lines.append(clipped)
        used_chars += len(clipped)

    return BriefSection(
        name=section_name,
        title=title,
        lines=tuple(bounded_lines),
        data=data,
        truncated=truncated,
    )


def _collect_contributed_sections(
    context: BriefContributorContext,
    *,
    contributors: Sequence[tuple[str, BriefContributor | BriefContributorCallable]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if contributors is not None:
        entries = [
            _RegisteredBriefContributor(name=name, contributor=item, priority=idx)
            for idx, (name, item) in enumerate(contributors)
        ]
    else:
        with _BRIEF_CONTRIBUTOR_LOCK:
            entries = sorted(
                _BRIEF_CONTRIBUTORS.values(),
                key=lambda entry: (entry.priority, entry.name),
            )

    sections: list[dict[str, Any]] = []
    errors: list[str] = []
    for entry in entries:
        if len(sections) >= MAX_CONTRIBUTED_SECTIONS:
            break
        try:
            if isinstance(entry.contributor, BriefContributor):
                raw = entry.contributor.contribute(context)
            else:
                raw = entry.contributor(context)
            normalized = _normalize_brief_section(entry.name, raw)
        except Exception as exc:  # noqa: BLE001 - external contributor boundary; fail open
            logger.warning("session brief contributor %r failed: %s", entry.name, exc)
            errors.append(f"{entry.name}: {exc}")
            continue
        if normalized is not None:
            sections.append(normalized.to_dict())
    return sections, errors


def _clip(text: str, width: int = LINE_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def _read_note(path: Path) -> dict[str, Any]:
    """Return up to NOTE_CHARS of a note; mark what was left out instead of cutting silently.

    The cut lands on the last line break inside the cap when one is close enough,
    so the brief never ends mid-item, and the marker says how much is missing.
    """
    with path.open(encoding="utf-8", errors="replace") as stream:
        modified = datetime.fromtimestamp(os.fstat(stream.fileno()).st_mtime, timezone.utc)
        source = {"path": str(path), "modified_at": modified.isoformat(timespec="seconds")}
        text = stream.read(NOTE_READ_LIMIT + 1)
    if len(text) <= NOTE_CHARS:
        return {**source, "text": text, "truncated": False}
    cut = text.rfind("\n", 0, NOTE_CHARS + 1)
    if cut < NOTE_CHARS // 2:
        cut = NOTE_CHARS
    shown = text[:cut].rstrip()
    more = len(text) - len(shown)
    amount = f"{more}+" if len(text) > NOTE_READ_LIMIT else str(more)
    marker = f"[truncated: {amount} more chars, see {path}]"
    return {
        **source,
        "text": f"{shown}\n{marker}",
        "truncated": True,
        "more_chars": more,
    }


def _pending_messages(
    manager: AFSManager, context_path: Path, scope: ResolvedScope, agent: str
) -> dict[str, Any]:
    from .hivemind import message_summary
    from .messages import MessageBus

    bus = MessageBus(
        context_path,
        scope_id=scope.scope_id,
        config=manager.config,
        include_legacy=scope.layout_version != LAYOUT_VERSION,
    )
    entries = bus.inbox(agent, limit=MAX_PENDING_MESSAGES, include_total=True, prioritize=True)
    expired = bus.inbox(agent, mailbox="expired", limit=1, include_total=True)
    return {
        "expired_actions": expired[0]["total"] if expired else 0,
        "total": entries[0]["total"] if entries else 0,
        "items": [
            {
                "id": entry["id"],
                "from": entry["from"],
                "to": entry.get("to"),
                "type": entry["type"],
                "category": entry["category"],
                "timestamp": entry["timestamp"],
                "state": entry["state"],
                "summary": message_summary(entry.get("payload"), width=160),
            }
            for entry in entries
        ],
        "ack_command": f"afs messages ack <id> --by {agent} --done",
    }


def _pending_handoffs(
    manager: AFSManager, context_path: Path, scope: ResolvedScope, agent: str
) -> dict[str, Any]:
    from .handoff import HandoffStore

    store = HandoffStore(context_path, scope_id=scope.scope_id, config=manager.config)
    pending = store.pending_for_agent(agent)
    return {
        "total": len(pending),
        "items": [
            {
                "revision_id": packet.revision_id,
                "title": packet.title,
                "from": packet.agent_name,
                "priority": packet.priority,
                "next": [_clip(step, 160) for step in packet.next_steps[:2]],
            }
            for packet in pending[:MAX_PENDING_HANDOFFS]
        ],
        "ack_command": f"afs handoff ack <revision> --by {agent}",
    }


def _pending_claims(context_path: Path, agent: str) -> dict[str, Any]:
    from .claims import ClaimStore

    claims = ClaimStore(context_path).list_active()
    items = [claim.to_dict() for claim in claims]
    return {
        "total": len(items),
        "items": items[:8],
        "own": [c for c in items if agent and c.get("agent") == agent][:4],
        "claim_command": "afs claims claim --agent NAME path...",
    }


def _coordination_files(roots: tuple[Path, ...], agent: str, now: datetime) -> dict[str, Any]:
    from . import leases
    from .coordination import (
        BOARD_FILE,
        INBOX_FILE,
        read_board,
        read_inbox,
        resolve_coordination_file,
    )

    result: dict[str, Any] = {}
    inbox_path = resolve_coordination_file(roots, INBOX_FILE)
    if inbox_path.is_file():
        inbox, _digest = read_inbox(inbox_path)
        cutoff = (now - timedelta(hours=INBOX_RECENT_HOURS)).strftime("%Y-%m-%d")
        recent = [entry for entry in inbox.open_for(agent) if entry.date >= cutoff] if agent else []
        result["inbox"] = {
            "path": str(inbox_path),
            "goal": _clip(inbox.goal, 400),
            "open_for_agent": len(recent),
            "lines": [f"{entry.line_no}: {_clip(entry.raw)}" for entry in recent[-MAX_INBOX_LINES:]],
            "done_command": f"afs inbox done --line N --path {inbox_path.parent}",
        }
    board_path = resolve_coordination_file(roots, BOARD_FILE)
    if board_path.is_file():
        board, _digest = read_board(board_path)
        sections = sorted(board.sections, key=lambda section: section.stamp, reverse=True)
        holds = [
            {"owner": section.owner, "stamp": section.stamp, "holds": _clip(section.fields["Holds"], 160)}
            for section in sections
            if section.fields.get("Holds") and not _NO_HOLDS.match(section.fields["Holds"])
        ]
        pinned = board.pinned()
        result["board"] = {
            "path": str(board_path),
            "pinned": {label: _clip(value, 240) for label, value in pinned.items()},
            "holds": holds[:MAX_BOARD_HOLDS],
            "own_section": next(
                (s.to_dict() for s in board.sections if agent and s.owner.lower() == agent.lower()),
                None,
            ),
        }
        lock_paths = sorted(
            {match.group(1) for value in pinned.values() for match in _LOCK_PATH.finditer(value)}
        )
        if lock_paths:
            result["leases"] = [leases.describe(leases.inspect(Path(path))) for path in lock_paths[:3]]
    return result


def build_session_brief(
    manager: AFSManager,
    context_path: Path,
    *,
    project_path: Path | None = None,
    agent_name: str = "",
    contributors: Sequence[tuple[str, BriefContributor | BriefContributorCallable]] | None = None,
) -> dict[str, Any]:
    """Read named notes and what is waiting for *agent_name*; never walk skill trees."""
    from .session_bootstrap import _safe_scoped_candidate

    context_path = context_path.expanduser().resolve()
    scope = resolve_scope(context_path, requester_path=project_path)
    scratchpad_root = manager.resolve_mount_root(context_path, MountType.SCRATCHPAD)
    roots = visible_mount_roots(
        scratchpad_root, mount_type=MountType.SCRATCHPAD, scoped=scope
    )
    notes: list[dict[str, Any]] = []
    for root in roots:
        for name in ("state.md", "deferred.md"):
            path = _safe_scoped_candidate(root / name, root=root, scoped=scope)
            if path is None or not path.is_file():
                continue
            notes.append(_read_note(path))
    agent = agent_name.strip() if agent_name and agent_name != "cli" else ""
    pending: dict[str, Any] = {"agent": agent}
    if not agent:
        pending["hint"] = NO_AGENT_HINT
    collectors: list[tuple[str, Any]] = [
        ("coordination", lambda: _coordination_files(roots, agent, datetime.now(timezone.utc))),
    ]
    if agent:
        collectors.extend(
            [
                ("messages", lambda: _pending_messages(manager, context_path, scope, agent)),
                ("handoffs", lambda: _pending_handoffs(manager, context_path, scope, agent)),
            ]
        )
    if not scope.project_id:
        collectors.append(("claims", lambda: _pending_claims(context_path, agent)))
    for key, collect in collectors:
        try:
            value = collect()
        except (OSError, ValueError, PermissionError, RuntimeError) as exc:
            logger.warning("session brief: %s unavailable: %s", key, exc)
            pending.setdefault("errors", []).append(f"{key}: {exc}")
            continue
        if key == "coordination":
            pending.update(value)
        elif key != "claims" or value["total"]:
            pending[key] = value
    profile = resolve_active_profile(manager.config)
    contributor_context = BriefContributorContext(
        context_path=context_path,
        scope_id=scope.scope_id,
        layout_version=scope.layout_version,
        project_path=project_path.expanduser().resolve() if project_path is not None else None,
        agent_name=agent,
        profile_name=profile.name,
    )
    contributed_sections, contributor_errors = _collect_contributed_sections(
        contributor_context,
        contributors=contributors,
    )
    next_commands = [
        "afs context query --help",
        "afs session bootstrap --json --no-write-artifacts",
    ]
    if agent:
        next_commands.insert(0, f"afs messages list --to {agent}")
    result: dict[str, Any] = {
        "compact": True,
        "context_path": str(context_path),
        "scope_id": scope.scope_id,
        "layout_version": scope.layout_version,
        "profile": profile.name,
        "scratchpad_roots": [str(root) for root in roots],
        "notes": notes,
        "pending": pending,
        "skills": {
            "mode": "native",
            "roots": [str(root) for root in resolve_skill_roots(list(profile.skill_roots))],
            "matches": [],
        },
        "next_commands": next_commands,
        "guidance": (
            "Use the host's skill loader. Act on `pending` first: ack messages and handoffs "
            "you take, prefix DONE on inbox lines you answer, update your board section. "
            "Query context when the task needs prior decisions. Use the full bootstrap for "
            "diagnostics."
        ),
    }
    if contributed_sections:
        result["contributed_sections"] = contributed_sections
    if contributor_errors:
        result["contributor_errors"] = contributor_errors
    return result


def render_session_brief(summary: dict[str, Any]) -> str:
    lines = [f"AFS: {summary['context_path']}", f"Scope: {summary['scope_id']}"]
    pending = summary.get("pending") or {}
    inbox = pending.get("inbox") or {}
    if inbox.get("goal"):
        lines.append(f"Goal: {inbox['goal']}")
    for lease in pending.get("leases", []):
        lines.append(f"Lease: {lease}")
    agent = pending.get("agent") or "this agent"
    messages = pending.get("messages") or {}
    if messages.get("total"):
        lines.extend(["", f"Messages for {agent} ({messages['total']}):"])
        for item in messages["items"]:
            target = _clip(item.get("to") or "broadcast", 64)
            kind = _clip(item.get("type") or "message", 32)
            route = item.get("category", "direct")
            lines.append(
                f"- {item['id']} [{item['state']}] [{route}] {kind} {item['from']} -> {target}: {item['summary']}"
            )
    if messages.get("expired_actions"):
        lines.append(
            f"Expired actions for review only ({messages['expired_actions']}). "
            f"afs messages list --to {agent} --mailbox expired"
        )
    handoffs = pending.get("handoffs") or {}
    if handoffs.get("total"):
        lines.extend(["", f"Handoffs for {agent} ({handoffs['total']}):"])
        for item in handoffs["items"]:
            lines.append(f"- {item['revision_id']} {item['title']} (from {item['from']})")
    if inbox.get("lines"):
        lines.extend(["", f"Inbox lines for {agent} ({inbox['open_for_agent']} open, {inbox['path']}):"])
        lines.extend(f"- {line}" for line in inbox["lines"])
    board = pending.get("board") or {}
    if board.get("holds"):
        lines.extend(["", f"Board holds ({board['path']}):"])
        lines.extend(f"- {h['owner']} {h['stamp']}: {h['holds']}" for h in board["holds"])
    for section in summary.get("contributed_sections") or []:
        title = section.get("title") or section.get("name") or "Extension"
        section_lines = section.get("lines") or []
        if section_lines:
            lines.extend(["", f"{title}:"])
            lines.extend(f"- {line}" for line in section_lines)
    for note in summary["notes"]:
        modified = note.get("modified_at")
        label = f"{note['path']} (modified {modified})" if modified else note["path"]
        lines.extend(["", label, note["text"]])
    if pending.get("hint"):
        lines.extend(["", pending["hint"]])
    lines.extend(["", "Skill roots:", *summary["skills"]["roots"], "", summary["guidance"]])
    return "\n".join(lines)
