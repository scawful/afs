"""Read-only AFS activity digest and memory stewardship summary.

Designed to turn raw `.context/` activity (scratchpad drafts, durable notes,
handoffs, agent jobs, memory consolidation state, pending insights, and recent
attributed history) into a calm, structured digest consumable by humans, CLI
agents, and Relay's Daily Brief without mutating any files.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

from .agent_jobs import AgentJobQueue
from .artifacts import MarkdownArtifactCodec, NoteStore, default_artifact_root
from .config import load_config_model
from .context_layout import LAYOUT_VERSION, LayoutStateError
from .context_paths import resolve_mount_root
from .handoff import HandoffStore, HandoffStream
from .history import iter_history_events, resolve_history_root
from .insights import InsightStore
from .memory_consolidation import memory_status
from .models import MountType
from .schema import AFSConfig
from .scopes import ResolvedScope, resolve_scope, visible_mount_roots, visible_scope_ids
from .scratchpad import _scope_directory

DIGEST_SCHEMA_VERSION = "1.0"
_COORDINATION_FILES = ("state.md", "deferred.md", "inbox.md", "agent_board.md")


@dataclass(frozen=True)
class DigestRequest:
    """Parameters for building a scoped, read-only AFS activity digest."""

    context_root: Path
    project_path: Path | None = None
    common: bool = False
    days: int = 7
    limit: int = 20
    agent_name: str = ""
    max_history_scan: int = 1000


@dataclass(frozen=True)
class StewardshipSuggestion:
    """One read-only hygiene or memory maintenance proposal."""

    category: str
    severity: str
    summary: str
    suggested_command: str
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActivityDigest:
    """Structured read-only snapshot of AFS activity and stewardship signals."""

    schema_version: str
    generated_at: str
    window_days: int
    context_path: str
    layout_version: int
    scope_id: str
    visible_scopes: tuple[str, ...]
    read_only: bool = True
    scratchpad: dict[str, Any] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)
    handoffs: dict[str, Any] = field(default_factory=dict)
    jobs: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    insights: dict[str, Any] = field(default_factory=dict)
    stewardship: tuple[StewardshipSuggestion, ...] = ()
    warnings: tuple[str, ...] = ()
    narrative: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "window_days": self.window_days,
            "context_path": self.context_path,
            "layout_version": self.layout_version,
            "scope_id": self.scope_id,
            "visible_scopes": list(self.visible_scopes),
            "read_only": self.read_only,
            "scratchpad": self.scratchpad,
            "notes": self.notes,
            "handoffs": self.handoffs,
            "jobs": self.jobs,
            "memory": self.memory,
            "history": self.history,
            "insights": self.insights,
            "stewardship": [item.to_dict() for item in self.stewardship],
            "warnings": list(self.warnings),
        }
        if self.narrative is not None:
            payload["narrative"] = self.narrative
        return payload


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _collect_scratchpad(
    context_root: Path,
    scoped: ResolvedScope,
    scopes: tuple[str, ...],
    *,
    config: AFSConfig,
    cutoff: datetime,
    now: datetime,
    limit: int,
    warnings: list[str],
    suggestions: list[StewardshipSuggestion],
) -> dict[str, Any]:
    active_items: list[dict[str, Any]] = []
    stale_items: list[dict[str, Any]] = []
    archived_count = 0

    sp_root = resolve_mount_root(context_root, MountType.SCRATCHPAD, config=config)
    for sid in scopes:
        try:
            scoped_dir = sp_root / _scope_directory(sid)
            active_dir = scoped_dir / "notes"
            archive_dir = scoped_dir / "archive"
            drafts = (
                list(MarkdownArtifactCodec(active_dir).iter_artifacts())[:limit]
                if active_dir.is_dir()
                else []
            )
            archived_count += (
                len(list(MarkdownArtifactCodec(archive_dir).iter_artifacts())[:limit])
                if archive_dir.is_dir()
                else 0
            )
        except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
            warnings.append(f"scratchpad[{sid}]: {exc}")
            continue
        for draft in drafts:
            created = _parse_iso(draft.metadata.created_at)
            age_days = (
                round((now - created).total_seconds() / 86400.0, 1)
                if created is not None
                else None
            )
            entry = {
                "artifact_id": draft.metadata.artifact_id,
                "title": draft.metadata.title,
                "scope_id": sid,
                "created_at": draft.metadata.created_at,
                "age_days": age_days,
                "path": str(draft.path),
            }
            active_items.append(entry)
            if created is not None and created < cutoff:
                stale_items.append(entry)

    coord_files: list[dict[str, Any]] = []
    try:
        for root in visible_mount_roots(
            sp_root,
            mount_type=MountType.SCRATCHPAD,
            scoped=scoped,
        ):
            for filename in _COORDINATION_FILES:
                candidate = root / filename
                try:
                    st = candidate.stat()
                except OSError:
                    continue
                mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
                coord_files.append(
                    {
                        "name": filename,
                        "path": str(candidate),
                        "size_bytes": st.st_size,
                        "updated_at": mtime.isoformat(),
                        "age_days": round((now - mtime).total_seconds() / 86400.0, 1),
                    }
                )
    except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
        warnings.append(f"scratchpad_files: {exc}")

    if stale_items:
        suggestions.append(
            StewardshipSuggestion(
                category="scratchpad_draft",
                severity="info",
                summary=(
                    f"{len(stale_items)} active scratchpad draft(s) are older than the digest "
                    f"window; review for promotion to durable notes or archiving."
                ),
                suggested_command="afs notes list --drafts",
                path=str(stale_items[0]["path"]),
            )
        )

    return {
        "active_drafts_count": len(active_items),
        "stale_drafts_count": len(stale_items),
        "archived_drafts_count": archived_count,
        "active_drafts": active_items[:limit],
        "coordination_files": coord_files,
    }


def _collect_notes(
    context_root: Path,
    scopes: tuple[str, ...],
    *,
    config: AFSConfig,
    cutoff: datetime,
    limit: int,
    warnings: list[str],
) -> dict[str, Any]:
    all_notes: list[dict[str, Any]] = []
    recent_count = 0
    for sid in scopes:
        try:
            notes_dir = default_artifact_root(
                context_root,
                scope_id=sid,
                collection="notes",
                config=config,
            )
            items = (
                NoteStore(context_root, scope_id=sid, config=config).list(limit=limit)
                if notes_dir.is_dir()
                else []
            )
        except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
            warnings.append(f"notes[{sid}]: {exc}")
            continue
        for item in items:
            created = _parse_iso(item.metadata.created_at)
            is_recent = created is not None and created >= cutoff
            if is_recent:
                recent_count += 1
            all_notes.append(
                {
                    "artifact_id": item.metadata.artifact_id,
                    "title": item.metadata.title,
                    "scope_id": sid,
                    "created_at": item.metadata.created_at,
                    "recent": is_recent,
                    "path": str(item.path),
                }
            )
    return {
        "total_listed": len(all_notes),
        "recent_count": recent_count,
        "items": all_notes[:limit],
    }


def _collect_handoffs(
    context_root: Path,
    scopes: tuple[str, ...],
    *,
    config: AFSConfig,
    limit: int,
    warnings: list[str],
    suggestions: list[StewardshipSuggestion],
) -> dict[str, Any]:
    open_streams: list[dict[str, Any]] = []
    recent_packets: list[dict[str, Any]] = []
    unacked_count = 0

    for sid in scopes:
        try:
            handoff_dir = default_artifact_root(
                context_root,
                scope_id=sid,
                collection="handoffs",
                config=config,
            )
            if not handoff_dir.is_dir():
                continue
            store = HandoffStore(context_root, scope_id=sid, config=config)
            streams = cast(list[HandoffStream], store.list_streams(limit=limit))
            packets = store.list(limit=limit)
        except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
            warnings.append(f"handoffs[{sid}]: {exc}")
            continue
        for stream in streams:
            if not stream.closed:
                open_streams.append(
                    {
                        "stream_id": stream.stream_id,
                        "title": stream.title,
                        "scope_id": stream.scope_id,
                        "revisions": stream.revision_count,
                        "updated_at": stream.updated_at,
                    }
                )
        for pkt in packets:
            if not pkt.closed and not pkt.acknowledged_by:
                unacked_count += 1
            recent_packets.append(
                {
                    "stream_id": pkt.stream_id,
                    "title": pkt.title,
                    "agent_name": pkt.agent_name,
                    "target_agent": pkt.target_agent,
                    "timestamp": pkt.timestamp,
                    "closed": pkt.closed,
                    "acknowledged_by": list(pkt.acknowledged_by),
                    "blocked_count": len(pkt.blocked),
                }
            )

    if open_streams:
        suggestions.append(
            StewardshipSuggestion(
                category="handoff",
                severity="warning" if unacked_count > 0 else "info",
                summary=(
                    f"{len(open_streams)} open handoff stream(s) ({unacked_count} unacknowledged "
                    f"packet(s)) awaiting review or closure."
                ),
                suggested_command="afs handoff list",
            )
        )

    return {
        "open_streams_count": len(open_streams),
        "unacknowledged_packets_count": unacked_count,
        "open_streams": open_streams[:limit],
        "recent_packets": recent_packets[:limit],
    }


def _collect_jobs(
    context_root: Path,
    scoped: ResolvedScope,
    *,
    now: datetime,
    limit: int,
    warnings: list[str],
    suggestions: list[StewardshipSuggestion],
) -> dict[str, Any]:
    if scoped.layout_version == LAYOUT_VERSION and scoped.scope_id != "common":
        return {
            "included": False,
            "note": "Shared agent_jobs compat queue omitted in project-only v2 scope; pass --common to include.",
            "counts": {},
            "attention": [],
        }

    try:
        jobs = AgentJobQueue(context_root).list(read_only=True)
    except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
        warnings.append(f"jobs: {exc}")
        return {"included": True, "counts": {}, "attention": []}

    counts: Counter[str] = Counter(job.status for job in jobs)
    attention: list[dict[str, Any]] = []
    for job in jobs:
        if job.status == "failed":
            attention.append(
                {
                    "id": job.id,
                    "title": job.title,
                    "status": job.status,
                    "updated_at": job.updated_at or job.created_at,
                }
            )
        elif job.status == "running":
            ts = _parse_iso(job.updated_at or job.created_at)
            if ts is not None and (now - ts).total_seconds() >= 3600.0:
                attention.append(
                    {
                        "id": job.id,
                        "title": job.title,
                        "status": "stale_running",
                        "updated_at": job.updated_at or job.created_at,
                    }
                )

    if attention:
        suggestions.append(
            StewardshipSuggestion(
                category="jobs",
                severity="warning",
                summary=f"{len(attention)} background agent job(s) failed or appear stalled.",
                suggested_command="afs agent-jobs status",
            )
        )

    return {
        "included": True,
        "counts": dict(counts),
        "attention": attention[:limit],
    }


def _collect_memory(
    context_root: Path,
    *,
    config: AFSConfig,
    warnings: list[str],
    suggestions: list[StewardshipSuggestion],
) -> dict[str, Any]:
    try:
        status = memory_status(context_root, config=config)
    except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
        warnings.append(f"memory: {exc}")
        return {}

    if status.get("stale"):
        suggestions.append(
            StewardshipSuggestion(
                category="memory",
                severity="info",
                summary="Durable memory consolidation cursor is stale; consider consolidating recent history.",
                suggested_command="afs memory consolidate --dry-run",
            )
        )
    return status


def _event_visible_to_scope(event: dict[str, Any], scoped: ResolvedScope, visible: set[str]) -> bool:
    if scoped.layout_version < LAYOUT_VERSION:
        return True
    ev_scope = str(event.get("scope_id") or "").strip()
    if ev_scope:
        return ev_scope in visible
    payload = event.get("payload")
    if isinstance(payload, dict):
        p_scope = str(payload.get("scope_id") or "").strip()
        if p_scope:
            return p_scope in visible
    return scoped.scope_id == "common"


def _collect_history(
    context_root: Path,
    scoped: ResolvedScope,
    scopes: tuple[str, ...],
    *,
    config: AFSConfig,
    cutoff: datetime,
    max_scan: int,
    warnings: list[str],
) -> dict[str, Any]:
    visible_set = set(scopes)
    by_type: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    matched = 0
    scanned = 0

    try:
        history_root = resolve_history_root(context_root, config=config)
        if history_root.exists():
            events = list(
                iter_history_events(history_root, include_payloads=False)
            )
            tail = events[-max_scan:] if max_scan > 0 else events
            for ev in tail:
                scanned += 1
                if not _event_visible_to_scope(ev, scoped, visible_set):
                    continue
                ts = _parse_iso(str(ev.get("timestamp") or ""))
                if ts is not None and ts < cutoff:
                    continue
                matched += 1
                by_type[str(ev.get("event_type") or "unknown")] += 1
                by_source[str(ev.get("source") or "unknown")] += 1
    except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
        warnings.append(f"history: {exc}")

    return {
        "scanned_events": scanned,
        "window_events": matched,
        "by_type": dict(by_type.most_common(10)),
        "by_source": dict(by_source.most_common(10)),
    }


def _collect_insights(
    context_root: Path,
    scoped: ResolvedScope,
    scopes: tuple[str, ...],
    project_path: Path | None,
    *,
    config: AFSConfig,
    limit: int,
    warnings: list[str],
    suggestions: list[StewardshipSuggestion],
) -> dict[str, Any]:
    if scoped.layout_version < LAYOUT_VERSION:
        return {"pending_count": 0, "items": []}

    pending: list[dict[str, Any]] = []
    for sid in scopes:
        try:
            insights_dir = default_artifact_root(
                context_root,
                scope_id=sid,
                collection="insights",
                config=config,
            )
            if not insights_dir.is_dir():
                continue
            store = InsightStore(
                context_root,
                scope_id=sid,
                requester_path=project_path,
                config=config,
            )
            records = store.list(status="pending", limit=limit)
            for rec in records:
                meta = rec.artifact.metadata
                pending.append(
                    {
                        "insight_id": meta.artifact_id,
                        "title": meta.title,
                        "scope_id": sid,
                        "created_at": meta.created_at,
                    }
                )
        except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
            warnings.append(f"insights[{sid}]: {exc}")
            continue

    if pending:
        suggestions.append(
            StewardshipSuggestion(
                category="insights",
                severity="info",
                summary=f"{len(pending)} pending insight candidate(s) ready for human review.",
                suggested_command="afs insights list --status pending",
            )
        )

    return {"pending_count": len(pending), "items": pending[:limit]}


def build_activity_digest(
    request: DigestRequest,
    *,
    config: AFSConfig | None = None,
) -> ActivityDigest:
    """Build a read-only AFS activity digest without mutating `.context/`."""
    if request.days < 1:
        raise ValueError("days must be >= 1")
    if request.limit < 1:
        raise ValueError("limit must be >= 1")

    cfg = config or load_config_model()
    context_root = request.context_root.expanduser().resolve()
    scoped = resolve_scope(
        context_root,
        requester_path=request.project_path,
        common=request.common,
    )
    scopes = visible_scope_ids(scoped)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=request.days)

    warnings: list[str] = []
    suggestions: list[StewardshipSuggestion] = []

    scratchpad = _collect_scratchpad(
        context_root,
        scoped,
        scopes,
        config=cfg,
        cutoff=cutoff,
        now=now,
        limit=request.limit,
        warnings=warnings,
        suggestions=suggestions,
    )
    notes = _collect_notes(
        context_root,
        scopes,
        config=cfg,
        cutoff=cutoff,
        limit=request.limit,
        warnings=warnings,
    )
    handoffs = _collect_handoffs(
        context_root,
        scopes,
        config=cfg,
        limit=request.limit,
        warnings=warnings,
        suggestions=suggestions,
    )
    jobs = _collect_jobs(
        context_root,
        scoped,
        now=now,
        limit=request.limit,
        warnings=warnings,
        suggestions=suggestions,
    )
    memory = _collect_memory(
        context_root,
        config=cfg,
        warnings=warnings,
        suggestions=suggestions,
    )
    history = _collect_history(
        context_root,
        scoped,
        scopes,
        config=cfg,
        cutoff=cutoff,
        max_scan=request.max_history_scan,
        warnings=warnings,
    )
    insights_data = _collect_insights(
        context_root,
        scoped,
        scopes,
        request.project_path,
        config=cfg,
        limit=request.limit,
        warnings=warnings,
        suggestions=suggestions,
    )

    return ActivityDigest(
        schema_version=DIGEST_SCHEMA_VERSION,
        generated_at=now.isoformat(),
        window_days=request.days,
        context_path=str(context_root),
        layout_version=scoped.layout_version,
        scope_id=scoped.scope_id,
        visible_scopes=scopes,
        read_only=True,
        scratchpad=scratchpad,
        notes=notes,
        handoffs=handoffs,
        jobs=jobs,
        memory=memory,
        history=history,
        insights=insights_data,
        stewardship=tuple(suggestions),
        warnings=tuple(warnings),
    )


def summarize_digest_via_endpoint(
    digest: ActivityDigest,
    *,
    endpoint_url: str,
    model: str = "robin-fast",
    strategy: str | None = None,
    token_env: str = "MAGI_TOKEN_JUSTIN",
    timeout_seconds: float = 45.0,
) -> str:
    """Optionally ask a local OpenAI-compatible router (e.g., MAGI) for a brief narrative.

    Strictly opt-in; never invoked unless the operator supplies `--summarize-url`.
    Sends only the bounded structured digest JSON (no raw secret files).
    """
    if not endpoint_url.startswith(("http://", "https://")):
        raise ValueError("summarize endpoint must be an http(s) URL")

    compact = json.dumps(digest.to_dict(), indent=2)[:12000]
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Summarize this read-only AFS activity digest concisely in 3 short sections: "
                    "1) Active Pulse, 2) Needs Attention, 3) Suggested Memory/Hygiene Updates. "
                    "Stick strictly to supplied facts and never invent files or tasks."
                ),
            },
            {"role": "user", "content": compact},
        ],
        "max_tokens": 500,
        "temperature": 0.2,
        "stream": False,
    }
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if strategy:
        headers["X-MAGI-Strategy"] = strategy
    token = os.environ.get(token_env, "").strip() if token_env else ""
    if token:
        headers["Authorization"] = f"Bearer {token}"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            raw = resp.read(2 * 1024 * 1024)
            body = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"digest summarize call failed: {exc}") from exc

    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("digest summarize endpoint returned no choices")
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = str(msg.get("content") or "").strip() if isinstance(msg, dict) else ""
    if not content:
        raise RuntimeError("digest summarize endpoint returned empty content")
    return content


def render_digest_text(digest: ActivityDigest, *, short: bool = False) -> str:
    """Render a clean human-readable terminal summary."""
    lines = [
        f"AFS Activity Digest (v{digest.layout_version}, scope={digest.scope_id}, window={digest.window_days}d)",
        f"Context: {digest.context_path}",
        (
            f"Summary: drafts={digest.scratchpad.get('active_drafts_count', 0)} "
            f"(stale={digest.scratchpad.get('stale_drafts_count', 0)}), "
            f"notes={digest.notes.get('recent_count', 0)} recent/{digest.notes.get('total_listed', 0)}, "
            f"open_handoffs={digest.handoffs.get('open_streams_count', 0)}, "
            f"history_events={digest.history.get('window_events', 0)}, "
            f"pending_insights={digest.insights.get('pending_count', 0)}"
        ),
    ]
    if short:
        if digest.stewardship:
            lines.append("Attention:")
            for item in digest.stewardship:
                lines.append(f"  - [{item.severity}] {item.summary} ({item.suggested_command})")
        return "\n".join(lines)

    if digest.narrative:
        lines.append("")
        lines.append("Narrative Brief:")
        lines.append(digest.narrative)

    if digest.stewardship:
        lines.append("")
        lines.append("Stewardship & Memory Proposals:")
        for item in digest.stewardship:
            lines.append(f"  - [{item.severity.upper()}] {item.category}: {item.summary}")
            lines.append(f"    next: {item.suggested_command}")

    open_streams = digest.handoffs.get("open_streams") or []
    if open_streams:
        lines.append("")
        lines.append("Open Handoffs:")
        for stream in open_streams[:5]:
            lines.append(
                f"  - {stream['stream_id']} ({stream['revisions']} rev): {stream['title']}"
            )

    attention_jobs = digest.jobs.get("attention") or []
    if attention_jobs:
        lines.append("")
        lines.append("Jobs Needing Attention:")
        for job in attention_jobs[:5]:
            lines.append(f"  - [{job['status']}] {job['id']}: {job['title']}")

    if digest.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warn in digest.warnings:
            lines.append(f"  - {warn}")

    return "\n".join(lines)


def render_digest_markdown(digest: ActivityDigest) -> str:
    """Render a clean Markdown Daily Brief for Relay or human review."""
    lines = [
        "# AFS Activity Digest",
        "",
        f"- **Generated:** `{digest.generated_at}`",
        f"- **Scope:** `{digest.scope_id}` (layout v{digest.layout_version}, last {digest.window_days}d)",
        f"- **Context:** `{digest.context_path}`",
        "",
        "## Pulse",
        "",
        f"- Active scratchpad drafts: **{digest.scratchpad.get('active_drafts_count', 0)}** "
        f"(stale: {digest.scratchpad.get('stale_drafts_count', 0)})",
        f"- Durable notes: **{digest.notes.get('recent_count', 0)}** recent / "
        f"{digest.notes.get('total_listed', 0)} listed",
        f"- Open handoff streams: **{digest.handoffs.get('open_streams_count', 0)}** "
        f"(unacknowledged: {digest.handoffs.get('unacknowledged_packets_count', 0)})",
        f"- Attributed history events: **{digest.history.get('window_events', 0)}**",
        f"- Pending insights: **{digest.insights.get('pending_count', 0)}**",
    ]
    if digest.narrative:
        lines.extend(["", "## Summary", "", digest.narrative])

    lines.extend(["", "## Stewardship & Memory Proposals", ""])
    if digest.stewardship:
        for item in digest.stewardship:
            lines.append(
                f"- **[{item.severity.upper()}] {item.category}:** {item.summary} "
                f"(`{item.suggested_command}`)"
            )
    else:
        lines.append("- No stewardship actions needed.")

    if digest.warnings:
        lines.extend(["", "## Warnings", ""])
        for warn in digest.warnings:
            lines.append(f"- {warn}")

    return "\n".join(lines) + "\n"
