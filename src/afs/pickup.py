"""Read-only AFS native task and handoff pickup aggregator.

Surfaces three local sources into one calm JSON/text snapshot without mutating
any files, creating directories, claiming lanes, or executing queue items:
1. Private AFS Pickup inbox (`~/Library/Application Support/AFS Pickup/inbox/latest.md`)
   treated strictly as read-only data (`authority = "data_only"`).
2. Native AFS open handoff streams (`.context/.../handoffs`).
3. Native open tasks (`folio/tasks/active.md` and active AFS agent jobs).
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from .agent_jobs import AgentJobQueue
from .artifacts import default_artifact_root
from .config import load_config_model
from .context_layout import LAYOUT_VERSION, LayoutStateError
from .handoff import HandoffStore, HandoffStream
from .scopes import resolve_scope, visible_scope_ids

SCHEMA_VERSION = "1.0"
DEFAULT_PICKUP_INBOX = Path.home() / "Library" / "Application Support" / "AFS Pickup" / "inbox" / "latest.md"
DEFAULT_TASKS_FILE = Path.home() / "src" / "folio" / "tasks" / "active.md"

_LINK_TEXT_RE = re.compile(r"\[`?([^`\]]+)`?\]\([^)]+\)")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_MD_OPEN_TASK_RE = re.compile(r"^\s*[-*+]\s+\[([ ~])\]\s+(.+?)\s*$")


@dataclass(frozen=True)
class PickupQueueRequest:
    request_id: str
    repo: str
    kind: str
    status: str
    base_sha: str
    owner: str
    summary: str


@dataclass(frozen=True)
class PickupHandoffItem:
    stream_id: str
    title: str
    scope_id: str
    revisions: int
    updated_at: str
    unacked: bool = False


@dataclass(frozen=True)
class PickupTaskItem:
    title: str
    section: str
    source: str
    state: str = "OPEN"


@dataclass
class PickupSnapshot:
    schema_version: str = SCHEMA_VERSION
    generated_at: str = ""
    read_only: bool = True
    authority: str = "data_only"
    inbox_path: str = ""
    inbox_present: bool = False
    fetched_commit: str = ""
    inbox_state: str = ""
    inbox_age_seconds: int | None = None
    queue_requests: list[PickupQueueRequest] = field(default_factory=list)
    open_handoffs: list[PickupHandoffItem] = field(default_factory=list)
    open_tasks: list[PickupTaskItem] = field(default_factory=list)
    active_jobs: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "read_only": self.read_only,
            "authority": self.authority,
            "inbox_path": self.inbox_path,
            "inbox_present": self.inbox_present,
            "fetched_commit": self.fetched_commit,
            "inbox_state": self.inbox_state,
            "inbox_age_seconds": self.inbox_age_seconds,
            "queue_requests": [asdict(r) for r in self.queue_requests],
            "open_handoffs": [asdict(h) for h in self.open_handoffs],
            "open_tasks": [asdict(t) for t in self.open_tasks],
            "active_jobs": list(self.active_jobs),
            "counts": {
                "queue_requests": len(self.queue_requests),
                "open_handoffs": len(self.open_handoffs),
                "open_tasks": len(self.open_tasks),
                "active_jobs": len(self.active_jobs),
            },
            "warnings": list(self.warnings),
        }


def _clean_cell(raw: str) -> str:
    text = raw.strip()
    m = _LINK_TEXT_RE.search(text)
    if m:
        text = m.group(1).strip()
    m2 = _CODE_SPAN_RE.fullmatch(text)
    if m2:
        text = m2.group(1).strip()
    return text.strip("`").strip()


def _split_markdown_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped `|` delimiters, unescaping `\\|`."""
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        bs = 0
        idx = len(text) - 2
        while idx >= 0 and text[idx] == "\\":
            bs += 1
            idx -= 1
        if bs % 2 == 0:
            text = text[:-1]
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ("|", "\\"):
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_pickup_inbox(inbox_path: Path) -> tuple[str, str, int | None, list[PickupQueueRequest]]:
    """Parse `latest.md` strictly as read-only data."""
    st = inbox_path.stat()
    age_seconds = max(0, int(time.time() - st.st_mtime))
    text = inbox_path.read_text(encoding="utf-8", errors="replace")

    fetched_commit = ""
    inbox_state = ""
    requests: list[PickupQueueRequest] = []
    in_live_requests = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not fetched_commit and line.startswith("Fetched commit:"):
            fetched_commit = line.split(":", 1)[1].strip()
            continue
        if not inbox_state and line.startswith("State:"):
            inbox_state = line.split(":", 1)[1].strip()
            continue

        if line.startswith("## "):
            heading = line[3:].strip().lower()
            in_live_requests = heading == "live requests"
            continue
        if line.startswith("====="):
            in_live_requests = False
            continue

        if in_live_requests and line.startswith("|") and line.endswith("|"):
            cells = _split_markdown_row(line)
            if len(cells) < 7:
                continue
            first_low = cells[0].lower()
            if first_low.startswith("request") or set(cells[0].replace(" ", "")) <= {"-", ":"}:
                continue
            req = PickupQueueRequest(
                request_id=_clean_cell(cells[0]),
                repo=_clean_cell(cells[1]),
                kind=_clean_cell(cells[2]),
                status=_clean_cell(cells[3]),
                base_sha=_clean_cell(cells[4]),
                owner=_clean_cell(cells[5]),
                summary=_clean_cell(cells[6]),
            )
            if req.request_id and req.repo and req.base_sha and req.owner:
                requests.append(req)

    return fetched_commit, inbox_state, age_seconds, requests


def _collect_open_tasks(tasks_file: Path, *, limit: int = 25) -> list[PickupTaskItem]:
    if not tasks_file.is_file():
        return []
    section = "Active"
    items: list[PickupTaskItem] = []
    for raw in tasks_file.read_text(encoding="utf-8", errors="replace").splitlines():
        h = _MD_HEADING_RE.match(raw)
        if h:
            section = h.group(1).strip()
            continue
        m = _MD_OPEN_TASK_RE.match(raw)
        if m:
            mark, title = m.group(1), m.group(2).strip()
            if not title:
                continue
            items.append(
                PickupTaskItem(
                    title=title,
                    section=section,
                    source=str(tasks_file),
                    state="ACTIVE" if mark == "~" else "OPEN",
                )
            )
            if len(items) >= limit:
                break
    return items


def build_pickup_snapshot(
    *,
    context_root: Path | None = None,
    inbox_path: Path | None = None,
    tasks_file: Path | None = None,
    scope_id: str | None = None,
    project_path: Path | None = None,
    common: bool = False,
    limit: int = 20,
) -> PickupSnapshot:
    """Build a read-only snapshot of pickup queue, AFS handoffs, tasks, and active jobs."""
    ctx = (context_root or (Path.home() / ".context")).expanduser()
    inbox = (inbox_path or DEFAULT_PICKUP_INBOX).expanduser()
    tfile = (tasks_file or DEFAULT_TASKS_FILE).expanduser()

    snap = PickupSnapshot(
        generated_at=datetime.now(timezone.utc).isoformat(),
        inbox_path=str(inbox),
    )

    # 1. Private AFS Pickup inbox (read-only data)
    if inbox.is_file():
        snap.inbox_present = True
        try:
            commit, state, age, reqs = parse_pickup_inbox(inbox)
            snap.fetched_commit = commit
            snap.inbox_state = state
            snap.inbox_age_seconds = age
            snap.queue_requests = reqs[:limit]
        except OSError as exc:
            snap.warnings.append(f"pickup_inbox: {exc}")

    # 2. Native AFS handoffs (strictly skip if directory absent to stay read-only)
    scoped_v2_project_only = False
    if ctx.is_dir():
        try:
            config = load_config_model()
        except (OSError, ValueError, RuntimeError):
            config = None
        if config is not None:
            target_scopes: tuple[str, ...]
            if scope_id is not None and scope_id.strip():
                target_scopes = (scope_id.strip(),)
            elif project_path is not None:
                try:
                    scoped = resolve_scope(
                        ctx.resolve(),
                        requester_path=project_path.expanduser(),
                        common=common,
                    )
                    target_scopes = visible_scope_ids(scoped)
                    scoped_v2_project_only = (
                        scoped.layout_version == LAYOUT_VERSION
                        and scoped.scope_id != "common"
                    )
                except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
                    snap.warnings.append(f"scope: {exc}")
                    target_scopes = ()
            else:
                target_scopes = ("common",)

            seen_streams: set[tuple[str, str]] = set()
            for sid in target_scopes:
                if len(snap.open_handoffs) >= limit:
                    break
                try:
                    handoff_dir = default_artifact_root(
                        ctx,
                        scope_id=sid,
                        collection="handoffs",
                        config=config,
                    )
                    if not handoff_dir.is_dir():
                        continue
                    store = HandoffStore(ctx, scope_id=sid, config=config)
                    streams = cast(list[HandoffStream], store.list_streams(limit=limit))
                    packets = store.list(limit=limit)
                    unacked_streams = {
                        p.stream_id for p in packets if not p.closed and not p.acknowledged_by
                    }
                    for stream in streams:
                        if stream.closed:
                            continue
                        key = (stream.scope_id, stream.stream_id)
                        if key in seen_streams:
                            continue
                        seen_streams.add(key)
                        snap.open_handoffs.append(
                            PickupHandoffItem(
                                stream_id=stream.stream_id,
                                title=stream.title,
                                scope_id=stream.scope_id,
                                revisions=stream.revision_count,
                                updated_at=stream.updated_at,
                                unacked=stream.stream_id in unacked_streams,
                            )
                        )
                        if len(snap.open_handoffs) >= limit:
                            break
                except (OSError, ValueError, LayoutStateError, PermissionError) as exc:
                    snap.warnings.append(f"handoffs[{sid}]: {exc}")

        # 3. Native AFS active agent jobs (only if jobs directory already exists; strictly read-only)
        jobs_dir = ctx / "items" / "agent_jobs"
        if jobs_dir.is_dir() and not scoped_v2_project_only:
            try:
                queue = AgentJobQueue(ctx)
                for status_name in ("queue", "running", "failed"):
                    for job in queue.list(status=status_name, read_only=True)[:limit]:
                        snap.active_jobs.append(
                            {
                                "id": job.id,
                                "title": job.title,
                                "state": getattr(job, "status", status_name),
                                "updated_at": getattr(job, "updated_at", ""),
                            }
                        )
            except (OSError, ValueError, RuntimeError) as exc:
                snap.warnings.append(f"agent_jobs: {exc}")

    # 4. Native markdown tasks
    try:
        snap.open_tasks = _collect_open_tasks(tfile, limit=limit)
    except OSError as exc:
        snap.warnings.append(f"tasks: {exc}")

    return snap


def render_pickup_text(snapshot: PickupSnapshot) -> str:
    lines = [
        f"AFS Pickup Snapshot (read-only · authority={snapshot.authority})",
    ]
    if snapshot.inbox_present:
        sha = snapshot.fetched_commit[:10] if snapshot.fetched_commit else "unknown"
        age_min = (snapshot.inbox_age_seconds // 60) if snapshot.inbox_age_seconds is not None else None
        age_str = f" · {age_min}m ago" if age_min is not None else ""
        lines.append(f"Inbox: {snapshot.inbox_state or 'FETCHED ONLY'} · commit {sha}{age_str}")
        if snapshot.queue_requests:
            lines.append(f"Live Requests ({len(snapshot.queue_requests)}):")
            for r in snapshot.queue_requests:
                lines.append(f"  - [{r.status}] {r.request_id} ({r.repo} @ {r.base_sha}) · owner={r.owner}: {r.summary}")
    else:
        lines.append(f"Inbox: not present ({snapshot.inbox_path})")

    lines.append(f"Open AFS Handoffs: {len(snapshot.open_handoffs)}")
    for h in snapshot.open_handoffs[:10]:
        tag = " [unacked]" if h.unacked else ""
        lines.append(f"  - {h.stream_id}: {h.title}{tag}")

    lines.append(f"Open Tasks: {len(snapshot.open_tasks)}")
    for t in snapshot.open_tasks[:10]:
        lines.append(f"  - [{t.section}] {t.title}")

    if snapshot.active_jobs:
        lines.append(f"Active/Failed Jobs: {len(snapshot.active_jobs)}")
        for j in snapshot.active_jobs[:10]:
            lines.append(f"  - [{j['state']}] {j['title']} ({j['id']})")
    return "\n".join(lines)
