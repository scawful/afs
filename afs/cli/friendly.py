"""Plain-language entry points over stable AFS APIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..context_layout import LAYOUT_VERSION, detect_layout_version
from ..hivemind import message_summary, normalize_agent_name
from ..message_doorbell import (
    HOOK_HOSTS,
    add_hook_arguments,
    ring_recipients,
    run_hook,
)
from ..messages import MessageBus
from ..project_registry import (
    COMMON_SCOPE_ID,
    ProjectRecord,
    ProjectRegistry,
)
from ..runtime_paths import default_workspace_root
from ._utils import load_manager, resolve_context_paths


def _add_context_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Config path.")
    parser.add_argument("--path", help="Project or working path.")
    parser.add_argument("--context-root", help="Context root override.")
    parser.add_argument("--context-dir", help="Context directory name.")


def _manager_context(args: argparse.Namespace):
    config = Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    manager = load_manager(config)
    project, context, _override, _directory = resolve_context_paths(args, manager)
    return manager, project, context


def _scope_for(
    context: Path,
    project: Path,
) -> tuple[str, ProjectRecord | None]:
    if detect_layout_version(context) != LAYOUT_VERSION:
        return COMMON_SCOPE_ID, None
    record = ProjectRegistry(context).resolve(project)
    if record is None:
        raise PermissionError(f"project is not registered in central context: {project}")
    return record.scope_id, record


def start_command(args: argparse.Namespace) -> int:
    """Build the normal session-start packet without exposing nested jargon."""
    from .core import session_bootstrap_command

    return session_bootstrap_command(args)


def _search_sources(
    context: Path,
    project: Path,
    *,
    semantic: bool,
    all_projects: bool,
    previously_consented_scopes: frozenset[str] = frozenset(),
    never_index: tuple[str, ...] = (),
    never_embed: tuple[str, ...] = (),
) -> tuple[list[Any], str, str]:
    """Compatibility wrapper for callers that imported the former CLI helper."""

    from ..search_service import build_scoped_sources

    scoped = build_scoped_sources(
        context,
        project,
        semantic=semantic,
        all_projects=all_projects,
        previously_consented_scopes=previously_consented_scopes,
        never_index=never_index,
        never_embed=never_embed,
    )
    return list(scoped.sources), scoped.scope_id, scoped.project_id


def search_command(args: argparse.Namespace) -> int:
    """Run local-first scoped retrieval with explicit semantic opt-in."""
    from ..search_service import ScopedSearchRequest, search_scoped

    manager, project, context = _manager_context(args)
    local_qwen = bool(getattr(args, "local_qwen", False))
    if local_qwen and (args.provider or args.model):
        raise ValueError("--local-qwen cannot be combined with --provider or --model")
    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=project,
            query=args.query,
            mode=args.mode,
            limit=args.limit,
            rebuild=bool(args.rebuild),
            semantic=bool(args.semantic),
            embedding_provider=args.provider or "gemini",
            local_qwen=local_qwen,
            embedding_model=args.model,
            all_projects=bool(args.all_projects),
        ),
        config=manager.config,
    )
    response = result.response
    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    mode = payload["mode"]
    print(
        f"search: {len(response.results)} result(s)  mode={mode}  "
        f"semantic={response.semantic_status}"
    )
    for hit in response.results:
        location = f"{hit.source_path}:{hit.line_start}"
        print(f"{hit.score:.6f}  [{hit.scope_id}]  {location}")
        if hit.text_preview:
            print(f"  {hit.text_preview.replace(chr(10), ' ')[:240]}")
    return 0


def projects_current_command(args: argparse.Namespace) -> int:
    try:
        manager, project, context = _manager_context(args)
    except FileNotFoundError:
        # This orientation command must still explain how to register a
        # checkout that has not yet been granted a project scope. Other
        # commands intentionally keep the stricter resolver boundary.
        config = Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
        manager = load_manager(config)
        project = (
            Path(args.path).expanduser().resolve()
            if getattr(args, "path", None)
            else Path.cwd().resolve()
        )
        context = manager.config.general.context_root.expanduser().resolve()
        if detect_layout_version(context) != LAYOUT_VERSION:
            raise
    layout_version = detect_layout_version(context)
    record = ProjectRegistry(context).resolve(project) if layout_version == LAYOUT_VERSION else None
    scope_id = record.scope_id if record is not None else COMMON_SCOPE_ID
    payload: dict[str, Any] = {
        "context_root": str(context),
        "layout_version": layout_version,
        "project_path": str(project),
        "registered": record is not None,
        "scope_id": scope_id,
        "project": record.to_dict() if record else None,
        "next_step": (
            None
            if record is not None or layout_version != LAYOUT_VERSION
            else f"afs projects register {project}"
        ),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"context_root: {payload['context_root']}")
        print(f"layout_version: {payload['layout_version']}")
        print(f"project_path: {payload['project_path']}")
        print(f"scope_id: {payload['scope_id']}")
        print(f"registered: {str(payload['registered']).lower()}")
        if payload["next_step"]:
            print(f"next_step: {payload['next_step']}")
    return 0


def _registry_from_args(args: argparse.Namespace) -> ProjectRegistry:
    config = Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    manager = load_manager(config)
    root = (
        Path(args.context_root).expanduser().resolve()
        if getattr(args, "context_root", None)
        else manager.config.general.context_root.expanduser().resolve()
    )
    return ProjectRegistry(root)


def projects_list_command(args: argparse.Namespace) -> int:
    registry = _registry_from_args(args)
    records = registry.all_records()
    payload = [record.to_dict() for record in records]
    if args.json:
        print(json.dumps(payload, indent=2))
    elif not records:
        print("no registered projects")
    else:
        for record in records:
            print(f"{record.project_id}\t{record.name}\t{record.path}")
    return 0


def projects_register_command(args: argparse.Namespace) -> int:
    registry = _registry_from_args(args)
    project = Path(args.project_path).expanduser().resolve()
    record = registry.register(project, name=args.name)
    if args.json:
        print(json.dumps(record.to_dict(), indent=2))
    else:
        print(f"registered: {record.project_id}")
        print(f"scope_id: {record.scope_id}")
        print(f"path: {record.path}")
    return 0


def projects_import_command(args: argparse.Namespace) -> int:
    from ..workspace_sync import load_workspace_entries

    registry = _registry_from_args(args)
    workspace_root = Path(args.workspace_root).expanduser().resolve()
    entries = load_workspace_entries(
        workspace_root,
        include_sections=False,
        include_items=True,
        include_local=not args.no_local,
    )
    existing_paths = {
        str(root.resolve()) for record in registry.all_records() for root in record.roots()
    }
    candidates = [
        entry for entry in entries if str(entry.path.expanduser().resolve()) not in existing_paths
    ]
    registered: list[dict[str, Any]] = []
    if args.apply:
        for entry in candidates:
            record = registry.register(entry.path, name=entry.path.name)
            registered.append(record.to_dict())
    payload = {
        "workspace_root": str(workspace_root),
        "applied": bool(args.apply),
        "candidate_count": len(candidates),
        "candidates": [str(entry.path.expanduser().resolve()) for entry in candidates],
        "registered": registered,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"mode: {'applied' if args.apply else 'dry-run'}")
        print(f"candidate_count: {len(candidates)}")
        for entry in candidates:
            print(f"  - {entry.path.expanduser().resolve()}")
        if candidates and not args.apply:
            print("run again with --apply to register these project paths")
    return 0


def _artifact_context(
    args: argparse.Namespace,
) -> tuple[Any, Path, Path, str, str]:
    common = bool(getattr(args, "common", False))
    try:
        manager, project, context = _manager_context(args)
    except FileNotFoundError:
        if not common:
            raise
        config_path = (
            Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
        )
        manager = load_manager(config_path)
        project = (
            Path(args.path).expanduser().resolve()
            if getattr(args, "path", None)
            else Path.cwd().resolve()
        )
        context = manager.config.general.context_root.expanduser().resolve()
        if detect_layout_version(context) != LAYOUT_VERSION:
            raise
    if common:
        scope_id = COMMON_SCOPE_ID
        record = None
    else:
        scope_id, record = _scope_for(context, project)
    project_id = record.project_id if record is not None else ""
    return manager, project, context, scope_id, project_id


def _artifact_body(args: argparse.Namespace) -> str:
    body = getattr(args, "body", None)
    body_file = getattr(args, "body_file", None)
    if body is not None and body_file:
        raise ValueError("provide only one of --body or --body-file")
    if body_file:
        return Path(body_file).expanduser().read_text(encoding="utf-8")
    if body is not None:
        return str(body)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise ValueError("note body is required; use --body, --body-file, or stdin")


def _render_artifact(artifact: Any, *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(artifact.to_dict(), indent=2))
        return
    print(f"id: {artifact.metadata.artifact_id}")
    print(f"title: {artifact.metadata.title}")
    print(f"scope_id: {artifact.metadata.scope_id}")
    print(f"path: {artifact.path}")
    print()
    sys.stdout.write(artifact.body)


def notes_create_command(args: argparse.Namespace) -> int:
    from ..artifacts import NoteStore

    manager, _project, context, scope_id, project_id = _artifact_context(args)
    note = NoteStore(context, scope_id=scope_id, config=manager.config).create(
        title=args.title,
        body=_artifact_body(args),
        project_id=project_id,
        task_id=args.task_id or "",
        agent_name=args.agent_name or "",
        author_kind=args.author_kind,
        sensitivity=args.sensitivity,
    )
    _render_artifact(note, json_output=args.json)
    return 0


def notes_list_command(args: argparse.Namespace) -> int:
    from ..artifacts import NoteStore

    manager, _project, context, scope_id, _project_id = _artifact_context(args)
    notes = NoteStore(context, scope_id=scope_id, config=manager.config).list(limit=args.limit)
    if args.json:
        print(json.dumps([note.to_dict() for note in notes], indent=2))
    elif not notes:
        print("no notes")
    else:
        for note in notes:
            print(
                f"{note.metadata.created_at[:19]}  {note.metadata.artifact_id}  "
                f"{note.metadata.title}"
            )
    return 0


def notes_read_command(args: argparse.Namespace) -> int:
    from ..artifacts import NoteStore

    manager, _project, context, scope_id, _project_id = _artifact_context(args)
    note = NoteStore(context, scope_id=scope_id, config=manager.config).read(args.identifier)
    if note is None:
        print(f"note not found: {args.identifier}")
        return 1
    _render_artifact(note, json_output=args.json)
    return 0


def notes_draft_command(args: argparse.Namespace) -> int:
    from ..scratchpad import ScratchpadStore

    manager, _project, context, scope_id, project_id = _artifact_context(args)
    draft = ScratchpadStore(context, scope_id=scope_id, config=manager.config).create(
        title=args.title,
        body=_artifact_body(args),
        project_id=project_id,
        task_id=args.task_id or "",
        agent_name=args.agent_name or "",
        author_kind=args.author_kind,
        sensitivity=args.sensitivity,
    )
    _render_artifact(draft, json_output=args.json)
    return 0


def notes_drafts_command(args: argparse.Namespace) -> int:
    from ..scratchpad import ScratchpadStore

    manager, _project, context, scope_id, _project_id = _artifact_context(args)
    drafts = ScratchpadStore(context, scope_id=scope_id, config=manager.config).list(
        archived=args.archived,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps([draft.to_dict() for draft in drafts], indent=2))
    elif not drafts:
        print("no archived drafts" if args.archived else "no drafts")
    else:
        for draft in drafts:
            print(
                f"{draft.metadata.created_at[:19]}  {draft.metadata.artifact_id}  "
                f"{draft.metadata.title}"
            )
    return 0


def notes_promote_command(args: argparse.Namespace) -> int:
    from ..scratchpad import ScratchpadStore

    manager, _project, context, scope_id, _project_id = _artifact_context(args)
    note = ScratchpadStore(context, scope_id=scope_id, config=manager.config).promote(
        args.identifier
    )
    _render_artifact(note, json_output=args.json)
    return 0


def notes_archive_command(args: argparse.Namespace) -> int:
    from ..scratchpad import ScratchpadStore

    manager, _project, context, scope_id, _project_id = _artifact_context(args)
    draft = ScratchpadStore(context, scope_id=scope_id, config=manager.config).archive(
        args.identifier
    )
    _render_artifact(draft, json_output=args.json)
    return 0


def _handoff_items(values: list[str] | None) -> list[str]:
    items: list[str] = []
    for value in values or []:
        items.extend(part.strip() for part in value.split(";") if part.strip())
    return items


def _handoff_store(args: argparse.Namespace):
    from ..handoff import HandoffStore

    manager, _project, context, scope_id, project_id = _artifact_context(args)
    store = HandoffStore(context, scope_id=scope_id, config=manager.config)
    return store, project_id


def _create_handoff_revision(
    args: argparse.Namespace,
    *,
    stream_id: str | None = None,
    supersedes: str | None = None,
) -> Any:
    store, project_id = _handoff_store(args)
    return store.create_revision(
        title=args.title,
        agent_name=args.agent_name,
        stream_id=stream_id,
        supersedes=supersedes,
        accomplished=_handoff_items(args.accomplished),
        blocked=_handoff_items(args.blocked),
        next_steps=_handoff_items(args.next_steps),
        target_agent=args.target_agent,
        priority=args.priority,
        project_id=project_id,
    )


def handoff_create_command(args: argparse.Namespace) -> int:
    packet = _create_handoff_revision(args)
    if args.json:
        print(json.dumps(packet.to_dict(), indent=2))
    else:
        print(f"handoff created: {packet.revision_id}")
        print(f"thread: {packet.stream_id}")
        print(f"path: {packet.artifact_path}")
    return 0


def handoff_revise_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    parent = store.read(session_id=args.revision_id)
    if parent is None:
        print(f"handoff revision not found: {args.revision_id}")
        return 1
    packet = _create_handoff_revision(
        args,
        stream_id=parent.stream_id,
        supersedes=parent.revision_id,
    )
    if args.json:
        print(json.dumps(packet.to_dict(), indent=2))
    else:
        print(f"handoff revised: {packet.revision_id}")
        print(f"thread: {packet.stream_id}")
        print(f"supersedes: {parent.revision_id}")
    return 0


def handoff_list_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    packets = store.list(limit=args.limit, stream_id=args.thread)
    if args.json:
        print(json.dumps([packet.to_dict() for packet in packets], indent=2))
    elif not packets:
        print("no handoffs")
    else:
        for packet in packets:
            state = "closed" if packet.closed else "open"
            print(f"{packet.timestamp[:19]}  {packet.revision_id}  {packet.title}  [{state}]")
    return 0


def handoff_read_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    packet = (
        store.read(stream_id=args.identifier)
        if args.thread
        else store.read(session_id=args.identifier)
    )
    if packet is None:
        print(f"handoff not found: {args.identifier}")
        return 1
    if args.json:
        print(json.dumps(packet.to_dict(), indent=2))
    else:
        print(f"revision: {packet.revision_id}")
        print(f"thread: {packet.stream_id}")
        print(f"title: {packet.title}")
        print(f"agent: {packet.agent_name}")
        print(f"status: {'closed' if packet.closed else 'open'}")
        for label, values in (
            ("accomplished", packet.accomplished),
            ("blocked", packet.blocked),
            ("next", packet.next_steps),
        ):
            if values:
                print(f"{label}:")
                for value in values:
                    print(f"  - {value}")
    return 0


def handoff_threads_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    threads = store.list_streams(limit=args.limit)
    if args.json:
        print(json.dumps([thread.to_dict() for thread in threads], indent=2))
    elif not threads:
        print("no handoff threads")
    else:
        for thread in threads:
            state = "closed" if thread.closed else "open"
            print(
                f"{thread.updated_at[:19]}  {thread.stream_id}  "
                f"{thread.title}  {thread.revision_count} revision(s)  [{state}]"
            )
    return 0


def handoff_ack_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    if not store.acknowledge(args.revision_id, args.by):
        print(f"handoff revision not found: {args.revision_id}")
        return 1
    print(f"acknowledged: {args.revision_id}")
    return 0


def handoff_prompt_command(args: argparse.Namespace) -> int:
    from ..handoff_prompt import render_folder_prompt, render_revision_prompt

    harness = normalize_agent_name(args.harness)
    project = Path(args.path).expanduser().resolve() if args.path else None
    if args.folder:
        text = render_folder_prompt(Path(args.folder), harness=harness, project_path=project)
    elif args.identifier:
        store, _project_id = _handoff_store(args)
        packet = (
            store.read(stream_id=args.identifier)
            if args.thread
            else store.read(session_id=args.identifier)
        )
        if packet is None:
            print(f"handoff not found: {args.identifier}")
            return 1
        latest = store.read(stream_id=packet.stream_id) if packet.stream_id else None
        text = render_revision_prompt(
            packet, harness=harness, latest=latest, project_path=project
        )
    else:
        print("provide a revision ID, a thread ID with --thread, or --folder DIR")
        return 2
    if args.json:
        print(json.dumps({"harness": harness, "prompt": text}, indent=2))
    else:
        print(text, end="")
    return 0


def handoff_supersede_command(args: argparse.Namespace) -> int:
    from ..file_io import FileWriteConflict
    from ..handoff_prompt import supersede_folder

    try:
        marker = supersede_folder(
            Path(args.folder), superseded_by=args.with_, by=args.by, reason=args.reason or ""
        )
    except FileWriteConflict:
        print(f"already superseded: {args.folder}")
        return 1
    if args.json:
        print(json.dumps(marker.to_dict(), indent=2))
    else:
        print(f"superseded: {marker.folder} -> {marker.superseded_by}")
    return 0


def _format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def handoff_folders_command(args: argparse.Namespace) -> int:
    from ..coordination import BOARD_FILE, INBOX_FILE
    from ..handoff_folders import folder_report
    from .coordination import _coordination_file

    root = (
        Path(args.root).expanduser().resolve()
        if args.root
        else _coordination_file(args, "handoffs")
    )
    live_texts = tuple(
        (root.parent / name).read_text(encoding="utf-8", errors="replace")
        for name in (INBOX_FILE, BOARD_FILE)
        if (root.parent / name).is_file()
    )
    report = folder_report(root, older_than_days=args.older_than_days, live_texts=live_texts)
    if args.json:
        report["largest"] = report["largest"][: args.limit]
        report["candidates"] = report["candidates"][: args.limit]
        print(json.dumps(report, indent=2))
        return 0
    print(f"handoff folders: {report['root']} (report only; nothing is moved or deleted)")
    print(
        f"  {report['folder_count']} folders, {_format_bytes(report['total_bytes'])}; "
        f"{report['superseded_count']} marked superseded"
    )
    kinds = ", ".join(
        f"{kind or 'none'} {_format_bytes(size)}"
        for kind, size in list(report["bytes_by_kind"].items())[:5]
    )
    print(f"  by kind: {kinds}")
    print(
        f"  archive candidates (>= {args.older_than_days:g} days idle, not on inbox/board): "
        f"{report['candidate_count']} folders, {_format_bytes(report['candidate_bytes'])}"
    )
    for item in report["candidates"][: args.limit]:
        flag = " superseded" if item["superseded_by"] else ""
        print(
            f"  - {item['name']}  {_format_bytes(item['size_bytes'])}  "
            f"{item['age_days']:g}d idle{flag}"
        )
    return 0


def _git_summary(project: Path) -> dict[str, Any]:
    import subprocess

    try:
        inside = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return {"available": False, "branch": "", "status": [], "diff_stat": ""}
        branch_proc = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        status_proc = subprocess.run(
            ["git", "-C", str(project), "status", "--short"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        diff_proc = subprocess.run(
            ["git", "-C", str(project), "diff", "--stat"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "branch": "", "status": [], "diff_stat": ""}
    status_lines = [line for line in status_proc.stdout.splitlines() if line.strip()][:50]
    return {
        "available": True,
        "branch": branch_proc.stdout.strip(),
        "status": status_lines,
        "diff_stat": diff_proc.stdout.strip(),
    }


def _transcript_tail_summary(path: Path, *, max_lines: int = 20) -> list[dict[str, str]]:
    from collections import deque

    if not path.is_file():
        raise FileNotFoundError(f"transcript not found: {path}")
    tail: deque[str] = deque(maxlen=max_lines)
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                tail.append(stripped)
    entries: list[dict[str, str]] = []
    for raw in tail:
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        role = str(record.get("role") or record.get("type") or "event").strip()
        text = ""
        for key in ("summary", "content", "text", "message"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                text = " ".join(value.split())[:160]
                break
        if text:
            entries.append({"role": role, "summary": text})
    return entries


def handoff_scaffold_command(args: argparse.Namespace) -> int:
    """Generate a structured handoff draft (read-only unless ``--write`` is set)."""
    from datetime import datetime, timezone

    config = Path(args.config).expanduser().resolve() if args.config else None
    manager = load_manager(config)
    project, context, _override, _directory = resolve_context_paths(args, manager)
    title = str(getattr(args, "title", "") or "Session handoff").strip() or "Session handoff"
    generated_at = datetime.now(timezone.utc).isoformat()
    git_info: dict[str, Any] = (
        _git_summary(project)
        if project.is_dir()
        else {"available": False, "branch": "", "status": [], "diff_stat": ""}
    )

    open_tasks: list[dict[str, Any]] = []
    if context.exists():
        from ..scopes import resolve_scope
        from ..tasks import TaskQueue

        scoped = resolve_scope(context, requester_path=project, common=project == context)
        for task in TaskQueue(context, scope_id=scoped.scope_id).list():
            if task.status in {"pending", "claimed", "in_progress"}:
                open_tasks.append(
                    {
                        "id": task.id,
                        "status": task.status,
                        "priority": task.priority,
                        "title": task.title,
                        "assigned_to": task.assigned_to,
                    }
                )
        open_tasks = open_tasks[:15]

    transcript_tail: list[dict[str, str]] = []
    transcript_arg = getattr(args, "from_transcript", None)
    if transcript_arg:
        try:
            transcript_tail = _transcript_tail_summary(
                Path(transcript_arg).expanduser().resolve()
            )
        except OSError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    lines = [
        f"# {title}",
        "",
        f"- Generated: {generated_at}",
        f"- Project: {project}",
    ]
    if git_info["available"]:
        lines.append(f"- Branch: {git_info['branch']}")
    lines.extend(["", "## Goal", "", "_TODO: summarize objective and done criteria._", ""])
    lines.extend(["## Workspace Changes", ""])
    if git_info["available"] and git_info["status"]:
        lines.extend(f"- `{item}`" for item in git_info["status"])
        if git_info["diff_stat"]:
            lines.extend(["", "```text", git_info["diff_stat"], "```"])
    else:
        lines.append("_No uncommitted git changes detected._")
    lines.extend(["", "## Open Tasks", ""])
    if open_tasks:
        for open_task in open_tasks:
            owner = f" ({open_task['assigned_to']})" if open_task["assigned_to"] else ""
            lines.append(
                f"- `{open_task['id']}` [{open_task['status']}] p{open_task['priority']}{owner}: {open_task['title']}"
            )
    else:
        lines.append("_No open tasks._")
    if transcript_tail:
        lines.extend(["", "## Recent Transcript Tail", ""])
        for entry in transcript_tail:
            lines.append(f"- **{entry['role']}**: {entry['summary']}")
    lines.extend(["", "## Verification & Next Steps", "", "- [ ] _TODO_", ""])
    markdown = "\n".join(lines)

    written_path: str | None = None
    if getattr(args, "write", False):
        from ..atomic_io import atomic_write_text
        from ..path_safety import assert_no_linklike_components

        output_arg = getattr(args, "output", None)
        if output_arg:
            target = Path(output_arg).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            scratch = context / "scratchpad"
            scratch.mkdir(parents=True, exist_ok=True)
            assert_no_linklike_components(scratch, allow_missing=False)
            target = scratch / f"handoff-draft-{stamp}.md"
            assert_no_linklike_components(target, boundary=scratch)
        atomic_write_text(target, markdown)
        written_path = str(target)

    payload: dict[str, Any] = {
        "title": title,
        "generated_at": generated_at,
        "project": str(project),
        "git": git_info,
        "open_tasks": open_tasks,
        "transcript_tail": transcript_tail,
        "markdown": markdown,
    }
    if written_path is not None:
        payload["written_path"] = written_path

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        print(markdown, end="")
    return 0


def handoff_close_command(args: argparse.Namespace) -> int:
    store, _project_id = _handoff_store(args)
    if not store.close(args.identifier, actor=args.by, reason=args.reason or ""):
        print(f"handoff thread or revision not found: {args.identifier}")
        return 1
    print(f"closed: {args.identifier}")
    return 0


def _message_bus(args: argparse.Namespace) -> MessageBus:
    manager, project, context = _manager_context(args)
    scope_id, _record = _scope_for(context, project)
    return MessageBus(
        context,
        scope_id=scope_id,
        config=manager.config,
        all_projects=bool(getattr(args, "all_projects", False)),
        include_legacy=bool(getattr(args, "include_legacy", False)),
    )


def messages_archive_command(args: argparse.Namespace) -> int:
    try:
        result = _message_bus(args).archive_inbox(
            args.to, apply=args.apply, restore=args.restore
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def messages_list_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    recipient = getattr(args, "to", None)
    category = getattr(args, "category", None)
    mailbox = getattr(args, "mailbox", "active")
    if not recipient and (category or mailbox != "active"):
        print("inbox filters require --to", file=sys.stderr)
        return 1
    if recipient:
        entries = bus.inbox(
            recipient,
            agent_name=args.agent,
            msg_type=args.type,
            topic=args.topic,
            include_done=bool(getattr(args, "include_done", False)),
            category=category,
            mailbox=mailbox,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(entries, indent=2))
        elif not entries:
            print(f"no open messages for {recipient}")
        else:
            for entry in entries:
                target = f" -> {entry['to']}" if entry.get("to") else " (broadcast)"
                summary = message_summary(entry.get("payload"))
                print(
                    f"{entry['timestamp'][:19]}  {entry['id']}  [{entry['state']}]  "
                    f"[{entry['category']}] {entry['from']}{target}: {summary}"
                )
        return 0
    messages = bus.read(
        agent_name=args.agent,
        msg_type=args.type,
        topic=args.topic,
        limit=args.limit,
    )
    payload = [message.to_dict() for message in messages]
    if args.json:
        print(json.dumps(payload, indent=2))
    elif not messages:
        print("no messages")
    else:
        for message in messages:
            target = f" -> {message.to}" if message.to else ""
            topic = f" #{message.topic}" if message.topic else ""
            print(
                f"{message.timestamp[:19]}  [{message.msg_type}]  "
                f"{message.from_agent}{target}{topic}  ({message.scope_id or 'legacy'})"
            )
    return 0


def _payload(value: str | None, text: str | None = None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    if value:
        loaded = json.loads(value)
        if not isinstance(loaded, dict):
            raise ValueError("--payload must be a JSON object")
        parsed = loaded
    if text:
        parsed.setdefault("text", text)
    return parsed


def messages_send_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    message = bus.send(
        args.from_agent,
        args.type,
        _payload(args.payload, getattr(args, "text", None)),
        to=args.to,
        topic=args.topic,
        ttl_hours=args.ttl_hours,
        scope_id=args.scope,
        reply_to=getattr(args, "reply_to", None),
    )
    ring: dict[str, Any] | None = None
    rings: list[dict[str, Any]] = []
    if getattr(args, "ring", False):
        ring, rings = ring_recipients(
            bus,
            message,
            resume=bool(getattr(args, "ring_resume", False)),
        )
    if args.json:
        result = message.to_dict()
        if ring is not None:
            result["ring"] = ring
            result["rings"] = rings
        print(json.dumps(result, indent=2))
    else:
        print(f"sent: {message.id}")
        print(f"scope_id: {message.scope_id}")
        if ring is not None:
            detail = ring.get("thread") or ring.get("reason", "")
            if ring.get("stderr") or ring.get("error"):
                detail = f"{detail} ({ring.get('stderr') or ring.get('error')})"
            print(f"ring: {ring['status']} {detail}".rstrip())
    return 0


def messages_hook_command(args: argparse.Namespace) -> int:
    return run_hook(args.host, event=args.event, path=args.path, config=args.config)


def messages_sessions_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    hosts = [args.host] if args.host else list(HOOK_HOSTS)
    sessions = [record for host in hosts for record in bus.live_sessions(host)]
    if args.json:
        print(json.dumps(sessions, indent=2))
    elif not sessions:
        print("no recorded sessions")
    else:
        for record in sessions:
            print(
                f"{str(record.get('registered_at', ''))[:19]}  {record.get('host')}  "
                f"{record.get('session_id')}  {record.get('cwd', '')}"
            )
    return 0


def messages_ack_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    try:
        result = bus.ack(
            args.message_id,
            args.by,
            status="done" if args.done else "read",
            note=args.note or "",
        )
    except KeyError:
        print(f"message not found in this scope: {args.message_id}")
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['acks'][-1]['status']}: {args.message_id} by {result['acks'][-1]['by']}")
    return 0


def messages_subscribe_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    subscription = bus.subscribe(
        args.agent,
        args.topic,
        ttl_hours=args.ttl_hours,
    )
    if args.json:
        print(json.dumps(subscription.to_dict(), indent=2))
    else:
        print(f"subscribed {subscription.agent_name}: {', '.join(subscription.topics)}")
    return 0


def messages_unsubscribe_command(args: argparse.Namespace) -> int:
    bus = _message_bus(args)
    subscription = bus.unsubscribe(args.agent, args.topic)
    if args.json:
        print(json.dumps(subscription.to_dict(), indent=2))
    else:
        remaining = ", ".join(subscription.topics) or "(none)"
        print(f"subscribed topics for {subscription.agent_name}: {remaining}")
    return 0


def messages_clean_command(args: argparse.Namespace) -> int:
    if not args.all_projects:
        raise PermissionError("message cleanup is queue-wide; pass --all-projects to authorize it")
    bus = _message_bus(args)
    result = bus.reap(
        max_age_hours=args.max_age_hours,
        dry_run=not args.apply,
    )
    result["applied"] = bool(args.apply)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        mode = "applied" if args.apply else "dry-run"
        print(f"mode: {mode}")
        print(f"would_remove: {result['removed_count']}")
        print(f"remaining: {result['remaining_count']}")
    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    start = subparsers.add_parser(
        "start",
        help="Start or resume work with the current scoped context.",
    )
    _add_context_args(start)
    start.add_argument("--task-limit", type=int, default=10)
    start.add_argument("--message-limit", type=int, default=10)
    start.add_argument("--agent-name", default="cli")
    start.add_argument("--skills-prompt", default="")
    start.add_argument("--skills-top-k", type=int, default=5)
    start.add_argument("--no-write-artifacts", action="store_true")
    start.add_argument("--engage", action="store_true")
    start.add_argument("--json", action="store_true")
    start.set_defaults(func=start_command)

    search = subparsers.add_parser(
        "search",
        help="Search the current project and shared context with scoped hybrid retrieval.",
    )
    _add_context_args(search)
    search.add_argument("query", help="Non-empty search query.")
    search.add_argument(
        "--mode",
        choices=["text", "symbol", "files"],
        default="text",
        help="Use files for one keyword match per file without loading models.",
    )
    search.add_argument("--limit", type=int, default=10)
    search.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the local index before searching.",
    )
    search.add_argument(
        "--semantic",
        action="store_true",
        help="Explicitly enable semantic embeddings for this rebuild/query.",
    )
    search.add_argument(
        "--local-qwen",
        action="store_true",
        help="Rerank scoped matches offline with Qwen3 on the Mac. Add --semantic "
        "to build a separate full vector index (expensive). Limit 1 to 10.",
    )
    search.add_argument(
        "--provider",
        default=None,
        choices=["auto", "lmstudio", "ollama", "gemini", "openai", "fastembed", "mlx"],
        help=(
            "Embedding provider used with --semantic (default: gemini; "
            "'auto' prefers local LM Studio / Ollama / MLX / FastEmbed)."
        ),
    )
    search.add_argument(
        "--model",
        help="Embedding model override; Gemini defaults to gemini-embedding-2.",
    )
    search.add_argument(
        "--all-projects",
        action="store_true",
        help="Explicitly authorize results from every registered project.",
    )
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=search_command)

    projects = subparsers.add_parser(
        "projects",
        help="Inspect projects registered with the central context.",
    )
    project_commands = projects.add_subparsers(dest="projects_command")
    current = project_commands.add_parser("current", help="Show the current project and scope.")
    _add_context_args(current)
    current.add_argument("--json", action="store_true")
    current.set_defaults(func=projects_current_command)
    listing = project_commands.add_parser("list", help="List project registry metadata.")
    listing.add_argument("--config")
    listing.add_argument("--context-root")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(func=projects_list_command)
    register = project_commands.add_parser("register", help="Register a project path.")
    register.add_argument("project_path")
    register.add_argument("--name")
    register.add_argument("--config")
    register.add_argument("--context-root")
    register.add_argument("--json", action="store_true")
    register.set_defaults(func=projects_register_command)
    project_import = project_commands.add_parser(
        "import",
        help="Preview or import project items from a workspace catalog.",
    )
    project_import.add_argument(
        "--workspace-root",
        default=str(default_workspace_root()),
        help="Directory containing WORKSPACE.toml (default: discovered from the current directory).",
    )
    project_import.add_argument("--config")
    project_import.add_argument("--context-root")
    project_import.add_argument(
        "--no-local",
        action="store_true",
        help="Ignore WORKSPACE.local.toml entries.",
    )
    project_import.add_argument(
        "--apply",
        action="store_true",
        help="Register the previewed project paths; default is dry-run.",
    )
    project_import.add_argument("--json", action="store_true")
    project_import.set_defaults(func=projects_import_command)

    notes = subparsers.add_parser(
        "notes",
        help="Create durable notes and manage temporary drafts.",
    )
    note_commands = notes.add_subparsers(dest="notes_command")

    def add_artifact_context(parser: argparse.ArgumentParser) -> None:
        _add_context_args(parser)
        parser.add_argument(
            "--common",
            action="store_true",
            help="Use the shared common scope instead of the current project.",
        )

    def add_note_content(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("title", help="Readable note title (required).")
        parser.add_argument("--body", help="Note body; reads stdin when omitted.")
        parser.add_argument("--body-file", help="Read the note body from a UTF-8 file.")
        parser.add_argument("--task-id")
        parser.add_argument("--agent-name")
        parser.add_argument(
            "--author-kind",
            choices=("human", "agent", "import", "system"),
            default="human",
        )
        parser.add_argument(
            "--sensitivity",
            choices=("internal", "private", "public", "restricted"),
            default="internal",
        )
        parser.add_argument("--json", action="store_true")

    note_create = note_commands.add_parser("create", help="Create a durable note.")
    add_artifact_context(note_create)
    add_note_content(note_create)
    note_create.set_defaults(func=notes_create_command)

    note_list = note_commands.add_parser("list", help="List durable notes.")
    add_artifact_context(note_list)
    note_list.add_argument("--limit", type=int, default=100)
    note_list.add_argument("--json", action="store_true")
    note_list.set_defaults(func=notes_list_command)

    note_read = note_commands.add_parser("read", help="Read a durable note.")
    add_artifact_context(note_read)
    note_read.add_argument("identifier", help="Full note UUID or contained filename/path.")
    note_read.add_argument("--json", action="store_true")
    note_read.set_defaults(func=notes_read_command)

    note_draft = note_commands.add_parser(
        "draft",
        help="Create a temporary note with a unique readable filename.",
    )
    add_artifact_context(note_draft)
    add_note_content(note_draft)
    note_draft.set_defaults(func=notes_draft_command)

    note_drafts = note_commands.add_parser("drafts", help="List temporary notes.")
    add_artifact_context(note_drafts)
    note_drafts.add_argument("--archived", action="store_true")
    note_drafts.add_argument("--limit", type=int, default=100)
    note_drafts.add_argument("--json", action="store_true")
    note_drafts.set_defaults(func=notes_drafts_command)

    note_promote = note_commands.add_parser(
        "promote",
        help="Copy a draft into durable notes while preserving provenance.",
    )
    add_artifact_context(note_promote)
    note_promote.add_argument("identifier")
    note_promote.add_argument("--json", action="store_true")
    note_promote.set_defaults(func=notes_promote_command)

    note_archive = note_commands.add_parser(
        "archive",
        help="Explicitly move a draft out of the active scratchpad.",
    )
    add_artifact_context(note_archive)
    note_archive.add_argument("identifier")
    note_archive.add_argument("--json", action="store_true")
    note_archive.set_defaults(func=notes_archive_command)

    handoff = subparsers.add_parser(
        "handoff",
        help="Create and follow immutable cross-session handoff threads.",
    )
    handoff_commands = handoff.add_subparsers(dest="handoff_command")
    from .commitments import register_handoff_parser

    register_handoff_parser(handoff_commands)

    def add_handoff_content(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--title", required=True, help="Readable handoff title.")
        parser.add_argument("--agent-name", default="cli")
        parser.add_argument("--accomplished", action="append")
        parser.add_argument("--blocked", action="append")
        parser.add_argument("--next", dest="next_steps", action="append")
        parser.add_argument("--target-agent")
        parser.add_argument(
            "--priority",
            choices=("low", "normal", "high", "critical"),
            default="normal",
        )
        parser.add_argument("--json", action="store_true")

    handoff_create = handoff_commands.add_parser(
        "create", help="Start a handoff thread with an immutable revision."
    )
    add_artifact_context(handoff_create)
    add_handoff_content(handoff_create)
    handoff_create.set_defaults(func=handoff_create_command)

    handoff_revise = handoff_commands.add_parser(
        "revise", help="Append a revision that supersedes an earlier handoff."
    )
    add_artifact_context(handoff_revise)
    handoff_revise.add_argument("revision_id", help="Revision to supersede.")
    add_handoff_content(handoff_revise)
    handoff_revise.set_defaults(func=handoff_revise_command)

    handoff_list = handoff_commands.add_parser("list", help="List handoff revisions.")
    add_artifact_context(handoff_list)
    handoff_list.add_argument("--thread", help="Restrict to one thread ID.")
    handoff_list.add_argument("--limit", type=int, default=20)
    handoff_list.add_argument("--json", action="store_true")
    handoff_list.set_defaults(func=handoff_list_command)

    handoff_read = handoff_commands.add_parser("read", help="Read a handoff revision.")
    add_artifact_context(handoff_read)
    handoff_read.add_argument("identifier", help="Revision ID, or thread ID with --thread.")
    handoff_read.add_argument("--thread", action="store_true")
    handoff_read.add_argument("--json", action="store_true")
    handoff_read.set_defaults(func=handoff_read_command)

    handoff_threads = handoff_commands.add_parser("threads", help="List logical handoff threads.")
    add_artifact_context(handoff_threads)
    handoff_threads.add_argument("--limit", type=int, default=100)
    handoff_threads.add_argument("--json", action="store_true")
    handoff_threads.set_defaults(func=handoff_threads_command)

    handoff_ack = handoff_commands.add_parser("ack", help="Acknowledge one revision.")
    add_artifact_context(handoff_ack)
    handoff_ack.add_argument("revision_id")
    handoff_ack.add_argument("--by", required=True)
    handoff_ack.set_defaults(func=handoff_ack_command)

    handoff_close = handoff_commands.add_parser("close", help="Close a handoff thread.")
    add_artifact_context(handoff_close)
    handoff_close.add_argument("identifier", help="Thread or revision ID.")
    handoff_close.add_argument("--by", required=True)
    handoff_close.add_argument("--reason")
    handoff_close.set_defaults(func=handoff_close_command)

    handoff_prompt = handoff_commands.add_parser(
        "prompt", help="Print a paste-ready next-agent prompt for a handoff."
    )
    add_artifact_context(handoff_prompt)
    handoff_prompt.add_argument(
        "identifier", nargs="?", help="Revision ID, or thread ID with --thread."
    )
    handoff_prompt.add_argument("--thread", action="store_true")
    handoff_prompt.add_argument("--folder", help="Handoff folder (handoffs/<topic>_<date>).")
    handoff_prompt.add_argument(
        "--for", dest="harness", required=True, help="Receiving harness: codex, claude, cursor, antigravity."
    )
    handoff_prompt.add_argument("--json", action="store_true")
    handoff_prompt.set_defaults(func=handoff_prompt_command)

    handoff_supersede = handoff_commands.add_parser(
        "supersede",
        help="Mark a handoff folder superseded by writing SUPERSEDED.json beside its files.",
    )
    handoff_supersede.add_argument("folder", help="Older handoff folder.")
    handoff_supersede.add_argument(
        "--with", dest="with_", required=True, help="Newer handoff folder, revision, or path."
    )
    handoff_supersede.add_argument("--by", required=True, help="Agent recording the change.")
    handoff_supersede.add_argument("--reason")
    handoff_supersede.add_argument("--json", action="store_true")
    handoff_supersede.set_defaults(func=handoff_supersede_command)

    handoff_folders = handoff_commands.add_parser(
        "folders", help="Report size and idle age of handoff folders (read-only)."
    )
    _add_context_args(handoff_folders)
    handoff_folders.add_argument("--root", help="Handoffs directory (default: scratchpad/handoffs).")
    handoff_folders.add_argument("--older-than-days", type=float, default=14.0)
    handoff_folders.add_argument("--limit", type=int, default=15)
    handoff_folders.add_argument("--json", action="store_true")
    handoff_folders.set_defaults(func=handoff_folders_command)

    handoff_scaffold = handoff_commands.add_parser(
        "scaffold",
        help="Generate a structured handoff draft from git, open tasks, and transcript tail.",
    )
    _add_context_args(handoff_scaffold)
    handoff_scaffold.add_argument("--title", default="Session handoff", help="Draft heading.")
    handoff_scaffold.add_argument(
        "--from-transcript",
        dest="from_transcript",
        help="Optional JSONL transcript path (tails last 20 entries).",
    )
    handoff_scaffold.add_argument(
        "--write",
        action="store_true",
        help="Write the draft to disk (read-only by default).",
    )
    handoff_scaffold.add_argument(
        "--output",
        help="Destination path when --write is set (defaults to scratchpad/handoff-draft-<ts>.md).",
    )
    handoff_scaffold.add_argument("--json", action="store_true")
    handoff_scaffold.set_defaults(func=handoff_scaffold_command)

    messages = subparsers.add_parser(
        "messages",
        help="Send and read scoped inter-agent messages.",
    )
    message_commands = messages.add_subparsers(dest="messages_command")

    def add_message_context(parser: argparse.ArgumentParser) -> None:
        _add_context_args(parser)
        parser.add_argument(
            "--all-projects",
            action="store_true",
            help="Explicitly authorize all registered project scopes.",
        )
        parser.add_argument(
            "--include-legacy",
            action="store_true",
            help="Include unscoped compatibility records.",
        )

    archive = message_commands.add_parser(
        "archive", help="Preview a recipient's open inbox or archive a reviewed selection."
    )
    add_message_context(archive)
    archive.add_argument("--to", required=True)
    operation = archive.add_mutually_exclusive_group()
    operation.add_argument("--apply", metavar="SELECTION", help="Apply the preview fingerprint.")
    operation.add_argument("--restore", metavar="BATCH", help="Reopen a batch for this recipient.")
    archive.set_defaults(func=messages_archive_command)

    listing = message_commands.add_parser("list", help="List visible messages.")
    add_message_context(listing)
    listing.add_argument("--agent", help="Filter by sender.")
    listing.add_argument(
        "--to",
        help="Inbox view: messages addressed to this agent (or its family) plus broadcasts, "
        "with read/done state.",
    )
    listing.add_argument(
        "--include-done", action="store_true", help="With --to, also show done and archived messages."
    )
    listing.add_argument("--category", choices=("direct", "inherited", "broadcast"))
    listing.add_argument("--mailbox", choices=("active", "automatic", "archived", "expired"), default="active")
    listing.add_argument("--type")
    listing.add_argument("--topic")
    listing.add_argument("--limit", type=int, default=50)
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(func=messages_list_command)

    send = message_commands.add_parser("send", help="Send a scoped message.")
    add_message_context(send)
    send.add_argument("--from", dest="from_agent", required=True)
    send.add_argument("--type", default="status")
    send.add_argument("--payload", help="JSON object payload.")
    send.add_argument("--text", help="Plain-text body (stored as payload.text).")
    send.add_argument(
        "--to", help="Recipient(s); separate several with ',' or '/'. 'all' is a broadcast."
    )
    send.add_argument("--reply-to", help="Message ID this message answers.")
    send.add_argument("--topic")
    send.add_argument(
        "--ttl-hours",
        type=int,
        help="Expiry. Directed messages default to no expiry; broadcasts use the config default.",
    )
    send.add_argument("--scope", help="Destination scope (default: current project).")
    send.add_argument(
        "--ring",
        action="store_true",
        help="After sending a request or blocker to codex, queue a pointer on the newest "
        "recorded Codex thread (codex queue). Other types wait for the next hook. Claude "
        "sessions get messages through the hook instead.",
    )
    send.add_argument(
        "--ring-resume",
        action="store_true",
        help="With --ring, also pass --resume so an unloaded thread resumes on the local "
        "daemon. Avoid for threads open in the Codex desktop app.",
    )
    send.add_argument("--json", action="store_true")
    send.set_defaults(func=messages_send_command)

    hook = message_commands.add_parser(
        "hook",
        help="Lifecycle hook: deliver new messages to a Claude or Codex session (reads stdin).",
    )
    add_hook_arguments(hook)
    hook.set_defaults(func=messages_hook_command)

    sessions = message_commands.add_parser(
        "sessions", help="List host sessions recorded by the message hook."
    )
    add_message_context(sessions)
    sessions.add_argument("--host", choices=HOOK_HOSTS)
    sessions.add_argument("--json", action="store_true")
    sessions.set_defaults(func=messages_sessions_command)

    ack = message_commands.add_parser("ack", help="Mark a message read or done for one agent.")
    add_message_context(ack)
    ack.add_argument("message_id")
    ack.add_argument("--by", required=True, help="Agent acknowledging the message.")
    ack.add_argument("--done", action="store_true", help="Mark done (hidden from the inbox).")
    ack.add_argument("--note")
    ack.add_argument("--json", action="store_true")
    ack.set_defaults(func=messages_ack_command)

    subscribe = message_commands.add_parser("subscribe", help="Subscribe to topics.")
    add_message_context(subscribe)
    subscribe.add_argument("--agent", required=True)
    subscribe.add_argument("--topic", action="append", required=True)
    subscribe.add_argument("--ttl-hours", type=int)
    subscribe.add_argument("--json", action="store_true")
    subscribe.set_defaults(func=messages_subscribe_command)

    unsubscribe = message_commands.add_parser("unsubscribe", help="Unsubscribe from topics.")
    add_message_context(unsubscribe)
    unsubscribe.add_argument("--agent", required=True)
    unsubscribe.add_argument("--topic", action="append", required=True)
    unsubscribe.add_argument("--json", action="store_true")
    unsubscribe.set_defaults(func=messages_unsubscribe_command)

    clean = message_commands.add_parser("clean", help="Preview or apply retention cleanup.")
    add_message_context(clean)
    clean.add_argument("--max-age-hours", type=int)
    clean.add_argument("--apply", action="store_true", help="Apply removals; default is dry-run.")
    clean.add_argument("--json", action="store_true")
    clean.set_defaults(func=messages_clean_command)
