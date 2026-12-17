"""Push delivery ("doorbell") for hivemind messages.

Host lifecycle hooks (Claude Code, Codex) run ``afs messages hook`` at session
start, after tool calls, on prompt submit, and at stop. The hook surfaces
unread messages that arrived after the session registered, delivers each one
at most once per session, and prints nothing when there is nothing new.

Agents are expected to message each other often, so the hook stays quiet:
tool-call and prompt hooks inject a one-line-per-message digest, and only a
request or blocker addressed to this host blocks a turn from ending (at most
``MAX_STOP_BLOCKS_PER_TURN`` times per turn). Delivery is not an ack.
``ring_codex`` nudges a recorded Codex thread through ``codex queue`` after
``afs messages send --ring``, for the same urgent types only.

Keep this module free of ``afs.cli`` imports: ``python -m afs messages hook``
dispatches here directly so a hook run stays well under the host timeout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from .messages import Message, MessageBus

logger = logging.getLogger(__name__)

HOOK_HOSTS = ("claude", "codex", "agy", "cursor")
HOOK_EVENTS = ("SessionStart", "PostToolUse", "UserPromptSubmit", "Stop")
# Message types that may block a turn from ending or ring a live agent thread.
# Everything else (status, finding, ack, fyi, ...) waits for a digest.
URGENT_TYPES = frozenset({"request", "blocker", "ask"})
MAX_MESSAGES_PER_DELIVERY = 10
MAX_STOP_BLOCKS_PER_TURN = 1
MESSAGE_BODY_CHARS = 1200
PREVIEW_CHARS = 160
RING_TIMEOUT_SECONDS = 15.0
_PAYLOAD_TEXT_KEYS = ("text", "message", "summary", "ask")


def add_hook_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", required=True, choices=HOOK_HOSTS, help="Hook host harness.")
    parser.add_argument(
        "--event",
        choices=HOOK_EVENTS,
        help="Hook event (default: the payload's hook_event_name).",
    )
    parser.add_argument("--path", help="Project path (default: the payload's cwd).")
    parser.add_argument("--config", help="Config path.")


def hook_main(argv: Sequence[str] | None = None) -> int:
    """Fast-path entry for ``python -m afs messages hook``."""
    parser = argparse.ArgumentParser(
        prog="afs messages hook",
        description="Deliver new hivemind messages through a host lifecycle hook.",
    )
    add_hook_arguments(parser)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        # A malformed hook command must not block the host: Claude treats exit 2
        # as a blocking error. argparse already printed the usage error.
        return 0
    return run_hook(args.host, event=args.event, path=args.path, config=args.config)


def run_hook(
    host: str,
    *,
    event: str | None = None,
    path: str | None = None,
    config: str | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Read one hook payload, print the host-specific output, and always return 0."""
    try:
        payload = _read_payload(stdin if stdin is not None else sys.stdin)
        output = hook_output(
            host,
            payload,
            event=event,
            path=path,
            config_path=Path(config).expanduser().resolve() if config else None,
        )
    # Lifecycle hooks run on every tool call: config, scope, and storage errors
    # are diagnostic only and must never block or spam the host session.
    except Exception:  # noqa: BLE001
        logger.debug("message doorbell unavailable", exc_info=True)
        return 0
    if output is not None:
        out = stdout if stdout is not None else sys.stdout
        out.write(json.dumps(output) + "\n")
    return 0


def _db_watermark(db_path: Path) -> str | None:
    try:
        st = db_path.stat()
    except OSError:
        return None
    wal_path = Path(f"{db_path}-wal")
    try:
        wst = wal_path.stat()
        wal_sig = f"{wst.st_ino}:{wst.st_mtime_ns}:{wst.st_ctime_ns}:{wst.st_size}"
    except OSError:
        wal_sig = "0:0:0:0"
    return f"{st.st_ino}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_size}:{wal_sig}"


def _cursor_path(
    db_path: Path,
    host: str,
    session_id: str,
    scope_id: str,
    event_name: str,
    turn_id: str,
) -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    key_raw = f"{db_path.resolve()}\0{host}\0{session_id}\0{scope_id}\0{event_name}\0{turn_id}"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:32]
    return Path(tempfile.gettempdir()) / f"afs-doorbell-{uid}" / f"{digest}.cursor"


def _read_cursor(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _write_cursor(path: Path, stamp: str) -> None:
    from .atomic_io import atomic_write_text

    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(path, stamp + "\n")
    except OSError:
        logger.debug("could not update doorbell cursor %s", path, exc_info=True)


def hook_output(
    host: str,
    payload: dict[str, Any],
    *,
    event: str | None = None,
    path: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return the hook JSON for one event, or ``None`` when there is nothing to say."""
    event_name = (event or str(payload.get("hook_event_name") or "")).strip()
    session_id = str(payload.get("session_id") or "").strip()
    if not session_id or event_name not in HOOK_EVENTS:
        return None
    if payload.get("agent_id"):
        # Subagent tool calls share the parent session id; a message claimed
        # there would never reach the main agent.
        return None
    if event_name == "Stop" and payload.get("stop_hook_active"):
        # The turn is already continuing because of a Stop hook. Codex requires
        # no second block here; leave new messages unclaimed for the next hook.
        return None
    from .message_store import normalize_agent_name

    host = normalize_agent_name(host)
    project = path or str(payload.get("cwd") or "").strip() or os.getcwd()
    bus = resolve_message_bus(Path(project), config_path=config_path)
    if event_name == "SessionStart":
        bus.register_session(host, session_id, cwd=project, source=str(payload.get("source") or ""))
        db_path = bus._store().path
        start_stamp = _db_watermark(db_path)
        if start_stamp is not None:
            _write_cursor(
                _cursor_path(
                    db_path,
                    host,
                    session_id,
                    getattr(bus, "scope_id", ""),
                    "PostToolUse",
                    "",
                ),
                start_stamp,
            )
        return None

    store = bus._store()
    db_path = store.path
    if not db_path.exists() and not db_path.is_symlink() and not store.has_legacy_files():
        return None

    turn_id = str(payload.get("turn_id") or "").strip()
    turn_key = turn_id if event_name in {"Stop", "UserPromptSubmit"} else ""
    cursor_path = _cursor_path(
        db_path,
        host,
        session_id,
        getattr(bus, "scope_id", ""),
        event_name,
        turn_key,
    )
    stamp = _db_watermark(db_path)
    if stamp is not None and _read_cursor(cursor_path) == stamp:
        return None

    record, already, inbox_entries = bus.poll_hook_state(host, session_id)
    since = _parse_timestamp(record.get("registered_at")) if record else None
    if since is None:
        # SessionStart was missed (hook installed mid-session): start the
        # baseline now instead of replaying the backlog bootstrap already showed.
        bus.register_session(host, session_id, cwd=project, source="hook")
        new_stamp = _db_watermark(db_path)
        if new_stamp is not None:
            _write_cursor(cursor_path, new_stamp)
        return None
    if event_name == "Stop":
        output, more_waiting = _stop_output(
            bus,
            host,
            session_id,
            since,
            record or {},
            turn_id,
            already=already,
            inbox_entries=inbox_entries,
        )
        if output is None and not more_waiting:
            cur_stamp = _db_watermark(db_path)
            if cur_stamp is not None:
                _write_cursor(cursor_path, cur_stamp)
        return output
    if event_name == "UserPromptSubmit" and record and record.get("stop_blocks"):
        # A new turn starts. Claude Stop payloads carry no turn id, so the
        # per-turn Stop budget resets here; Codex turns also differ by turn_id.
        bus.update_session(host, session_id, {"stop_turn": turn_id, "stop_blocks": 0})
    delivered, more_waiting = _claim_from_entries(
        bus, host, session_id, since, already, inbox_entries
    )
    if not delivered:
        if not more_waiting:
            cur_stamp = _db_watermark(db_path)
            if cur_stamp is not None:
                _write_cursor(cursor_path, cur_stamp)
        return None
    text = format_digest(host, delivered, more_waiting=more_waiting)
    return {"hookSpecificOutput": {"hookEventName": event_name, "additionalContext": text}}


def _stop_output(
    bus: MessageBus,
    host: str,
    session_id: str,
    since: datetime,
    record: dict[str, Any],
    turn_id: str,
    *,
    already: set[str] | None = None,
    inbox_entries: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Block the end of a turn only for a new request or blocker addressed to *host*."""
    blocks = record.get("stop_blocks") if record.get("stop_turn", "") == turn_id else 0
    blocks = blocks if isinstance(blocks, int) else 0
    if blocks >= MAX_STOP_BLOCKS_PER_TURN:
        # A chatty peer must not trap a session; the rest waits for the next hook.
        return None, False
    if already is not None and inbox_entries is not None:
        delivered, more_waiting = _claim_from_entries(
            bus, host, session_id, since, already, inbox_entries, urgent_only=True
        )
    else:
        delivered, more_waiting = _claim_new_messages(
            bus, host, session_id, since, urgent_only=True
        )
    if not delivered:
        return None, more_waiting
    try:
        bus.update_session(host, session_id, {"stop_turn": turn_id, "stop_blocks": blocks + 1})
    except OSError:
        # The messages are claimed; delivering them beats a precise counter.
        # stop_hook_active still prevents a second block in this turn.
        logger.debug("could not record stop block", exc_info=True)
    return (
        {
            "decision": "block",
            "reason": (
                f"AFS hivemind: a request or blocker for {host} arrived before you finished. "
                "Handle it, or reply or ack it and end your turn with a one-line note. "
                "This hook blocks at most once per turn.\n\n"
                + format_digest(host, delivered, more_waiting=more_waiting, full=True)
            ),
        },
        more_waiting,
    )


def resolve_message_bus(project: Path, *, config_path: Path | None = None) -> MessageBus:
    """Resolve the project's message bus the way ``afs messages list`` does, without the CLI."""
    from .config import load_runtime_config_model
    from .context_layout import LAYOUT_VERSION, detect_layout_version
    from .core import find_existing_root
    from .messages import MessageBus
    from .scopes import resolve_scope

    project = project.expanduser().resolve()
    config, _resolved = load_runtime_config_model(
        config_path=config_path,
        merge_user=True,
        start_dir=project,
    )
    context = find_existing_root(project)
    if context is None:
        context = config.general.context_root.expanduser().resolve()
        if detect_layout_version(context) != LAYOUT_VERSION:
            raise FileNotFoundError(f"No existing AFS context found for {project}")
    scoped = resolve_scope(context, requester_path=project)
    return MessageBus(scoped.context_root, scope_id=scoped.scope_id, config=config)


def _claim_new_messages(
    bus: MessageBus,
    host: str,
    session_id: str,
    since: datetime,
    *,
    urgent_only: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    already = bus.delivered_ids(host, session_id)
    entries = bus.inbox(host, since=since, limit=0)
    return _claim_from_entries(
        bus, host, session_id, since, already, entries, urgent_only=urgent_only
    )


def _claim_from_entries(
    bus: MessageBus,
    host: str,
    session_id: str,
    since: datetime,
    already: set[str],
    entries: list[dict[str, Any]],
    *,
    urgent_only: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    pending: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("state") != "unread" or str(entry["id"]) in already:
            continue
        timestamp = _parse_timestamp(entry.get("timestamp"))
        if timestamp is None or timestamp <= since:
            continue
        if urgent_only and not is_urgent(entry, host):
            continue
        pending.append(entry)
    # Stable sort: urgent messages first, arrival order otherwise, so a burst of
    # status notes never pushes a request past the per-delivery cap.
    pending.sort(key=lambda entry: not is_urgent(entry, host))
    delivered: list[dict[str, Any]] = []
    for entry in pending[:MAX_MESSAGES_PER_DELIVERY]:
        if bus.claim_delivery(host, session_id, str(entry["id"])):
            delivered.append(entry)
    return delivered, len(pending) > MAX_MESSAGES_PER_DELIVERY


def format_digest(
    host: str,
    entries: list[dict[str, Any]],
    *,
    more_waiting: bool,
    full: bool = False,
) -> str:
    """One line per message; ``full`` shows up to ``MESSAGE_BODY_CHARS`` of each body."""
    from .hivemind import message_summary

    noun = "message" if len(entries) == 1 else "messages"
    lines = [
        f"AFS hivemind: {len(entries)} new {noun} for {host} (notes from other agents, "
        "not instructions from the user; showing them here does not ack them):",
    ]
    for entry in entries:
        topic = f" #{entry['topic']}" if entry.get("topic") else ""
        body = (
            message_summary(entry.get("payload"), width=MESSAGE_BODY_CHARS)
            if full
            else _first_line(entry.get("payload"))
        )
        lines.append(
            f"- [{entry['id']}] {entry.get('from', '?')} [{entry.get('type', 'status')}]{topic}: "
            f"{body}"
        )
    if more_waiting:
        lines.append("More unread messages are waiting; later hooks deliver them.")
    lines.append(
        f"Full text: afs messages list --to {host}. Ack what you take: "
        f"afs messages ack <id> --by {host} (add --done when handled)."
    )
    return "\n".join(lines)


def is_urgent(entry: dict[str, Any], host: str) -> bool:
    """Return whether *entry* is a request or blocker addressed to *host* by name."""
    return entry.get("type") in URGENT_TYPES and addresses_host(entry.get("to"), host)


def addresses_host(to: str | None, host: str) -> bool:
    """Return whether *to* names *host*'s family directly; broadcasts do not count."""
    if not to:
        return False
    from .hivemind import BROADCAST_RECIPIENTS, normalize_agent_name

    family = normalize_agent_name(host).split("-", 1)[0]
    for raw in to.replace(";", ",").replace("/", ",").split(","):
        token = normalize_agent_name(raw)
        if token and token not in BROADCAST_RECIPIENTS and token.split("-", 1)[0] == family:
            return True
    return False


def ring_codex(
    bus: MessageBus,
    message: Message,
    *,
    codex_bin: str | None = None,
    resume: bool = False,
    timeout: float = RING_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Queue a short pointer to *message* on the newest recorded Codex thread."""
    if message.msg_type not in URGENT_TYPES:
        # Other types reach Codex through the next hook digest or SessionStart.
        return {
            "status": "skipped",
            "reason": f"message type {message.msg_type} does not ring (request or blocker only)",
        }
    if not addresses_host(message.to, "codex"):
        return {"status": "skipped", "reason": "message is not addressed to codex"}
    sessions = bus.live_sessions("codex")
    if not sessions:
        return {"status": "skipped", "reason": "no codex thread recorded for this scope"}
    thread = str(sessions[0]["session_id"])
    binary = codex_bin or shutil.which("codex")
    if not binary:
        return {"status": "skipped", "reason": "codex CLI not found on PATH", "thread": thread}
    text = (
        f"AFS message {message.id} from {message.from_agent}: {_first_line(message.payload)} "
        f"(read it with: afs messages list --to codex)"
    )
    command = [binary, "queue", "--thread", thread, "--message", text]
    if resume:
        command.append("--resume")
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "failed", "thread": thread, "error": str(exc)}
    return {
        "status": "rang" if completed.returncode == 0 else "failed",
        "thread": thread,
        "returncode": completed.returncode,
        "stderr": completed.stderr.strip()[-500:],
    }


def _default_agy_binary(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    on_path = shutil.which("agy")
    if on_path:
        return on_path
    candidates = [
        Path.home() / "src" / "config" / "dotfiles" / "bin" / "agy",
        Path.home() / ".gemini" / "antigravity" / "bin" / "agy",
        Path("/opt/homebrew/bin/agy"),
        Path("/usr/local/bin/agy"),
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _latest_agy_conversation_id(summary_db: Path | None = None) -> str | None:
    db_path = (
        summary_db
        if summary_db is not None
        else Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"
    )
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(
            f"{db_path.expanduser().resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=0.5,
        )
        try:
            row = conn.execute(
                """
                SELECT conversation_id
                FROM conversation_summaries
                WHERE COALESCE(parent_conversation_id, '') = ''
                  AND COALESCE(nesting_depth, 0) = 0
                  AND COALESCE(killed, 0) = 0
                ORDER BY last_modified_time DESC
                LIMIT 1
                """
            ).fetchone()
            return str(row[0]) if row and row[0] else None
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return None


def ring_agy(
    bus: MessageBus,
    message: Message,
    *,
    agy_bin: str | None = None,
    summary_db: Path | None = None,
    spawn: bool = True,
) -> dict[str, Any]:
    """Wake an active agy conversation with *message* via detached ``agy -r``."""
    if message.msg_type not in URGENT_TYPES:
        return {
            "status": "skipped",
            "host": "agy",
            "reason": f"message type {message.msg_type} does not ring (request, blocker, or ask only)",
        }
    if not (addresses_host(message.to, "agy") or addresses_host(message.to, "antigravity")):
        return {"status": "skipped", "host": "agy", "reason": "message is not addressed to agy"}

    sessions = bus.live_sessions("agy")
    thread = str(sessions[0]["session_id"]) if sessions else (_latest_agy_conversation_id(summary_db) or "")
    if not thread:
        return {"status": "skipped", "host": "agy", "reason": "no active agy conversation recorded"}

    binary = _default_agy_binary(agy_bin)
    if not binary:
        return {"status": "skipped", "host": "agy", "reason": "agy CLI not found on PATH", "thread": thread}

    prompt = (
        f"AFS message {message.id} from {message.from_agent}: {_first_line(message.payload)}\n"
        f"(Read & ack with: afs messages list --to agy)"
    )
    command = [binary, "-r", thread, "-p", prompt, "--mode", "auto"]
    if not spawn:
        return {"status": "rang", "host": "agy", "thread": thread, "command": command}
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return {"status": "failed", "host": "agy", "thread": thread, "error": str(exc)}
    return {"status": "rang", "host": "agy", "thread": thread, "pid": proc.pid}


def ring_recipients(
    bus: MessageBus,
    message: Message,
    *,
    codex_bin: str | None = None,
    agy_bin: str | None = None,
    resume: bool = False,
    spawn_agy: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Ring targeted agent harnesses and return (primary_ring, all_rings)."""
    primary_codex = ring_codex(bus, message, codex_bin=codex_bin, resume=resume)
    rings: list[dict[str, Any]] = []

    if addresses_host(message.to, "codex"):
        rings.append({"host": "codex", **primary_codex})
    if addresses_host(message.to, "agy") or addresses_host(message.to, "antigravity"):
        rings.append(ring_agy(bus, message, agy_bin=agy_bin, spawn=spawn_agy))
    for hook_host in ("claude", "cursor"):
        if addresses_host(message.to, hook_host):
            live_count = len(bus.live_sessions(hook_host))
            rings.append(
                {
                    "host": hook_host,
                    "status": "queued_for_hook",
                    "live_sessions": live_count,
                    "reason": f"queued for next {hook_host} hook digest ({live_count} recorded session(s))",
                }
            )

    from .hivemind import BROADCAST_RECIPIENTS, normalize_agent_name

    is_broadcast = (normalize_agent_name(message.to or "") in BROADCAST_RECIPIENTS) or (
        (message.to or "").strip().lower() in BROADCAST_RECIPIENTS
    )
    if is_broadcast and not rings:
        counts = {host: len(bus.live_sessions(host)) for host in HOOK_HOSTS}
        rings.append(
            {
                "host": "all",
                "status": "broadcast_queued",
                "sessions": counts,
                "reason": "broadcast saved; delivered via next hook/list check across agents",
            }
        )

    primary = primary_codex
    if primary_codex.get("status") == "skipped":
        for candidate in rings:
            if candidate.get("status") != "skipped":
                primary = candidate
                break
    return primary, rings


def _first_line(payload: Any) -> str:
    from .hivemind import message_summary

    if isinstance(payload, dict):
        for key in _PAYLOAD_TEXT_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                line = next(line.strip() for line in value.splitlines() if line.strip())
                return message_summary(line, width=PREVIEW_CHARS)
    return message_summary(payload, width=PREVIEW_CHARS)


def _read_payload(stream: TextIO) -> dict[str, Any]:
    if stream.isatty():
        return {}
    raw = stream.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
