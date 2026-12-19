"""CLI subcommand for `afs pickup` (read-only task & handoff pickup snapshot)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..pickup import (
    DEFAULT_PICKUP_INBOX,
    DEFAULT_TASKS_FILE,
    build_pickup_snapshot,
    render_pickup_text,
)


def pickup_command(args: argparse.Namespace) -> int:
    ctx = Path(args.context).expanduser() if getattr(args, "context", None) else None
    inbox = Path(args.inbox).expanduser() if getattr(args, "inbox", None) else DEFAULT_PICKUP_INBOX
    tasks = Path(args.tasks_file).expanduser() if getattr(args, "tasks_file", None) else DEFAULT_TASKS_FILE
    snap = build_pickup_snapshot(
        context_root=ctx,
        inbox_path=inbox,
        tasks_file=tasks,
        scope_id=str(getattr(args, "scope", "global") or "global"),
        limit=max(1, int(getattr(args, "limit", 20))),
    )
    if getattr(args, "json", False):
        print(json.dumps(snap.to_dict(), indent=2))
    else:
        print(render_pickup_text(snap))
    return 0


def register_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "pickup",
        help="Read-only snapshot of AFS pickup inbox, open handoffs, and active tasks.",
    )
    parser.add_argument("--context", default=None, help="Override AFS context root (default: ~/.context).")
    parser.add_argument("--inbox", default=None, help="Override private AFS Pickup latest.md path.")
    parser.add_argument("--tasks-file", default=None, help="Override active markdown tasks file.")
    parser.add_argument("--scope", default="global", help="AFS scope id for handoffs (default: global).")
    parser.add_argument("--limit", type=int, default=20, help="Max items per section.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.set_defaults(func=pickup_command, _skip_cli_history=True)
