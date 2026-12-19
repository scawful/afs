"""CLI entry point for `afs digest` (read-only activity summarizer & memory steward)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any

from ..context_layout import LayoutStateError
from ..digest import (
    DigestRequest,
    build_activity_digest,
    render_digest_markdown,
    render_digest_text,
    summarize_digest_via_endpoint,
)
from ._utils import load_manager, resolve_context_paths

COMMAND_HELP = "Build a read-only activity digest and memory stewardship summary."


def _terminal_text(value: Any, *, limit: int = 8000) -> str:
    cleaned = "".join(
        character
        if character in ("\n", "\t") or not unicodedata.category(character).startswith("C")
        else " "
        for character in str(value)
    )
    return cleaned[:limit]


def digest_command(args: argparse.Namespace) -> int:
    """Build and print a read-only AFS activity digest."""
    args._skip_cli_history = True
    try:
        config_path = (
            Path(args.config).expanduser().resolve()
            if getattr(args, "config", None)
            else None
        )
        manager = load_manager(config_path)
        project_path, context_path, _override, _directory = resolve_context_paths(
            args, manager
        )
        req = DigestRequest(
            context_root=context_path,
            project_path=project_path,
            common=bool(args.common),
            days=int(args.days),
            limit=int(args.limit),
            agent_name=str(args.agent_name or os.environ.get("AFS_AGENT_NAME", "")),
            max_history_scan=int(args.max_history_scan),
        )
        digest = build_activity_digest(req, config=manager.config)
        if args.summarize_url:
            narrative = summarize_digest_via_endpoint(
                digest,
                endpoint_url=str(args.summarize_url),
                model=str(args.model),
                strategy=str(args.strategy) if args.strategy else None,
                token_env=str(args.token_env),
            )
            digest = dataclasses.replace(digest, narrative=narrative)
    except (FileNotFoundError, PermissionError, ValueError, LayoutStateError, RuntimeError) as exc:
        print(f"afs digest: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(digest.to_dict(), indent=2))
    elif args.markdown:
        print(_terminal_text(render_digest_markdown(digest), limit=32000), end="")
    else:
        print(_terminal_text(render_digest_text(digest, short=bool(args.short)), limit=32000))
    return 0


def register_parsers(subparsers: argparse._SubParsersAction[Any]) -> None:
    parser = subparsers.add_parser("digest", help=COMMAND_HELP)
    parser.add_argument("--config", help="Config path.")
    parser.add_argument("--path", help="Project or working path.")
    parser.add_argument("--context-root", help="Context root override.")
    parser.add_argument("--context-dir", help="Context directory name.")
    parser.add_argument(
        "--common",
        action="store_true",
        help="Inspect the shared common scope (includes shared agent jobs in v2).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Activity window in days (default: 7).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum items listed per section (default: 20).",
    )
    parser.add_argument(
        "--max-history-scan",
        type=int,
        default=1000,
        help="Maximum tail history events scanned (default: 1000).",
    )
    parser.add_argument("--agent-name", default="", help="Optional agent name filter.")
    parser.add_argument("--short", action="store_true", help="Compact one-screen summary.")
    parser.add_argument("--markdown", action="store_true", help="Render Markdown Daily Brief.")
    parser.add_argument("--json", action="store_true", help="Render structured JSON.")
    parser.add_argument(
        "--summarize-url",
        default="",
        help="Opt-in local OpenAI-compatible endpoint (e.g. MAGI router) for narrative summary.",
    )
    parser.add_argument("--model", default="robin-fast", help="Model/lane for --summarize-url.")
    parser.add_argument("--strategy", default="", help="Optional X-MAGI-Strategy header.")
    parser.add_argument(
        "--token-env",
        default="MAGI_TOKEN_JUSTIN",
        help="Env var holding bearer token for --summarize-url.",
    )
    parser.set_defaults(func=digest_command, _allow_missing_subcommand=True)
