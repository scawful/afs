"""``afs claims``: path/repo claim store for swarm coordination."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..claims import DEFAULT_LEASE_SECONDS, ClaimConflict, ClaimStore
from ._utils import load_manager, resolve_context_paths


def _add_context_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Config path.")
    parser.add_argument("--path", help="Project or working path.")
    parser.add_argument("--context-root", help="Context root override.")
    parser.add_argument("--context-dir", help="Context directory name.")


def _store(args: argparse.Namespace) -> ClaimStore:
    config = Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    manager = load_manager(config)
    _project, context, _override, _directory = resolve_context_paths(args, manager)
    return ClaimStore(context)


def claims_claim_command(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        claim = store.claim(
            args.agent,
            list(args.paths),
            repo=args.repo or "",
            branch=args.branch or "",
            lease_seconds=args.lease_seconds,
        )
    except ClaimConflict as exc:
        if args.json:
            print(json.dumps({"error": "conflict", "conflicts": exc.conflicts}, indent=2))
        else:
            print(f"conflict: {exc}")
            for item in exc.conflicts:
                print(
                    f"  - {item['claim_id']} agent={item['agent']} "
                    f"paths={item['paths']}"
                )
        return 1
    if args.json:
        print(json.dumps(claim.to_dict(), indent=2))
    else:
        print(
            f"claimed {claim.claim_id} agent={claim.agent} "
            f"until={claim.lease_until} paths={claim.paths}"
        )
    return 0


def claims_list_command(args: argparse.Namespace) -> int:
    store = _store(args)
    claims = store.list_active(agent=args.agent or None)
    if args.json:
        print(json.dumps({"claims": [c.to_dict() for c in claims]}, indent=2))
        return 0
    if not claims:
        print("no active claims")
        return 0
    for claim in claims:
        print(
            f"{claim.claim_id}  {claim.agent}  until={claim.lease_until}  "
            f"paths={claim.paths}"
        )
    return 0


def claims_renew_command(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        claim = store.renew(
            args.claim_id, agent=args.agent, lease_seconds=args.lease_seconds
        )
    except (LookupError, PermissionError, ValueError) as exc:
        print(str(exc))
        return 1
    if args.json:
        print(json.dumps(claim.to_dict(), indent=2))
    else:
        print(f"renewed {claim.claim_id} until={claim.lease_until}")
    return 0


def claims_release_command(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        claim = store.release(args.claim_id, agent=args.agent)
    except (LookupError, PermissionError, ValueError) as exc:
        print(str(exc))
        return 1
    if args.json:
        print(json.dumps(claim.to_dict(), indent=2))
    else:
        print(f"released {claim.claim_id}")
    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    claims = subparsers.add_parser(
        "claims",
        help="Path/repo claims with leases (SQLite under .afs/claims.sqlite3).",
    )
    commands = claims.add_subparsers(dest="claims_command")

    claim = commands.add_parser("claim", help="Claim paths (conflict if another agent holds them).")
    _add_context_args(claim)
    claim.add_argument("--agent", required=True)
    claim.add_argument("--repo", default="")
    claim.add_argument("--branch", default="")
    claim.add_argument(
        "--lease-seconds",
        type=int,
        default=DEFAULT_LEASE_SECONDS,
        help=f"Lease duration (default {DEFAULT_LEASE_SECONDS}).",
    )
    claim.add_argument("paths", nargs="+", help="Paths relative to the repo/workspace.")
    claim.add_argument("--json", action="store_true")
    claim.set_defaults(func=claims_claim_command)

    listing = commands.add_parser("list", help="List active claims.")
    _add_context_args(listing)
    listing.add_argument("--agent", default="", help="Filter by agent.")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(func=claims_list_command)

    renew = commands.add_parser("renew", help="Extend an active claim lease.")
    _add_context_args(renew)
    renew.add_argument("claim_id")
    renew.add_argument("--agent", required=True)
    renew.add_argument("--lease-seconds", type=int, default=DEFAULT_LEASE_SECONDS)
    renew.add_argument("--json", action="store_true")
    renew.set_defaults(func=claims_renew_command)

    release = commands.add_parser("release", help="Release an active claim.")
    _add_context_args(release)
    release.add_argument("claim_id")
    release.add_argument("--agent", required=True)
    release.add_argument("--json", action="store_true")
    release.set_defaults(func=claims_release_command)
