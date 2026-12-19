"""Private local storage inventory. Records are evidence, never cleanup authority."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .path_safety import assert_no_linklike_components, lexical_absolute

KINDS = ("snapshot", "model", "run", "build", "archive", "dataset")
Row = dict[str, Any]


def location() -> Path:
    return Path.home() / ".local/state/afs/artifacts.sqlite3"


def _database(path: Path) -> sqlite3.Connection:
    path = assert_no_linklike_components(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    return sqlite3.connect(path, timeout=10)


def record_many(rows: list[Row], *, database: Path | None = None) -> int:
    """Upsert one origin at a time. Discovery cannot replace owner annotations."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(_database(database or location())) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS artifacts (path TEXT, origin TEXT, detail TEXT NOT NULL, updated TEXT NOT NULL, PRIMARY KEY(path,origin))"
        )
        for row in rows:
            if row.get("kind") not in KINDS or not row.get("project") or not row.get("path"):
                raise ValueError("Need artifact kind, project and path")
            db.execute(
                "INSERT INTO artifacts VALUES (?,?,?,?) ON CONFLICT(path,origin) DO UPDATE SET detail=excluded.detail,updated=excluded.updated",
                (row["path"], row.get("origin", "owner"), json.dumps(row, sort_keys=True), now),
            )
    return len(rows)


def catalog(
    query: str = "",
    project: str | None = None,
    kind: str | None = None,
    *,
    database: Path | None = None,
) -> list[Row]:
    path = assert_no_linklike_components(database or location())
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        raw = db.execute("SELECT detail, updated FROM artifacts ORDER BY path, origin").fetchall()
    rows = []
    dependents: dict[str, set[str]] = {}
    for detail, updated in raw:
        row = json.loads(detail)
        for dependency in row.get("uses", []):
            dependents.setdefault(dependency, set()).add(row["path"])
        rows.append({**row, "updated": updated})
    # Suppress generic discovery when the same path has a richer record.
    # Owner holds and actual verification receipts remain separate evidence.
    described = {
        (r["path"], r["kind"], r["project"]) for r in rows if r.get("origin") != "discovery"
    }
    selected = []
    for row in rows:
        if (
            row.get("origin") == "discovery"
            and (row["path"], row["kind"], row["project"]) in described
        ):
            continue
        if (project and row["project"] != project) or (kind and row["kind"] != kind):
            continue
        row["used_by"] = sorted(dependents.get(row["path"], set()))
        if query.casefold() not in json.dumps(row, ensure_ascii=False).casefold():
            continue
        if not row.get("copies") and not row.get("remote"):
            row["present"] = Path(row["path"]).exists()
        selected.append(row)
    return selected


def storage_record(args: argparse.Namespace) -> int:
    if args.storage_command == "catalog":
        rows = catalog(args.query, args.project, args.kind)
    else:
        p = assert_no_linklike_components(Path(args.path), allow_missing=False)
        row: Row = {
            "path": str(p),
            "project": args.project,
            "owner": args.owner,
            "kind": args.kind,
            "uses": [str(lexical_absolute(Path(x))) for x in args.uses],
            "hold": args.hold,
            "revision": args.revision,
            "origin": "owner",
        }
        record_many([row])
        rows = [row]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            state = r.get("status") or (
                "receipt" if r.get("copies") else "local" if r.get("present", True) else "missing"
            )
            print(
                json.dumps(
                    {
                        "project": r["project"],
                        "kind": r["kind"],
                        "state": state,
                        "path": r["path"],
                        "owner": r.get("owner"),
                        "hold": r.get("hold"),
                        "copies": r.get("copies", []),
                        "used_by": r.get("used_by", []),
                        "uses": r.get("uses", []),
                    }
                )
            )
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    view = commands.add_parser(
        "catalog", help="Find local artifacts, dependencies and archive receipts."
    )
    view.add_argument("query", nargs="?", default="")
    view.add_argument("--project")
    view.add_argument("--kind", choices=KINDS)
    add = commands.add_parser("record", help="Record local ownership and known dependencies.")
    add.add_argument("path")
    add.add_argument("--kind", required=True, choices=KINDS)
    add.add_argument("--project", required=True)
    add.add_argument("--owner", required=True)
    add.add_argument(
        "--uses", action="append", default=[], help="Path to a dependency. Repeatable."
    )
    add.add_argument("--hold", help="Retention reason or pending acceptance")
    add.add_argument("--revision")
    for parser in (add, view):
        parser.add_argument("--json", action="store_true")
        parser.set_defaults(func=storage_record, _skip_cli_history=True)
    from .snapshot_copy import snapshot_command

    snap = commands.add_parser(
        "snapshot", help="Make an independent clone-first scratch copy and catalog it."
    )
    snap.add_argument("source")
    snap.add_argument("destination")
    snap.add_argument("--project", required=True)
    snap.add_argument("--owner", required=True)
    snap.add_argument(
        "--require-clone", action="store_true", help="Fail instead of allocating a full copy."
    )
    snap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Skip this exact basename at any depth. Repeatable.",
    )
    snap.set_defaults(func=snapshot_command, _skip_cli_history=True)
