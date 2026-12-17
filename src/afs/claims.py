"""Path/repo claims with lease expiry for swarm coordination.

Store: ``<context>/.afs/claims.sqlite3``. Markdown board holds remain
human-facing; this SQLite layer is the race-safe machine record.
"""

from __future__ import annotations

import json
import ntpath
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .context_layout import AFS_STATE_DIR
from .path_safety import assert_no_linklike_components
from .sqlite_store import open_sqlite
from .state_machines import CLAIM_TRANSITIONS, ClaimStatus, validate_transition

SCHEMA_VERSION = 2
_MIN_READABLE_SCHEMA_VERSION = 1
DB_FILENAME = "claims.sqlite3"
DEFAULT_LEASE_SECONDS = 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    repo TEXT NOT NULL DEFAULT '',
    branch TEXT NOT NULL DEFAULT '',
    paths_json TEXT NOT NULL,
    lease_until TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    fencing_token INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_status_lease
    ON claims(status, lease_until);
CREATE INDEX IF NOT EXISTS idx_claims_agent
    ON claims(agent);
"""


class ClaimConflict(RuntimeError):
    """Raised when paths overlap an active claim held by another agent."""

    def __init__(
        self, conflicts: list[dict[str, Any]], message: str | None = None
    ) -> None:
        self.conflicts = conflicts
        super().__init__(
            message or f"path claim conflict: {len(conflicts)} overlapping claim(s)"
        )


@dataclass
class Claim:
    claim_id: str
    agent: str
    repo: str = ""
    branch: str = ""
    paths: list[str] | None = None
    lease_until: str = ""
    status: str = "active"
    fencing_token: int = 0
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.paths is None:
            self.paths = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "agent": self.agent,
            "repo": self.repo,
            "branch": self.branch,
            "paths": list(self.paths or []),
            "lease_until": self.lease_until,
            "status": self.status,
            "fencing_token": self.fencing_token,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict[str, Any]) -> Claim:
        data = dict(row)
        paths = json.loads(data.get("paths_json") or "[]")
        if not isinstance(paths, list):
            paths = []
        return cls(
            claim_id=str(data.get("claim_id") or ""),
            agent=str(data.get("agent") or ""),
            repo=str(data.get("repo") or ""),
            branch=str(data.get("branch") or ""),
            paths=[str(p) for p in paths],
            lease_until=str(data.get("lease_until") or ""),
            status=str(data.get("status") or "active"),
            fencing_token=int(data.get("fencing_token") or 0),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _normalize_paths(paths: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        path = str(raw).strip().replace("\\", "/")
        if not path:
            continue
        if path.startswith("/") or ntpath.splitdrive(path)[0] or ".." in path.split("/"):
            raise ValueError(f"claim path must be repository-relative: {raw}")
        path = "/".join(part for part in path.split("/") if part not in {"", "."}) or "."
        key = path.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(path)
    if not normalized:
        raise ValueError("at least one path is required")
    return normalized


def paths_overlap(a: list[str], b: list[str]) -> bool:
    """Compare canonical paths conservatively across case-sensitive and Windows clients."""
    if not a or not b:
        return False
    left = [p.casefold() for p in _normalize_paths(a)]
    right = [p.casefold() for p in _normalize_paths(b)]
    for x in left:
        for y in right:
            if x == "." or y == "." or x == y or x.startswith(y + "/") or y.startswith(x + "/"):
                return True
    return False


class ClaimStore:
    """Per-context path/repo claim database."""

    def __init__(self, context_path: Path) -> None:
        self.context_path = context_path.expanduser().resolve()
        self.state_dir = self.context_path / AFS_STATE_DIR
        self.path = self.state_dir / DB_FILENAME

    def _connect_readonly(self) -> sqlite3.Connection | None:
        assert_no_linklike_components(self.path)
        if not self.path.exists():
            return None
        connection = open_sqlite(
            self.path,
            read_only=True,
            busy_timeout_ms=5000,
            immutable_if_no_wal=True,
            isolation_level=None,
        )
        try:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"claims store at {self.path} has schema v{version}; "
                    f"this AFS understands v{SCHEMA_VERSION}"
                )
            if version < _MIN_READABLE_SCHEMA_VERSION:
                connection.close()
                return None
        except Exception:
            connection.close()
            raise
        return connection

    def _connect(self) -> sqlite3.Connection:
        existed = self.path.exists() or self.path.is_symlink()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        assert_no_linklike_components(self.state_dir, allow_missing=False)
        if existed:
            assert_no_linklike_components(
                self.path, boundary=self.state_dir, allow_missing=False
            )
        connection = open_sqlite(
            self.path,
            busy_timeout_ms=5000,
            isolation_level=None,
        )
        try:
            initialized = self._ensure_schema(connection)
            if not existed or initialized:
                try:
                    self.path.chmod(0o600)
                except OSError:
                    pass
        except Exception:
            connection.close()
            raise
        return connection

    def _ensure_schema(self, connection: sqlite3.Connection) -> bool:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"claims store at {self.path} has schema v{version}; "
                f"this AFS understands v{SCHEMA_VERSION}"
            )
        if version == 0:
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.executescript(
                f"BEGIN IMMEDIATE;{_SCHEMA}PRAGMA user_version={SCHEMA_VERSION};COMMIT;"
            )
            return True
        if version < SCHEMA_VERSION:
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("BEGIN IMMEDIATE")
            try:
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(claims)").fetchall()
                }
                if "fencing_token" not in columns:
                    connection.execute(
                        "ALTER TABLE claims "
                        "ADD COLUMN fencing_token INTEGER NOT NULL DEFAULT 0"
                    )
                connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            return True
        return False

    def _expire_unlocked(self, connection: sqlite3.Connection, now: datetime) -> int:
        cursor = connection.execute(
            "UPDATE claims SET status='expired', updated_at=? "
            "WHERE status='active' AND lease_until<?",
            (_iso(now), _iso(now)),
        )
        return int(cursor.rowcount or 0)

    def claim(
        self,
        agent: str,
        paths: list[str],
        *,
        repo: str = "",
        branch: str = "",
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        claim_id: str | None = None,
    ) -> Claim:
        agent_name = str(agent).strip()
        if not agent_name:
            raise ValueError("agent is required")
        normalized = _normalize_paths(paths)
        if lease_seconds < 30:
            raise ValueError("lease_seconds must be at least 30")
        now = _now()
        lease_until = _iso(now + timedelta(seconds=lease_seconds))
        new_id = (claim_id or "").strip() or f"claim-{uuid.uuid4().hex[:12]}"
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                rows = connection.execute(
                    "SELECT * FROM claims WHERE status='active'"
                ).fetchall()
                active = [Claim.from_row(row) for row in rows]
                conflicts = [
                    other.to_dict()
                    for other in active
                    if other.agent != agent_name
                    and paths_overlap(normalized, other.paths or [])
                ]
                if conflicts:
                    raise ClaimConflict(conflicts)
                next_token = (
                    int(
                        connection.execute(
                            "SELECT COALESCE(MAX(fencing_token), 0) FROM claims"
                        ).fetchone()[0]
                    )
                    + 1
                )
                # Same agent overlapping paths: merge and extend in place with a fresh token.
                for other in active:
                    if other.agent == agent_name and paths_overlap(
                        normalized, other.paths or []
                    ):
                        merged = _normalize_paths([*(other.paths or []), *normalized])
                        connection.execute(
                            "UPDATE claims SET paths_json=?, repo=?, branch=?, "
                            "lease_until=?, fencing_token=?, updated_at=? "
                            "WHERE claim_id=?",
                            (
                                json.dumps(merged),
                                repo or other.repo,
                                branch or other.branch,
                                lease_until,
                                next_token,
                                _iso(now),
                                other.claim_id,
                            ),
                        )
                        connection.execute("COMMIT")
                        refreshed = connection.execute(
                            "SELECT * FROM claims WHERE claim_id=?",
                            (other.claim_id,),
                        ).fetchone()
                        return Claim.from_row(refreshed)
                connection.execute(
                    "INSERT INTO claims ("
                    "claim_id, agent, repo, branch, paths_json, lease_until, "
                    "status, fencing_token, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)",
                    (
                        new_id,
                        agent_name,
                        repo,
                        branch,
                        json.dumps(normalized),
                        lease_until,
                        next_token,
                        _iso(now),
                        _iso(now),
                    ),
                )
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            row = connection.execute(
                "SELECT * FROM claims WHERE claim_id=?", (new_id,)
            ).fetchone()
            return Claim.from_row(row)

    def renew(
        self,
        claim_id: str,
        *,
        agent: str,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        fencing_token: int | None = None,
    ) -> Claim:
        agent_name = str(agent).strip()
        if not agent_name:
            raise ValueError("agent is required")
        if lease_seconds < 30:
            raise ValueError("lease_seconds must be at least 30")
        now = _now()
        lease_until = _iso(now + timedelta(seconds=lease_seconds))
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                row = connection.execute(
                    "SELECT * FROM claims WHERE claim_id=? AND status='active'",
                    (claim_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(f"active claim not found: {claim_id}")
                claim = Claim.from_row(row)
                if claim.agent != agent_name:
                    raise PermissionError(
                        f"claim {claim_id} is owned by {claim.agent}, not {agent_name}"
                    )
                if fencing_token is not None:
                    cursor = connection.execute(
                        "UPDATE claims SET lease_until=?, updated_at=? "
                        "WHERE claim_id=? AND status='active' AND fencing_token=?",
                        (lease_until, _iso(now), claim_id, int(fencing_token)),
                    )
                    if cursor.rowcount == 0:
                        raise ClaimConflict(
                            [claim.to_dict()],
                            message=(
                                f"stale fencing token for claim {claim_id}: "
                                f"expected {claim.fencing_token}, got {fencing_token}"
                            ),
                        )
                else:
                    connection.execute(
                        "UPDATE claims SET lease_until=?, updated_at=? "
                        "WHERE claim_id=? AND status='active'",
                        (lease_until, _iso(now), claim_id),
                    )
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            refreshed = connection.execute(
                "SELECT * FROM claims WHERE claim_id=?", (claim_id,)
            ).fetchone()
            return Claim.from_row(refreshed)

    def release(
        self,
        claim_id: str,
        *,
        agent: str,
        fencing_token: int | None = None,
    ) -> Claim:
        agent_name = str(agent).strip()
        if not agent_name:
            raise ValueError("agent is required")
        now = _now()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                row = connection.execute(
                    "SELECT * FROM claims WHERE claim_id=?", (claim_id,)
                ).fetchone()
                if row is None:
                    raise LookupError(f"claim not found: {claim_id}")
                claim = Claim.from_row(row)
                if claim.agent != agent_name:
                    raise PermissionError(
                        f"claim {claim_id} is owned by {claim.agent}, not {agent_name}"
                    )
                validate_transition(
                    claim.status,
                    ClaimStatus.RELEASED,
                    CLAIM_TRANSITIONS,
                    entity="claim",
                    allow_same=False,
                )
                if fencing_token is not None:
                    cursor = connection.execute(
                        "UPDATE claims SET status='released', updated_at=? "
                        "WHERE claim_id=? AND status='active' AND fencing_token=?",
                        (_iso(now), claim_id, int(fencing_token)),
                    )
                    if cursor.rowcount == 0:
                        raise ClaimConflict(
                            [claim.to_dict()],
                            message=(
                                f"stale fencing token for claim {claim_id}: "
                                f"expected {claim.fencing_token}, got {fencing_token}"
                            ),
                        )
                else:
                    connection.execute(
                        "UPDATE claims SET status='released', updated_at=? "
                        "WHERE claim_id=? AND status='active'",
                        (_iso(now), claim_id),
                    )
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            refreshed = connection.execute(
                "SELECT * FROM claims WHERE claim_id=?", (claim_id,)
            ).fetchone()
            return Claim.from_row(refreshed)

    def list_active(self, *, agent: str | None = None) -> list[Claim]:
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            sql = "SELECT * FROM claims WHERE status='active' AND lease_until>=?"
            now = _iso(_now())
            if agent:
                rows = connection.execute(
                    sql + " AND agent=? ORDER BY created_at", (now, agent.strip())
                )
            else:
                rows = connection.execute(sql + " ORDER BY created_at", (now,))
            return [Claim.from_row(row) for row in rows]

    def conflicts(self, paths: list[str], *, agent: str = "") -> list[Claim]:
        normalized = _normalize_paths(paths)
        active = self.list_active()
        return [
            claim
            for claim in active
            if (not agent or claim.agent != agent)
            and paths_overlap(normalized, claim.paths or [])
        ]
