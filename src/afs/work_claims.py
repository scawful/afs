"""Atomic work claiming for agent-jobs and tasks.

Store: ``<context>/.afs/work_claims.sqlite3``. Markdown queues remain the human
source of truth; this layer serializes who may claim a work id.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from .context_layout import AFS_STATE_DIR
from .path_safety import assert_no_linklike_components
from .sqlite_store import open_sqlite
from .state_machines import WORK_CLAIM_TRANSITIONS, WorkClaimStatus, validate_transition

SCHEMA_VERSION = 2
_MIN_READABLE_SCHEMA_VERSION = 1
DB_FILENAME = "work_claims.sqlite3"
DEFAULT_LEASE_SECONDS = 3600
WorkKind = Literal["agent_job", "task"]
VALID_KINDS = frozenset({"agent_job", "task"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS work_claims (
    kind TEXT NOT NULL,
    work_id TEXT NOT NULL,
    claimant TEXT NOT NULL DEFAULT '',
    lease_until TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    fencing_token INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (kind, work_id)
);
CREATE INDEX IF NOT EXISTS idx_work_claims_status
    ON work_claims(status, lease_until);
"""


class WorkClaimConflict(RuntimeError):
    def __init__(self, existing: dict[str, Any], message: str | None = None) -> None:
        self.existing = existing
        super().__init__(
            message
            or (
                f"work already claimed by {existing.get('claimant')} "
                f"until {existing.get('lease_until')}"
            )
        )


@dataclass
class WorkClaim:
    kind: str
    work_id: str
    claimant: str = ""
    lease_until: str = ""
    status: str = "open"
    fencing_token: int = 0
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "work_id": self.work_id,
            "claimant": self.claimant,
            "lease_until": self.lease_until,
            "status": self.status,
            "fencing_token": self.fencing_token,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict[str, Any]) -> WorkClaim:
        data = dict(row)
        return cls(
            kind=str(data.get("kind") or ""),
            work_id=str(data.get("work_id") or ""),
            claimant=str(data.get("claimant") or ""),
            lease_until=str(data.get("lease_until") or ""),
            status=str(data.get("status") or "open"),
            fencing_token=int(data.get("fencing_token") or 0),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _validate_kind(kind: str) -> str:
    value = str(kind).strip()
    if value not in VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}")
    return value


class WorkClaimStore:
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
                    f"work claims store at {self.path} has schema v{version}; "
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
                f"work claims store at {self.path} has schema v{version}; "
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
                    for row in connection.execute(
                        "PRAGMA table_info(work_claims)"
                    ).fetchall()
                }
                if "fencing_token" not in columns:
                    connection.execute(
                        "ALTER TABLE work_claims "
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
            "UPDATE work_claims SET status='open', claimant='', lease_until='', "
            "updated_at=? WHERE status='claimed' AND lease_until!='' AND lease_until<?",
            (_iso(now), _iso(now)),
        )
        return int(cursor.rowcount or 0)

    def claim_work(
        self,
        agent: str,
        kind: str,
        work_id: str,
        *,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
    ) -> WorkClaim:
        with self.claiming(agent, kind, work_id, lease_seconds=lease_seconds) as claim:
            return claim

    @contextmanager
    def claiming(
        self,
        agent: str,
        kind: str,
        work_id: str,
        *,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
    ) -> Iterator[WorkClaim]:
        """Commit a lease only after the authoritative queue accepts the claim."""
        agent_name = str(agent).strip()
        if not agent_name:
            raise ValueError("agent is required")
        work_kind = _validate_kind(kind)
        wid = str(work_id).strip()
        if not wid:
            raise ValueError("work_id is required")
        if lease_seconds < 30:
            raise ValueError("lease_seconds must be at least 30")
        now = _now()
        lease_until = _iso(now + timedelta(seconds=lease_seconds))
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                row = connection.execute(
                    "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                    (work_kind, wid),
                ).fetchone()
                if row is not None:
                    existing = WorkClaim.from_row(row)
                    if (
                        existing.status == "claimed"
                        and existing.claimant
                        and existing.claimant != agent_name
                    ):
                        raise WorkClaimConflict(existing.to_dict())
                stamp = _iso(now)
                next_token = (
                    int(
                        connection.execute(
                            "SELECT COALESCE(MAX(fencing_token), 0) FROM work_claims"
                        ).fetchone()[0]
                    )
                    + 1
                )
                connection.execute(
                    "INSERT INTO work_claims ("
                    "kind, work_id, claimant, lease_until, status, fencing_token, "
                    "created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, 'claimed', ?, ?, ?) "
                    "ON CONFLICT(kind, work_id) DO UPDATE SET "
                    "claimant=excluded.claimant, lease_until=excluded.lease_until, "
                    "status='claimed', fencing_token=excluded.fencing_token, "
                    "updated_at=excluded.updated_at",
                    (work_kind, wid, agent_name, lease_until, next_token, stamp, stamp),
                )
                refreshed = connection.execute(
                    "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                    (work_kind, wid),
                ).fetchone()
                yield WorkClaim.from_row(refreshed)
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")

    def renew(
        self,
        kind: str,
        work_id: str,
        *,
        agent: str,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        fencing_token: int | None = None,
    ) -> WorkClaim:
        agent_name = str(agent).strip()
        if not agent_name:
            raise ValueError("agent is required")
        work_kind = _validate_kind(kind)
        wid = str(work_id).strip()
        if not wid:
            raise ValueError("work_id is required")
        if lease_seconds < 30:
            raise ValueError("lease_seconds must be at least 30")
        now = _now()
        lease_until = _iso(now + timedelta(seconds=lease_seconds))
        assert_no_linklike_components(self.path)
        if not self.path.exists():
            raise LookupError(f"active work claim not found: {work_kind}/{wid}")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                row = connection.execute(
                    "SELECT * FROM work_claims "
                    "WHERE kind=? AND work_id=? AND status='claimed'",
                    (work_kind, wid),
                ).fetchone()
                if row is None:
                    raise LookupError(f"active work claim not found: {work_kind}/{wid}")
                claim = WorkClaim.from_row(row)
                if claim.claimant != agent_name:
                    raise PermissionError(
                        f"work claim held by {claim.claimant}, not {agent_name}"
                    )
                if fencing_token is not None:
                    cursor = connection.execute(
                        "UPDATE work_claims SET lease_until=?, updated_at=? "
                        "WHERE kind=? AND work_id=? AND status='claimed' "
                        "AND fencing_token=?",
                        (lease_until, _iso(now), work_kind, wid, int(fencing_token)),
                    )
                    if cursor.rowcount == 0:
                        raise WorkClaimConflict(
                            claim.to_dict(),
                            message=(
                                f"stale fencing token for work claim {work_kind}/{wid}: "
                                f"expected {claim.fencing_token}, got {fencing_token}"
                            ),
                        )
                else:
                    connection.execute(
                        "UPDATE work_claims SET lease_until=?, updated_at=? "
                        "WHERE kind=? AND work_id=? AND status='claimed'",
                        (lease_until, _iso(now), work_kind, wid),
                    )
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            refreshed = connection.execute(
                "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                (work_kind, wid),
            ).fetchone()
            return WorkClaim.from_row(refreshed)

    def release(
        self,
        kind: str,
        work_id: str,
        *,
        agent: str,
        fencing_token: int | None = None,
    ) -> WorkClaim:
        agent_name = str(agent).strip()
        work_kind = _validate_kind(kind)
        wid = str(work_id).strip()
        now = _now()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_unlocked(connection, now)
                row = connection.execute(
                    "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                    (work_kind, wid),
                ).fetchone()
                if row is None:
                    raise LookupError(f"work claim not found: {work_kind}/{wid}")
                claim = WorkClaim.from_row(row)
                if claim.claimant and claim.claimant != agent_name:
                    raise PermissionError(
                        f"work claim held by {claim.claimant}, not {agent_name}"
                    )
                if fencing_token is not None:
                    if (
                        claim.status != WorkClaimStatus.CLAIMED
                        or claim.fencing_token != int(fencing_token)
                    ):
                        raise WorkClaimConflict(
                            claim.to_dict(),
                            message=(
                                f"stale fencing token for work claim {work_kind}/{wid}: "
                                f"status={claim.status}, expected {claim.fencing_token}, "
                                f"got {fencing_token}"
                            ),
                        )
                    cursor = connection.execute(
                        "UPDATE work_claims SET status='open', claimant='', lease_until='', "
                        "updated_at=? WHERE kind=? AND work_id=? AND status='claimed' "
                        "AND fencing_token=?",
                        (_iso(now), work_kind, wid, int(fencing_token)),
                    )
                    if cursor.rowcount == 0:
                        raise WorkClaimConflict(
                            claim.to_dict(),
                            message=(
                                f"stale fencing token for work claim {work_kind}/{wid}: "
                                f"expected {claim.fencing_token}, got {fencing_token}"
                            ),
                        )
                else:
                    validate_transition(
                        claim.status,
                        WorkClaimStatus.OPEN,
                        WORK_CLAIM_TRANSITIONS,
                        entity="work claim",
                        allow_same=True,
                    )
                    connection.execute(
                        "UPDATE work_claims SET status='open', claimant='', lease_until='', "
                        "updated_at=? WHERE kind=? AND work_id=?",
                        (_iso(now), work_kind, wid),
                    )
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            refreshed = connection.execute(
                "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                (work_kind, wid),
            ).fetchone()
            return WorkClaim.from_row(refreshed)

    def clear(self, kind: str, work_id: str) -> bool:
        """Release any active claim on *kind*/*work_id* without creating the store."""
        work_kind = _validate_kind(kind)
        wid = str(work_id).strip()
        assert_no_linklike_components(self.path)
        if not self.path.exists():
            return False
        now = _iso(_now())
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE work_claims SET status='open', claimant='', lease_until='', "
                "updated_at=? WHERE kind=? AND work_id=? AND status='claimed'",
                (now, work_kind, wid),
            )
            return int(cursor.rowcount or 0) > 0

    def list_claimed(self, *, kind: str | None = None) -> list[WorkClaim]:
        validated_kind = _validate_kind(kind) if kind else None
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            sql = "SELECT * FROM work_claims WHERE status='claimed' AND lease_until>=?"
            now = _iso(_now())
            if validated_kind:
                rows = connection.execute(
                    sql + " AND kind=? ORDER BY updated_at", (now, validated_kind)
                )
            else:
                rows = connection.execute(sql + " ORDER BY updated_at", (now,))
            return [WorkClaim.from_row(row) for row in rows]

    def get(self, kind: str, work_id: str) -> WorkClaim | None:
        work_kind = _validate_kind(kind)
        wid = str(work_id).strip()
        readonly = self._connect_readonly()
        if readonly is None:
            return None
        with closing(readonly) as connection:
            row = connection.execute(
                "SELECT * FROM work_claims WHERE kind=? AND work_id=?",
                (work_kind, wid),
            ).fetchone()
        if row is None:
            return None
        claim = WorkClaim.from_row(row)
        if claim.status == "claimed" and claim.lease_until and claim.lease_until < _iso(_now()):
            return WorkClaim(
                kind=claim.kind,
                work_id=claim.work_id,
                claimant="",
                lease_until="",
                status="open",
                fencing_token=claim.fencing_token,
                created_at=claim.created_at,
                updated_at=claim.updated_at,
            )
        return claim
