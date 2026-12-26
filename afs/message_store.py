"""SQLite store for inter-agent messages.

Scratchpad and handoff documents stay files: agents read those paths
directly. Mail does not. A message is a row with a recipient index, an
ack label (``unread`` / ``read`` / ``done``), and ``reply_to`` for the
thread. Listing an inbox is a query, not a scan of one JSON file per
message.

Legacy ``<agent>/<id>.json`` and ``.acks/<id>.json`` files are imported
once. New messages are not written back out as JSON.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .path_safety import assert_no_linklike_components
from .sqlite_store import open_sqlite

SCHEMA_VERSION = 3
_MIN_READABLE_SCHEMA_VERSION = 2
_IN_CLAUSE_BATCH_SIZE = 500
DB_FILENAME = "messages.sqlite3"
ACK_STATUSES = frozenset({"read", "done"})
_BROADCAST_TOKENS = frozenset({"all", "*", "everyone"})
_RECIPIENT_SEPARATORS = re.compile(r"[,/;]+")

# Only known informational types can age out of the active inbox. Keep
# replies, explicit action fields and unknown types visible by default.
_ROUTINE_DAYS = {"status": 7, "info": 14, "claim": 30, "release": 30}
_AGE_SQL = "CASE lower(trim(msg_type)) " + " ".join(
    f"WHEN '{kind}' THEN {days}" for kind, days in _ROUTINE_DAYS.items()
) + " END"
_ACTION_SQL = """(
    lower(trim(msg_type)) IN ('ask','task','blocker','urgent','action','question','assignment')
    OR lower(msg_type) LIKE '%request%'
    OR lower(msg_type) LIKE '%handoff%'
    OR lower(replace(trim(msg_type),'_','-')) LIKE '%-ask'
    OR CASE WHEN json_valid(payload_json) THEN (
        json_type(payload_json,'$.ask') IS NOT NULL
        OR json_type(payload_json,'$.request') IS NOT NULL
        OR json_type(payload_json,'$.handoff') IS NOT NULL
        OR json_type(payload_json,'$.blocker') IS NOT NULL
        OR json_type(payload_json,'$.action_required') IS NOT NULL
        OR json_type(payload_json,'$.urgent') IS NOT NULL
        OR coalesce(lower(json_extract(payload_json,'$.priority')) IN ('urgent','critical','p0'),0)
    ) ELSE 1 END
)"""
# Some imported timestamps have YYYYMMDD dates. Normalize without rewriting history.
_STAMP_SQL = """CASE WHEN substr(timestamp,9,1)='T' THEN
    substr(timestamp,1,4)||'-'||substr(timestamp,5,2)||'-'||substr(timestamp,7)
    ELSE timestamp END"""
_AUTO_SQL = f"""CASE WHEN reply_to IS NULL AND ({_AGE_SQL}) IS NOT NULL
    AND julianday({_STAMP_SQL}) <= julianday(?) - ({_AGE_SQL})
    THEN NOT {_ACTION_SQL} AND (
        NOT EXISTS (SELECT 1 FROM message_recipients WHERE message_id=messages.id AND token=?)
        OR EXISTS (SELECT 1 FROM message_acks WHERE message_id=messages.id AND by_norm=?)
    ) ELSE 0 END"""


def delivery_category(to: str | None, recipient: str) -> str:
    tokens = {normalize_agent_name(raw) for raw in _RECIPIENT_SEPARATORS.split(to or "")}
    if recipient in tokens:
        return "direct"
    return "broadcast" if to is None or tokens & _BROADCAST_TOKENS else "inherited"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    from_agent TEXT NOT NULL,
    from_norm TEXT NOT NULL,
    to_raw TEXT,
    broadcast INTEGER NOT NULL DEFAULT 0,
    msg_type TEXT NOT NULL,
    topic TEXT,
    payload_json TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    expires_at TEXT,
    scope_id TEXT NOT NULL DEFAULT '',
    reply_to TEXT,
    revision INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_messages_from_ts ON messages(from_agent, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_scope_ts ON messages(scope_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_reply_to ON messages(reply_to);
CREATE INDEX IF NOT EXISTS idx_messages_expires_at ON messages(expires_at);

CREATE TABLE IF NOT EXISTS message_recipients (
    message_id TEXT NOT NULL,
    token TEXT NOT NULL,
    family TEXT NOT NULL,
    PRIMARY KEY (message_id, token)
);
CREATE INDEX IF NOT EXISTS idx_recipients_token ON message_recipients(token);
CREATE INDEX IF NOT EXISTS idx_recipients_family ON message_recipients(family);

CREATE TABLE IF NOT EXISTS message_acks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    by_norm TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_acks_message ON message_acks(message_id, by_norm);
CREATE INDEX IF NOT EXISTS idx_acks_by_norm_status ON message_acks(by_norm, status);

CREATE TABLE IF NOT EXISTS subscriptions (
    agent_name TEXT PRIMARY KEY,
    topics_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ttl_hours INTEGER
);

CREATE TABLE IF NOT EXISTS sessions (
    host TEXT NOT NULL,
    session_id TEXT NOT NULL,
    scope_id TEXT NOT NULL DEFAULT '',
    cwd TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    registered_at TEXT NOT NULL,
    extra_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (host, session_id)
);
CREATE INDEX IF NOT EXISTS idx_sessions_host_reg ON sessions(host, registered_at);

CREATE TABLE IF NOT EXISTS delivery_claims (
    host TEXT NOT NULL,
    session_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL,
    PRIMARY KEY (host, session_id, message_id)
);

CREATE TABLE IF NOT EXISTS store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def normalize_agent_name(name: str) -> str:
    """Comparable agent label. Kept aligned with ``hivemind.normalize_agent_name``."""
    return re.sub(r"[\s_]+", "-", str(name).strip().lower()).strip("-")


def _family(name: str) -> str:
    return name.split("-", 1)[0]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MessageStoreError(RuntimeError):
    """The message database cannot be read or written."""


class MessageStore:
    """One database per message-mount root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / DB_FILENAME

    def _connect_readonly(self) -> sqlite3.Connection | None:
        if not self.path.exists() and not self.path.is_symlink():
            return None
        assert_no_linklike_components(self.root, allow_missing=False)
        assert_no_linklike_components(self.path, boundary=self.root, allow_missing=False)
        try:
            connection = open_sqlite(
                self.path,
                read_only=True,
                busy_timeout_ms=5000,
                immutable_if_no_wal=True,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise MessageStoreError(f"message store cannot be opened at {self.path}: {exc}") from exc
        try:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise MessageStoreError(
                    f"message store at {self.path} has schema v{version}; "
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
        self.root.mkdir(parents=True, exist_ok=True)
        assert_no_linklike_components(self.root, allow_missing=False)
        if existed:
            assert_no_linklike_components(self.path, boundary=self.root, allow_missing=False)
        try:
            connection = open_sqlite(
                self.path,
                busy_timeout_ms=5000,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise MessageStoreError(f"message store cannot be opened at {self.path}: {exc}") from exc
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
            raise MessageStoreError(
                f"message store at {self.path} has schema v{version}; "
                f"this AFS understands v{SCHEMA_VERSION}"
            )
        if version < SCHEMA_VERSION:
            mark_clean = version == 0 and not self.has_legacy_files()
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                f"BEGIN IMMEDIATE;{_SCHEMA}PRAGMA user_version={SCHEMA_VERSION};COMMIT;"
            )
            if mark_clean:
                _set_meta(connection, "legacy_import", "1")
                _set_meta(connection, "mailbox_sidecars_import", "1")
            return True
        return False

    def has_legacy_files(self) -> bool:
        """Return True when legacy JSON queue or sidecar entries exist."""
        if not self.root.exists():
            return False
        for sidecar in (".acks", ".subscriptions", ".sessions"):
            candidate = self.root / sidecar
            if candidate.exists() or candidate.is_symlink():
                return True
        for child in self.root.iterdir():
            name = child.name
            if name.startswith(".") or name == DB_FILENAME:
                continue
            if name.endswith(("-wal", "-shm", "-journal")):
                continue
            if child.is_symlink() or child.is_dir():
                return True
        return False

    def ensure_imported(self) -> None:
        """Import legacy JSON once. Link-like queue entries are refused."""
        if not self.path.exists() and not self.path.is_symlink():
            if not self.has_legacy_files():
                return
        else:
            readonly = self._connect_readonly()
            if readonly is not None:
                with closing(readonly) as connection:
                    if (
                        _meta(connection, "legacy_import") == "1"
                        and _meta(connection, "mailbox_sidecars_import") == "1"
                    ):
                        return
        with closing(self._connect()) as connection:
            self._import_legacy(connection)

    def insert(self, message: Any) -> None:
        """Insert one message. ``message`` is a ``HivemindMessage``."""
        payload = message.payload if isinstance(message.payload, dict) else {}
        to_raw = message.to if isinstance(message.to, str) else None
        broadcast = 1 if to_raw is None else 0
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """
                    INSERT INTO messages (
                        id, from_agent, from_norm, to_raw, broadcast, msg_type,
                        topic, payload_json, timestamp, expires_at, scope_id, reply_to
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message.id,
                        message.from_agent,
                        normalize_agent_name(message.from_agent),
                        to_raw,
                        broadcast,
                        message.msg_type,
                        message.topic,
                        json.dumps(payload, ensure_ascii=False),
                        message.timestamp,
                        message.expires_at,
                        message.scope_id or "",
                        message.reply_to,
                    ),
                )
                self._insert_recipients(connection, message.id, to_raw)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise

    def get(self, message_id: str) -> dict[str, Any] | None:
        readonly = self._connect_readonly()
        if readonly is None:
            return None
        with closing(readonly) as connection:
            row = connection.execute(
                "SELECT * FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def update_fields(
        self,
        message_id: str,
        *,
        timestamp: str | None = None,
        expires_at: str | None = None,
    ) -> None:
        """Adjust stored clocks. Used by retention tests and repairs."""
        assignments: list[str] = ["revision = revision + 1"]
        params: list[Any] = []
        if timestamp is not None:
            assignments.append("timestamp = ?")
            params.append(timestamp)
        if expires_at is not None:
            assignments.append("expires_at = ?")
            params.append(expires_at)
        params.append(message_id)
        with closing(self._connect()) as connection:
            connection.execute(
                f"UPDATE messages SET {', '.join(assignments)} WHERE id = ?",
                params,
            )

    def query(
        self,
        *,
        from_agent: str | None = None,
        msg_type: str | None = None,
        topic: str | None = None,
        since_iso: str | None = None,
        now_iso: str | None = None,
        scope_ids: set[str] | None = None,
        include_unscoped: bool = True,
        require_scope: bool = False,
        recipient_norm: str | None = None,
        recipient_family: str | None = None,
        exclude_from_norm: str | None = None,
        include_broadcasts: bool = True,
        exclude_done_for: str | None = None,
        include_total: bool = False,
        category: str | None = None,
        mailbox: str = "active",
        prioritize: bool = False,
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        if scope_ids is not None and not scope_ids and not include_unscoped:
            return []
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            return self._query_on(
                connection,
                from_agent=from_agent,
                msg_type=msg_type,
                topic=topic,
                since_iso=since_iso,
                now_iso=now_iso,
                scope_ids=scope_ids,
                include_unscoped=include_unscoped,
                require_scope=require_scope,
                recipient_norm=recipient_norm,
                recipient_family=recipient_family,
                exclude_from_norm=exclude_from_norm,
                include_broadcasts=include_broadcasts,
                exclude_done_for=exclude_done_for,
                include_total=include_total,
                category=category,
                mailbox=mailbox,
                prioritize=prioritize,
                limit=limit,
            )

    def coordination_counts(self, scope: str, *, legacy: bool) -> list[dict[str, Any]]:
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            rows = connection.execute(f"""
                WITH ranked AS (
                    SELECT msg_type AS kind, id AS sample, {_STAMP_SQL} AS latest,
                           count(*) OVER (PARTITION BY msg_type) AS count,
                           row_number() OVER (
                               PARTITION BY msg_type ORDER BY julianday({_STAMP_SQL}) DESC, id DESC
                           ) AS pos
                    FROM messages WHERE scope_id=? OR (? AND scope_id='')
                )
                SELECT kind, sample, latest, count FROM ranked WHERE pos=1 ORDER BY count DESC, kind
            """, (scope, legacy))
            return [dict(row) for row in rows]

    def archive_inbox(
        self, recipient: str, *, apply: str | None = None, restore: str | None = None,
        **scope: Any,
    ) -> dict[str, Any]:
        """Preview, archive a reviewed selection, or restore a batch for one recipient."""
        if not recipient or (apply is not None and restore is not None):
            raise ValueError("provide a recipient and at most one archive operation")
        writing = apply is not None or restore is not None
        connection = self._connect() if writing else self._connect_readonly()
        if connection is None:
            return {"recipient": recipient, "count": 0}
        with closing(connection):
            # Closing rolls back on any exception, including a stale preview.
            connection.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
            rows = self._query_on(
                connection, recipient_norm=recipient, exclude_from_norm=recipient,
                exclude_done_for=None if restore is not None else recipient,
                archive_batch=restore, metadata_only=True, **scope,
            )
            ids = [row["id"] for row in rows]
            result: dict[str, Any] = {
                "recipient": recipient, "count": len(ids),
                "types": dict(Counter(row["msg_type"] for row in rows)),
            }
            if restore is not None:
                if not ids:
                    raise ValueError("no visible messages in that archive batch")
                connection.executemany(
                    "DELETE FROM message_archives WHERE by_norm=? AND batch=? AND message_id=?",
                    ((recipient, restore, mid) for mid in ids),
                )
                result["restored"] = restore
            else:
                selection = json.dumps([str(self.path), recipient, rows], sort_keys=True)
                digest = hashlib.sha256(selection.encode()).hexdigest()
                result["selection"] = digest
                if apply is not None:
                    if apply != digest or not ids:
                        raise ValueError("empty or changed inbox, preview again")
                    # Optional local view. Older stores stay readable without a migration.
                    connection.execute("""
                        CREATE TABLE IF NOT EXISTS message_archives (
                            by_norm TEXT NOT NULL, message_id TEXT NOT NULL,
                            batch TEXT NOT NULL, archived_at TEXT NOT NULL,
                            PRIMARY KEY (by_norm, message_id)
                        )
                    """)
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_archives_message ON message_archives(message_id)"
                    )
                    batch = uuid.uuid4().hex
                    now = _utcnow().isoformat()
                    connection.executemany(
                        "INSERT INTO message_archives VALUES (?, ?, ?, ?)",
                        ((recipient, mid, batch, now) for mid in ids),
                    )
                    result["batch"] = batch
            connection.execute("COMMIT")
            return result

    def _query_on(
        self,
        connection: sqlite3.Connection,
        *,
        from_agent: str | None = None,
        msg_type: str | None = None,
        topic: str | None = None,
        since_iso: str | None = None,
        now_iso: str | None = None,
        scope_ids: set[str] | None = None,
        include_unscoped: bool = True,
        require_scope: bool = False,
        recipient_norm: str | None = None,
        recipient_family: str | None = None,
        exclude_from_norm: str | None = None,
        include_broadcasts: bool = True,
        exclude_done_for: str | None = None,
        include_total: bool = False,
        category: str | None = None,
        mailbox: str = "active",
        prioritize: bool = False,
        limit: int = 0,
        archive_batch: str | None = None,
        metadata_only: bool = False,
    ) -> list[dict[str, Any]]:
        now = now_iso or _utcnow().isoformat()
        # Expired requests are reviewable without replaying old instructions.
        clauses = ["(expires_at IS NULL OR expires_at > ?)"]
        if mailbox == "expired":
            clauses = ["expires_at <= ?", _ACTION_SQL]
        elif mailbox == "archived" or archive_batch is not None:
            clauses = [f"(expires_at IS NULL OR expires_at > ? OR {_ACTION_SQL})"]
        params: list[Any] = [now]
        if mailbox not in {"active", "automatic", "archived", "expired"}:
            raise ValueError("unknown inbox view")
        if category is not None or not include_broadcasts:
            direct = "EXISTS (SELECT 1 FROM message_recipients WHERE message_id=messages.id AND token=?)"
            broadcast = """(broadcast=1 OR EXISTS (SELECT 1 FROM message_recipients
                WHERE message_id=messages.id AND token IN ('all','*','everyone')))"""
            if category is not None:
                if category not in {"direct", "broadcast", "inherited"} or not recipient_norm:
                    raise ValueError("invalid inbox category or recipient")
                clauses.append(f"CASE WHEN {direct} THEN 'direct' WHEN {broadcast} THEN 'broadcast' ELSE 'inherited' END = ?")
                params.extend((recipient_norm, category))
            if not include_broadcasts:
                clauses.append(f"NOT {broadcast}")
        if from_agent is not None:
            clauses.append("from_agent = ?")
            params.append(from_agent)
        if msg_type is not None:
            clauses.append("msg_type = ?")
            params.append(msg_type)
        if topic is not None:
            clauses.append("topic = ?")
            params.append(topic)
        if since_iso is not None:
            clauses.append("timestamp >= ?")
            params.append(since_iso)
        if require_scope:
            clauses.append("scope_id != ''")
        if scope_ids is not None:
            if not scope_ids and not include_unscoped:
                return []
            marks = ", ".join("?" for _ in scope_ids)
            scope_params = sorted(scope_ids)
            if include_unscoped:
                clauses.append(f"(scope_id IN ({marks}) OR scope_id = '')" if marks else "scope_id = ''")
            else:
                clauses.append(f"scope_id IN ({marks})")
            params.extend(scope_params)
        if recipient_norm is not None:
            family = recipient_family if recipient_family is not None else _family(recipient_norm)
            clauses.append(
                """
                (
                    broadcast = 1
                    OR EXISTS (
                        SELECT 1 FROM message_recipients AS r
                        WHERE r.message_id = messages.id
                          AND (
                            r.token = ?
                            OR r.family = ?
                            OR r.token = ?
                            OR r.token IN ('all', '*', 'everyone')
                          )
                    )
                )
                """
            )
            params.extend((recipient_norm, recipient_norm, family))
        if exclude_from_norm:
            clauses.append("from_norm != ?")
            params.append(exclude_from_norm)
        if exclude_done_for:
            # Build the recipient's done set once. A correlated lookup can
            # rescan every done ack per message. message_id is NOT NULL.
            clauses.append(
                """
                messages.id NOT IN (
                    SELECT message_id FROM message_acks
                    WHERE by_norm = ? AND status = 'done'
                )
                """
            )
            params.append(exclude_done_for)
        if mailbox == "automatic" or (exclude_done_for and mailbox == "active"):
            clauses.append(_AUTO_SQL if mailbox == "automatic" else f"NOT ({_AUTO_SQL})")
            params.extend((now, recipient_norm, recipient_norm))
        if exclude_done_for or archive_batch is not None or mailbox != "active":
            has_archive = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_archives'"
            ).fetchone()
            if archive_batch is not None:
                if not has_archive:
                    return []
                clauses.append(
                    "messages.id IN (SELECT message_id FROM message_archives "
                    "WHERE by_norm=? AND batch=?)"
                )
                params.extend((recipient_norm, archive_batch))
            elif mailbox == "archived":
                if not has_archive:
                    return []
                clauses.append("messages.id IN (SELECT message_id FROM message_archives WHERE by_norm=?)")
                params.append(recipient_norm)
            elif has_archive:
                clauses.append(
                    "messages.id NOT IN (SELECT message_id FROM message_archives WHERE by_norm=?)"
                )
                params.append(recipient_norm)
        where = " AND ".join(clauses)
        if metadata_only:
            return [dict(row) for row in connection.execute(
                f"SELECT id, revision, msg_type FROM messages WHERE {where} ORDER BY id", params
            )]
        if include_total:
            priority = f"{_ACTION_SQL} DESC," if prioritize else ""
            # Count and page the same snapshot. Keep large payloads out of
            # the window and sort, then fetch only the selected messages.
            sql = f"""
                WITH page AS (
                    SELECT rowid AS rid, COUNT(*) OVER () AS total
                    FROM messages WHERE {where}
                    ORDER BY {priority} julianday({_STAMP_SQL}) DESC, timestamp DESC, id DESC LIMIT ?
                )
                SELECT m.*, page.total FROM page JOIN messages AS m ON m.rowid = page.rid
                ORDER BY julianday({_STAMP_SQL}), m.timestamp, m.id
            """
            params.append(limit if limit > 0 else -1)
        elif limit > 0:
            sql = f"""
                SELECT * FROM (
                    SELECT * FROM messages
                    WHERE {where}
                    ORDER BY julianday({_STAMP_SQL}) DESC, timestamp DESC, id DESC
                    LIMIT ?
                )
                ORDER BY julianday({_STAMP_SQL}), timestamp, id
            """
            params.append(limit)
        else:
            sql = f"SELECT * FROM messages WHERE {where} ORDER BY julianday({_STAMP_SQL}), timestamp, id"
        rows = connection.execute(sql, params).fetchall()
        if include_total:
            return [{**_row_to_dict(row), "total": row["total"]} for row in rows]
        return [_row_to_dict(row) for row in rows]

    def acks(self, message_id: str) -> list[dict[str, str]]:
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            rows = connection.execute(
                """
                SELECT by_norm, status, note, at
                FROM message_acks
                WHERE message_id = ?
                ORDER BY id ASC
                """,
                (message_id,),
            ).fetchall()
        records: list[dict[str, str]] = []
        for row in rows:
            record = {"by": row["by_norm"], "status": row["status"], "at": row["at"]}
            if row["note"]:
                record["note"] = row["note"]
            records.append(record)
        return records

    def states_for(self, message_ids: list[str], recipient_norm: str) -> dict[str, str]:
        if not message_ids:
            return {}
        readonly = self._connect_readonly()
        if readonly is None:
            return {}
        with closing(readonly) as connection:
            return self._states_for_on(connection, message_ids, recipient_norm)

    def _states_for_on(
        self,
        connection: sqlite3.Connection,
        message_ids: list[str],
        recipient_norm: str,
    ) -> dict[str, str]:
        if not message_ids:
            return {}
        unique_ids = list(dict.fromkeys(message_ids))
        states: dict[str, str] = {}
        for start in range(0, len(unique_ids), _IN_CLAUSE_BATCH_SIZE):
            chunk = unique_ids[start : start + _IN_CLAUSE_BATCH_SIZE]
            marks = ", ".join("?" for _ in chunk)
            rows = connection.execute(
                f"""
                SELECT message_id, status FROM message_acks
                WHERE by_norm = ? AND message_id IN ({marks})
                """,
                (recipient_norm, *chunk),
            ).fetchall()
            for row in rows:
                current = states.get(row["message_id"], "unread")
                if row["status"] == "done" or current == "done":
                    states[row["message_id"]] = "done"
                else:
                    states[row["message_id"]] = "read"
        return states

    def ack_state(self, message_id: str, recipient_norm: str) -> str:
        readonly = self._connect_readonly()
        if readonly is None:
            return "unread"
        with closing(readonly) as connection:
            rows = connection.execute(
                """
                SELECT status FROM message_acks
                WHERE message_id = ? AND by_norm = ?
                """,
                (message_id, recipient_norm),
            ).fetchall()
        state = "unread"
        for row in rows:
            if row["status"] == "done":
                return "done"
            state = "read"
        return state

    def add_ack(
        self,
        message_id: str,
        by_norm: str,
        *,
        status: str,
        note: str,
        at: str,
    ) -> list[dict[str, str]]:
        if status not in ACK_STATUSES:
            raise ValueError(f"status must be one of {', '.join(sorted(ACK_STATUSES))}")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                found = connection.execute(
                    "SELECT 1 FROM messages WHERE id = ?",
                    (message_id,),
                ).fetchone()
                if found is None:
                    connection.execute("ROLLBACK")
                    raise KeyError(f"message not found: {message_id}")
                existing = connection.execute(
                    """
                    SELECT status, note FROM message_acks
                    WHERE message_id = ? AND by_norm = ?
                    """,
                    (message_id, by_norm),
                ).fetchall()
                redundant = any(
                    (row["status"] == status and row["note"] == note)
                    or (row["status"] == "done" and status == "read" and not note)
                    for row in existing
                )
                if redundant:
                    connection.execute("ROLLBACK")
                else:
                    connection.execute(
                        """
                        INSERT INTO message_acks (message_id, by_norm, status, note, at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (message_id, by_norm, status, note, at),
                    )
                    connection.execute(
                        "UPDATE messages SET revision = revision + 1 WHERE id = ?",
                        (message_id,),
                    )
                    connection.execute("COMMIT")
                rows = connection.execute(
                    """
                    SELECT by_norm, status, note, at
                    FROM message_acks
                    WHERE message_id = ?
                    ORDER BY id ASC
                    """,
                    (message_id,),
                ).fetchall()
            except KeyError:
                raise
            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        records: list[dict[str, str]] = []
        for row in rows:
            record = {"by": row["by_norm"], "status": row["status"], "at": row["at"]}
            if row["note"]:
                record["note"] = row["note"]
            records.append(record)
        return records

    def cleanup_stats(
        self,
        *,
        max_age_hours: int,
        now: datetime | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        current = now or _utcnow()
        now_iso = current.isoformat()
        cutoff_iso = datetime.fromtimestamp(
            current.timestamp() - (max_age_hours * 3600),
            tz=timezone.utc,
        ).isoformat()
        if dry_run:
            conn_obj = self._connect_readonly()
            if conn_obj is None:
                return {
                    "removed_count": 0,
                    "remaining_count": 0,
                    "expired_count": 0,
                    "aged_out_count": 0,
                    "oldest_remaining": None,
                    "per_agent": {},
                }
        else:
            conn_obj = self._connect()
        with closing(conn_obj) as connection:
            if not dry_run:
                connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT id, from_agent, timestamp, expires_at, to_raw, {_ACTION_SQL} AS actionable FROM messages"
            ).fetchall()
            removed_count = 0
            remaining_count = 0
            expired_count = 0
            aged_out_count = 0
            oldest_remaining: str | None = None
            per_agent: dict[str, dict[str, int]] = {}
            delete_ids: list[str] = []
            for row in rows:
                agent = str(row["from_agent"])
                stats = per_agent.setdefault(
                    agent,
                    {"removed": 0, "remaining": 0, "expired": 0, "aged_out": 0},
                )
                expired = bool(row["expires_at"]) and str(row["expires_at"]) <= now_iso
                awaiting = (row["to_raw"] is not None or row["actionable"]) and not _all_done(
                    connection, row["id"], row["to_raw"]
                )
                if row["actionable"] and awaiting:
                    expired = False
                aged_out = str(row["timestamp"]) < cutoff_iso and not awaiting
                if expired or aged_out:
                    delete_ids.append(str(row["id"]))
                    stats["removed"] += 1
                    removed_count += 1
                    if expired:
                        stats["expired"] += 1
                        expired_count += 1
                    if aged_out:
                        stats["aged_out"] += 1
                        aged_out_count += 1
                else:
                    stats["remaining"] += 1
                    remaining_count += 1
                    stamp = str(row["timestamp"])
                    if oldest_remaining is None or stamp < oldest_remaining:
                        oldest_remaining = stamp
            if not dry_run:
                try:
                    has_archive = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_archives'"
                    ).fetchone()
                    for message_id in delete_ids:
                        if has_archive:
                            connection.execute("DELETE FROM message_archives WHERE message_id=?", (message_id,))
                        connection.execute("DELETE FROM message_acks WHERE message_id = ?", (message_id,))
                        connection.execute(
                            "DELETE FROM message_recipients WHERE message_id = ?",
                            (message_id,),
                        )
                        connection.execute("DELETE FROM messages WHERE id = ?", (message_id,))
                    connection.execute("COMMIT")
                except Exception:
                    connection.execute("ROLLBACK")
                    raise
        return {
            "removed_count": removed_count,
            "remaining_count": remaining_count,
            "expired_count": expired_count,
            "aged_out_count": aged_out_count,
            "oldest_remaining": oldest_remaining,
            "per_agent": per_agent,
        }

    def upsert_subscription(
        self,
        agent_name: str,
        topics: list[str],
        *,
        created_at: str,
        updated_at: str,
        ttl_hours: int | None = None,
    ) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO subscriptions (agent_name, topics_json, created_at, updated_at, ttl_hours)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(agent_name) DO UPDATE SET
                    topics_json = excluded.topics_json,
                    updated_at = excluded.updated_at,
                    ttl_hours = excluded.ttl_hours
                """,
                (
                    agent_name,
                    json.dumps(list(topics), ensure_ascii=False),
                    created_at,
                    updated_at,
                    ttl_hours,
                ),
            )
        return {
            "agent_name": agent_name,
            "topics": list(topics),
            "created_at": created_at,
            "updated_at": updated_at,
            "ttl_hours": ttl_hours,
        }

    def get_subscription(self, agent_name: str) -> dict[str, Any] | None:
        readonly = self._connect_readonly()
        if readonly is None:
            return None
        with closing(readonly) as connection:
            row = connection.execute(
                "SELECT * FROM subscriptions WHERE agent_name = ?",
                (agent_name,),
            ).fetchone()
        if row is None:
            return None
        topics = json.loads(row["topics_json"] or "[]")
        if not isinstance(topics, list):
            topics = []
        return {
            "agent_name": row["agent_name"],
            "topics": [str(item) for item in topics],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "ttl_hours": row["ttl_hours"],
        }

    def upsert_session(self, record: dict[str, Any]) -> dict[str, Any]:
        host = str(record["host"])
        session_id = str(record["session_id"])
        known = {"host", "session_id", "scope_id", "cwd", "source", "registered_at"}
        extra = {key: value for key, value in record.items() if key not in known}
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    host, session_id, scope_id, cwd, source, registered_at, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(host, session_id) DO UPDATE SET
                    scope_id = excluded.scope_id,
                    cwd = excluded.cwd,
                    source = excluded.source,
                    registered_at = excluded.registered_at,
                    extra_json = excluded.extra_json
                """,
                (
                    host,
                    session_id,
                    str(record.get("scope_id", "") or ""),
                    str(record.get("cwd", "") or ""),
                    str(record.get("source", "") or ""),
                    str(record["registered_at"]),
                    json.dumps(extra, ensure_ascii=False),
                ),
            )
        return self.get_session(host, session_id) or dict(record)

    def get_session(self, host: str, session_id: str) -> dict[str, Any] | None:
        readonly = self._connect_readonly()
        if readonly is None:
            return None
        with closing(readonly) as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE host = ? AND session_id = ?",
                (host, session_id),
            ).fetchone()
        return _session_row(row) if row is not None else None

    def list_sessions(self, host: str, *, scope_id: str | None = None) -> list[dict[str, Any]]:
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            if scope_id is None:
                rows = connection.execute(
                    """
                    SELECT * FROM sessions
                    WHERE host = ?
                    ORDER BY registered_at DESC, session_id DESC
                    """,
                    (host,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM sessions
                    WHERE host = ? AND scope_id = ?
                    ORDER BY registered_at DESC, session_id DESC
                    """,
                    (host, scope_id),
                ).fetchall()
        return [_session_row(row) for row in rows if row is not None]

    def prune_sessions(self, *, retention_days: int) -> int:
        cutoff = datetime.fromtimestamp(
            _utcnow().timestamp() - retention_days * 86400,
            tz=timezone.utc,
        ).isoformat()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                stale = connection.execute(
                    "SELECT host, session_id FROM sessions WHERE registered_at < ?",
                    (cutoff,),
                ).fetchall()
                for row in stale:
                    connection.execute(
                        "DELETE FROM delivery_claims WHERE host = ? AND session_id = ?",
                        (row["host"], row["session_id"]),
                    )
                    connection.execute(
                        "DELETE FROM sessions WHERE host = ? AND session_id = ?",
                        (row["host"], row["session_id"]),
                    )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            return len(stale)

    def delivered_ids(self, host: str, session_id: str) -> set[str]:
        readonly = self._connect_readonly()
        if readonly is None:
            return set()
        with closing(readonly) as connection:
            rows = connection.execute(
                """
                SELECT message_id FROM delivery_claims
                WHERE host = ? AND session_id = ?
                """,
                (host, session_id),
            ).fetchall()
        return {str(row["message_id"]) for row in rows}

    def poll_hook_inbox(
        self,
        host: str,
        session_id: str,
        *,
        recipient_norm: str,
        recipient_family: str,
        scope_ids: set[str] | None = None,
        include_unscoped: bool = True,
        require_scope: bool = False,
    ) -> tuple[bool, dict[str, Any] | None, set[str], list[dict[str, Any]], dict[str, str]]:
        """Read session, delivery claims, and inbox rows in one read-only open.

        Returns ``(ready, session, delivered_ids, rows, states)``. When
        ``ready`` is False, callers must run ``ensure_imported()`` first.
        """
        readonly = self._connect_readonly()
        if readonly is None:
            if self.path.exists() or self.path.is_symlink() or self.has_legacy_files():
                return False, None, set(), [], {}
            return True, None, set(), [], {}
        with closing(readonly) as connection:
            if (
                _meta(connection, "legacy_import") != "1"
                or _meta(connection, "mailbox_sidecars_import") != "1"
            ):
                return False, None, set(), [], {}
            session_row = connection.execute(
                "SELECT * FROM sessions WHERE host = ? AND session_id = ?",
                (host, session_id),
            ).fetchone()
            if session_row is None:
                return True, None, set(), [], {}
            record = _session_row(session_row)
            since_iso = str(record.get("registered_at") or "") or None
            claim_rows = connection.execute(
                "SELECT message_id FROM delivery_claims WHERE host = ? AND session_id = ?",
                (host, session_id),
            ).fetchall()
            delivered = {str(row["message_id"]) for row in claim_rows}
            rows = self._query_on(
                connection,
                since_iso=since_iso,
                scope_ids=scope_ids,
                include_unscoped=include_unscoped,
                require_scope=require_scope,
                recipient_norm=recipient_norm,
                recipient_family=recipient_family,
                include_broadcasts=True,
                exclude_from_norm=recipient_norm,
                exclude_done_for=recipient_norm,
                limit=0,
            )
            states = self._states_for_on(
                connection, [str(row["id"]) for row in rows], recipient_norm
            )
            return True, record, delivered, rows, states

    def claim_delivery(self, host: str, session_id: str, message_id: str, *, claimed_at: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO delivery_claims (host, session_id, message_id, claimed_at)
                VALUES (?, ?, ?, ?)
                """,
                (host, session_id, message_id, claimed_at),
            )
            return int(cursor.rowcount or 0) > 0

    def iter_inventory(self) -> list[dict[str, Any]]:
        """Lightweight rows for watchers that used to stat JSON files."""
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly) as connection:
            rows = connection.execute(
                """
                SELECT id, from_agent, timestamp, revision,
                       length(payload_json) AS nbytes
                FROM messages
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "from_agent": row["from_agent"],
                "timestamp": row["timestamp"],
                "revision": int(row["revision"]),
                "nbytes": int(row["nbytes"] or 0),
            }
            for row in rows
        ]

    def message_json_bytes(self, message_id: str) -> bytes | None:
        row = self.get(message_id)
        if row is None:
            return None
        return json.dumps(_public_dict(row), ensure_ascii=False).encode("utf-8")

    def _import_legacy(self, connection: sqlite3.Connection) -> None:
        if (
            _meta(connection, "legacy_import") == "1"
            and _meta(connection, "mailbox_sidecars_import") == "1"
        ):
            return
        if not self.root.exists():
            _set_meta(connection, "legacy_import", "1")
            _set_meta(connection, "mailbox_sidecars_import", "1")
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            if _meta(connection, "legacy_import") != "1":
                for child in self.root.iterdir():
                    if child.name.startswith(".") or child.name == DB_FILENAME:
                        continue
                    if child.name.endswith("-wal") or child.name.endswith("-shm"):
                        continue
                    assert_no_linklike_components(child, boundary=self.root, allow_missing=False)
                    if not child.is_dir():
                        continue
                    for msg_file in child.glob("*.json"):
                        assert_no_linklike_components(
                            msg_file,
                            boundary=self.root,
                            allow_missing=False,
                        )
                        self._import_message_file(connection, msg_file)
                ack_dir = self.root / ".acks"
                if ack_dir.exists():
                    assert_no_linklike_components(
                        ack_dir,
                        boundary=self.root,
                        allow_missing=False,
                    )
                    if ack_dir.is_dir():
                        for ack_file in ack_dir.glob("*.json"):
                            assert_no_linklike_components(
                                ack_file,
                                boundary=self.root,
                                allow_missing=False,
                            )
                            self._import_ack_file(connection, ack_file)
                _set_meta(connection, "legacy_import", "1")
            if _meta(connection, "mailbox_sidecars_import") != "1":
                self._import_mailbox_sidecars(connection)
                _set_meta(connection, "mailbox_sidecars_import", "1")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise

    def _import_mailbox_sidecars(self, connection: sqlite3.Connection) -> None:
        subscriptions = self.root / ".subscriptions"
        if subscriptions.exists():
            assert_no_linklike_components(subscriptions, boundary=self.root, allow_missing=False)
            if subscriptions.is_dir():
                for path in subscriptions.glob("*.json"):
                    assert_no_linklike_components(
                        path,
                        boundary=self.root,
                        allow_missing=False,
                    )
                    self._import_subscription_file(connection, path)
        sessions_root = self.root / ".sessions"
        if sessions_root.exists():
            assert_no_linklike_components(sessions_root, boundary=self.root, allow_missing=False)
            if sessions_root.is_dir():
                for host_dir in sessions_root.iterdir():
                    if host_dir.name.startswith("."):
                        continue
                    assert_no_linklike_components(
                        host_dir,
                        boundary=self.root,
                        allow_missing=False,
                    )
                    if not host_dir.is_dir():
                        continue
                    for path in host_dir.glob("*.json"):
                        assert_no_linklike_components(
                            path,
                            boundary=self.root,
                            allow_missing=False,
                        )
                        self._import_session_file(connection, path)
                    for claims_dir in host_dir.glob("*.delivered"):
                        assert_no_linklike_components(
                            claims_dir,
                            boundary=self.root,
                            allow_missing=False,
                        )
                        if not claims_dir.is_dir():
                            continue
                        session_id = claims_dir.name[: -len(".delivered")]
                        for claim in claims_dir.iterdir():
                            assert_no_linklike_components(
                                claim,
                                boundary=self.root,
                                allow_missing=False,
                            )
                            if not claim.is_file():
                                continue
                            try:
                                claimed_at = claim.read_text(encoding="utf-8").strip()
                            except OSError:
                                claimed_at = ""
                            connection.execute(
                                """
                                INSERT OR IGNORE INTO delivery_claims
                                    (host, session_id, message_id, claimed_at)
                                VALUES (?, ?, ?, ?)
                                """,
                                (
                                    host_dir.name,
                                    session_id,
                                    claim.name,
                                    claimed_at or _utcnow().isoformat(),
                                ),
                            )

    def _import_subscription_file(
        self, connection: sqlite3.Connection, path: Path
    ) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict):
            return
        agent_name = str(data.get("agent_name", "") or path.stem)
        topics = data.get("topics")
        if not agent_name or not isinstance(topics, list):
            return
        connection.execute(
            """
            INSERT OR IGNORE INTO subscriptions
                (agent_name, topics_json, created_at, updated_at, ttl_hours)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                agent_name,
                json.dumps([str(item) for item in topics], ensure_ascii=False),
                str(data.get("created_at", "")),
                str(data.get("updated_at", "")),
                data.get("ttl_hours") if isinstance(data.get("ttl_hours"), int) else None,
            ),
        )

    def _import_session_file(self, connection: sqlite3.Connection, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict) or not data.get("session_id"):
            return
        known = {"host", "session_id", "scope_id", "cwd", "source", "registered_at"}
        extra = {key: value for key, value in data.items() if key not in known}
        connection.execute(
            """
            INSERT OR IGNORE INTO sessions (
                host, session_id, scope_id, cwd, source, registered_at, extra_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(data.get("host", "") or path.parent.name),
                str(data["session_id"]),
                str(data.get("scope_id", "") or ""),
                str(data.get("cwd", "") or ""),
                str(data.get("source", "") or ""),
                str(data.get("registered_at", "")),
                json.dumps(extra, ensure_ascii=False),
            ),
        )

    def _import_message_file(self, connection: sqlite3.Connection, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict) or not str(data.get("id", "")).strip():
            return
        payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}
        to_raw = data.get("to") if isinstance(data.get("to"), str) else None
        message_id = str(data["id"])
        connection.execute(
            """
            INSERT OR IGNORE INTO messages (
                id, from_agent, from_norm, to_raw, broadcast, msg_type,
                topic, payload_json, timestamp, expires_at, scope_id, reply_to
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                str(data.get("from", "")),
                normalize_agent_name(str(data.get("from", ""))),
                to_raw,
                1 if to_raw is None else 0,
                str(data.get("type", "status")),
                data.get("topic") if isinstance(data.get("topic"), str) else None,
                json.dumps(payload, ensure_ascii=False),
                str(data.get("timestamp", "")),
                data.get("expires_at") if isinstance(data.get("expires_at"), str) else None,
                str(data.get("scope_id", "") or ""),
                data.get("reply_to") if isinstance(data.get("reply_to"), str) else None,
            ),
        )
        self._insert_recipients(connection, message_id, to_raw)

    def _import_ack_file(self, connection: sqlite3.Connection, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict):
            return
        message_id = str(data.get("msg_id") or path.stem)
        records = data.get("acks")
        if not isinstance(records, list):
            return
        exists = connection.execute(
            "SELECT 1 FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        if exists is None:
            return
        for record in records:
            if not isinstance(record, dict):
                continue
            by_norm = normalize_agent_name(str(record.get("by", "")))
            status = str(record.get("status", ""))
            if not by_norm or status not in {"read", "done"}:
                continue
            connection.execute(
                """
                INSERT INTO message_acks (message_id, by_norm, status, note, at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    by_norm,
                    status,
                    str(record.get("note", "") or ""),
                    str(record.get("at", "")),
                ),
            )

    @staticmethod
    def _insert_recipients(connection: sqlite3.Connection, message_id: str, to_raw: str | None) -> None:
        if not to_raw:
            return
        for raw in _RECIPIENT_SEPARATORS.split(to_raw):
            token = normalize_agent_name(raw)
            if not token:
                continue
            connection.execute(
                """
                INSERT OR IGNORE INTO message_recipients (message_id, token, family)
                VALUES (?, ?, ?)
                """,
                (message_id, token, _family(token)),
            )


def _meta(connection: sqlite3.Connection, key: str) -> str:
    row = connection.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
    return "" if row is None else str(row["value"])


def _set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO store_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _all_done(connection: sqlite3.Connection, message_id: str, to: str | None) -> bool:
    recipients = {normalize_agent_name(t) for t in _RECIPIENT_SEPARATORS.split(to or "")} - {""}
    if not recipients or recipients & _BROADCAST_TOKENS:
        return False
    done = connection.execute(
        "SELECT by_norm FROM message_acks WHERE message_id = ? AND status = 'done'",
        (message_id,),
    )
    return recipients.issubset(row[0] for row in done)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
    if not isinstance(payload, dict):
        payload = {}
    return {
        "id": row["id"],
        "from": row["from_agent"],
        "to": row["to_raw"],
        "type": row["msg_type"],
        "payload": payload,
        "timestamp": row["timestamp"],
        "topic": row["topic"],
        "expires_at": row["expires_at"],
        "scope_id": row["scope_id"] or "",
        "reply_to": row["reply_to"],
    }


def _public_dict(row: dict[str, Any]) -> dict[str, Any]:
    published = {
        "id": row["id"],
        "from": row["from"],
        "to": row["to"],
        "type": row["type"],
        "payload": row["payload"],
        "timestamp": row["timestamp"],
    }
    if row.get("topic") is not None:
        published["topic"] = row["topic"]
    if row.get("expires_at") is not None:
        published["expires_at"] = row["expires_at"]
    if row.get("scope_id"):
        published["scope_id"] = row["scope_id"]
    if row.get("reply_to") is not None:
        published["reply_to"] = row["reply_to"]
    return published


def _session_row(row: sqlite3.Row) -> dict[str, Any]:
    extra_raw = row["extra_json"] or "{}"
    try:
        extra = json.loads(extra_raw)
    except json.JSONDecodeError:
        extra = {}
    if not isinstance(extra, dict):
        extra = {}
    record = {
        "host": row["host"],
        "session_id": row["session_id"],
        "scope_id": row["scope_id"] or "",
        "cwd": row["cwd"] or "",
        "source": row["source"] or "",
        "registered_at": row["registered_at"],
    }
    record.update(extra)
    return record
