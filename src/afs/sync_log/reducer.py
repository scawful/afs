"""Projection schema and commutative, idempotent per-event merge rules.

Deduplication by ``event_id`` plus ULID total-order LWW registers, per-actor
ack maps, per-key LWW work-item payloads, monotonic archive/close tombstones
and a monotonic claim acquisition counter make the projection converge to the
same state regardless of event arrival order or replay duplicates.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Any

from .log import SyncEvent, SyncEventKind, _canonical_json

SCHEMA_VERSION = 1


_PROJECTION_TABLES: tuple[tuple[str, str], ...] = (
    ("messages", "message_id"),
    ("message_acks", "message_id, actor"),
    ("handoffs", "handoff_id"),
    ("handoff_acks", "handoff_id, actor"),
    ("work_items", "work_id"),
    ("claims", "resource_id"),
)

_ALL_TABLES: tuple[str, ...] = (
    "applied_events",
    "fold_cursors",
    *(name for name, _order in _PROJECTION_TABLES),
)

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS applied_events (
        event_id TEXT PRIMARY KEY,
        host_id TEXT NOT NULL,
        ts_ms INTEGER NOT NULL,
        kind TEXT NOT NULL,
        applied_at_ms INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fold_cursors (
        rel_path TEXT PRIMARY KEY,
        byte_offset INTEGER NOT NULL,
        file_size INTEGER NOT NULL,
        mtime_ns INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        message_id TEXT PRIMARY KEY,
        sender TEXT,
        body TEXT,
        metadata_json TEXT,
        created_event_id TEXT,
        created_ts_ms INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS message_acks (
        message_id TEXT NOT NULL,
        actor TEXT NOT NULL,
        status TEXT NOT NULL,
        event_id TEXT NOT NULL,
        ts_ms INTEGER NOT NULL,
        PRIMARY KEY (message_id, actor)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sync_message_acks_actor
        ON message_acks(actor)
    """,
    """
    CREATE TABLE IF NOT EXISTS handoffs (
        handoff_id TEXT PRIMARY KEY,
        title TEXT,
        status TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        last_event_id TEXT NOT NULL,
        archived INTEGER NOT NULL DEFAULT 0,
        created_event_id TEXT,
        closed_event_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS handoff_acks (
        handoff_id TEXT NOT NULL,
        actor TEXT NOT NULL,
        event_id TEXT NOT NULL,
        ts_ms INTEGER NOT NULL,
        PRIMARY KEY (handoff_id, actor)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sync_handoff_acks_actor
        ON handoff_acks(actor)
    """,
    """
    CREATE TABLE IF NOT EXISTS work_items (
        work_id TEXT PRIMARY KEY,
        title TEXT,
        status TEXT,
        payload_json TEXT NOT NULL DEFAULT '{}',
        last_event_id TEXT NOT NULL,
        status_event_id TEXT,
        archived INTEGER NOT NULL DEFAULT 0,
        archived_event_id TEXT,
        title_event_id TEXT,
        field_versions_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS claims (
        resource_id TEXT PRIMARY KEY,
        holder TEXT,
        fencing_token INTEGER NOT NULL DEFAULT 0,
        active INTEGER NOT NULL,
        last_event_id TEXT NOT NULL
    )
    """,
)


def _opt_nonempty_str(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return None


def _extract_metadata_json(payload: Mapping[str, Any], *, exclude: frozenset[str]) -> str:
    extra = {key: value for key, value in payload.items() if key not in exclude}
    if set(extra) == {"metadata"} and isinstance(extra["metadata"], Mapping):
        return _canonical_json(extra["metadata"])
    return _canonical_json(extra)


def _load_json_dict(raw: object) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw:
        return {}
    parsed: object = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def _apply_work_event(connection: sqlite3.Connection, event: SyncEvent) -> None:
    row = connection.execute(
        """
        SELECT title, status, payload_json, last_event_id, status_event_id,
               archived, archived_event_id, title_event_id, field_versions_json
        FROM work_items
        WHERE work_id = ?
        """,
        (event.entity_id,),
    ).fetchone()

    if row is None:
        title: str | None = None
        status: str | None = None
        merged_payload: dict[str, Any] = {}
        last_event_id = ""
        status_event_id: str | None = None
        archived = 0
        archived_event_id: str | None = None
        title_event_id: str | None = None
        field_versions: dict[str, str] = {}
    else:
        raw_title = row["title"]
        raw_status = row["status"]
        raw_status_eid = row["status_event_id"]
        raw_archived_eid = row["archived_event_id"]
        raw_title_eid = row["title_event_id"]
        title = str(raw_title) if raw_title is not None else None
        status = str(raw_status) if raw_status is not None else None
        merged_payload = _load_json_dict(row["payload_json"])
        last_event_id = str(row["last_event_id"])
        status_event_id = str(raw_status_eid) if raw_status_eid is not None else None
        archived = int(row["archived"])
        archived_event_id = (
            str(raw_archived_eid) if raw_archived_eid is not None else None
        )
        title_event_id = str(raw_title_eid) if raw_title_eid is not None else None
        field_versions = {
            str(k): str(v) for k, v in _load_json_dict(row["field_versions_json"]).items()
        }

    eid = event.event_id
    if eid > last_event_id:
        last_event_id = eid

    if event.kind in {SyncEventKind.WORK_CREATED, SyncEventKind.WORK_UPDATED}:
        incoming_title = event.payload.get("title")
        if isinstance(incoming_title, str) and (
            title_event_id is None or eid > title_event_id
        ):
            title = incoming_title
            title_event_id = eid

        for key, value in event.payload.items():
            if key in {"title", "status"}:
                continue
            prev_version = field_versions.get(key)
            if prev_version is None or eid > prev_version:
                merged_payload[key] = value
                field_versions[key] = eid

        incoming_status = _opt_nonempty_str(event.payload, "status")
        if incoming_status is None and event.kind is SyncEventKind.WORK_CREATED:
            incoming_status = "open"
        if incoming_status is not None and (
            status_event_id is None or eid > status_event_id
        ):
            status_event_id = eid
            if not archived:
                status = incoming_status
    elif event.kind is SyncEventKind.WORK_STATUS_CHANGED:
        incoming_status = _opt_nonempty_str(event.payload, "status")
        if incoming_status is not None and (
            status_event_id is None or eid > status_event_id
        ):
            status_event_id = eid
            if not archived:
                status = incoming_status
    elif event.kind is SyncEventKind.WORK_ARCHIVED:
        archived = 1
        if archived_event_id is None or eid > archived_event_id:
            archived_event_id = eid
        status = "archived"

    connection.execute(
        """
        INSERT INTO work_items (
            work_id, title, status, payload_json, last_event_id,
            status_event_id, archived, archived_event_id,
            title_event_id, field_versions_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(work_id) DO UPDATE SET
            title = excluded.title,
            status = excluded.status,
            payload_json = excluded.payload_json,
            last_event_id = excluded.last_event_id,
            status_event_id = excluded.status_event_id,
            archived = excluded.archived,
            archived_event_id = excluded.archived_event_id,
            title_event_id = excluded.title_event_id,
            field_versions_json = excluded.field_versions_json
        """,
        (
            event.entity_id,
            title,
            status,
            _canonical_json(merged_payload),
            last_event_id,
            status_event_id,
            archived,
            archived_event_id,
            title_event_id,
            _canonical_json(field_versions),
        ),
    )


def _apply_event(
    connection: sqlite3.Connection, event: SyncEvent, *, applied_at_ms: int
) -> bool:
    """Apply *event* exactly once. Returns True if applied, False if duplicate."""
    inserted = connection.execute(
        """
        INSERT OR IGNORE INTO applied_events (
            event_id, host_id, ts_ms, kind, applied_at_ms
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (event.event_id, event.host_id, event.ts_ms, str(event.kind), applied_at_ms),
    )
    if inserted.rowcount == 0:
        return False

    kind = event.kind
    payload = event.payload
    eid = event.event_id

    if kind is SyncEventKind.MESSAGE_CREATED:
        sender = _opt_nonempty_str(payload, "sender") or event.actor
        raw_body = payload.get("body")
        body = raw_body if isinstance(raw_body, str) else ""
        metadata_json = _extract_metadata_json(
            payload, exclude=frozenset({"sender", "body"})
        )
        connection.execute(
            """
            INSERT INTO messages (
                message_id, sender, body, metadata_json, created_event_id, created_ts_ms
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(message_id) DO UPDATE SET
                sender = excluded.sender,
                body = excluded.body,
                metadata_json = excluded.metadata_json,
                created_event_id = excluded.created_event_id,
                created_ts_ms = excluded.created_ts_ms
            WHERE messages.created_event_id IS NULL
               OR excluded.created_event_id < messages.created_event_id
            """,
            (event.entity_id, sender, body, metadata_json, eid, event.ts_ms),
        )
    elif kind is SyncEventKind.MESSAGE_ACKED:
        actor = _opt_nonempty_str(payload, "actor") or event.actor
        status = _opt_nonempty_str(payload, "status") or "acked"
        connection.execute(
            """
            INSERT INTO message_acks (message_id, actor, status, event_id, ts_ms)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(message_id, actor) DO UPDATE SET
                status = excluded.status,
                event_id = excluded.event_id,
                ts_ms = excluded.ts_ms
            WHERE excluded.event_id > message_acks.event_id
            """,
            (event.entity_id, actor, status, eid, event.ts_ms),
        )
    elif kind is SyncEventKind.HANDOFF_CREATED:
        raw_title = payload.get("title")
        title = raw_title if isinstance(raw_title, str) else None
        status = _opt_nonempty_str(payload, "status") or "open"
        metadata_json = _extract_metadata_json(
            payload, exclude=frozenset({"title", "status"})
        )
        connection.execute(
            """
            INSERT INTO handoffs (
                handoff_id, title, status, metadata_json, last_event_id,
                archived, created_event_id, closed_event_id
            ) VALUES (?, ?, ?, ?, ?, 0, ?, NULL)
            ON CONFLICT(handoff_id) DO UPDATE SET
                title = CASE
                    WHEN handoffs.created_event_id IS NULL
                      OR excluded.created_event_id < handoffs.created_event_id
                    THEN excluded.title ELSE handoffs.title END,
                metadata_json = CASE
                    WHEN handoffs.created_event_id IS NULL
                      OR excluded.created_event_id < handoffs.created_event_id
                    THEN excluded.metadata_json ELSE handoffs.metadata_json END,
                status = CASE
                    WHEN handoffs.archived = 1 THEN 'closed'
                    WHEN handoffs.created_event_id IS NULL
                      OR excluded.created_event_id < handoffs.created_event_id
                    THEN excluded.status ELSE handoffs.status END,
                created_event_id = CASE
                    WHEN handoffs.created_event_id IS NULL
                      OR excluded.created_event_id < handoffs.created_event_id
                    THEN excluded.created_event_id ELSE handoffs.created_event_id END,
                last_event_id = CASE
                    WHEN excluded.last_event_id > handoffs.last_event_id
                    THEN excluded.last_event_id ELSE handoffs.last_event_id END
            """,
            (event.entity_id, title, status, metadata_json, eid, eid),
        )
    elif kind is SyncEventKind.HANDOFF_ACKED:
        actor = _opt_nonempty_str(payload, "actor") or event.actor
        connection.execute(
            """
            INSERT INTO handoff_acks (handoff_id, actor, event_id, ts_ms)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(handoff_id, actor) DO UPDATE SET
                event_id = excluded.event_id,
                ts_ms = excluded.ts_ms
            WHERE excluded.event_id > handoff_acks.event_id
            """,
            (event.entity_id, actor, eid, event.ts_ms),
        )
    elif kind is SyncEventKind.HANDOFF_CLOSED:
        connection.execute(
            """
            INSERT INTO handoffs (
                handoff_id, title, status, metadata_json, last_event_id,
                archived, created_event_id, closed_event_id
            ) VALUES (?, NULL, 'closed', '{}', ?, 1, NULL, ?)
            ON CONFLICT(handoff_id) DO UPDATE SET
                status = 'closed',
                archived = 1,
                closed_event_id = CASE
                    WHEN handoffs.closed_event_id IS NULL
                      OR excluded.closed_event_id > handoffs.closed_event_id
                    THEN excluded.closed_event_id ELSE handoffs.closed_event_id END,
                last_event_id = CASE
                    WHEN excluded.last_event_id > handoffs.last_event_id
                    THEN excluded.last_event_id ELSE handoffs.last_event_id END
            """,
            (event.entity_id, eid, eid),
        )
    elif kind in {
        SyncEventKind.WORK_CREATED,
        SyncEventKind.WORK_UPDATED,
        SyncEventKind.WORK_STATUS_CHANGED,
        SyncEventKind.WORK_ARCHIVED,
    }:
        _apply_work_event(connection, event)
    elif kind is SyncEventKind.CLAIM_ACQUIRED:
        holder = _opt_nonempty_str(payload, "holder") or event.actor
        connection.execute(
            """
            INSERT INTO claims (resource_id, holder, fencing_token, active, last_event_id)
            VALUES (?, ?, 1, 1, ?)
            ON CONFLICT(resource_id) DO UPDATE SET
                holder = CASE
                    WHEN excluded.last_event_id > claims.last_event_id
                    THEN excluded.holder ELSE claims.holder END,
                active = CASE
                    WHEN excluded.last_event_id > claims.last_event_id
                    THEN 1 ELSE claims.active END,
                last_event_id = CASE
                    WHEN excluded.last_event_id > claims.last_event_id
                    THEN excluded.last_event_id ELSE claims.last_event_id END,
                fencing_token = claims.fencing_token + 1
            """,
            (event.entity_id, holder, eid),
        )
    elif kind is SyncEventKind.CLAIM_RELEASED:
        connection.execute(
            """
            INSERT INTO claims (resource_id, holder, fencing_token, active, last_event_id)
            VALUES (?, NULL, 0, 0, ?)
            ON CONFLICT(resource_id) DO UPDATE SET
                holder = NULL,
                active = 0,
                last_event_id = excluded.last_event_id
            WHERE excluded.last_event_id > claims.last_event_id
            """,
            (event.entity_id, eid),
        )
    return True


def _create_schema(connection: sqlite3.Connection) -> None:
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)
    connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
