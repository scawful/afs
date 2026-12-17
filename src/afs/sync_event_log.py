"""Sync-safe immutable per-host ULID event log and idempotent SQLite folder.

Multi-host file sync (such as newer-wins, no-delete rsync) corrupts live SQLite
WAL databases, drops concurrent appends to shared files, and resurrects moved
or deleted records. This module separates syncable truth from local state:

1. Each host appends immutable, ULID-keyed JSONL event records exclusively
   under ``<events_root>/<host_id>/YYYY-MM-DD.jsonl`` (see
   :mod:`afs.sync_log.log`).
2. Each host folds all discovered host segments idempotently into a local,
   rebuildable SQLite projection via :class:`SyncEventFolder` (see
   :mod:`afs.sync_log.folder` and :mod:`afs.sync_log.reducer`).

Unlike :mod:`afs.event_log` (a read-only analytics and timeline view over the
``history/`` mount), this module owns durable coordination events and their
materialized local state. It is a stable facade over :mod:`afs.sync_log`.
"""

from __future__ import annotations

from .sync_log.folder import FoldResult, SyncEventFolder, rebuild_projection
from .sync_log.log import (
    AFS_STATE_DIR,
    DEFAULT_DB_FILENAME,
    DEFAULT_EVENTS_SUBDIR,
    EVENT_SCHEMA_VERSION,
    SyncEvent,
    SyncEventKind,
    SyncEventLog,
    SyncEventStoreError,
    default_events_root,
    default_host_id,
    default_projection_db_path,
    sanitize_host_id,
)
from .sync_log.reducer import SCHEMA_VERSION
from .sync_log.segments import summarize_sync_events
from .sync_log.ulid import (
    ULID_LENGTH,
    MonotonicUlidGenerator,
    generate_ulid,
    is_valid_ulid,
    normalize_ulid,
    parse_ulid_timestamp_ms,
)

__all__ = [
    "AFS_STATE_DIR",
    "DEFAULT_DB_FILENAME",
    "DEFAULT_EVENTS_SUBDIR",
    "EVENT_SCHEMA_VERSION",
    "FoldResult",
    "MonotonicUlidGenerator",
    "SCHEMA_VERSION",
    "SyncEvent",
    "SyncEventFolder",
    "SyncEventKind",
    "SyncEventLog",
    "SyncEventStoreError",
    "ULID_LENGTH",
    "default_events_root",
    "default_host_id",
    "default_projection_db_path",
    "generate_ulid",
    "is_valid_ulid",
    "normalize_ulid",
    "parse_ulid_timestamp_ms",
    "rebuild_projection",
    "sanitize_host_id",
    "summarize_sync_events",
]
