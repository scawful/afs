"""Idempotent incremental folder from per-host JSONL segments to local SQLite."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..atomic_io import secure_mkdir
from ..path_safety import assert_no_linklike_components
from ..sqlite_store import DEFAULT_BUSY_TIMEOUT_MS, open_sqlite
from .log import (
    _DIR_MODE,
    _FILE_MODE,
    SyncEventStoreError,
    default_events_root,
    default_projection_db_path,
)
from .reducer import (
    _ALL_TABLES,
    _PROJECTION_TABLES,
    SCHEMA_VERSION,
    _apply_event,
    _create_schema,
)
from .segments import _discover_segments, _read_segment, _ReadSegmentResult, _SegmentFile
from .ulid import _now_ms


@dataclass(frozen=True)
class FoldResult:
    """Summary counters returned by :meth:`SyncEventFolder.fold`."""

    files_scanned: int = 0
    events_read: int = 0
    events_applied: int = 0
    events_skipped_duplicate: int = 0
    corrupt_lines_skipped: int = 0
    incomplete_trailing_lines: int = 0
    bytes_read: int = 0
    files_skipped_unchanged: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of fold counters."""
        return {
            "files_scanned": self.files_scanned,
            "events_read": self.events_read,
            "events_applied": self.events_applied,
            "events_skipped_duplicate": self.events_skipped_duplicate,
            "corrupt_lines_skipped": self.corrupt_lines_skipped,
            "incomplete_trailing_lines": self.incomplete_trailing_lines,
            "bytes_read": self.bytes_read,
            "files_skipped_unchanged": self.files_skipped_unchanged,
            "dry_run": self.dry_run,
        }


@dataclass(frozen=True)
class _Cursor:
    byte_offset: int
    file_size: int
    mtime_ns: int


def _load_cursors(connection: sqlite3.Connection) -> dict[str, _Cursor]:
    rows = connection.execute(
        "SELECT rel_path, byte_offset, file_size, mtime_ns FROM fold_cursors"
    ).fetchall()
    return {
        str(row["rel_path"]): _Cursor(
            byte_offset=int(row["byte_offset"]),
            file_size=int(row["file_size"]),
            mtime_ns=int(row["mtime_ns"]),
        )
        for row in rows
    }


def _checked_user_version(connection: sqlite3.Connection, target: Path) -> int:
    """Return ``PRAGMA user_version``, refusing schemas newer than this code."""
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version > SCHEMA_VERSION:
        raise SyncEventStoreError(
            f"sync projection database at {target} has schema v{version}; "
            f"this AFS understands v{SCHEMA_VERSION}"
        )
    return version


def _segments_match_cursors(
    segments: list[_SegmentFile], cursors: Mapping[str, _Cursor]
) -> bool:
    if len(segments) != len(cursors):
        return False
    for segment in segments:
        cursor = cursors.get(segment.rel_path)
        if cursor is None:
            return False
        if segment.file_size != cursor.file_size or segment.mtime_ns != cursor.mtime_ns:
            return False
    return True


def _start_offset_for(segment: _SegmentFile, cursor: _Cursor | None) -> int:
    if cursor is None:
        return 0
    if segment.file_size < cursor.byte_offset or segment.file_size < cursor.file_size:
        return 0
    return cursor.byte_offset


@dataclass
class _ScanResult:
    """Segments read by one fold pass, in discovery order, plus skip counts."""

    reads: list[tuple[_SegmentFile, _ReadSegmentResult]] = field(default_factory=list)
    files_skipped_unchanged: int = 0

    def to_fold_result(
        self,
        *,
        events_read: int,
        events_applied: int,
        events_skipped_duplicate: int,
        dry_run: bool,
    ) -> FoldResult:
        results = [read for _segment, read in self.reads]
        return FoldResult(
            files_scanned=len(results),
            events_read=events_read,
            events_applied=events_applied,
            events_skipped_duplicate=events_skipped_duplicate,
            corrupt_lines_skipped=sum(r.corrupt_lines for r in results),
            incomplete_trailing_lines=sum(r.incomplete_trailing_lines for r in results),
            bytes_read=sum(r.bytes_read for r in results),
            files_skipped_unchanged=self.files_skipped_unchanged,
            dry_run=dry_run,
        )


def _scan_segments(
    segments: list[_SegmentFile],
    cursors: Mapping[str, _Cursor],
    *,
    full_rebuild: bool,
) -> _ScanResult:
    """Read every segment whose size or mtime moved since its stored cursor."""
    scan = _ScanResult()
    for segment in segments:
        cursor = cursors.get(segment.rel_path)
        if (
            not full_rebuild
            and cursor is not None
            and segment.file_size == cursor.file_size
            and segment.mtime_ns == cursor.mtime_ns
        ):
            scan.files_skipped_unchanged += 1
            continue
        start_offset = 0 if full_rebuild else _start_offset_for(segment, cursor)
        read_result = _read_segment(segment.path, start_offset=start_offset)
        if read_result is not None:
            scan.reads.append((segment, read_result))
    return scan


class SyncEventFolder:
    """Idempotent incremental folder from per-host JSONL logs to local SQLite."""

    def __init__(
        self,
        events_root: Path,
        db_path: Path,
        *,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        self.events_root = Path(events_root)
        self.db_path = Path(db_path)
        self.busy_timeout_ms = busy_timeout_ms

    @classmethod
    def for_context(
        cls,
        context_path: Path,
        *,
        db_path: Path | None = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> SyncEventFolder:
        """Create a folder for ``<context_path>`` using default ``.afs/`` paths."""
        resolved_db = (
            default_projection_db_path(context_path) if db_path is None else Path(db_path)
        )
        return cls(
            default_events_root(context_path),
            resolved_db,
            busy_timeout_ms=busy_timeout_ms,
        )

    def _connect_readonly(self) -> sqlite3.Connection | None:
        if not self.db_path.exists() and not self.db_path.is_symlink():
            return None
        parent = assert_no_linklike_components(self.db_path.parent, allow_missing=False)
        target = assert_no_linklike_components(
            self.db_path, boundary=parent, allow_missing=False
        )
        try:
            connection = open_sqlite(
                target,
                read_only=True,
                busy_timeout_ms=self.busy_timeout_ms,
                immutable_if_no_wal=True,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise SyncEventStoreError(
                f"sync projection database cannot be opened at {target}: {exc}"
            ) from exc
        try:
            version = _checked_user_version(connection, target)
            if version == 0:
                connection.close()
                return None
        except Exception:
            connection.close()
            raise
        return connection

    def _connect_writable(self) -> sqlite3.Connection:
        parent = assert_no_linklike_components(self.db_path.parent, allow_missing=True)
        secure_mkdir(parent, mode=_DIR_MODE)
        target = assert_no_linklike_components(
            self.db_path, boundary=parent, allow_missing=True
        )
        if not target.exists():
            create_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            try:
                fd = os.open(target, create_flags, _FILE_MODE)
            except FileExistsError:
                assert_no_linklike_components(target, boundary=parent, allow_missing=False)
            else:
                try:
                    if hasattr(os, "fchmod"):
                        os.fchmod(fd, _FILE_MODE)
                finally:
                    os.close(fd)
        try:
            connection = open_sqlite(
                target,
                read_only=False,
                busy_timeout_ms=self.busy_timeout_ms,
                enable_wal=False,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise SyncEventStoreError(
                f"sync projection database cannot be opened at {target}: {exc}"
            ) from exc
        try:
            self._ensure_schema(connection, target)
        except Exception:
            connection.close()
            raise
        return connection

    def _ensure_schema(self, connection: sqlite3.Connection, target: Path) -> None:
        version = _checked_user_version(connection, target)
        if version == SCHEMA_VERSION:
            return
        connection.execute("PRAGMA journal_mode=WAL").fetchone()
        connection.execute("BEGIN IMMEDIATE")
        try:
            current = _checked_user_version(connection, target)
            if current == 0:
                _create_schema(connection)
            connection.execute("COMMIT")
        except Exception:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def fold(self, *, full_rebuild: bool = False, dry_run: bool = False) -> FoldResult:
        """Scan host segments and fold unseen events into the SQLite projection.

        When *dry_run* is True, performs no filesystem or database writes (and
        never creates ``db_path`` or its parent directory). When *full_rebuild*
        is True, drops and rebuilds all projection and bookkeeping tables from
        scratch inside a single ``BEGIN IMMEDIATE`` transaction.
        """
        segments = _discover_segments(self.events_root)
        if dry_run:
            return self._fold_dry_run(segments, full_rebuild=full_rebuild)

        if not full_rebuild and (self.db_path.exists() or self.db_path.is_symlink()):
            readonly = self._connect_readonly()
            if readonly is not None:
                with closing(readonly):
                    cursors = _load_cursors(readonly)
                if _segments_match_cursors(segments, cursors):
                    return FoldResult(files_skipped_unchanged=len(segments))

        with closing(self._connect_writable()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if full_rebuild:
                    for table in _ALL_TABLES:
                        connection.execute(f"DROP TABLE IF EXISTS {table}")
                    _create_schema(connection)
                    cursors = {}
                else:
                    cursors = _load_cursors(connection)

                # Re-discover inside the write transaction so concurrent adds are seen.
                segments = _discover_segments(self.events_root)
                live_paths = {segment.rel_path for segment in segments}
                for stale_path in set(cursors) - live_paths:
                    connection.execute(
                        "DELETE FROM fold_cursors WHERE rel_path = ?",
                        (stale_path,),
                    )

                scan = _scan_segments(segments, cursors, full_rebuild=full_rebuild)
                pending_events = [
                    event for _segment, read in scan.reads for event in read.events
                ]
                cursor_updates = [
                    (segment.rel_path, read.new_offset, read.file_size, read.mtime_ns)
                    for segment, read in scan.reads
                ]

                pending_events.sort(key=lambda item: item.event_id)
                applied_at_ms = _now_ms()
                events_applied = 0
                events_skipped_duplicate = 0
                for event in pending_events:
                    if _apply_event(connection, event, applied_at_ms=applied_at_ms):
                        events_applied += 1
                    else:
                        events_skipped_duplicate += 1

                if cursor_updates:
                    connection.executemany(
                        """
                        INSERT INTO fold_cursors (rel_path, byte_offset, file_size, mtime_ns)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(rel_path) DO UPDATE SET
                            byte_offset = excluded.byte_offset,
                            file_size = excluded.file_size,
                            mtime_ns = excluded.mtime_ns
                        """,
                        cursor_updates,
                    )

                connection.execute("COMMIT")
            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

        return scan.to_fold_result(
            events_read=len(pending_events),
            events_applied=events_applied,
            events_skipped_duplicate=events_skipped_duplicate,
            dry_run=False,
        )

    def _fold_dry_run(
        self, segments: list[_SegmentFile], *, full_rebuild: bool
    ) -> FoldResult:
        cursors: dict[str, _Cursor] = {}
        existing_ids: set[str] = set()
        if not full_rebuild:
            readonly = self._connect_readonly()
            if readonly is not None:
                with closing(readonly):
                    cursors = _load_cursors(readonly)
                    existing_ids = {
                        str(row["event_id"])
                        for row in readonly.execute(
                            "SELECT event_id FROM applied_events"
                        ).fetchall()
                    }

        scan = _scan_segments(segments, cursors, full_rebuild=full_rebuild)
        events_read = 0
        events_applied = 0
        events_skipped_duplicate = 0
        seen_new: set[str] = set()
        for _segment, read in scan.reads:
            for event in read.events:
                events_read += 1
                if event.event_id in existing_ids or event.event_id in seen_new:
                    events_skipped_duplicate += 1
                else:
                    seen_new.add(event.event_id)
                    events_applied += 1

        return scan.to_fold_result(
            events_read=events_read,
            events_applied=events_applied,
            events_skipped_duplicate=events_skipped_duplicate,
            dry_run=True,
        )

    def rebuild(self) -> FoldResult:
        """Drop and rebuild the local projection from scratch."""
        return self.fold(full_rebuild=True)

    def _query_rows(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        readonly = self._connect_readonly()
        if readonly is None:
            return []
        with closing(readonly):
            return [dict(row) for row in readonly.execute(sql, params).fetchall()]

    def read_messages(self) -> list[dict[str, Any]]:
        """Return projected message rows ordered by ``message_id`` (read-only)."""
        return self._query_rows("SELECT * FROM messages ORDER BY message_id")

    def read_message_acks(
        self, message_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return projected message ack rows ordered by ``(message_id, actor)``."""
        if message_id is None:
            return self._query_rows(
                "SELECT * FROM message_acks ORDER BY message_id, actor"
            )
        return self._query_rows(
            "SELECT * FROM message_acks WHERE message_id = ? ORDER BY actor",
            (message_id,),
        )

    def read_handoffs(self) -> list[dict[str, Any]]:
        """Return projected handoff rows ordered by ``handoff_id`` (read-only)."""
        return self._query_rows("SELECT * FROM handoffs ORDER BY handoff_id")

    def read_handoff_acks(
        self, handoff_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return projected handoff ack rows ordered by ``(handoff_id, actor)``."""
        if handoff_id is None:
            return self._query_rows(
                "SELECT * FROM handoff_acks ORDER BY handoff_id, actor"
            )
        return self._query_rows(
            "SELECT * FROM handoff_acks WHERE handoff_id = ? ORDER BY actor",
            (handoff_id,),
        )

    def read_work_items(self, *, include_archived: bool = True) -> list[dict[str, Any]]:
        """Return projected work-item rows ordered by ``work_id`` (read-only)."""
        if include_archived:
            return self._query_rows("SELECT * FROM work_items ORDER BY work_id")
        return self._query_rows(
            "SELECT * FROM work_items WHERE archived = 0 ORDER BY work_id"
        )

    def read_claims(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        """Return projected claim rows ordered by ``resource_id`` (read-only)."""
        if active_only:
            return self._query_rows(
                "SELECT * FROM claims WHERE active = 1 ORDER BY resource_id"
            )
        return self._query_rows("SELECT * FROM claims ORDER BY resource_id")

    def read_cursors(self) -> list[dict[str, Any]]:
        """Return incremental fold cursor rows ordered by ``rel_path`` (read-only)."""
        return self._query_rows("SELECT * FROM fold_cursors ORDER BY rel_path")

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Return a deterministic read-only snapshot of all projection tables."""
        readonly = self._connect_readonly()
        if readonly is None:
            return {table: [] for table, _order in _PROJECTION_TABLES}
        with closing(readonly):
            return {
                table: [
                    dict(row)
                    for row in readonly.execute(
                        f"SELECT * FROM {table} ORDER BY {order_by}"
                    ).fetchall()
                ]
                for table, order_by in _PROJECTION_TABLES
            }


def rebuild_projection(
    events_root: Path,
    db_path: Path,
    *,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> FoldResult:
    """Rebuild *db_path* from scratch while reading *events_root* read-only."""
    return SyncEventFolder(
        events_root, db_path, busy_timeout_ms=busy_timeout_ms
    ).fold(full_rebuild=True)
