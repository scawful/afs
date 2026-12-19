"""Read-only discovery and parsing of per-host sync event segments."""

from __future__ import annotations

import logging
import os
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..path_safety import assert_no_linklike_components, is_linklike
from .log import SyncEvent, SyncEventStoreError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SegmentFile:
    rel_path: str
    host_dir_name: str
    path: Path
    file_size: int
    mtime_ns: int


@dataclass(frozen=True)
class _ReadSegmentResult:
    events: list[SyncEvent]
    new_offset: int
    file_size: int
    mtime_ns: int
    bytes_read: int
    corrupt_lines: int
    incomplete_trailing_lines: int


def _discover_segments(events_root: Path) -> list[_SegmentFile]:
    if not events_root.exists() and not events_root.is_symlink():
        return []
    root = assert_no_linklike_components(events_root, allow_missing=False)
    root_stat = os.lstat(root)
    if not stat.S_ISDIR(root_stat.st_mode):
        raise SyncEventStoreError(f"events root is not a directory: {root}")

    segments: list[_SegmentFile] = []
    for host_entry in sorted(root.iterdir(), key=lambda item: item.name):
        if host_entry.name.startswith("."):
            continue
        try:
            host_stat = os.lstat(host_entry)
        except FileNotFoundError:
            logger.debug("skipping vanished host directory entry: %s", host_entry)
            continue
        if is_linklike(host_stat) or not stat.S_ISDIR(host_stat.st_mode):
            continue
        for file_entry in sorted(
            host_entry.iterdir(), key=lambda item: (item.stem, item.name)
        ):
            name = file_entry.name
            if name.startswith(".") or not name.endswith(".jsonl"):
                continue
            try:
                file_stat = os.lstat(file_entry)
            except FileNotFoundError:
                logger.debug("skipping vanished event segment: %s", file_entry)
                continue
            if is_linklike(file_stat) or not stat.S_ISREG(file_stat.st_mode):
                continue
            segments.append(
                _SegmentFile(
                    rel_path=f"{host_entry.name}/{name}",
                    host_dir_name=host_entry.name,
                    path=file_entry,
                    file_size=file_stat.st_size,
                    mtime_ns=file_stat.st_mtime_ns,
                )
            )
    return segments


def _read_segment(path: Path, *, start_offset: int) -> _ReadSegmentResult | None:
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, open_flags)
    except FileNotFoundError:
        logger.debug("skipping vanished segment during read: %s", path)
        return None
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            return None
        file_size = file_stat.st_size
        mtime_ns = file_stat.st_mtime_ns
        offset = 0 if file_size < start_offset else start_offset
        if offset > 0:
            os.lseek(fd, offset, os.SEEK_SET)

        events: list[SyncEvent] = []
        new_offset = offset
        bytes_read = 0
        corrupt_lines = 0
        incomplete_trailing_lines = 0

        with os.fdopen(fd, "rb", closefd=False) as handle:
            while True:
                raw_line = handle.readline()
                if not raw_line:
                    break
                bytes_read += len(raw_line)
                if not raw_line.endswith(b"\n"):
                    incomplete_trailing_lines += 1
                    break
                new_offset += len(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    event = SyncEvent.from_json_line(raw_line)
                except ValueError as exc:
                    corrupt_lines += 1
                    logger.debug("skipping corrupt sync event line in %s: %s", path, exc)
                    continue
                events.append(event)

        return _ReadSegmentResult(
            events=events,
            new_offset=new_offset,
            file_size=max(file_size, new_offset),
            mtime_ns=mtime_ns,
            bytes_read=bytes_read,
            corrupt_lines=corrupt_lines,
            incomplete_trailing_lines=incomplete_trailing_lines,
        )
    finally:
        os.close(fd)


def summarize_sync_events(events_root: Path) -> dict[str, Any]:
    """Return read-only diagnostics across all host segments under *events_root*."""
    root = Path(events_root)
    exists = root.exists() or root.is_symlink()
    segments = _discover_segments(root) if exists else []

    seen_ids: set[str] = set()
    kind_counts: Counter[str] = Counter()
    hosts: dict[str, dict[str, int]] = {}
    total_bytes = 0
    total_events = 0
    duplicate_events = 0
    corrupt_lines = 0
    incomplete_trailing = 0
    oldest_event_id: str | None = None
    newest_event_id: str | None = None
    oldest_ts_ms: int | None = None
    newest_ts_ms: int | None = None

    for segment in segments:
        read_result = _read_segment(segment.path, start_offset=0)
        if read_result is None:
            continue
        total_bytes += read_result.file_size
        corrupt_lines += read_result.corrupt_lines
        incomplete_trailing += read_result.incomplete_trailing_lines
        host_stats = hosts.setdefault(
            segment.host_dir_name,
            {
                "files": 0,
                "bytes": 0,
                "events": 0,
                "corrupt_lines": 0,
                "incomplete_trailing_lines": 0,
            },
        )
        host_stats["files"] += 1
        host_stats["bytes"] += read_result.file_size
        host_stats["corrupt_lines"] += read_result.corrupt_lines
        host_stats["incomplete_trailing_lines"] += read_result.incomplete_trailing_lines

        for event in read_result.events:
            total_events += 1
            host_stats["events"] += 1
            if event.event_id in seen_ids:
                duplicate_events += 1
                continue
            seen_ids.add(event.event_id)
            kind_counts[str(event.kind)] += 1
            if oldest_event_id is None or event.event_id < oldest_event_id:
                oldest_event_id = event.event_id
            if newest_event_id is None or event.event_id > newest_event_id:
                newest_event_id = event.event_id
            if oldest_ts_ms is None or event.ts_ms < oldest_ts_ms:
                oldest_ts_ms = event.ts_ms
            if newest_ts_ms is None or event.ts_ms > newest_ts_ms:
                newest_ts_ms = event.ts_ms

    return {
        "events_root": str(root),
        "exists": exists,
        "host_count": len(hosts),
        "file_count": sum(stats["files"] for stats in hosts.values()),
        "total_bytes": total_bytes,
        "total_events": total_events,
        "unique_events": len(seen_ids),
        "duplicate_events": duplicate_events,
        "corrupt_lines": corrupt_lines,
        "incomplete_trailing_lines": incomplete_trailing,
        "oldest_event_id": oldest_event_id,
        "newest_event_id": newest_event_id,
        "oldest_ts_ms": oldest_ts_ms,
        "newest_ts_ms": newest_ts_ms,
        "kinds": dict(sorted(kind_counts.items())),
        "hosts": dict(sorted(hosts.items())),
    }
