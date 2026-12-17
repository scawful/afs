"""Sync event envelope and the per-host append-only JSONL writer.

Each host appends immutable, ULID-keyed records only under
``<events_root>/<host_id>/YYYY-MM-DD.jsonl`` (optionally rotated to
``YYYY-MM-DD-<ulid>.jsonl``), so newer-wins sync never creates cross-host file
conflicts. A POSIX directory-descriptor ``flock`` serializes local writers
without placing ``.lock`` files inside synced directories.
"""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..atomic_io import secure_mkdir
from ..path_safety import assert_no_linklike_components, is_linklike
from ..state_machines import StrEnum
from .ulid import (
    MonotonicUlidGenerator,
    _validate_timestamp_ms,
    is_valid_ulid,
    parse_ulid_timestamp_ms,
)

AFS_STATE_DIR = ".afs"
DEFAULT_EVENTS_SUBDIR = "sync_events"
DEFAULT_DB_FILENAME = "sync_state.sqlite3"

EVENT_SCHEMA_VERSION = 1


_HOST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HOST_ID_MAX_LEN = 128
_HOST_ID_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ROTATED_SEGMENT_PREFIX = "{date}-"
_FILE_MODE = 0o600
_DIR_MODE = 0o700


class SyncEventStoreError(RuntimeError):
    """Raised when the sync event projection database cannot be read or written."""


class SyncEventKind(StrEnum):
    """Coordination event types stored in the sync-safe event log."""

    MESSAGE_CREATED = "message.created"
    MESSAGE_ACKED = "message.acked"
    HANDOFF_CREATED = "handoff.created"
    HANDOFF_ACKED = "handoff.acked"
    HANDOFF_CLOSED = "handoff.closed"
    WORK_CREATED = "work.created"
    WORK_UPDATED = "work.updated"
    WORK_STATUS_CHANGED = "work.status_changed"
    WORK_ARCHIVED = "work.archived"
    CLAIM_ACQUIRED = "claim.acquired"
    CLAIM_RELEASED = "claim.released"


def sanitize_host_id(raw: str) -> str:
    """Validate and trim a host identifier for safe per-host directory naming.

    Accepts ``[A-Za-z0-9][A-Za-z0-9._-]{0,127}`` without ``..`` sequences,
    path separators, or NUL bytes. Raises :class:`ValueError` otherwise so
    distinct invalid inputs are never silently aliased onto one host directory.
    """
    if not isinstance(raw, str):
        raise ValueError("host_id must be a string")
    value = raw.strip()
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or ".." in value
        or not _HOST_ID_RE.fullmatch(value)
    ):
        raise ValueError(
            "host_id must be 1-128 characters matching [A-Za-z0-9][A-Za-z0-9._-]* "
            f"without path separators or '..': {raw!r}"
        )
    return value


def default_host_id() -> str:
    """Return a sanitized identifier derived from ``socket.gethostname()``."""
    raw = socket.gethostname().strip()
    cleaned = _HOST_ID_UNSAFE_RE.sub("-", raw)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", ".")
    cleaned = cleaned.strip("._-")[:_HOST_ID_MAX_LEN]
    if not cleaned:
        cleaned = "unknown-host"
    return sanitize_host_id(cleaned)


def default_events_root(context_path: Path) -> Path:
    """Return the default sync-safe event log directory for *context_path*."""
    return Path(context_path) / AFS_STATE_DIR / DEFAULT_EVENTS_SUBDIR


def default_projection_db_path(context_path: Path) -> Path:
    """Return the default local SQLite projection path for *context_path*."""
    return Path(context_path) / AFS_STATE_DIR / DEFAULT_DB_FILENAME


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant is not allowed: {token}")


def _validate_nonempty_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{field_name} must be a non-empty string without NUL bytes")
    return value


def _validate_payload(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("payload must be a JSON object")
    copied: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("payload keys must be strings")
        copied[key] = item
    try:
        _canonical_json(copied)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload must be valid strict JSON: {exc}") from exc
    return copied


@dataclass(frozen=True)
class SyncEvent:
    """Immutable coordination event envelope stored as one JSONL line."""

    event_id: str
    host_id: str
    ts_ms: int
    kind: SyncEventKind
    entity_id: str
    actor: str
    payload: dict[str, Any] = field(default_factory=dict)
    v: int = EVENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            not isinstance(self.v, int)
            or isinstance(self.v, bool)
            or self.v != EVENT_SCHEMA_VERSION
        ):
            raise ValueError(
                f"unsupported event schema version {self.v!r}; "
                f"expected {EVENT_SCHEMA_VERSION}"
            )
        if not is_valid_ulid(self.event_id):
            raise ValueError(f"event_id must be a canonical ULID: {self.event_id!r}")
        sanitized_host = sanitize_host_id(self.host_id)
        if sanitized_host != self.host_id:
            raise ValueError(f"host_id must be trimmed and canonical: {self.host_id!r}")
        _validate_timestamp_ms(self.ts_ms)
        if isinstance(self.kind, SyncEventKind):
            resolved_kind = self.kind
        elif isinstance(self.kind, str):
            resolved_kind = SyncEventKind(self.kind)
        else:
            raise ValueError(f"invalid event kind: {self.kind!r}")
        object.__setattr__(self, "kind", resolved_kind)
        _validate_nonempty_str(self.entity_id, field_name="entity_id")
        _validate_nonempty_str(self.actor, field_name="actor")
        object.__setattr__(self, "payload", _validate_payload(self.payload))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event envelope into a plain JSON-ready dictionary."""
        return {
            "v": self.v,
            "event_id": self.event_id,
            "host_id": self.host_id,
            "ts_ms": self.ts_ms,
            "kind": str(self.kind),
            "entity_id": self.entity_id,
            "actor": self.actor,
            "payload": self.payload,
        }

    def to_json_line(self) -> str:
        """Serialize the event to a compact, newline-terminated JSON line."""
        return _canonical_json(self.to_dict()) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SyncEvent:
        """Validate and construct a :class:`SyncEvent` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("event record must be a JSON object")
        version = data.get("v")
        event_id = data.get("event_id")
        host_id = data.get("host_id")
        ts_ms = data.get("ts_ms")
        kind = data.get("kind")
        entity_id = data.get("entity_id")
        actor = data.get("actor")
        payload = data.get("payload")

        if not isinstance(version, int) or isinstance(version, bool):
            raise ValueError("event field 'v' must be an integer")
        if not isinstance(event_id, str):
            raise ValueError("event field 'event_id' must be a string")
        if not isinstance(host_id, str):
            raise ValueError("event field 'host_id' must be a string")
        validated_ts = _validate_timestamp_ms(ts_ms)
        if not isinstance(kind, str):
            raise ValueError("event field 'kind' must be a string")
        resolved_kind = SyncEventKind(kind)
        validated_entity = _validate_nonempty_str(entity_id, field_name="entity_id")
        validated_actor = _validate_nonempty_str(actor, field_name="actor")
        validated_payload = _validate_payload(payload)
        return cls(
            event_id=event_id,
            host_id=host_id,
            ts_ms=validated_ts,
            kind=resolved_kind,
            entity_id=validated_entity,
            actor=validated_actor,
            payload=validated_payload,
            v=version,
        )

    @classmethod
    def from_json_line(cls, line: str | bytes) -> SyncEvent:
        """Parse and validate a :class:`SyncEvent` from a UTF-8 JSON line."""
        if isinstance(line, bytes):
            text = line.decode("utf-8")
        elif isinstance(line, str):
            text = line
        else:
            raise ValueError("event line must be str or bytes")
        parsed: object = json.loads(text, parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError("event JSON line must decode to an object")
        return cls.from_dict(parsed)


@contextmanager
def _lock_directory(directory: Path) -> Iterator[int]:
    """Hold an exclusive POSIX advisory lock on *directory* without lock files."""
    if os.name != "posix":  # pragma: no cover - non-POSIX fallback
        raise OSError("sync event log appends require POSIX flock support")
    import fcntl

    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_fd = os.open(directory, flags)
    try:
        dir_stat = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_stat.st_mode):
            raise NotADirectoryError(directory)
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        yield dir_fd
    finally:
        os.close(dir_fd)


def _utc_date_from_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError("short write while appending sync event")
        written += count


def _select_segment_path(
    host_dir: Path,
    *,
    date_label: str,
    event_id: str,
    record_len: int,
    rotate_max_bytes: int | None,
) -> Path:
    base = host_dir / f"{date_label}.jsonl"
    if rotate_max_bytes is None:
        return base

    prefix = _ROTATED_SEGMENT_PREFIX.format(date=date_label)
    rotated = sorted(
        (
            entry
            for entry in host_dir.iterdir()
            if entry.name.startswith(prefix) and entry.name.endswith(".jsonl")
        ),
        key=lambda item: item.name,
    )
    candidate = rotated[-1] if rotated else base
    try:
        candidate_stat = os.lstat(candidate)
    except FileNotFoundError:
        return candidate
    if is_linklike(candidate_stat) or not stat.S_ISREG(candidate_stat.st_mode):
        raise ValueError(f"event segment is not a regular file: {candidate}")
    if candidate_stat.st_size > 0 and candidate_stat.st_size + record_len > rotate_max_bytes:
        return host_dir / f"{date_label}-{event_id}.jsonl"
    return candidate


class SyncEventLog:
    """Append-only writer scoped strictly to a single host's directory."""

    def __init__(
        self,
        events_root: Path,
        *,
        host_id: str | None = None,
        generator: MonotonicUlidGenerator | None = None,
        rotate_max_bytes: int | None = None,
        durable: bool = False,
    ) -> None:
        if rotate_max_bytes is not None and (
            not isinstance(rotate_max_bytes, int)
            or isinstance(rotate_max_bytes, bool)
            or rotate_max_bytes <= 0
        ):
            raise ValueError("rotate_max_bytes must be a positive integer or None")
        self.events_root = Path(events_root)
        self.host_id = sanitize_host_id(default_host_id() if host_id is None else host_id)
        self.generator = MonotonicUlidGenerator() if generator is None else generator
        self.rotate_max_bytes = rotate_max_bytes
        self.durable = bool(durable)
        self._thread_lock = threading.Lock()

    @classmethod
    def for_context(
        cls,
        context_path: Path,
        *,
        host_id: str | None = None,
        generator: MonotonicUlidGenerator | None = None,
        rotate_max_bytes: int | None = None,
        durable: bool = False,
    ) -> SyncEventLog:
        """Create a writer targeting ``<context_path>/.afs/sync_events``."""
        return cls(
            default_events_root(context_path),
            host_id=host_id,
            generator=generator,
            rotate_max_bytes=rotate_max_bytes,
            durable=durable,
        )

    @property
    def host_dir(self) -> Path:
        """Return this host's exclusive segment directory."""
        return self.events_root / self.host_id

    def append(
        self,
        kind: SyncEventKind | str,
        *,
        entity_id: str,
        actor: str,
        payload: Mapping[str, Any] | None = None,
        ts_ms: int | None = None,
        event_id: str | None = None,
    ) -> SyncEvent:
        """Build and durably append a new event to this host's log."""
        with self._thread_lock:
            if event_id is None:
                resolved_id = self.generator.generate(ts_ms=ts_ms)
                resolved_ts = parse_ulid_timestamp_ms(resolved_id)
            else:
                if not is_valid_ulid(event_id):
                    raise ValueError(f"event_id must be a canonical ULID: {event_id!r}")
                resolved_id = event_id
                resolved_ts = (
                    parse_ulid_timestamp_ms(event_id)
                    if ts_ms is None
                    else _validate_timestamp_ms(ts_ms)
                )
            resolved_kind = (
                kind if isinstance(kind, SyncEventKind) else SyncEventKind(str(kind))
            )
            event = SyncEvent(
                event_id=resolved_id,
                host_id=self.host_id,
                ts_ms=resolved_ts,
                kind=resolved_kind,
                entity_id=entity_id,
                actor=actor,
                payload={} if payload is None else dict(payload),
            )
            self._append_event_unlocked(event)
            return event

    def append_event(self, event: SyncEvent) -> Path:
        """Append a pre-built :class:`SyncEvent` belonging to this host."""
        with self._thread_lock:
            return self._append_event_unlocked(event)

    def _append_event_unlocked(self, event: SyncEvent) -> Path:
        if event.host_id != self.host_id:
            raise ValueError(
                f"refusing cross-host write: event host_id {event.host_id!r} "
                f"does not match log host_id {self.host_id!r}"
            )
        encoded = event.to_json_line().encode("utf-8")
        assert_no_linklike_components(self.events_root, allow_missing=True)
        host_dir = assert_no_linklike_components(
            self.host_dir, boundary=self.events_root, allow_missing=True
        )
        secure_mkdir(host_dir, mode=_DIR_MODE, durable=self.durable)

        date_label = _utc_date_from_ms(event.ts_ms)
        with _lock_directory(host_dir) as dir_fd:
            segment = _select_segment_path(
                host_dir,
                date_label=date_label,
                event_id=event.event_id,
                record_len=len(encoded),
                rotate_max_bytes=self.rotate_max_bytes,
            )
            assert_no_linklike_components(segment, boundary=host_dir, allow_missing=True)
            existed = segment.exists()
            open_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_APPEND
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            fd = os.open(segment.name, open_flags, _FILE_MODE, dir_fd=dir_fd)
            try:
                file_stat = os.fstat(fd)
                if not stat.S_ISREG(file_stat.st_mode):
                    raise ValueError(f"event segment is not a regular file: {segment}")
                if not existed and hasattr(os, "fchmod"):
                    os.fchmod(fd, _FILE_MODE)
                _write_all(fd, encoded)
                if self.durable:
                    os.fsync(fd)
            finally:
                os.close(fd)
            if self.durable and not existed:
                os.fsync(dir_fd)
        return segment
