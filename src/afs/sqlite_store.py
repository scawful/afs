"""Shared SQLite connection helper with consistent pragmas and read-only safety."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any, Literal

DEFAULT_BUSY_TIMEOUT_MS = 5000
DEFAULT_MMAP_BYTES = 67_108_864


def open_sqlite(
    path: Path,
    *,
    read_only: bool = False,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    enable_wal: bool = False,
    foreign_keys: bool = True,
    mmap_bytes: int = DEFAULT_MMAP_BYTES,
    immutable_if_no_wal: bool = False,
    isolation_level: Literal["DEFERRED", "EXCLUSIVE", "IMMEDIATE"] | None = "DEFERRED",
    row_factory: Any = sqlite3.Row,
) -> sqlite3.Connection:
    """Open a SQLite connection with consistent pragmas.

    Callers remain responsible for closing the returned connection (for
    example via ``contextlib.closing``) and for validating/creating parent
    directories before writable opens.

    Read-only opens use ``file:...?mode=ro`` URIs and never create directories,
    change permissions, or invoke ``PRAGMA journal_mode=WAL``.
    """
    timeout_ms = max(0, int(busy_timeout_ms))
    timeout_seconds = max(0.001, timeout_ms / 1000.0)
    if read_only:
        resolved = path.resolve()
        base_uri = resolved.as_uri()
        has_wal_sidecar = (
            Path(f"{resolved}-wal").exists() or Path(f"{resolved}-shm").exists()
        )
        if immutable_if_no_wal and not has_wal_sidecar:
            try:
                connection = sqlite3.connect(
                    f"{base_uri}?mode=ro&immutable=1",
                    uri=True,
                    timeout=timeout_seconds,
                    isolation_level=isolation_level,
                )
            except sqlite3.DatabaseError:
                connection = sqlite3.connect(
                    f"{base_uri}?mode=ro",
                    uri=True,
                    timeout=timeout_seconds,
                    isolation_level=isolation_level,
                )
        else:
            connection = sqlite3.connect(
                f"{base_uri}?mode=ro",
                uri=True,
                timeout=timeout_seconds,
                isolation_level=isolation_level,
            )
    else:
        connection = sqlite3.connect(
            str(path),
            timeout=timeout_seconds,
            isolation_level=isolation_level,
        )

    try:
        if row_factory is not None:
            connection.row_factory = row_factory
        connection.execute(f"PRAGMA busy_timeout={timeout_ms}")
        if not read_only:
            if enable_wal:
                connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("PRAGMA synchronous=NORMAL")
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys=ON")
        with contextlib.suppress(sqlite3.OperationalError):
            connection.execute("PRAGMA temp_store=MEMORY")
        mmap_limit = int(mmap_bytes)
        if mmap_limit > 0:
            with contextlib.suppress(sqlite3.OperationalError):
                connection.execute(f"PRAGMA mmap_size={mmap_limit}")
    except Exception:
        connection.close()
        raise
    return connection
