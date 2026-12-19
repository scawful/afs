"""Backward-compatible facade for :mod:`afs.daemon` (``afsd``).

The implementation lives in ``afs.daemon.{protocol,client,server,handlers,watch}``.
This module re-exports the historical public ``afs.afsd`` surface plus the
private helpers existing tests reach for. Monkeypatching
``afs.afsd._has_watchfiles`` still selects the watcher backend.
"""

from __future__ import annotations

from .daemon.client import rpc_call, rpc_subscribe, start_daemon_background, stop_daemon
from .daemon.protocol import (
    CONTEXT_ENV_VAR,
    CONTEXT_ROOT_ENV_VAR,
    DEFAULT_EVENT_BUFFER_SIZE,
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_WATCH_INTERVAL_S,
    DEFAULT_WATCHDOG_INTERVAL_S,
    DEFAULT_WORK_READY_LIMIT,
    ERROR_BAD_REQUEST,
    ERROR_INTERNAL,
    ERROR_INVALID_PARAMS,
    ERROR_UNKNOWN_METHOD,
    ERROR_UNSUPPORTED_VERSION,
    LOG_FILENAME,
    MAX_CHANGED_PATHS,
    MAX_LIMIT,
    MAX_REQUEST_BYTES,
    MAX_SUN_PATH_BYTES,
    MAX_WATCH_ENTRIES,
    PID_FILENAME,
    PROTOCOL_VERSION,
    SOCKET_ENV_VAR,
    SOCKET_FILENAME,
    AfsdError,
    DaemonAlreadyRunningError,
    DaemonUnavailableError,
    RpcError,
    _socket_is_listening,
    default_pid_path,
    default_socket_path,
    read_locked_pid,
    resolve_context_path,
    resolve_socket_path,
    validate_socket_path,
)
from .daemon.server import Afsd
from .daemon.watch import _has_watchfiles

__all__ = [
    "Afsd",
    "AfsdError",
    "CONTEXT_ENV_VAR",
    "CONTEXT_ROOT_ENV_VAR",
    "DEFAULT_EVENT_BUFFER_SIZE",
    "DEFAULT_WATCHDOG_INTERVAL_S",
    "DEFAULT_WATCH_INTERVAL_S",
    "DaemonAlreadyRunningError",
    "DaemonUnavailableError",
    "ERROR_BAD_REQUEST",
    "ERROR_INTERNAL",
    "ERROR_INVALID_PARAMS",
    "ERROR_UNKNOWN_METHOD",
    "ERROR_UNSUPPORTED_VERSION",
    "MAX_REQUEST_BYTES",
    "MAX_SUN_PATH_BYTES",
    "PID_FILENAME",
    "PROTOCOL_VERSION",
    "RpcError",
    "SOCKET_ENV_VAR",
    "SOCKET_FILENAME",
    "default_pid_path",
    "default_socket_path",
    "read_locked_pid",
    "resolve_context_path",
    "resolve_socket_path",
    "rpc_call",
    "rpc_subscribe",
    "start_daemon_background",
    "stop_daemon",
    "validate_socket_path",
]

# Names the monolithic module exposed outside ``__all__``; kept for compatibility.
_COMPAT_REEXPORTS = (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_WORK_READY_LIMIT,
    LOG_FILENAME,
    MAX_CHANGED_PATHS,
    MAX_LIMIT,
    MAX_WATCH_ENTRIES,
    _has_watchfiles,
    _socket_is_listening,
)
