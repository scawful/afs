"""Local AFS control-plane daemon (``afsd``) and NDJSON Unix-socket client.

Serves short-lived RPC calls and long-lived ``events.subscribe`` streams over a
mode-``0600`` ``AF_UNIX`` ``SOCK_STREAM`` socket guarded by an ``fcntl.flock``
PID file. Uses the Python standard library only, with opportunistic
``watchfiles`` support and a graceful ``mtime_ns``-polling fallback.

Modules: ``protocol`` (wire format, paths, PID lock), ``client`` (thin RPC
client and process control), ``server`` (``Afsd`` lifecycle and dispatch),
``handlers`` (RPC methods), ``watch`` (filesystem watcher and watchdog).
Attributes resolve lazily so client-only callers never import the server.
"""

from __future__ import annotations

import importlib
from typing import Any

_PROTOCOL_EXPORTS = (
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
    "validate_socket_path",
)
_CLIENT_EXPORTS = ("rpc_call", "rpc_subscribe", "start_daemon_background", "stop_daemon")

_EXPORTS: dict[str, str] = {
    **dict.fromkeys(_PROTOCOL_EXPORTS, "protocol"),
    **dict.fromkeys(_CLIENT_EXPORTS, "client"),
    "Afsd": "server",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
