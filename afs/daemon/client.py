"""Thin NDJSON client and process-control helpers for ``afsd``.

Imports only :mod:`afs.daemon.protocol`, so ``afs daemon ping|status|watch``
never loads the server, handlers, or AFS managers.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .protocol import (
    DEFAULT_WATCH_INTERVAL_S,
    DEFAULT_WATCHDOG_INTERVAL_S,
    ERROR_INTERNAL,
    LOG_FILENAME,
    MAX_REQUEST_BYTES,
    PROTOCOL_VERSION,
    AfsdError,
    DaemonAlreadyRunningError,
    DaemonUnavailableError,
    RpcError,
    _encode_json_line,
    _ensure_private_parent,
    _pid_alive,
    _require_af_unix,
    _socket_is_listening,
    _validate_interval,
    read_locked_pid,
    validate_socket_path,
)

_MAX_RESPONSE_BYTES = 4 * MAX_REQUEST_BYTES


def _connect_unix(socket_path: Path, *, timeout: float) -> socket.socket:
    _require_af_unix()
    socket_str = validate_socket_path(socket_path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(socket_str)
    except (FileNotFoundError, ConnectionRefusedError, TimeoutError, OSError) as exc:
        sock.close()
        raise DaemonUnavailableError(f"cannot connect to afsd at {socket_path}: {exc}") from exc
    return sock


def _request(method: str, params: dict[str, Any], request_id: Any) -> bytes:
    return _encode_json_line(
        {"v": PROTOCOL_VERSION, "id": request_id, "method": method, "params": params}
    )


def rpc_call(
    socket_path: Path,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: Any = 1,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Send one NDJSON RPC request to ``afsd`` and return the parsed response envelope."""
    payload = _request(method, {} if params is None else params, request_id)
    sock = _connect_unix(socket_path, timeout=timeout)
    try:
        sock.sendall(payload)
        with sock.makefile("rb") as reader:
            line = reader.readline(_MAX_RESPONSE_BYTES + 1)
    except (TimeoutError, ConnectionResetError, BrokenPipeError, OSError) as exc:
        raise DaemonUnavailableError(f"afsd RPC {method!r} failed: {exc}") from exc
    finally:
        sock.close()
    if not line:
        raise DaemonUnavailableError(f"afsd closed connection before replying to {method!r}")
    if len(line) > _MAX_RESPONSE_BYTES and not line.endswith(b"\n"):
        raise AfsdError("afsd response line exceeded 4 MiB limit")
    parsed = json.loads(line.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise AfsdError("afsd returned a non-object JSON response")
    return parsed


def rpc_subscribe(
    socket_path: Path,
    *,
    since_seq: int | None = None,
    limit: int | None = None,
    request_id: Any = 1,
    timeout: float = 5.0,
    include_ack: bool = False,
) -> Iterator[dict[str, Any]]:
    """Subscribe to ``afsd`` events and yield decoded NDJSON frames."""
    params: dict[str, Any] = {}
    if since_seq is not None:
        params["since_seq"] = since_seq
    if limit is not None:
        params["limit"] = limit
    payload = _request("events.subscribe", params, request_id)
    sock = _connect_unix(socket_path, timeout=timeout)
    try:
        sock.sendall(payload)
        with sock.makefile("rb") as reader:
            ack_line = reader.readline(_MAX_RESPONSE_BYTES + 1)
            if not ack_line:
                raise DaemonUnavailableError("afsd closed connection before subscribe ack")
            ack = json.loads(ack_line.decode("utf-8"))
            if not isinstance(ack, dict):
                raise AfsdError("afsd returned malformed subscribe ack")
            if not ack.get("ok"):
                raw_err = ack.get("error")
                err: dict[str, Any] = raw_err if isinstance(raw_err, dict) else {}
                raise RpcError(
                    str(err.get("code") or ERROR_INTERNAL),
                    str(err.get("message") or "subscribe rejected"),
                )
            if include_ack:
                yield ack
            # Disable read timeout after ack for long-lived streaming.
            sock.settimeout(None)
            while True:
                line = reader.readline(_MAX_RESPONSE_BYTES + 1)
                if not line:
                    break
                frame = json.loads(line.decode("utf-8"))
                if isinstance(frame, dict):
                    yield frame
    except (TimeoutError, ConnectionResetError, BrokenPipeError, OSError) as exc:
        raise DaemonUnavailableError(f"afsd subscribe interrupted: {exc}") from exc
    finally:
        sock.close()


def _wait_until_stopped(socket_path: Path, pid_file: Path, *, timeout: float) -> bool:
    socket_str = os.fspath(socket_path)
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() <= deadline:
        locked_pid = read_locked_pid(pid_file)
        if locked_pid is None and not _socket_is_listening(socket_str):
            return True
        time.sleep(0.05)
    return read_locked_pid(pid_file) is None and not _socket_is_listening(socket_str)


def _cleanup_stale_files(socket_path: Path, pid_file: Path) -> None:
    if read_locked_pid(pid_file) is None and not pid_file.is_symlink():
        with contextlib.suppress(FileNotFoundError, OSError):
            os.unlink(pid_file)
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if stat.S_ISSOCK(st.st_mode) and not _socket_is_listening(os.fspath(socket_path)):
        with contextlib.suppress(FileNotFoundError, OSError):
            os.unlink(socket_path)


def stop_daemon(
    socket_path: Path,
    pid_file: Path,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Stop a running ``afsd`` via RPC ``shutdown``, falling back to ``SIGTERM``."""
    validate_socket_path(socket_path)
    timeout_s = _validate_interval("timeout", timeout)
    locked_pid = read_locked_pid(pid_file)
    socket_str = os.fspath(socket_path)

    def _result(stopped: bool, pid: int | None, **extra: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"stopped": stopped, **extra, "pid": pid}
        body.update(socket_path=socket_str, pid_file=str(pid_file))
        return body

    rpc_sent = False
    try:
        response = rpc_call(socket_path, "shutdown", {}, timeout=min(timeout_s or 1.0, 2.0))
        rpc_sent = bool(response.get("ok"))
    except DaemonUnavailableError:
        rpc_sent = False

    if rpc_sent:
        if _wait_until_stopped(socket_path, pid_file, timeout=max(0.5, timeout_s)):
            pid = locked_pid if locked_pid and locked_pid > 0 else None
            return _result(True, pid, method="rpc")
        locked_pid = read_locked_pid(pid_file)

    if locked_pid is not None and locked_pid > 0 and _pid_alive(locked_pid):
        try:
            os.kill(locked_pid, signal.SIGTERM)
        except ProcessLookupError:
            _cleanup_stale_files(socket_path, pid_file)
            return _result(True, locked_pid, method="sigterm")
        if _wait_until_stopped(socket_path, pid_file, timeout=max(0.5, timeout_s)):
            _cleanup_stale_files(socket_path, pid_file)
            return _result(True, locked_pid, method="sigterm")
        return _result(False, locked_pid, reason="timeout")

    _cleanup_stale_files(socket_path, pid_file)
    return _result(False, None, reason="not_running")


def _open_private_log(log_path: Path) -> Any:
    log_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_APPEND
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    log_fd = os.open(log_path, log_flags, 0o600)
    try:
        return os.fdopen(log_fd, "ab")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(log_fd)
        raise


def start_daemon_background(
    context_path: Path,
    *,
    socket_path: Path,
    pid_file: Path,
    config_path: Path | None = None,
    watchdog_interval_s: float = DEFAULT_WATCHDOG_INTERVAL_S,
    watch_interval_s: float = DEFAULT_WATCH_INTERVAL_S,
    watch_enabled: bool = True,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Launch ``afsd`` detached in the background and wait until ``ping`` succeeds."""
    _require_af_unix()
    socket_str = validate_socket_path(socket_path)
    _validate_interval("watchdog_interval_s", watchdog_interval_s)
    _validate_interval("watch_interval_s", watch_interval_s)
    timeout_s = _validate_interval("timeout", timeout)

    existing_pid = read_locked_pid(pid_file)
    if existing_pid is not None:
        detail = f"pid={existing_pid}" if existing_pid > 0 else "lock held"
        raise DaemonAlreadyRunningError(
            f"afsd is already running ({detail}, pid_file={pid_file})"
        )
    if _socket_is_listening(socket_str):
        raise DaemonAlreadyRunningError(
            f"afsd socket is already accepting connections: {socket_path}"
        )

    _ensure_private_parent(pid_file)
    log_path = pid_file.parent / LOG_FILENAME
    cmd = [
        sys.executable,
        "-m",
        "afs",
        "daemon",
        "start",
        "--foreground",
        "--context",
        str(context_path),
        "--socket",
        socket_str,
        "--pid-file",
        str(pid_file),
        "--watchdog-interval",
        str(watchdog_interval_s),
        "--watch-interval",
        str(watch_interval_s),
    ]
    if not watch_enabled:
        cmd.append("--no-watch")
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])

    log_offset = log_path.stat().st_size if log_path.exists() and not log_path.is_symlink() else 0
    with _open_private_log(log_path) as log_stream:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_stream,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + max(0.2, timeout_s)
    while time.monotonic() <= deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            detail = ""
            with contextlib.suppress(OSError):
                with log_path.open("rb") as stream:
                    stream.seek(log_offset)
                    detail = stream.read(1024).decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise AfsdError(f"afsd exited during startup (code {exit_code}){suffix}")
        with contextlib.suppress(DaemonUnavailableError):
            response = rpc_call(socket_path, "ping", {}, timeout=0.5)
            if response.get("ok") and isinstance(response.get("result"), dict):
                result = response["result"]
                return {
                    "started": True,
                    "pid": result.get("pid", proc.pid),
                    "protocol": result.get("protocol", PROTOCOL_VERSION),
                    "started_at": result.get("started_at", ""),
                    "context_path": str(context_path),
                    "socket_path": socket_str,
                    "pid_file": str(pid_file),
                }
        time.sleep(0.05)

    with contextlib.suppress(ProcessLookupError, OSError):
        proc.terminate()
    raise DaemonUnavailableError(f"timed out waiting for afsd to listen on {socket_path}")
