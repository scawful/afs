"""Wire protocol, path resolution, and PID-lock primitives shared by ``afsd``.

Everything here is standard-library only so the thin client (``client.py``)
can import it without pulling in the server, handlers, or AFS managers.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import math
import os
import select
import socket
import stat
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 1024 * 1024
DEFAULT_EVENT_BUFFER_SIZE = 256
DEFAULT_WATCHDOG_INTERVAL_S = 30.0
DEFAULT_WATCH_INTERVAL_S = 2.0
DEFAULT_MESSAGE_LIMIT = 10
DEFAULT_WORK_READY_LIMIT = 50
MAX_LIMIT = 200
MAX_WATCH_ENTRIES = 50_000
MAX_CHANGED_PATHS = 100

_AFS_STATE_DIR = ".afs"
SOCKET_FILENAME = "afsd.sock"
PID_FILENAME = "afsd.pid"
LOG_FILENAME = "afsd.log"
SOCKET_ENV_VAR = "AFS_DAEMON_SOCKET"
CONTEXT_ENV_VAR = "AFS_CONTEXT"
CONTEXT_ROOT_ENV_VAR = "AFS_CONTEXT_ROOT"

# sizeof(sockaddr_un.sun_path): 104 on macOS/BSD, 108 on Linux (includes NUL).
MAX_SUN_PATH_BYTES = 104 if sys.platform == "darwin" else 108

ERROR_BAD_REQUEST = "bad_request"
ERROR_UNSUPPORTED_VERSION = "unsupported_version"
ERROR_UNKNOWN_METHOD = "unknown_method"
ERROR_INVALID_PARAMS = "invalid_params"
ERROR_INTERNAL = "internal_error"


class AfsdError(RuntimeError):
    """Base error raised by ``afsd`` daemon and client helpers."""


class DaemonAlreadyRunningError(AfsdError):
    """Raised when another ``afsd`` instance already holds the PID lock or socket."""


class DaemonUnavailableError(AfsdError):
    """Raised when the ``afsd`` socket cannot be reached or times out."""


class RpcError(AfsdError):
    """Structured RPC error returned to or from ``afsd``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant: {token}")


def _encode_json_line(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
        + b"\n"
    )


def _ok_envelope(request_id: Any, result: Any) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "id": request_id, "ok": True, "result": result}


def _error_envelope(request_id: Any, code: str, message: str) -> dict[str, Any]:
    return {
        "v": PROTOCOL_VERSION,
        "id": request_id,
        "ok": False,
        "error": {"code": code, "message": message},
    }


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _validate_interval(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return numeric


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def default_socket_path(context_path: Path) -> Path:
    """Return the default Unix socket path for *context_path*."""
    return context_path / _AFS_STATE_DIR / SOCKET_FILENAME


def default_pid_path(context_path: Path) -> Path:
    """Return the default PID lock file path for *context_path*."""
    return context_path / _AFS_STATE_DIR / PID_FILENAME


def resolve_context_path(context: str | Path | None = None) -> Path:
    """Resolve the AFS context path from explicit arg, env vars, or ``~/.context``."""
    if context is not None and str(context).strip():
        return Path(context).expanduser().resolve()
    for env_name in (CONTEXT_ENV_VAR, CONTEXT_ROOT_ENV_VAR):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    return (Path.home() / ".context").expanduser().resolve()


def resolve_socket_path(
    context_path: Path | None = None,
    socket_path: str | Path | None = None,
) -> Path:
    """Resolve the daemon socket path without lengthening explicit symlinked paths."""
    if socket_path is not None and str(socket_path).strip():
        return Path(socket_path).expanduser()
    env_socket = os.environ.get(SOCKET_ENV_VAR, "").strip()
    if env_socket:
        return Path(env_socket).expanduser()
    ctx = context_path if context_path is not None else resolve_context_path()
    return default_socket_path(ctx)


def validate_socket_path(socket_path: Path) -> str:
    """Validate that *socket_path* fits in ``sockaddr_un.sun_path``."""
    raw = os.fspath(socket_path)
    if not raw or not raw.strip():
        raise ValueError("socket path must be non-empty")
    encoded = os.fsencode(raw)
    if b"\x00" in encoded:
        raise ValueError("socket path must not contain NUL bytes")
    max_usable = MAX_SUN_PATH_BYTES - 1
    if len(encoded) > max_usable:
        raise ValueError(
            f"Unix socket path is too long ({len(encoded)} bytes; max {max_usable} "
            f"on {sys.platform}): {raw}. Pass --socket or set {SOCKET_ENV_VAR} to a shorter path."
        )
    return raw


def _expand_lexical_path(raw: str | Path) -> Path:
    """Expand ``~`` and make absolute without resolving a trailing symlink."""
    expanded = Path(raw).expanduser()
    return Path(os.path.abspath(os.fspath(expanded)))


def _require_af_unix() -> None:
    if not hasattr(socket, "AF_UNIX"):
        raise AfsdError("AF_UNIX sockets are not supported on this platform")


def _ensure_private_parent(path: Path) -> None:
    parent = path.parent
    if parent.exists():
        if not parent.is_dir():
            raise AfsdError(f"parent path is not a directory: {parent}")
        return
    from ..atomic_io import secure_mkdir

    secure_mkdir(parent.resolve(), mode=0o700)


def _path_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_pid_from_fd(fd: int) -> int | None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 64).decode("ascii", errors="ignore").strip()
    except OSError:
        return None
    if raw.isdigit():
        pid = int(raw)
        return pid if pid > 0 else None
    return None


def _is_would_block(exc: OSError) -> bool:
    return exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK)


def read_locked_pid(pid_file: Path) -> int | None:
    """Return the PID holding *pid_file*'s flock, or ``None`` if absent/unlocked.

    Returns ``-1`` if the lock is currently held but the file content is not yet
    a valid positive PID.
    """
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(pid_file, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
        raise
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if _is_would_block(exc):
                pid = _read_pid_from_fd(fd)
                return pid if pid is not None else -1
            raise
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


class _PidFileLock:
    """Exclusive non-blocking ``fcntl.flock`` lock stored in a PID file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None
        self._identity: tuple[int, int] | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        if self.path.is_symlink():
            raise AfsdError(f"refusing to use symlink as PID file: {self.path}")
        _ensure_private_parent(self.path)
        flags = (
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            fd = os.open(self.path, flags, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise AfsdError(f"refusing to use symlink as PID file: {self.path}") from exc
            raise
        try:
            file_stat = os.fstat(fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise AfsdError(f"PID path is not a regular file: {self.path}")
            if hasattr(os, "fchmod"):
                with contextlib.suppress(OSError):
                    os.fchmod(fd, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if _is_would_block(exc):
                    existing = _read_pid_from_fd(fd)
                    detail = f"pid={existing}" if existing is not None else "lock held"
                    raise DaemonAlreadyRunningError(
                        f"afsd is already running ({detail}, pid_file={self.path})"
                    ) from None
                raise
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            payload = f"{os.getpid()}\n".encode("ascii")
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                written += os.write(fd, view[written:])
            with contextlib.suppress(OSError):
                os.fsync(fd)
            self._identity = (file_stat.st_dev, file_stat.st_ino)
            self._fd = fd
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        fd = self._fd
        identity = self._identity
        self._fd = None
        self._identity = None
        if fd is None:
            return
        try:
            if identity is not None and _path_identity(self.path) == identity:
                with contextlib.suppress(FileNotFoundError, OSError):
                    os.unlink(self.path)
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _socket_is_listening(socket_str: str) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.2)
        probe.connect(socket_str)
        return True
    except (FileNotFoundError, ConnectionRefusedError, TimeoutError, OSError):
        return False
    finally:
        probe.close()


def _prepare_socket_path(socket_path: Path) -> str:
    socket_str = validate_socket_path(socket_path)
    _ensure_private_parent(socket_path)
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return socket_str
    if stat.S_ISLNK(st.st_mode):
        raise AfsdError(f"refusing to remove symlink at socket path: {socket_path}")
    if not stat.S_ISSOCK(st.st_mode):
        raise AfsdError(f"refusing to overwrite non-socket file at {socket_path}")
    if _socket_is_listening(socket_str):
        raise DaemonAlreadyRunningError(
            f"afsd socket is already accepting connections: {socket_path}"
        )
    with contextlib.suppress(FileNotFoundError):
        os.unlink(socket_path)
    return socket_str


def _read_line(
    conn: socket.socket,
    buf: bytearray,
    stop_event: threading.Event,
    *,
    max_bytes: int,
) -> tuple[bytes | None, bool]:
    """Read one ``\\n``-delimited line up to *max_bytes* (including ``\\n``)."""
    while not stop_event.is_set():
        newline = buf.find(b"\n")
        if newline != -1:
            line = bytes(buf[:newline])
            del buf[: newline + 1]
            return line, (newline + 1) > max_bytes
        if len(buf) >= max_bytes:
            return b"", True
        try:
            readable, _, _ = select.select([conn], [], [], 0.2)
        except InterruptedError:
            continue
        except (OSError, ValueError):
            return None, False
        if not readable:
            continue
        try:
            chunk = conn.recv(65536)
        except InterruptedError:
            continue
        except (BlockingIOError, TimeoutError):
            continue
        except OSError:
            return None, False
        if not chunk:
            if buf:
                trailing = bytes(buf)
                buf.clear()
                return trailing, len(trailing) > max_bytes
            return None, False
        buf.extend(chunk)
    return None, False
