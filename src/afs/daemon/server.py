"""``afsd`` server: socket lifecycle, request framing, and RPC dispatch."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .handlers import _HandlersMixin, _Subscriber
from .protocol import (
    _AFS_STATE_DIR,
    DEFAULT_EVENT_BUFFER_SIZE,
    DEFAULT_WATCH_INTERVAL_S,
    DEFAULT_WATCHDOG_INTERVAL_S,
    ERROR_BAD_REQUEST,
    ERROR_INTERNAL,
    ERROR_INVALID_PARAMS,
    ERROR_UNKNOWN_METHOD,
    ERROR_UNSUPPORTED_VERSION,
    MAX_REQUEST_BYTES,
    PROTOCOL_VERSION,
    RpcError,
    _encode_json_line,
    _error_envelope,
    _expand_lexical_path,
    _is_strict_int,
    _now_iso,
    _ok_envelope,
    _path_identity,
    _PidFileLock,
    _prepare_socket_path,
    _read_line,
    _reject_json_constant,
    _require_af_unix,
    _validate_interval,
    default_pid_path,
    default_socket_path,
    validate_socket_path,
)
from .watch import _WatchMixin

if TYPE_CHECKING:
    from ..manager import AFSManager
    from ..schema import AFSConfig

logger = logging.getLogger("afs.afsd")


class _AfsdRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server = cast(_AfsdUnixServer, self.server)
        daemon = server.daemon
        conn = cast(socket.socket, self.request)
        buf = bytearray()
        while not daemon.stop_event.is_set():
            raw_line, too_long = _read_line(
                conn, buf, daemon.stop_event, max_bytes=MAX_REQUEST_BYTES
            )
            if too_long:
                self._send(
                    conn,
                    _error_envelope(
                        None,
                        ERROR_BAD_REQUEST,
                        f"request line exceeds {MAX_REQUEST_BYTES} byte limit",
                    ),
                )
                return
            if raw_line is None:
                return
            keep_open = daemon._handle_raw_request(conn, raw_line)
            if not keep_open:
                return

    @staticmethod
    def _send(conn: socket.socket, payload: dict[str, Any]) -> bool:
        try:
            conn.sendall(_encode_json_line(payload))
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False


def _send_error(conn: socket.socket, request_id: Any, code: str, message: str) -> bool:
    return _AfsdRequestHandler._send(conn, _error_envelope(request_id, code, message))


class _AfsdUnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, server_address: str, *, daemon: Afsd, socket_path: Path) -> None:
        self.daemon = daemon
        self.socket_path = socket_path
        self.socket_identity: tuple[int, int] | None = None
        super().__init__(server_address, _AfsdRequestHandler)

    def server_bind(self) -> None:
        super().server_bind()
        os.chmod(self.socket_path, 0o600)
        self.socket_identity = _path_identity(self.socket_path)

    def handle_error(self, request: Any, client_address: Any) -> None:
        _exc_type, exc, _tb = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            logger.debug("afsd client disconnected: %s", exc)
            return
        logger.warning("afsd request handler error", exc_info=True)


def _resolve_paths(
    raw: Iterable[str | Path] | None, default: tuple[Path, ...]
) -> tuple[Path, ...]:
    if raw is None:
        return default
    return tuple(Path(p).expanduser().resolve() for p in raw)


class Afsd(_WatchMixin, _HandlersMixin):
    """Local AFS control-plane daemon serving NDJSON RPCs over a Unix socket."""

    def __init__(
        self,
        context_path: str | Path,
        *,
        socket_path: str | Path | None = None,
        pid_file: str | Path | None = None,
        config_path: str | Path | None = None,
        watchdog_interval_s: float = DEFAULT_WATCHDOG_INTERVAL_S,
        watch_interval_s: float = DEFAULT_WATCH_INTERVAL_S,
        watch_enabled: bool = True,
        watch_paths: Iterable[str | Path] | None = None,
        lease_dirs: Iterable[str | Path] | None = None,
        lease_paths: Iterable[str | Path] | None = None,
        event_buffer_size: int = DEFAULT_EVENT_BUFFER_SIZE,
    ) -> None:
        _require_af_unix()
        self.context_path = Path(context_path).expanduser().resolve()
        self.socket_path = (
            Path(socket_path).expanduser()
            if socket_path is not None
            else default_socket_path(self.context_path)
        )
        validate_socket_path(self.socket_path)
        self.pid_file = (
            _expand_lexical_path(pid_file)
            if pid_file is not None
            else default_pid_path(self.context_path)
        )
        self.config_path = (
            Path(config_path).expanduser().resolve() if config_path is not None else None
        )
        self.watchdog_interval_s = _validate_interval("watchdog_interval_s", watchdog_interval_s)
        self.watch_interval_s = _validate_interval("watch_interval_s", watch_interval_s)
        self.watch_enabled = bool(watch_enabled)
        if not _is_strict_int(event_buffer_size) or event_buffer_size < 1:
            raise ValueError("event_buffer_size must be a positive integer")
        self.event_buffer_size = event_buffer_size

        state_dir = self.context_path / _AFS_STATE_DIR
        self.watch_paths = _resolve_paths(watch_paths, (state_dir,))
        self.lease_dirs = _resolve_paths(lease_dirs, (state_dir / "leases",))
        self.lease_paths = _resolve_paths(lease_paths, ())

        self.started_at = _now_iso()
        self._started_mono: float = time.monotonic()
        self.watcher_backend = "disabled"
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self._signal_received = False

        self._lifecycle_lock = threading.Lock()
        self._stop_dispatch_lock = threading.Lock()
        self._stop_dispatched = False
        self._running = False
        self._pid_lock = _PidFileLock(self.pid_file)
        self._server: _AfsdUnixServer | None = None
        self._server_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._watcher_thread = None
        self._socket_identity: tuple[int, int] | None = None

        self._stats_lock = threading.Lock()
        self._requests_handled = 0
        self._watchdog_runs = 0
        self._watchdog_last_run_at = None
        self._watchdog_reclaimed_leases = 0
        self._watchdog_reclaimed_work_claims = 0
        self._watchdog_lock = threading.Lock()

        self._events_lock = threading.Lock()
        self._event_seq = 0
        self._event_buffer = deque(maxlen=self.event_buffer_size)
        self._subscribers = set()
        self._subscriber_objs = {}

        self._manager_lock = threading.Lock()
        self._config: AFSConfig | None = None
        self._manager: AFSManager | None = None

    @property
    def is_running(self) -> bool:
        return self._running and not self.stop_event.is_set()

    def __enter__(self) -> Afsd:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _spawn(self, target: Callable[..., Any], name: str, **kwargs: Any) -> threading.Thread:
        thread = threading.Thread(target=target, kwargs=kwargs, name=name, daemon=True)
        thread.start()
        return thread

    def start(self) -> None:
        """Acquire PID lock, bind the Unix socket, and launch background threads."""
        with self._lifecycle_lock:
            if self._running:
                return
            self.stop_event.clear()
            self.ready_event.clear()
            self._signal_received = False
            self._stop_dispatched = False
            self.started_at = _now_iso()
            self._started_mono = time.monotonic()

            self._pid_lock.acquire()
            try:
                socket_str = _prepare_socket_path(self.socket_path)
                server = _AfsdUnixServer(socket_str, daemon=self, socket_path=self.socket_path)
                self._server = server
                self._socket_identity = server.socket_identity
                self._server_thread = self._spawn(
                    server.serve_forever, "afsd-server", poll_interval=0.1
                )
                if self.watchdog_interval_s > 0.0:
                    self._watchdog_thread = self._spawn(self._watchdog_loop, "afsd-watchdog")
                self._start_watcher_unlocked()
                self._running = True
                self.ready_event.set()
            except BaseException:
                self._cleanup_unlocked()
                raise

    def serve_forever(self) -> None:
        """Start the daemon and block until stopped via RPC or ``SIGINT``/``SIGTERM``."""
        on_main = threading.current_thread() is threading.main_thread()
        previous_handlers: dict[int, Any] = {}
        if on_main:
            def _handle_signal(_signum: int, _frame: Any) -> None:
                self._signal_received = True

            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, _handle_signal)
        try:
            self.start()
            while not self.stop_event.is_set() and not self._signal_received:
                self.stop_event.wait(0.1)
        except KeyboardInterrupt:
            self._signal_received = True
        finally:
            self.stop()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    def request_stop(self) -> None:
        """Trigger asynchronous graceful shutdown without blocking the caller."""
        self.stop_event.set()
        self._wake_all_subscribers()
        with self._stop_dispatch_lock:
            if self._stop_dispatched:
                return
            self._stop_dispatched = True
        self._spawn(self.stop, "afsd-stopper")

    def stop(self) -> None:
        """Gracefully shut down server, background loops, socket, and PID lock."""
        self.stop_event.set()
        self._wake_all_subscribers()
        with self._lifecycle_lock:
            self._cleanup_unlocked()

    def _cleanup_unlocked(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            with contextlib.suppress(OSError):
                server.shutdown()
            with contextlib.suppress(OSError):
                server.server_close()

        current = threading.current_thread()
        for attr in ("_server_thread", "_watchdog_thread", "_watcher_thread"):
            thread = cast("threading.Thread | None", getattr(self, attr))
            setattr(self, attr, None)
            if thread is not None and thread is not current and thread.is_alive():
                thread.join(timeout=5.0)

        identity = self._socket_identity
        self._socket_identity = None
        if identity is not None:
            try:
                st = os.lstat(self.socket_path)
            except FileNotFoundError:
                st = None
            if (
                st is not None
                and stat.S_ISSOCK(st.st_mode)
                and (st.st_dev, st.st_ino) == identity
            ):
                with contextlib.suppress(FileNotFoundError, OSError):
                    os.unlink(self.socket_path)

        self._pid_lock.release()
        self._running = False
        self.ready_event.clear()

    def _uptime_s(self) -> float:
        return round(max(0.0, time.monotonic() - self._started_mono), 6)

    def publish_event(self, event: str, payload: dict[str, Any] | None = None) -> int:
        """Append an event to the bounded ring buffer and wake subscribers."""
        if not isinstance(event, str) or not event.strip():
            raise RpcError(ERROR_INVALID_PARAMS, "event must be a non-empty string")
        body = {} if payload is None else payload
        if not isinstance(body, dict):
            raise RpcError(ERROR_INVALID_PARAMS, "payload must be a JSON object")
        with self._events_lock:
            self._event_seq += 1
            seq = self._event_seq
            frame = {
                "v": PROTOCOL_VERSION,
                "event": event,
                "seq": seq,
                "ts": _now_iso(),
                "payload": body,
            }
            self._event_buffer.append(frame)
            subscribers: list[_Subscriber] = list(self._subscriber_objs.values())
        for sub in subscribers:
            sub.notify()
        return seq

    def _wake_all_subscribers(self) -> None:
        with self._events_lock:
            subscribers = list(self._subscriber_objs.values())
        for sub in subscribers:
            sub.notify()

    def _parse_request(
        self, conn: socket.socket, raw_line: bytes
    ) -> tuple[Any, str, dict[str, Any]] | bool:
        """Validate one NDJSON request, or send an error reply and return its send status."""
        try:
            text = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _send_error(conn, None, ERROR_BAD_REQUEST, f"invalid UTF-8: {exc}")
        try:
            parsed = json.loads(text, parse_constant=_reject_json_constant)
        except ValueError as exc:
            return _send_error(conn, None, ERROR_BAD_REQUEST, f"invalid JSON: {exc}")
        if not isinstance(parsed, dict):
            return _send_error(conn, None, ERROR_BAD_REQUEST, "request must be a JSON object")

        request_id = parsed.get("id")
        if "v" not in parsed:
            return _send_error(conn, request_id, ERROR_BAD_REQUEST, "missing protocol version 'v'")
        version = parsed.get("v")
        if not _is_strict_int(version) or version != PROTOCOL_VERSION:
            return _send_error(
                conn,
                request_id,
                ERROR_UNSUPPORTED_VERSION,
                f"unsupported protocol version: {version!r} (expected {PROTOCOL_VERSION})",
            )

        method = parsed.get("method")
        if not isinstance(method, str) or not method.strip():
            return _send_error(conn, request_id, ERROR_BAD_REQUEST, "method must be a non-empty string")

        raw_params = parsed.get("params")
        if raw_params is None:
            return request_id, method, {}
        if isinstance(raw_params, dict):
            return request_id, method, raw_params
        return _send_error(conn, request_id, ERROR_INVALID_PARAMS, "params must be a JSON object")

    def _handle_raw_request(self, conn: socket.socket, raw_line: bytes) -> bool:
        """Parse and execute one NDJSON request line. Returns True to keep connection open."""
        request = self._parse_request(conn, raw_line)
        if isinstance(request, bool):
            return request
        request_id, method, params = request

        with self._stats_lock:
            self._requests_handled += 1

        if method == "events.subscribe":
            try:
                self._handle_subscribe(conn, request_id, params)
            except RpcError as exc:
                return _send_error(conn, request_id, exc.code, exc.message)
            except Exception as exc:  # noqa: BLE001 - top-level RPC boundary isolates handler.
                logger.warning("afsd events.subscribe failed", exc_info=True)
                return _send_error(conn, request_id, ERROR_INTERNAL, str(exc))
            return False

        if method == "shutdown":
            _AfsdRequestHandler._send(conn, _ok_envelope(request_id, {"stopping": True}))
            self.request_stop()
            return False

        handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "ping": self._rpc_ping,
            "status": self._rpc_status,
            "messages.hook": self._rpc_messages_hook,
            "coord.status": self._rpc_coord_status,
            "work.ready": self._rpc_work_ready,
            "watchdog.run": self._rpc_watchdog_run,
            "events.publish": self._rpc_events_publish,
        }
        handler = handlers.get(method)
        if handler is None:
            return _send_error(
                conn, request_id, ERROR_UNKNOWN_METHOD, f"unknown method: {method!r}"
            )

        try:
            result = handler(params)
        except RpcError as exc:
            return _send_error(conn, request_id, exc.code, exc.message)
        except ValueError as exc:
            return _send_error(conn, request_id, ERROR_INVALID_PARAMS, str(exc))
        except Exception as exc:  # noqa: BLE001 - top-level RPC boundary isolates each request.
            logger.warning("afsd RPC %s failed", method, exc_info=True)
            return _send_error(conn, request_id, ERROR_INTERNAL, str(exc))
        return _AfsdRequestHandler._send(conn, _ok_envelope(request_id, result))
