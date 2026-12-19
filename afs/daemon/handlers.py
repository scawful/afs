"""RPC method handlers and the ``events.subscribe`` stream for ``afsd``.

``_HandlersMixin`` is mixed into :class:`afs.daemon.server.Afsd`. AFS managers
and stores are imported lazily inside each handler to keep daemon start-up and
the thin client import-light.
"""

from __future__ import annotations

import contextlib
import os
import select
import socket
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .protocol import (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_WORK_READY_LIMIT,
    ERROR_INVALID_PARAMS,
    MAX_LIMIT,
    PROTOCOL_VERSION,
    RpcError,
    _encode_json_line,
    _is_strict_int,
    _ok_envelope,
    _parse_iso,
)

if TYPE_CHECKING:
    from ..manager import AFSManager
    from ..schema import AFSConfig


@dataclass
class _Subscriber:
    wake_r: int
    wake_w: int

    def notify(self) -> None:
        with contextlib.suppress(BlockingIOError, OSError):
            os.write(self.wake_w, b"\x01")

    def drain(self) -> None:
        while True:
            try:
                chunk = os.read(self.wake_r, 4096)
                if not chunk:
                    return
            except BlockingIOError:
                return
            except OSError:
                return

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.wake_r)
        with contextlib.suppress(OSError):
            os.close(self.wake_w)


def _positive_limit(params: dict[str, Any], default: int) -> int:
    raw_limit = params.get("limit", default)
    if not _is_strict_int(raw_limit) or raw_limit < 1:
        raise RpcError(ERROR_INVALID_PARAMS, "limit must be a positive integer")
    return min(int(raw_limit), MAX_LIMIT)


def _optional_non_negative(params: dict[str, Any], name: str) -> int | None:
    raw = params.get(name)
    if raw is not None and (not _is_strict_int(raw) or raw < 0):
        raise RpcError(ERROR_INVALID_PARAMS, f"{name} must be a non-negative integer or null")
    return int(raw) if raw is not None else None


class _HandlersMixin:
    """Request handlers dispatched by ``Afsd._handle_raw_request``."""

    context_path: Path
    socket_path: Path
    pid_file: Path
    config_path: Path | None
    started_at: str
    watcher_backend: str
    watchdog_interval_s: float
    stop_event: threading.Event
    _stats_lock: threading.Lock
    _requests_handled: int
    _watchdog_runs: int
    _watchdog_last_run_at: str | None
    _watchdog_reclaimed_leases: int
    _watchdog_reclaimed_work_claims: int
    _events_lock: threading.Lock
    _event_seq: int
    _event_buffer: deque[dict[str, Any]]
    _subscribers: set[int]
    _subscriber_objs: dict[int, _Subscriber]
    _manager_lock: threading.Lock
    _config: AFSConfig | None
    _manager: AFSManager | None

    if TYPE_CHECKING:  # Provided by Afsd / _WatchMixin; declared for type checkers only.

        def publish_event(self, event: str, payload: dict[str, Any] | None = None) -> int: ...
        def run_watchdog(self) -> dict[str, int]: ...
        def _uptime_s(self) -> float: ...

    def _get_manager(self) -> AFSManager:
        with self._manager_lock:
            if self._manager is not None:
                return self._manager
            from ..manager import AFSManager

            config = self._get_config_unlocked()
            self._manager = AFSManager(config=config)
            return self._manager

    def _get_config(self) -> AFSConfig:
        with self._manager_lock:
            return self._get_config_unlocked()

    def _get_config_unlocked(self) -> AFSConfig:
        if self._config is not None:
            return self._config
        from ..config import load_runtime_config_model
        from ..schema import AFSConfig, GeneralConfig

        if self.config_path is not None:
            config, _resolved = load_runtime_config_model(
                config_path=self.config_path,
                merge_user=True,
                start_dir=self.context_path,
            )
            self._config = config
        else:
            self._config = AFSConfig(general=GeneralConfig(context_root=self.context_path))
        return self._config

    def _rpc_ping(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "pong": True,
            "pid": os.getpid(),
            "protocol": PROTOCOL_VERSION,
            "started_at": self.started_at,
            "uptime_s": self._uptime_s(),
            "context_path": str(self.context_path),
        }

    def _rpc_status(self, _params: dict[str, Any]) -> dict[str, Any]:
        with self._stats_lock:
            requests_handled = self._requests_handled
            runs = self._watchdog_runs
            last_run_at = self._watchdog_last_run_at
            reclaimed_leases = self._watchdog_reclaimed_leases
            reclaimed_work_claims = self._watchdog_reclaimed_work_claims
        with self._events_lock:
            subscribers = len(self._subscribers)
        return {
            "pid": os.getpid(),
            "protocol": PROTOCOL_VERSION,
            "started_at": self.started_at,
            "uptime_s": self._uptime_s(),
            "context_path": str(self.context_path),
            "socket_path": str(self.socket_path),
            "pid_file": str(self.pid_file),
            "watcher_backend": self.watcher_backend,
            "watchdog": {
                "interval_s": float(self.watchdog_interval_s),
                "runs": runs,
                "last_run_at": last_run_at,
                "reclaimed": {
                    "leases": reclaimed_leases,
                    "work_claims": reclaimed_work_claims,
                },
            },
            "subscribers": subscribers,
            "requests_handled": requests_handled,
        }

    def _rpc_messages_hook(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_agent = params.get("agent")
        if not isinstance(raw_agent, str) or not raw_agent.strip():
            raise RpcError(ERROR_INVALID_PARAMS, "agent must be a non-empty string")

        raw_session = params.get("session_id")
        session_id: str | None
        if raw_session is None:
            session_id = None
        elif isinstance(raw_session, str):
            stripped = raw_session.strip()
            session_id = stripped if stripped else None
        else:
            raise RpcError(ERROR_INVALID_PARAMS, "session_id must be a string or null")

        limit = _positive_limit(params, DEFAULT_MESSAGE_LIMIT)

        raw_mark = params.get("mark_delivered", False)
        if not isinstance(raw_mark, bool):
            raise RpcError(ERROR_INVALID_PARAMS, "mark_delivered must be a boolean")
        mark_delivered = raw_mark
        if mark_delivered and session_id is None:
            raise RpcError(
                ERROR_INVALID_PARAMS, "session_id is required when mark_delivered is true"
            )

        from ..context_layout import LAYOUT_VERSION, detect_layout_version
        from ..hivemind import _validate_agent_name
        from ..message_doorbell import format_digest, is_urgent
        from ..messages import COMMON_SCOPE, MessageBus, normalize_agent_name

        norm_agent = normalize_agent_name(raw_agent)
        if not norm_agent:
            raise RpcError(ERROR_INVALID_PARAMS, "agent must contain valid identifier characters")
        if session_id is not None:
            try:
                session_id = _validate_agent_name(session_id)
            except ValueError as exc:
                raise RpcError(ERROR_INVALID_PARAMS, f"invalid session_id: {exc}") from exc

        empty_result: dict[str, Any] = {
            "agent": norm_agent,
            "session_id": session_id,
            "messages": [],
            "count": 0,
            "more_waiting": False,
            "marked_delivered": 0,
            "digest": "",
        }

        include_legacy = detect_layout_version(self.context_path) != LAYOUT_VERSION
        bus = MessageBus(
            self.context_path,
            scope_id=COMMON_SCOPE,
            config=self._get_config(),
            include_legacy=include_legacy,
        )
        if not bus._root.exists():
            return empty_result
        store = bus._store()
        db_path = store.path
        has_legacy = store.has_legacy_files()
        if not db_path.exists() and not db_path.is_symlink() and not has_legacy:
            return empty_result
        if db_path.exists() and not has_legacy:
            readonly = store._connect_readonly()
            if readonly is None:
                return empty_result
            readonly.close()

        entries = bus.inbox(norm_agent, limit=0)
        already: set[str] = set()
        since: datetime | None = None
        if session_id is not None:
            already = bus.delivered_ids(norm_agent, session_id)
            record = bus.session_record(norm_agent, session_id)
            if record is not None:
                since = _parse_iso(record.get("registered_at"))

        pending: list[dict[str, Any]] = []
        for entry in entries:
            if entry.get("state") != "unread":
                continue
            if str(entry.get("id", "")) in already:
                continue
            if since is not None:
                timestamp = _parse_iso(entry.get("timestamp"))
                if timestamp is None or timestamp <= since:
                    continue
            pending.append(entry)

        if not pending:
            return empty_result

        pending.sort(key=lambda entry: not is_urgent(entry, norm_agent))
        selected = pending[:limit]
        more_waiting = len(pending) > limit

        delivered: list[dict[str, Any]]
        marked = 0
        if mark_delivered and session_id is not None:
            delivered = []
            for entry in selected:
                if bus.claim_delivery(norm_agent, session_id, str(entry["id"])):
                    delivered.append(entry)
                    marked += 1
        else:
            delivered = selected

        digest = format_digest(norm_agent, delivered, more_waiting=more_waiting) if delivered else ""
        return {
            **empty_result,
            "messages": delivered,
            "count": len(delivered),
            "more_waiting": more_waiting,
            "marked_delivered": marked,
            "digest": digest,
        }

    def _rpc_coord_status(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_agent = params.get("agent", "")
        if raw_agent is None:
            agent = ""
        elif isinstance(raw_agent, str):
            agent = raw_agent.strip()
        else:
            raise RpcError(ERROR_INVALID_PARAMS, "agent must be a string")

        raw_project = params.get("project_path")
        project_path: Path | None
        if raw_project is None:
            project_path = None
        elif isinstance(raw_project, str) and raw_project.strip():
            project_path = Path(raw_project).expanduser().resolve()
        else:
            raise RpcError(ERROR_INVALID_PARAMS, "project_path must be a non-empty string or null")

        from ..coord_status import build_coord_status

        return build_coord_status(
            self._get_manager(),
            self.context_path,
            project_path=project_path,
            agent_name=agent,
        )

    def _rpc_work_ready(self, params: dict[str, Any]) -> dict[str, Any]:
        limit = _positive_limit(params, DEFAULT_WORK_READY_LIMIT)

        raw_kind = params.get("kind", "all")
        if not isinstance(raw_kind, str) or raw_kind.strip().lower() not in {
            "all",
            "task",
            "agent_job",
        }:
            raise RpcError(ERROR_INVALID_PARAMS, "kind must be one of: all, task, agent_job")
        kind = raw_kind.strip().lower()

        raw_include_claimed = params.get("include_claimed", False)
        if not isinstance(raw_include_claimed, bool):
            raise RpcError(ERROR_INVALID_PARAMS, "include_claimed must be a boolean")
        include_claimed = raw_include_claimed

        from ..agent_jobs import AgentJobQueue
        from ..scopes import resolve_scope
        from ..tasks import TaskQueue
        from ..work_claims import WorkClaimStore

        scoped = resolve_scope(self.context_path, common=True)
        claimed_tasks: set[str] = set()
        claimed_jobs: set[str] = set()
        if not include_claimed:
            active_claims = WorkClaimStore(self.context_path).list_claimed()
            claimed_tasks = {claim.work_id for claim in active_claims if claim.kind == "task"}
            claimed_jobs = {claim.work_id for claim in active_claims if claim.kind == "agent_job"}

        items: list[dict[str, Any]] = []
        if kind in {"all", "task"}:
            for task in TaskQueue(self.context_path, scope_id=scoped.scope_id).ready(
                include_claimed=True
            ):
                if task.id in claimed_tasks:
                    continue
                items.append(
                    {
                        "kind": "task",
                        "id": task.id,
                        "title": task.title,
                        "status": task.status,
                        "priority": task.priority,
                        "due": task.due,
                    }
                )
        if kind in {"all", "agent_job"}:
            for job in AgentJobQueue(self.context_path).list(status="queue"):
                if job.id in claimed_jobs:
                    continue
                items.append(
                    {
                        "kind": "agent_job",
                        "id": job.id,
                        "title": job.title,
                        "status": job.status,
                        "priority": job.priority,
                    }
                )

        items.sort(key=lambda row: (int(row.get("priority", 5)), str(row["id"])))
        return {
            "items": items[:limit],
            "total": len(items),
            "context_path": str(self.context_path),
            "scope_id": scoped.scope_id,
        }

    def _rpc_watchdog_run(self, _params: dict[str, Any]) -> dict[str, int]:
        return self.run_watchdog()

    def _rpc_events_publish(self, params: dict[str, Any]) -> dict[str, int]:
        event = params.get("event")
        payload = params.get("payload", {})
        if not isinstance(event, str) or not event.strip():
            raise RpcError(ERROR_INVALID_PARAMS, "event must be a non-empty string")
        if payload is not None and not isinstance(payload, dict):
            raise RpcError(ERROR_INVALID_PARAMS, "payload must be a JSON object")
        seq = self.publish_event(event, payload)
        return {"seq": seq}

    def _handle_subscribe(
        self, conn: socket.socket, request_id: Any, params: dict[str, Any]
    ) -> None:
        since_seq = _optional_non_negative(params, "since_seq")
        limit = _optional_non_negative(params, "limit")

        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_r, False)
        os.set_blocking(wake_w, False)
        subscriber = _Subscriber(wake_r=wake_r, wake_w=wake_w)
        sub_id = id(subscriber)

        with self._events_lock:
            current_seq = self._event_seq
            next_seq = (since_seq + 1) if since_seq is not None else (current_seq + 1)
            self._subscribers.add(sub_id)
            self._subscriber_objs[sub_id] = subscriber

        try:
            ack = _ok_envelope(request_id, {"subscribed": True, "seq": current_seq})
            try:
                conn.sendall(_encode_json_line(ack))
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

            if limit == 0:
                return

            sent = 0
            conn_fd = conn.fileno()
            poller = select.poll()
            poller.register(wake_r, select.POLLIN)
            poller.register(conn_fd, select.POLLIN)
            peer_write_closed = False

            while not self.stop_event.is_set():
                with self._events_lock:
                    batch = [
                        frame for frame in self._event_buffer if int(frame["seq"]) >= next_seq
                    ]
                    if batch:
                        next_seq = int(batch[-1]["seq"]) + 1
                    subscriber.drain()

                for frame in batch:
                    try:
                        conn.sendall(_encode_json_line(frame))
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    sent += 1
                    if limit is not None and sent >= limit:
                        return

                if self.stop_event.is_set():
                    return

                try:
                    ready = poller.poll()
                except InterruptedError:
                    continue
                except OSError:
                    return

                for fd, mask in ready:
                    if fd == wake_r:
                        subscriber.drain()
                    elif fd == conn_fd:
                        if mask & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                            return
                        if mask & select.POLLIN and not peer_write_closed:
                            try:
                                peek = conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                            except BlockingIOError:
                                continue
                            except OSError:
                                return
                            if peek == b"":
                                # Peer called shutdown(SHUT_WR) while still reading events;
                                # stop watching POLLIN and wait on POLLHUP/wake_r.
                                peer_write_closed = True
                                poller.modify(conn_fd, 0)
                            else:
                                # Drain unexpected extra bytes so select does not spin.
                                with contextlib.suppress(BlockingIOError, OSError):
                                    conn.recv(4096, socket.MSG_DONTWAIT)
        finally:
            with self._events_lock:
                self._subscribers.discard(sub_id)
                self._subscriber_objs.pop(sub_id, None)
            subscriber.close()
