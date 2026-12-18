"""Tests for the local AFS control-plane daemon (``afsd``) and ``afs daemon`` CLI."""

from __future__ import annotations

import importlib.machinery
import json
import os
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from afs import afsd, leases
from afs.cli import main as cli_main
from afs.manager import AFSManager
from afs.messages import COMMON_SCOPE, MessageBus
from afs.schema import AFSConfig, GeneralConfig
from afs.tasks import TaskQueue
from afs.work_claims import WorkClaimStore

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _dead_pid() -> int:
    pid = 999_999
    while leases._pid_alive(pid):
        pid -= 1
    return pid


def _wait_until(predicate: Any, *, timeout: float = 3.0, step: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step)
    assert predicate()


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            path = Path(dirpath) / name
            st = path.lstat()
            snap[str(path.relative_to(root))] = (st.st_mtime_ns, st.st_size)
    return snap


@pytest.fixture
def short_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Provide a short ``/tmp`` directory (fits ``sun_path``) with isolated env."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="afsd-") as raw:
        base = Path(raw)
        home = base / "home"
        home.mkdir(mode=0o700)
        cfg = base / "cfg"
        cfg.mkdir(mode=0o700)
        ctx = base / "ctx"
        ctx.mkdir(mode=0o700)
        monkeypatch.chdir(base)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
        monkeypatch.setenv("AFS_CONFIG_HOME", str(cfg / "afs"))
        monkeypatch.setenv("AFS_CONTEXT_ROOT", str(ctx))
        monkeypatch.setenv("AFS_HISTORY_DISABLED", "1")
        monkeypatch.setenv("AFS_AGENT_REGISTRY_PATH", str(base / "agent_registry.json"))
        monkeypatch.delenv("AFS_DAEMON_SOCKET", raising=False)
        monkeypatch.delenv("AFS_CONTEXT", raising=False)
        yield base


def _init_context(ctx: Path, project: Path) -> AFSManager:
    project.mkdir(parents=True, exist_ok=True)
    manager = AFSManager(config=AFSConfig(general=GeneralConfig(context_root=ctx)))
    manager.ensure(path=project, context_root=ctx)
    return manager


def test_socket_path_length_validation() -> None:
    over_limit = Path("/tmp/" + ("a" * afsd.MAX_SUN_PATH_BYTES) + ".sock")
    with pytest.raises(ValueError, match="too long"):
        afsd.validate_socket_path(over_limit)
    with pytest.raises(ValueError, match="NUL"):
        afsd.validate_socket_path(Path("/tmp/bad\x00.sock"))
    exact_max = Path("/tmp/" + ("b" * (afsd.MAX_SUN_PATH_BYTES - 1 - len("/tmp/"))))
    assert afsd.validate_socket_path(exact_max) == str(exact_max)


def test_ping_status_permissions_and_cleanup(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    daemon = afsd.Afsd(ctx, watchdog_interval_s=0.0, watch_enabled=False)
    daemon.start()
    try:
        assert daemon.socket_path.exists()
        assert daemon.pid_file.exists()
        sock_mode = stat.S_IMODE(os.lstat(daemon.socket_path).st_mode)
        pid_mode = stat.S_IMODE(os.lstat(daemon.pid_file).st_mode)
        assert sock_mode == 0o600
        assert pid_mode == 0o600
        assert afsd.read_locked_pid(daemon.pid_file) == os.getpid()

        ping = afsd.rpc_call(daemon.socket_path, "ping", request_id="p1")
        assert ping["v"] == 1
        assert ping["id"] == "p1"
        assert ping["ok"] is True
        assert ping["result"]["pong"] is True
        assert ping["result"]["pid"] == os.getpid()
        assert ping["result"]["protocol"] == 1
        assert ping["result"]["context_path"] == str(ctx.resolve())
        assert isinstance(ping["result"]["uptime_s"], float)

        status = afsd.rpc_call(daemon.socket_path, "status", request_id=2)
        assert status["ok"] is True
        res = status["result"]
        assert res["watcher_backend"] == "disabled"
        assert res["subscribers"] == 0
        assert res["requests_handled"] == 2
        assert res["socket_path"] == str(daemon.socket_path)
        assert res["pid_file"] == str(daemon.pid_file)
        assert res["watchdog"] == {
            "interval_s": 0.0,
            "runs": 0,
            "last_run_at": None,
            "reclaimed": {"leases": 0, "work_claims": 0},
        }
    finally:
        daemon.stop()

    assert not daemon.socket_path.exists()
    assert not daemon.pid_file.exists()
    assert afsd.read_locked_pid(daemon.pid_file) is None


def test_duplicate_daemon_rejected_and_stale_socket_cleaned(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    state_dir = ctx / ".afs"
    state_dir.mkdir(mode=0o700, parents=True)
    stale_sock = state_dir / "afsd.sock"
    stale_pid = state_dir / "afsd.pid"
    stale_pid.write_text(f"{_dead_pid()}\n", encoding="utf-8")

    # Create an unbound/closed Unix socket file to simulate a crashed daemon.
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    raw.bind(str(stale_sock))
    raw.close()
    assert stale_sock.exists()

    with afsd.Afsd(ctx, watchdog_interval_s=0.0, watch_enabled=False) as first:
        assert first.socket_path == stale_sock
        assert afsd.read_locked_pid(stale_pid) == os.getpid()

        # Second daemon sharing the same PID file must fail without unlinking socket.
        second = afsd.Afsd(ctx, watchdog_interval_s=0.0, watch_enabled=False)
        with pytest.raises(afsd.DaemonAlreadyRunningError):
            second.start()
        assert stale_sock.exists()
        assert afsd.rpc_call(stale_sock, "ping")["ok"] is True

        # Second daemon with a different PID file but same active socket also fails.
        other_pid = short_dir / "other.pid"
        third = afsd.Afsd(
            ctx,
            socket_path=stale_sock,
            pid_file=other_pid,
            watchdog_interval_s=0.0,
            watch_enabled=False,
        )
        with pytest.raises(afsd.DaemonAlreadyRunningError):
            third.start()
        assert afsd.read_locked_pid(other_pid) is None


def test_protocol_errors_and_multiple_requests_per_connection(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    with afsd.Afsd(ctx, watchdog_interval_s=0.0, watch_enabled=False) as daemon:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(2.0)
            sock.connect(str(daemon.socket_path))
            reader = sock.makefile("rb")

            def send_raw(line: bytes) -> dict[str, Any]:
                sock.sendall(line)
                return json.loads(reader.readline().decode("utf-8"))

            assert send_raw(b"{not-json\n")["error"]["code"] == "bad_request"
            assert send_raw(b'["list"]\n')["error"]["code"] == "bad_request"
            assert send_raw(b'{"id":1,"method":"ping"}\n')["error"]["code"] == "bad_request"
            assert (
                send_raw(b'{"v":2,"id":2,"method":"ping"}\n')["error"]["code"]
                == "unsupported_version"
            )
            assert (
                send_raw(b'{"v":true,"id":3,"method":"ping"}\n')["error"]["code"]
                == "unsupported_version"
            )
            assert send_raw(b'{"v":1,"id":4,"method":""}\n')["error"]["code"] == "bad_request"
            assert (
                send_raw(b'{"v":1,"id":5,"method":"ping","params":[]}\n')["error"]["code"]
                == "invalid_params"
            )
            assert (
                send_raw(b'{"v":1,"id":6,"method":"no.such"}\n')["error"]["code"]
                == "unknown_method"
            )
            assert send_raw(b'{"v":1,"id":7,"method":"ping"}\n')["ok"] is True
            # Omitted id and params are accepted.
            bare = send_raw(b'{"v":1,"method":"ping"}\n')
            assert bare["ok"] is True and bare["id"] is None

        # Oversized request (> 1 MiB) receives bad_request and closes cleanly.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(2.0)
            sock.connect(str(daemon.socket_path))
            reader = sock.makefile("rb")
            huge = b'{"v":1,"id":9,"method":"ping","params":{"x":"' + (b"a" * afsd.MAX_REQUEST_BYTES) + b'"}}\n'
            sock.sendall(huge)
            resp = json.loads(reader.readline().decode("utf-8"))
            assert resp["ok"] is False
            assert resp["error"]["code"] == "bad_request"
            assert reader.readline() == b""


def test_messages_hook_readonly_on_empty_and_delivery_claim(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    _init_context(ctx, short_dir / "proj")
    runtime_dir = short_dir / "run"
    runtime_dir.mkdir(mode=0o700)
    sock_path = runtime_dir / "afsd.sock"
    pid_path = runtime_dir / "afsd.pid"

    before = _snapshot_tree(ctx)
    with afsd.Afsd(
        ctx,
        socket_path=sock_path,
        pid_file=pid_path,
        watchdog_interval_s=0.0,
        watch_enabled=False,
    ):
        # Empty context: zero disk writes even when mark_delivered=True.
        empty = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": "s1", "limit": 5, "mark_delivered": True},
        )
        assert empty["ok"] is True
        assert empty["result"]["messages"] == []
        assert empty["result"]["count"] == 0
        assert empty["result"]["marked_delivered"] == 0
        assert _snapshot_tree(ctx) == before

        # Parameter validation.
        bad_agent = afsd.rpc_call(sock_path, "messages.hook", {"agent": "   "})
        assert bad_agent["error"]["code"] == "invalid_params"
        bad_mark = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": None, "mark_delivered": True},
        )
        assert bad_mark["error"]["code"] == "invalid_params"
        bad_sess = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": "a/b"},
        )
        assert bad_sess["error"]["code"] == "invalid_params"

        # Send two messages (one status, one urgent request) and check read-only poll.
        bus = MessageBus(ctx, scope_id=COMMON_SCOPE, include_legacy=True)
        bus.send("beta", "status", {"text": "fyi"}, to="alpha")
        bus.send("beta", "request", {"text": "urgent item"}, to="alpha")

        after_send = _snapshot_tree(ctx)
        peek = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": None, "limit": 1, "mark_delivered": False},
        )
        assert peek["ok"] is True
        assert peek["result"]["count"] == 1
        assert peek["result"]["more_waiting"] is True
        assert peek["result"]["marked_delivered"] == 0
        # Urgent request is prioritized ahead of status note.
        assert peek["result"]["messages"][0]["type"] == "request"
        assert "urgent item" in peek["result"]["digest"]
        assert _snapshot_tree(ctx) == after_send

        # Claim delivery for session s1; repeat call returns empty without writes.
        claimed = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": "s1", "limit": 10, "mark_delivered": True},
        )
        assert claimed["ok"] is True
        assert claimed["result"]["count"] == 2
        assert claimed["result"]["marked_delivered"] == 2

        after_claim = _snapshot_tree(ctx)
        repeat = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": "s1", "limit": 10, "mark_delivered": True},
        )
        assert repeat["ok"] is True
        assert repeat["result"]["messages"] == []
        assert _snapshot_tree(ctx) == after_claim

        # Another session (s2) still sees both messages.
        other = afsd.rpc_call(
            sock_path,
            "messages.hook",
            {"agent": "alpha", "session_id": "s2", "limit": 10, "mark_delivered": False},
        )
        assert other["result"]["count"] == 2


def test_coord_status_and_work_ready(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    _init_context(ctx, short_dir / "proj")
    runtime_dir = short_dir / "run"
    runtime_dir.mkdir(mode=0o700)
    sock_path = runtime_dir / "afsd.sock"
    pid_path = runtime_dir / "afsd.pid"

    queue = TaskQueue(ctx)
    blocker = queue.create("blocker task", priority=2)
    queue.create(
        "blocked task",
        priority=1,
        dependencies=[{"type": "blocks", "target": blocker.id}],
    )
    second = queue.create("ready task", priority=3)
    claimed_task = queue.create("claimed task", priority=1)
    WorkClaimStore(ctx).claim_work("worker-a", "task", claimed_task.id, lease_seconds=300)

    before = _snapshot_tree(ctx)
    with afsd.Afsd(
        ctx,
        socket_path=sock_path,
        pid_file=pid_path,
        watchdog_interval_s=0.0,
        watch_enabled=False,
    ):
        coord = afsd.rpc_call(sock_path, "coord.status", {})
        assert coord["ok"] is True
        assert coord["result"]["context_path"] == str(ctx.resolve())
        assert coord["result"]["pending"]["tasks"]["total"] == 4
        assert _snapshot_tree(ctx) == before

        ready = afsd.rpc_call(sock_path, "work.ready", {"limit": 1})
        assert ready["ok"] is True
        assert ready["result"]["total"] == 2
        assert len(ready["result"]["items"]) == 1
        assert ready["result"]["items"][0]["id"] == blocker.id

        ready_all = afsd.rpc_call(sock_path, "work.ready", {"limit": 10})
        ids = [item["id"] for item in ready_all["result"]["items"]]
        assert ids == [blocker.id, second.id]
        assert _snapshot_tree(ctx) == before


def test_watchdog_reclaims_stale_lease_and_expired_work_claim(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    _init_context(ctx, short_dir / "proj")
    runtime_dir = short_dir / "run"
    runtime_dir.mkdir(mode=0o700)
    sock_path = runtime_dir / "afsd.sock"
    pid_path = runtime_dir / "afsd.pid"

    before = _snapshot_tree(ctx)
    with afsd.Afsd(
        ctx,
        socket_path=sock_path,
        pid_file=pid_path,
        watchdog_interval_s=0.0,
        watch_enabled=False,
    ):
        # Empty sweep returns zeros and does not create work_claims.sqlite3 or leases/.
        zero = afsd.rpc_call(sock_path, "watchdog.run", {})
        assert zero["ok"] is True
        assert zero["result"] == {"leases": 0, "work_claims": 0}
        assert _snapshot_tree(ctx) == before

        # Create one stale lease (dead PID) and one live lease (current PID).
        lease_dir = ctx / ".afs" / "leases"
        lease_dir.mkdir(mode=0o700, parents=True)
        stale_lease = lease_dir / "stale.lock"
        live_lease = lease_dir / "live.lock"
        leases.acquire(stale_lease, "worker-old", pid=_dead_pid(), wait_seconds=0)
        leases.acquire(live_lease, "worker-live", pid=os.getpid(), wait_seconds=0)

        # Create one expired work claim and one active work claim.
        store = WorkClaimStore(ctx)
        expired_claim = store.claim_work("worker-old", "task", "t-expired", lease_seconds=60)
        store.claim_work("worker-live", "task", "t-live", lease_seconds=600)
        past = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
        conn = sqlite3.connect(str(store.path))
        try:
            conn.execute(
                "UPDATE work_claims SET lease_until=? WHERE kind=? AND work_id=?",
                (past, "task", expired_claim.work_id),
            )
            conn.commit()
        finally:
            conn.close()

        swept = afsd.rpc_call(sock_path, "watchdog.run", {})
        assert swept["ok"] is True
        assert swept["result"] == {"leases": 1, "work_claims": 1}
        assert not stale_lease.exists()
        assert live_lease.exists()
        reclaimed_row = store.get("task", "t-expired")
        assert reclaimed_row is not None and reclaimed_row.status == "open"
        live_row = store.get("task", "t-live")
        assert live_row is not None and live_row.status == "claimed"

        # Watchdog stats updated and event emitted.
        status = afsd.rpc_call(sock_path, "status", {})["result"]
        assert status["watchdog"]["runs"] == 2
        assert status["watchdog"]["last_run_at"] is not None
        assert status["watchdog"]["reclaimed"] == {"leases": 1, "work_claims": 1}

        events = list(afsd.rpc_subscribe(sock_path, since_seq=0, limit=1, timeout=2.0))
        assert len(events) == 1
        assert events[0]["event"] == "watchdog.reclaimed"
        assert events[0]["payload"] == {"reclaimed": {"leases": 1, "work_claims": 1}}

        # Follow-up sweep on now-clean work_claims.sqlite3 does not rewrite it.
        after_sweep = _snapshot_tree(ctx)
        again = afsd.rpc_call(sock_path, "watchdog.run", {})
        assert again["result"] == {"leases": 0, "work_claims": 0}
        assert _snapshot_tree(ctx) == after_sweep


def test_events_publish_subscribe_replay_ring_and_half_close(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    with afsd.Afsd(
        ctx,
        watchdog_interval_s=0.0,
        watch_enabled=False,
        event_buffer_size=4,
    ) as daemon:
        for idx in range(6):
            resp = afsd.rpc_call(
                daemon.socket_path,
                "events.publish",
                {"event": "tick", "payload": {"n": idx}},
            )
            assert resp["ok"] is True
            assert resp["result"]["seq"] == idx + 1

        # Bounded ring buffer keeps only the latest 4 events (seq 3..6).
        frames = list(
            afsd.rpc_subscribe(
                daemon.socket_path,
                since_seq=0,
                limit=4,
                timeout=2.0,
                include_ack=True,
            )
        )
        assert frames[0]["ok"] is True
        assert frames[0]["result"] == {"subscribed": True, "seq": 6}
        assert [f["seq"] for f in frames[1:]] == [3, 4, 5, 6]
        assert [f["payload"]["n"] for f in frames[1:]] == [2, 3, 4, 5]

        # Live half-closed (SHUT_WR) subscriber receives ack + next event, then exits on close.
        sub_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sub_sock.settimeout(2.0)
        sub_sock.connect(str(daemon.socket_path))
        sub_sock.sendall(
            b'{"v":1,"id":42,"method":"events.subscribe","params":{"since_seq":null,"limit":null}}\n'
        )
        sub_sock.shutdown(socket.SHUT_WR)
        reader = sub_sock.makefile("rb")
        ack = json.loads(reader.readline().decode("utf-8"))
        assert ack == {"v": 1, "id": 42, "ok": True, "result": {"subscribed": True, "seq": 6}}

        _wait_until(lambda: afsd.rpc_call(daemon.socket_path, "status")["result"]["subscribers"] == 1)
        afsd.rpc_call(daemon.socket_path, "events.publish", {"event": "hello", "payload": {"ok": True}})
        ev = json.loads(reader.readline().decode("utf-8"))
        assert ev["v"] == 1
        assert ev["event"] == "hello"
        assert ev["seq"] == 7
        assert ev["payload"] == {"ok": True}

        reader.close()
        sub_sock.close()
        _wait_until(lambda: afsd.rpc_call(daemon.socket_path, "status")["result"]["subscribers"] == 0)


def test_events_subscribe_limit_one_closes_and_shutdown_rpc(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    daemon = afsd.Afsd(ctx, watchdog_interval_s=0.0, watch_enabled=False)
    daemon.start()
    try:
        sub_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sub_sock.settimeout(2.0)
        sub_sock.connect(str(daemon.socket_path))
        sub_sock.sendall(b'{"v":1,"id":1,"method":"events.subscribe","params":{"limit":1}}\n')
        reader = sub_sock.makefile("rb")
        ack = json.loads(reader.readline().decode("utf-8"))
        assert ack["result"] == {"subscribed": True, "seq": 0}

        afsd.rpc_call(daemon.socket_path, "events.publish", {"event": "once", "payload": {}})
        ev = json.loads(reader.readline().decode("utf-8"))
        assert ev["event"] == "once"
        assert ev["seq"] == 1
        # Server closes connection cleanly right after limit=1.
        assert reader.readline() == b""
        reader.close()
        sub_sock.close()

        # Shutdown RPC replies cleanly and tears down daemon + socket + pid file.
        bye = afsd.rpc_call(daemon.socket_path, "shutdown", {})
        assert bye["ok"] is True
        assert bye["result"] == {"stopping": True}
        _wait_until(lambda: not daemon.is_running and not daemon.socket_path.exists())
        assert not daemon.pid_file.exists()
    finally:
        daemon.stop()


def test_poll_watcher_emits_fs_changed(short_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = short_dir / "ctx"
    monkeypatch.setattr(afsd, "_has_watchfiles", lambda: False)
    with afsd.Afsd(
        ctx,
        watchdog_interval_s=0.0,
        watch_interval_s=0.05,
        watch_enabled=True,
    ) as daemon:
        status = afsd.rpc_call(daemon.socket_path, "status")["result"]
        assert status["watcher_backend"] == "poll"

        received: list[dict[str, Any]] = []
        sub_ready = threading.Event()

        def consume() -> None:
            for idx, frame in enumerate(
                afsd.rpc_subscribe(daemon.socket_path, limit=1, timeout=2.0, include_ack=True)
            ):
                if idx == 0:
                    sub_ready.set()
                else:
                    received.append(frame)

        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        assert sub_ready.wait(timeout=2.0)

        marker = ctx / ".afs" / "marker.txt"
        marker.write_text("changed\n", encoding="utf-8")
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert len(received) == 1
        assert received[0]["event"] == "fs.changed"
        assert received[0]["payload"]["backend"] == "poll"
        assert str(marker) in received[0]["payload"]["paths"]


def test_watchfiles_backend_used_when_available(
    short_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = short_dir / "ctx"
    (ctx / ".afs").mkdir(mode=0o700, parents=True)
    target = str(ctx / ".afs" / "watched.txt")

    def fake_watch(*_roots: str, stop_event: threading.Event, **_kwargs: Any) -> Iterator[set[tuple[int, str]]]:
        yield {(1, target)}
        stop_event.wait(2.0)

    fake_mod = types.ModuleType("watchfiles")
    fake_mod.__spec__ = importlib.machinery.ModuleSpec("watchfiles", None)
    fake_mod.watch = fake_watch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "watchfiles", fake_mod)

    with afsd.Afsd(
        ctx,
        watchdog_interval_s=0.0,
        watch_interval_s=0.05,
        watch_enabled=True,
    ) as daemon:
        status = afsd.rpc_call(daemon.socket_path, "status")["result"]
        assert status["watcher_backend"] == "watchfiles"
        events = list(afsd.rpc_subscribe(daemon.socket_path, since_seq=0, limit=1, timeout=2.0))
        assert events[0]["event"] == "fs.changed"
        assert events[0]["payload"]["backend"] == "watchfiles"
        assert target in events[0]["payload"]["paths"]


def test_cli_daemon_lifecycle_and_watch(short_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ctx = short_dir / "ctx"
    sock = short_dir / "cli.sock"
    pid = short_dir / "cli.pid"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # Start detached via subprocess so PYTHONPATH is cleanly inherited.
    start_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "afs",
            "daemon",
            "start",
            "--context",
            str(ctx),
            "--socket",
            str(sock),
            "--pid-file",
            str(pid),
            "--watchdog-interval",
            "0",
            "--no-watch",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert start_proc.returncode == 0, start_proc.stderr
    started = json.loads(start_proc.stdout)
    assert started["started"] is True
    assert sock.exists()

    try:
        assert cli_main(["daemon", "ping", "--socket", str(sock), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["pong"] is True

        assert cli_main(["daemon", "status", "--socket", str(sock), "--json"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["running"] is True
        assert st["watcher_backend"] == "disabled"

        assert cli_main(["daemon", "watchdog", "--socket", str(sock), "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {"leases": 0, "work_claims": 0}

        afsd.rpc_call(sock, "events.publish", {"event": "cli.test", "payload": {"k": "v"}})
        assert (
            cli_main(["daemon", "watch", "--socket", str(sock), "--since-seq", "0", "--limit", "1"])
            == 0
        )
        line = capsys.readouterr().out.strip()
        assert json.loads(line)["event"] == "cli.test"
    finally:
        stop_rc = cli_main(["daemon", "stop", "--socket", str(sock), "--pid-file", str(pid), "--json"])
        stop_out = json.loads(capsys.readouterr().out)
        assert stop_rc == 0
        assert stop_out["stopped"] is True

    assert not sock.exists()
    assert not pid.exists()
    assert cli_main(["daemon", "status", "--socket", str(sock), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["running"] is False
    assert cli_main(["daemon", "stop", "--socket", str(sock), "--pid-file", str(pid), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "not_running"


def test_serve_forever_handles_sigterm_in_subprocess(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    sock = short_dir / "fg.sock"
    pid = short_dir / "fg.pid"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "afs",
            "daemon",
            "start",
            "--foreground",
            "--context",
            str(ctx),
            "--socket",
            str(sock),
            "--pid-file",
            str(pid),
            "--watchdog-interval",
            "0",
            "--no-watch",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_until(lambda: sock.exists() and afsd._socket_is_listening(str(sock)), timeout=5.0)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0, proc.stderr.read() if proc.stderr else ""
        assert not sock.exists()
        assert not pid.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_import_afs_and_daemon_cli_stay_lazy() -> None:
    code = (
        "import json, sys\n"
        "import afs\n"
        "after_afs = sorted(m for m in sys.modules if m.startswith('afs.'))\n"
        "from afs.cli import build_parser\n"
        "p = build_parser(command='daemon')\n"
        "p.parse_args(['daemon', 'ping', '--json'])\n"
        "after_cli = sorted(m for m in sys.modules if m.startswith('afs.'))\n"
        "print(json.dumps({'after_afs': after_afs, 'after_cli': after_cli}))\n"
    )
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(SRC),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["after_afs"] == []
    assert "afs.cli.daemon" in payload["after_cli"]
    assert "afs.afsd" not in payload["after_cli"]
    assert "afs.manager" not in payload["after_cli"]


def test_env_socket_override_and_empty_dir_and_safety_guards(
    short_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_ctx = short_dir / "bare"
    empty_ctx.mkdir(mode=0o700)
    env_sock = short_dir / "env.sock"
    pid_file = short_dir / "env.pid"
    monkeypatch.setenv("AFS_DAEMON_SOCKET", str(env_sock))
    assert afsd.resolve_socket_path(empty_ctx) == env_sock

    # Non-socket regular file and symlink are refused at socket path.
    regular = short_dir / "not_a_sock"
    regular.write_text("x", encoding="utf-8")
    with pytest.raises(afsd.AfsdError, match="non-socket"):
        afsd.Afsd(empty_ctx, socket_path=regular, pid_file=pid_file, watch_enabled=False).start()
    assert afsd.read_locked_pid(pid_file) is None

    sym_sock = short_dir / "sym.sock"
    sym_sock.symlink_to(regular)
    with pytest.raises(afsd.AfsdError, match="symlink"):
        afsd.Afsd(empty_ctx, socket_path=sym_sock, pid_file=pid_file, watch_enabled=False).start()

    sym_pid = short_dir / "sym.pid"
    sym_pid.symlink_to(regular)
    bad_daemon = afsd.Afsd(
        empty_ctx, socket_path=env_sock, pid_file=sym_pid, watch_enabled=False
    )
    try:
        with pytest.raises(afsd.AfsdError, match="symlink"):
            bad_daemon.start()
    finally:
        bad_daemon.stop()

    # Empty uninitialized context works cleanly and writes zero files inside empty_ctx.
    with afsd.Afsd(
        empty_ctx,
        socket_path=env_sock,
        pid_file=pid_file,
        watchdog_interval_s=0.0,
        watch_enabled=False,
    ):
        assert afsd.rpc_call(env_sock, "messages.hook", {"agent": "alpha"})["result"]["count"] == 0
        assert afsd.rpc_call(env_sock, "coord.status", {})["ok"] is True
        assert afsd.rpc_call(env_sock, "work.ready", {"limit": 5})["result"]["items"] == []
        assert afsd.rpc_call(env_sock, "watchdog.run", {})["result"] == {
            "leases": 0,
            "work_claims": 0,
        }
    assert list(empty_ctx.iterdir()) == []


def test_watchdog_handles_missing_table_and_periodic_loop(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    state_dir = ctx / ".afs"
    state_dir.mkdir(mode=0o700, parents=True)
    # Create a work_claims.sqlite3 with user_version=2 but no work_claims table.
    db = state_dir / "work_claims.sqlite3"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("PRAGMA user_version=2")
        conn.commit()
    finally:
        conn.close()

    lease_dir = state_dir / "leases"
    lease_dir.mkdir(mode=0o700)
    stale = lease_dir / "auto.lock"
    leases.acquire(stale, "gone", pid=_dead_pid(), wait_seconds=0)

    with afsd.Afsd(ctx, watchdog_interval_s=0.05, watch_enabled=False) as daemon:
        _wait_until(
            lambda: afsd.rpc_call(daemon.socket_path, "status")["result"]["watchdog"]["runs"] >= 1
            and not stale.exists(),
            timeout=3.0,
        )
        wd = afsd.rpc_call(daemon.socket_path, "status")["result"]["watchdog"]
        assert wd["reclaimed"] == {"leases": 1, "work_claims": 0}


def test_messages_hook_respects_registered_session_since(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    _init_context(ctx, short_dir / "proj")
    sock = short_dir / "m.sock"
    pid = short_dir / "m.pid"
    bus = MessageBus(ctx, scope_id=COMMON_SCOPE, include_legacy=True)
    bus.send("beta", "status", {"text": "old"}, to="alpha")
    time.sleep(0.01)
    bus.register_session("alpha", "sess-reg")
    time.sleep(0.01)
    bus.send("beta", "status", {"text": "new"}, to="alpha")

    with afsd.Afsd(ctx, socket_path=sock, pid_file=pid, watchdog_interval_s=0.0, watch_enabled=False):
        res = afsd.rpc_call(
            sock,
            "messages.hook",
            {"agent": "alpha", "session_id": "sess-reg", "limit": 10, "mark_delivered": False},
        )["result"]
        assert res["count"] == 1
        assert res["messages"][0]["payload"] == {"text": "new"}


def test_stop_daemon_sigterm_fallback_when_socket_missing(short_dir: Path) -> None:
    ctx = short_dir / "ctx"
    sock = short_dir / "term.sock"
    pid = short_dir / "term.pid"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "afs",
            "daemon",
            "start",
            "--foreground",
            "--context",
            str(ctx),
            "--socket",
            str(sock),
            "--pid-file",
            str(pid),
            "--watchdog-interval",
            "0",
            "--no-watch",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_until(lambda: sock.exists() and afsd._socket_is_listening(str(sock)), timeout=5.0)
        # Remove socket so stop_daemon must fall back to SIGTERM via the locked PID file.
        sock.unlink()
        res = afsd.stop_daemon(sock, pid, timeout=5.0)
        assert res["stopped"] is True
        assert res["method"] == "sigterm"
        assert res["pid"] == proc.pid
        assert proc.wait(timeout=5.0) == 0
        assert not pid.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
