"""Tests for the compiled C99 thin client (native/afs_fast*.c)."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="afs-fast uses POSIX AF_UNIX sockets",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_SRCS = [REPO_ROOT / "native" / f for f in ("afs_fast.c", "afs_fast_io.c", "afs_fast_json.c")]

RequestHandler = Callable[[bytes, socket.socket], None]


def _find_cc() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


@pytest.fixture(scope="module")
def afs_fast_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cc = _find_cc()
    if cc is None:
        pytest.skip("no C compiler available")
    build_dir = tmp_path_factory.mktemp("afs-fast-bin")
    binary = build_dir / "afs-fast"
    subprocess.run(
        [
            cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
            "-o",
            str(binary),
            *map(str, NATIVE_SRCS),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


def _isolated_env(home_dir: Path, **extra: str) -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home_dir)}
    env.update(extra)
    return env


class MockAfsdServer:
    """Minimal multi-connection AF_UNIX NDJSON server for afs-fast tests."""

    def __init__(self, sock_path: Path, handler: RequestHandler) -> None:
        self.sock_path = sock_path
        self._handler = handler
        self._lock = threading.Lock()
        self.connections = 0
        self.requests: list[bytes] = []
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._threads: list[threading.Thread] = []
        self._client_socks: set[socket.socket] = set()

    def start(self) -> None:
        self._sock.bind(str(self.sock_path))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        thread = threading.Thread(target=self._accept_loop, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._lock:
                self.connections += 1
                self._client_socks.add(conn)
            worker = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
            worker.start()
            self._threads.append(worker)

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0)
            buf = bytearray()
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(8192)
                except TimeoutError:
                    continue
                if not chunk:
                    return
                buf.extend(chunk)
                nl = buf.find(b"\n")
                if nl != -1:
                    line = bytes(buf[:nl])
                    with self._lock:
                        self.requests.append(line)
                    self._handler(line, conn)
                    return
        except OSError:
            return
        finally:
            with self._lock:
                self._client_socks.discard(conn)
            with contextlib.suppress(OSError):
                conn.close()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        with self._lock:
            clients = list(self._client_socks)
        for conn in clients:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()
        for thread in self._threads:
            thread.join(timeout=1.0)
        with contextlib.suppress(OSError):
            self.sock_path.unlink()


@contextlib.contextmanager
def run_mock_server(
    handler: RequestHandler,
    sock_path: Path | None = None,
) -> Iterator[MockAfsdServer]:
    if sock_path is not None:
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        server = MockAfsdServer(sock_path, handler)
        server.start()
        try:
            yield server
        finally:
            server.close()
        return

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="afsf-") as tmp_dir:
        path = Path(tmp_dir) / "d.sock"
        server = MockAfsdServer(path, handler)
        server.start()
        try:
            yield server
        finally:
            server.close()


def _json_reply(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def _echo_handler(tag: str = "ok") -> RequestHandler:
    def _handle(line: bytes, conn: socket.socket) -> None:
        req = json.loads(line.decode("utf-8"))
        conn.sendall(
            _json_reply(
                {
                    "v": 1,
                    "id": req["id"],
                    "ok": True,
                    "result": {
                        "tag": tag,
                        "method": req["method"],
                        "params": req["params"],
                    },
                }
            )
        )

    return _handle


def test_help_and_version(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "no-home")
    for flag in ("-h", "--help"):
        res = subprocess.run([str(afs_fast_bin), flag], env=env, capture_output=True, text=True)
        assert res.returncode == 0
        assert "messages-hook" in res.stdout
        assert res.stderr == ""

    sub_help = subprocess.run(
        [str(afs_fast_bin), "subscribe", "--help"], env=env, capture_output=True, text=True
    )
    assert sub_help.returncode == 0
    assert "Usage:" in sub_help.stdout

    for flag in ("-V", "--version"):
        res = subprocess.run([str(afs_fast_bin), flag], env=env, capture_output=True, text=True)
        assert res.returncode == 0
        assert res.stdout.startswith("afs-fast ")


def test_standard_subcommands_and_global_option_positions(
    afs_fast_bin: Path, tmp_path: Path
) -> None:
    env = _isolated_env(tmp_path / "home")
    with run_mock_server(_echo_handler()) as srv:
        cases = [
            (["--socket", str(srv.sock_path), "ping"], "ping", {}),
            (["status", f"--socket={srv.sock_path}"], "status", {}),
            (["coord-status", "--socket", str(srv.sock_path)], "coord.status", {}),
            (["watchdog", "--socket", str(srv.sock_path)], "watchdog.run", {}),
            (["shutdown", "--socket", str(srv.sock_path)], "shutdown", {}),
            (["work-ready", "--socket", str(srv.sock_path)], "work.ready", {}),
            (
                ["work-ready", "--limit", "12", "--socket", str(srv.sock_path)],
                "work.ready",
                {"limit": 12},
            ),
            (
                ["work-ready", "--limit=7", "--socket", str(srv.sock_path)],
                "work.ready",
                {"limit": 7},
            ),
        ]
        for args, expected_method, expected_params in cases:
            res = subprocess.run([str(afs_fast_bin), *args], env=env, capture_output=True, text=True)
            assert res.returncode == 0, res.stderr
            body = json.loads(res.stdout)
            assert body["ok"] is True
            assert body["result"]["method"] == expected_method
            assert body["result"]["params"] == expected_params


def test_socket_resolution_order(afs_fast_bin: Path) -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="afsf-") as tmp_dir:
        root = Path(tmp_dir)
        s_flag = root / "flag.sock"
        s_env = root / "env.sock"
        ctx_flag = root / "cf"
        ctx_env = root / "ce"
        ctx_root_env = root / "cr"
        home = root / "h"

        with (
            run_mock_server(_echo_handler("flag"), s_flag),
            run_mock_server(_echo_handler("env"), s_env),
            run_mock_server(_echo_handler("ctx_flag"), ctx_flag / ".afs" / "afsd.sock"),
            run_mock_server(_echo_handler("ctx_env"), ctx_env / ".afs" / "afsd.sock"),
            run_mock_server(_echo_handler("ctx_root_env"), ctx_root_env / ".afs" / "afsd.sock"),
            run_mock_server(_echo_handler("home"), home / ".context" / ".afs" / "afsd.sock"),
        ):
            full_env = _isolated_env(
                home,
                AFS_DAEMON_SOCKET=str(s_env),
                AFS_CONTEXT=str(ctx_env),
                AFS_CONTEXT_ROOT=str(ctx_root_env),
            )
            r1 = subprocess.run(
                [str(afs_fast_bin), "--socket", str(s_flag), "--context", str(ctx_flag), "ping"],
                env=full_env,
                capture_output=True,
                text=True,
            )
            assert json.loads(r1.stdout)["result"]["tag"] == "flag"

            r2 = subprocess.run(
                [str(afs_fast_bin), "--context", str(ctx_flag), "ping"],
                env=full_env,
                capture_output=True,
                text=True,
            )
            assert json.loads(r2.stdout)["result"]["tag"] == "env"

            # Empty AFS_DAEMON_SOCKET falls through to --context.
            r3 = subprocess.run(
                [str(afs_fast_bin), "--context", str(ctx_flag), "ping"],
                env=_isolated_env(
                    home,
                    AFS_DAEMON_SOCKET="",
                    AFS_CONTEXT=str(ctx_env),
                    AFS_CONTEXT_ROOT=str(ctx_root_env),
                ),
                capture_output=True,
                text=True,
            )
            assert json.loads(r3.stdout)["result"]["tag"] == "ctx_flag"

            r4 = subprocess.run(
                [str(afs_fast_bin), "ping"],
                env=_isolated_env(
                    home,
                    AFS_CONTEXT=str(ctx_env),
                    AFS_CONTEXT_ROOT=str(ctx_root_env),
                ),
                capture_output=True,
                text=True,
            )
            assert json.loads(r4.stdout)["result"]["tag"] == "ctx_env"

            # Empty AFS_CONTEXT falls through to AFS_CONTEXT_ROOT.
            r5 = subprocess.run(
                [str(afs_fast_bin), "ping"],
                env=_isolated_env(home, AFS_CONTEXT="", AFS_CONTEXT_ROOT=str(ctx_root_env)),
                capture_output=True,
                text=True,
            )
            assert json.loads(r5.stdout)["result"]["tag"] == "ctx_root_env"

            # Empty AFS_CONTEXT_ROOT falls through to HOME/.context.
            r6 = subprocess.run(
                [str(afs_fast_bin), "ping"],
                env=_isolated_env(home, AFS_CONTEXT="", AFS_CONTEXT_ROOT=""),
                capture_output=True,
                text=True,
            )
            assert json.loads(r6.stdout)["result"]["tag"] == "home"

            r7 = subprocess.run(
                [str(afs_fast_bin), "ping"],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                capture_output=True,
                text=True,
            )
            assert r7.returncode == 2
            assert "socket path" in r7.stderr.lower()


def test_rpc_omitted_inline_stdin_and_validation(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    with run_mock_server(_echo_handler()) as srv:
        r_default = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "rpc", "custom.op"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_default.returncode == 0
        assert json.loads(r_default.stdout)["result"] == {
            "tag": "ok",
            "method": "custom.op",
            "params": {},
        }

        tricky_method = 'm"quote\\slash\nline'
        r_inline = subprocess.run(
            [
                str(afs_fast_bin),
                "--socket",
                str(srv.sock_path),
                "rpc",
                tricky_method,
                '  {"k":"v","n":[1,2]} \n',
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_inline.returncode == 0, r_inline.stderr
        parsed = json.loads(r_inline.stdout)["result"]
        assert parsed["method"] == tricky_method
        assert parsed["params"] == {"k": "v", "n": [1, 2]}

        r_stdin = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "rpc", "stdin.op", "-"],
            input='{"hello":"world","msg":"line1\\nline2","nested":{"x":true}}\n',
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_stdin.returncode == 0, r_stdin.stderr
        assert json.loads(r_stdin.stdout)["result"]["params"] == {
            "hello": "world",
            "msg": "line1\nline2",
            "nested": {"x": True},
        }

        r_dd = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "rpc", "--", "-dash", '{"a":1}'],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_dd.returncode == 0, r_dd.stderr
        assert json.loads(r_dd.stdout)["result"]["method"] == "-dash"

        bad_params = [
            "[1,2]",
            '"string"',
            '{"a":1}\n{"b":2}',
            '{"a":\n1}',
            '{"a":1\r}',
            '{"a":1',
            '{"a":1} {}',
            '{"a": [1, 2}',
            "",
        ]
        for bad in bad_params:
            res = subprocess.run(
                [str(afs_fast_bin), "--socket", str(srv.sock_path), "rpc", "bad.op", "-"],
                input=bad,
                env=env,
                capture_output=True,
                text=True,
            )
            assert res.returncode == 2, f"expected 2 for {bad!r}, got {res.returncode}"


def test_messages_hook_json_escaping_and_flags(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    agent = 'agent"one\\two\nthree\rfour\tfive\x07\x1f'
    session_id = 'sess-"a\\b\nc"'

    with run_mock_server(_echo_handler()) as srv:
        res = subprocess.run(
            [
                str(afs_fast_bin),
                "messages-hook",
                "--agent",
                agent,
                "--session-id",
                session_id,
                "--limit",
                "5",
                "--mark-delivered",
                "--socket",
                str(srv.sock_path),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        result = json.loads(res.stdout)["result"]
        assert result["method"] == "messages.hook"
        assert result["params"] == {
            "agent": agent,
            "session_id": session_id,
            "limit": 5,
            "mark_delivered": True,
        }

        # Flag-like string immediately after --agent is consumed as its value.
        r_flag_agent = subprocess.run(
            [
                str(afs_fast_bin),
                "--socket",
                str(srv.sock_path),
                "messages-hook",
                "--agent",
                "--socket",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_flag_agent.returncode == 0
        assert json.loads(r_flag_agent.stdout)["result"]["params"] == {
            "agent": "--socket",
            "mark_delivered": False,
        }


def test_messages_hook_watermark_fast_path(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    wm = tmp_path / "watermark"
    cur = tmp_path / "cursor"
    wm.write_text("  42019 \r\nignored second line\n", encoding="utf-8")
    cur.write_text("42019\n", encoding="utf-8")

    before_entries = sorted(p.name for p in tmp_path.iterdir())
    wm_mtime = wm.stat().st_mtime_ns
    cur_mtime = cur.stat().st_mtime_ns
    missing_sock = tmp_path / "does-not-exist.sock"

    res = subprocess.run(
        [
            str(afs_fast_bin),
            "--socket",
            str(missing_sock),
            "messages-hook",
            "--agent",
            "worker",
            "--watermark",
            str(wm),
            "--cursor",
            str(cur),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == (
        '{"v":1,"id":1,"ok":true,"result":{"skipped":true,'
        '"reason":"watermark_unchanged","seq":"42019","messages":[]}}\n'
    )
    assert not missing_sock.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before_entries
    assert wm.stat().st_mtime_ns == wm_mtime
    assert cur.stat().st_mtime_ns == cur_mtime

    # Missing --agent still exits 2 even when watermark and cursor match.
    r_no_agent = subprocess.run(
        [
            str(afs_fast_bin),
            "messages-hook",
            "--watermark",
            str(wm),
            "--cursor",
            str(cur),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_no_agent.returncode == 2

    # Exactly 64 ASCII digits hits fast path; 65 falls through to socket.
    digits_64 = "9" * 64
    wm.write_text(digits_64 + "\n", encoding="utf-8")
    cur.write_text(digits_64, encoding="utf-8")
    r_64 = subprocess.run(
        [
            str(afs_fast_bin),
            "--socket",
            str(missing_sock),
            "messages-hook",
            "--agent",
            "worker",
            "--watermark",
            str(wm),
            "--cursor",
            str(cur),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_64.returncode == 0
    assert json.loads(r_64.stdout)["result"]["seq"] == digits_64

    with run_mock_server(_echo_handler()) as srv:
        fallthrough_cases: list[tuple[str | None, str | None]] = [
            ("10", "11"),
            (None, "10"),
            ("10", None),
            ("", ""),
            ("   \n", "   \n"),
            ("abc", "abc"),
            ("12:34", "12:34"),
            ("-5", "-5"),
            ("1 2", "1 2"),
            ("9" * 65, "9" * 65),
        ]
        for idx, (wm_val, cur_val) in enumerate(fallthrough_cases, start=1):
            with contextlib.suppress(FileNotFoundError):
                wm.unlink()
            with contextlib.suppress(FileNotFoundError):
                cur.unlink()
            if wm_val is not None:
                wm.write_text(wm_val, encoding="utf-8")
            if cur_val is not None:
                cur.write_text(cur_val, encoding="utf-8")

            r_ft = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "messages-hook",
                    "--agent",
                    "worker",
                    "--watermark",
                    str(wm),
                    "--cursor",
                    str(cur),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            assert r_ft.returncode == 0, f"case {wm_val!r}/{cur_val!r}: {r_ft.stderr}"
            body = json.loads(r_ft.stdout)
            assert body["result"]["method"] == "messages.hook"
            assert "watermark" not in body["result"]["params"]
            assert "cursor" not in body["result"]["params"]
            assert srv.connections == idx

        # Mismatched single --watermark without --cursor fails usage.
        r_half = subprocess.run(
            [
                str(afs_fast_bin),
                "--socket",
                str(srv.sock_path),
                "messages-hook",
                "--agent",
                "worker",
                "--watermark",
                str(wm),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_half.returncode == 2


def test_ok_exit_codes_and_embedded_string_trap(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    responses: list[bytes] = [
        _json_reply({"v": 1, "id": 1, "ok": False, "error": {"code": "bad", "message": "no"}}),
        _json_reply(
            {
                "v": 1,
                "id": 1,
                "result": {"body": '"ok":false', "nested": {"ok": False}, "esc": 'a\\"ok":false'},
                "ok": True,
            }
        ),
        b'{"v": 1, "id": 1, "ok" : true, "result": {"ok": false, "txt": "\\"ok\\":false"}}\n',
        b'{"v":1,"id":1,"ok":"true","result":{}}\n',
        b'{"v":1,"id":1,"result":{"ok":true}}\n',
        b'{"v":1,"id":1,"ok":trueish}\n',
        b'{"v":1,"id":1,"ok":true\n',
    ]
    expected_codes = [1, 0, 0, 1, 1, 1, 1]
    cursor = {"i": 0}

    def _handler(_line: bytes, conn: socket.socket) -> None:
        conn.sendall(responses[cursor["i"]])
        cursor["i"] += 1

    with run_mock_server(_handler) as srv:
        for raw, expected in zip(responses, expected_codes, strict=True):
            res = subprocess.run(
                [str(afs_fast_bin), "--socket", str(srv.sock_path), "ping"],
                env=env,
                capture_output=True,
            )
            assert res.returncode == expected, f"raw={raw!r} rc={res.returncode}"
            assert res.stdout == raw


def test_unavailable_socket_and_dropped_peer_exit_75(
    afs_fast_bin: Path, tmp_path: Path
) -> None:
    env = _isolated_env(tmp_path / "home")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="afsf-") as tmp_dir:
        root = Path(tmp_dir)
        missing = root / "missing.sock"
        r_missing = subprocess.run(
            [str(afs_fast_bin), "--socket", str(missing), "ping"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_missing.returncode == 75
        assert r_missing.stdout == ""
        assert r_missing.stderr != ""

        stale = root / "stale.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(stale))
        sock.close()
        r_refused = subprocess.run(
            [str(afs_fast_bin), "--socket", str(stale), "ping"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_refused.returncode == 75
        assert r_refused.stdout == ""

    def _close_immediately(_line: bytes, conn: socket.socket) -> None:
        conn.close()

    with run_mock_server(_close_immediately) as srv:
        r_eof = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "ping"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_eof.returncode == 75

    def _truncated(_line: bytes, conn: socket.socket) -> None:
        conn.sendall(b'{"v":1,"id":1,"ok":true')

    with run_mock_server(_truncated) as srv:
        r_trunc = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "ping"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_trunc.returncode == 75


def test_timeout_exit_75(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    release = threading.Event()

    def _hang(_line: bytes, _conn: socket.socket) -> None:
        release.wait(timeout=5.0)

    try:
        with run_mock_server(_hang) as srv:
            t0 = time.perf_counter()
            res = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "--timeout-ms",
                    "100",
                    "ping",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            elapsed = time.perf_counter() - t0
            assert res.returncode == 75
            assert res.stdout == ""
            assert 0.08 <= elapsed < 2.0
    finally:
        release.set()


def test_oversized_socket_path_and_invalid_usage_exit_2(
    afs_fast_bin: Path, tmp_path: Path
) -> None:
    env = _isolated_env(tmp_path / "home")
    long_path = "/tmp/" + ("a" * 120) + ".sock"
    r_long = subprocess.run(
        [str(afs_fast_bin), "--socket", long_path, "ping"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_long.returncode == 2
    assert "too long" in r_long.stderr.lower()

    bad_invocations = [
        [],
        ["nope"],
        ["--bogus", "ping"],
        ["ping", "--bogus"],
        ["ping", "extra"],
        ["--socket"],
        ["--socket=", "ping"],
        ["--context=", "ping"],
        ["--timeout-ms", "0", "ping"],
        ["--timeout-ms", "-5", "ping"],
        ["--timeout-ms", "abc", "ping"],
        ["work-ready", "--limit", "-1"],
        ["subscribe", "--since-seq", "nope"],
        ["messages-hook"],
        ["messages-hook", "--agent", ""],
        ["rpc"],
        ["rpc", ""],
        ["rpc", "a", "{}", "extra"],
    ]
    for argv in bad_invocations:
        res = subprocess.run([str(afs_fast_bin), *argv], env=env, capture_output=True, text=True)
        assert res.returncode == 2, f"argv={argv!r} rc={res.returncode} stderr={res.stderr!r}"


def test_large_response_and_4mib_cap(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    big_blob = "x" * (256 * 1024)
    big_reply = _json_reply({"v": 1, "id": 1, "ok": True, "result": {"data": big_blob}})
    mode = {"oversize": False}

    def _handler(_line: bytes, conn: socket.socket) -> None:
        if mode["oversize"]:
            conn.sendall(b'{"v":1,"id":1,"ok":true,"result":"' + (b"z" * (4 * 1024 * 1024 + 64)))
        else:
            conn.sendall(big_reply)

    with run_mock_server(_handler) as srv:
        r_big = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "status"],
            env=env,
            capture_output=True,
        )
        assert r_big.returncode == 0
        assert r_big.stdout == big_reply

        mode["oversize"] = True
        r_over = subprocess.run(
            [str(afs_fast_bin), "--socket", str(srv.sock_path), "status"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_over.returncode == 1
        assert "limit" in r_over.stderr.lower()


def test_subscribe_streaming_ack_timeout_and_sigterm(
    afs_fast_bin: Path, tmp_path: Path
) -> None:
    env = _isolated_env(tmp_path / "home")
    ack = _json_reply({"v": 1, "id": 1, "ok": True, "result": {"subscribed": True, "seq": 7}})
    ev1 = _json_reply({"v": 1, "event": "fs.changed", "seq": 8, "ts": "2026-01-01T00:00:01Z", "payload": {}})
    ev2 = _json_reply({"v": 1, "event": "msg.new", "seq": 9, "ts": "2026-01-01T00:00:02Z", "payload": {}})
    ev3 = _json_reply({"v": 1, "event": "msg.new", "seq": 10, "ts": "2026-01-01T00:00:03Z", "payload": {}})
    behavior = {"mode": "stream"}
    release = threading.Event()
    send_delayed = threading.Event()

    def _handler(line: bytes, conn: socket.socket) -> None:
        req = json.loads(line.decode("utf-8"))
        assert req["method"] == "events.subscribe"
        mode = behavior["mode"]
        if mode == "stream":
            # Coalesce ack + ev1 in a single write to test residual buffering.
            conn.sendall(ack + ev1)
            time.sleep(0.02)
            conn.sendall(ev2 + ev3)
        elif mode == "eof":
            conn.sendall(ack + ev1)
        elif mode == "err":
            conn.sendall(_json_reply({"v": 1, "id": 1, "ok": False, "error": {"code": "bad", "message": "x"}}))
        elif mode == "hold":
            conn.sendall(ack)
            release.wait(timeout=5.0)
        elif mode == "slow_event":
            conn.sendall(ack)
            if send_delayed.wait(timeout=5.0):
                conn.sendall(ev1)

    try:
        with run_mock_server(_handler) as srv:
            r_lim = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "subscribe",
                    "--since-seq",
                    "7",
                    "--limit",
                    "2",
                ],
                env=env,
                capture_output=True,
            )
            assert r_lim.returncode == 0
            assert r_lim.stdout == ev1 + ev2
            last_req = json.loads(srv.requests[-1].decode("utf-8"))
            assert last_req["params"] == {"since_seq": 7, "limit": 2}

            r_ack = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "subscribe",
                    "--limit",
                    "2",
                    "--include-ack",
                ],
                env=env,
                capture_output=True,
            )
            assert r_ack.returncode == 0
            assert r_ack.stdout == ack + ev1 + ev2

            r_zero = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "subscribe",
                    "--limit",
                    "0",
                ],
                env=env,
                capture_output=True,
            )
            assert r_zero.returncode == 0
            assert r_zero.stdout == b""

            behavior["mode"] = "eof"
            r_eof = subprocess.run(
                [str(afs_fast_bin), "--socket", str(srv.sock_path), "subscribe"],
                env=env,
                capture_output=True,
            )
            assert r_eof.returncode == 0
            assert r_eof.stdout == ev1

            behavior["mode"] = "err"
            r_err = subprocess.run(
                [str(afs_fast_bin), "--socket", str(srv.sock_path), "subscribe"],
                env=env,
                capture_output=True,
                text=True,
            )
            assert r_err.returncode == 1
            assert json.loads(r_err.stdout)["ok"] is False

            # Explicit --timeout-ms still bounds waiting for events after ack.
            behavior["mode"] = "hold"
            r_to = subprocess.run(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "--timeout-ms",
                    "100",
                    "subscribe",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            assert r_to.returncode == 75

            # SIGTERM terminates subscribe cleanly with exit 0.
            with subprocess.Popen(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "subscribe",
                    "--include-ack",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc:
                try:
                    assert proc.stdout is not None
                    assert proc.stdout.readline() == ack
                    proc.terminate()
                    assert proc.wait(timeout=2.0) == 0
                finally:
                    if proc.poll() is None:
                        proc.kill()

            # Default 1000ms read timeout is disabled after ack when not passed explicitly.
            behavior["mode"] = "slow_event"
            with subprocess.Popen(
                [
                    str(afs_fast_bin),
                    "--socket",
                    str(srv.sock_path),
                    "subscribe",
                    "--limit",
                    "1",
                    "--include-ack",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc_slow:
                try:
                    assert proc_slow.stdout is not None
                    assert proc_slow.stdout.readline() == ack
                    time.sleep(1.15)
                    send_delayed.set()
                    assert proc_slow.stdout.readline() == ev1
                    assert proc_slow.wait(timeout=2.0) == 0
                finally:
                    if proc_slow.poll() is None:
                        proc_slow.kill()
    finally:
        release.set()
        send_delayed.set()


def test_cold_start_ping_benchmark(afs_fast_bin: Path, tmp_path: Path) -> None:
    env = _isolated_env(tmp_path / "home")
    with run_mock_server(_echo_handler("pong")) as srv:
        samples_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            res = subprocess.run(
                [str(afs_fast_bin), "--socket", str(srv.sock_path), "ping"],
                env=env,
                capture_output=True,
                text=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert res.returncode == 0
            assert json.loads(res.stdout)["result"]["tag"] == "pong"
            samples_ms.append(elapsed_ms)

    ordered = sorted(samples_ms)
    min_ms = ordered[0]
    median_ms = statistics.median(ordered)
    p95_ms = ordered[int(0.95 * (len(ordered) - 1))]
    print(
        f"\nafs-fast ping cold-start (n={len(ordered)}): "
        f"min={min_ms:.2f}ms median={median_ms:.2f}ms p95={p95_ms:.2f}ms"
    )
    assert median_ms < 500.0
