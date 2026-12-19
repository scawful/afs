"""``afs daemon``: manage the local AFS control-plane daemon (``afsd``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Must match the help string in ``afs.cli._BUILTIN_COMMANDS`` verbatim.
DAEMON_COMMAND_HELP = "Manage the local AFS control-plane daemon (afsd)."


def _resolve_context(args: argparse.Namespace) -> Path:
    explicit_context = getattr(args, "context", None)
    if explicit_context:
        return Path(explicit_context).expanduser().resolve()

    has_afs_target = any(
        getattr(args, attr, None) for attr in ("path", "context_root", "context_dir", "config")
    )
    if has_afs_target:
        from ._utils import load_manager, resolve_context_paths

        raw_config = getattr(args, "config", None)
        config_path = Path(raw_config).expanduser().resolve() if raw_config else None
        manager = load_manager(config_path)
        prefer_existing = bool(
            getattr(args, "path", None)
            and not getattr(args, "context_root", None)
            and not getattr(args, "context_dir", None)
        )
        _project, context_path, _override, _directory = resolve_context_paths(
            args, manager, prefer_existing=prefer_existing
        )
        return context_path

    from ..daemon.protocol import resolve_context_path

    return resolve_context_path()


def _resolve_socket(args: argparse.Namespace, context_path: Path | None = None) -> Path:
    from ..daemon.protocol import SOCKET_ENV_VAR, resolve_socket_path

    raw_socket = getattr(args, "socket", None)
    if raw_socket:
        return resolve_socket_path(socket_path=raw_socket)
    if os.environ.get(SOCKET_ENV_VAR, "").strip():
        return resolve_socket_path()
    ctx = context_path if context_path is not None else _resolve_context(args)
    return resolve_socket_path(context_path=ctx)


def _resolve_pid_file(args: argparse.Namespace, context_path: Path) -> Path:
    raw_pid = getattr(args, "pid_file", None)
    if raw_pid:
        return Path(os.path.abspath(os.fspath(Path(raw_pid).expanduser())))
    from ..daemon.protocol import default_pid_path

    return default_pid_path(context_path)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _dict_field(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


def _emit_error(message: str, *, as_json: bool, payload: dict[str, Any] | None = None) -> None:
    if as_json:
        body = dict(payload) if payload is not None else {}
        body.setdefault("ok", False)
        body["error"] = message
        _print_json(body)
    else:
        print(f"afs daemon: {message}", file=sys.stderr)


def daemon_start_command(args: argparse.Namespace) -> int:
    """Start ``afsd`` in the foreground or as a detached background process."""
    from ..daemon.client import start_daemon_background
    from ..daemon.protocol import AfsdError, DaemonAlreadyRunningError
    from ..daemon.server import Afsd

    as_json = bool(getattr(args, "json", False))
    try:
        context_path = _resolve_context(args)
        socket_path = _resolve_socket(args, context_path)
        pid_file = _resolve_pid_file(args, context_path)
        raw_config = getattr(args, "config", None)
        config_path = Path(raw_config).expanduser().resolve() if raw_config else None
        watch_enabled = not bool(getattr(args, "no_watch", False))
        watchdog_interval = float(args.watchdog_interval)
        watch_interval = float(args.watch_interval)

        if args.foreground:
            daemon = Afsd(
                context_path,
                socket_path=socket_path,
                pid_file=pid_file,
                config_path=config_path,
                watchdog_interval_s=watchdog_interval,
                watch_interval_s=watch_interval,
                watch_enabled=watch_enabled,
            )
            daemon.serve_forever()
            if as_json:
                _print_json(
                    {
                        "stopped": True,
                        "context_path": str(context_path),
                        "socket_path": str(socket_path),
                        "pid_file": str(pid_file),
                    }
                )
            return 0

        info = start_daemon_background(
            context_path,
            socket_path=socket_path,
            pid_file=pid_file,
            config_path=config_path,
            watchdog_interval_s=watchdog_interval,
            watch_interval_s=watch_interval,
            watch_enabled=watch_enabled,
            timeout=float(args.timeout),
        )
    except ValueError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 2
    except DaemonAlreadyRunningError as exc:
        _emit_error(str(exc), as_json=as_json, payload={"started": False, "already_running": True})
        return 1
    except AfsdError as exc:
        _emit_error(str(exc), as_json=as_json, payload={"started": False})
        return 1

    if as_json:
        _print_json(info)
    else:
        print(f"afsd started (pid={info['pid']}, socket={info['socket_path']})")
    return 0


def daemon_stop_command(args: argparse.Namespace) -> int:
    """Stop a running ``afsd`` instance."""
    from ..daemon.client import stop_daemon
    from ..daemon.protocol import AfsdError

    as_json = bool(getattr(args, "json", False))
    try:
        raw_pid = getattr(args, "pid_file", None)
        context_path: Path | None = None if (raw_pid and (getattr(args, "socket", None) or os.environ.get("AFS_DAEMON_SOCKET", "").strip())) else _resolve_context(args)
        socket_path = _resolve_socket(args, context_path)
        pid_file = (
            Path(os.path.abspath(os.fspath(Path(raw_pid).expanduser())))
            if raw_pid
            else _resolve_pid_file(args, context_path if context_path is not None else _resolve_context(args))
        )
        result = stop_daemon(socket_path, pid_file, timeout=float(args.timeout))
    except ValueError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 2
    except AfsdError as exc:
        _emit_error(str(exc), as_json=as_json, payload={"stopped": False})
        return 1

    if as_json:
        _print_json(result)
    elif result.get("stopped"):
        pid = result.get("pid")
        suffix = f" (pid={pid}, via {result.get('method')})" if pid else ""
        print(f"afsd stopped{suffix}")
    else:
        reason = result.get("reason", "unknown")
        print(f"afsd not stopped: {reason} ({socket_path})", file=sys.stderr)
    return 0 if result.get("stopped") else 1


def daemon_status_command(args: argparse.Namespace) -> int:
    """Query status from a running ``afsd`` instance."""
    from ..daemon.client import rpc_call
    from ..daemon.protocol import AfsdError, DaemonUnavailableError

    as_json = bool(getattr(args, "json", False))
    socket_path: Path | None = None
    try:
        socket_path = _resolve_socket(args)
        response = rpc_call(socket_path, "status", {}, timeout=float(args.timeout))
    except ValueError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 2
    except DaemonUnavailableError as exc:
        _emit_error(
            str(exc),
            as_json=as_json,
            payload={"running": False, "socket_path": str(socket_path) if socket_path else ""},
        )
        return 1
    except AfsdError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 1

    if not response.get("ok"):
        err = _dict_field(response, "error")
        _emit_error(str(err.get("message") or "status failed"), as_json=as_json, payload=response)
        return 1

    result = response.get("result")
    if not isinstance(result, dict):
        _emit_error("malformed status result", as_json=as_json)
        return 1
    if as_json:
        _print_json({"running": True, **result})
    else:
        watchdog = _dict_field(result, "watchdog")
        reclaimed = _dict_field(watchdog, "reclaimed")
        print(
            f"afsd running: pid={result.get('pid')} uptime={result.get('uptime_s')}s "
            f"watcher={result.get('watcher_backend')} subscribers={result.get('subscribers')} "
            f"requests={result.get('requests_handled')}"
        )
        print(f"  context: {result.get('context_path')}")
        print(f"  socket:  {result.get('socket_path')}")
        print(
            f"  watchdog: interval={watchdog.get('interval_s')}s runs={watchdog.get('runs')} "
            f"reclaimed_leases={reclaimed.get('leases', 0)} "
            f"reclaimed_work_claims={reclaimed.get('work_claims', 0)}"
        )
    return 0


def daemon_ping_command(args: argparse.Namespace) -> int:
    """Ping a running ``afsd`` instance."""
    from ..daemon.client import rpc_call
    from ..daemon.protocol import AfsdError, DaemonUnavailableError

    as_json = bool(getattr(args, "json", False))
    try:
        socket_path = _resolve_socket(args)
        response = rpc_call(socket_path, "ping", {}, timeout=float(args.timeout))
    except ValueError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 2
    except DaemonUnavailableError as exc:
        _emit_error(str(exc), as_json=as_json, payload={"pong": False})
        return 1
    except AfsdError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 1

    if not response.get("ok"):
        err = _dict_field(response, "error")
        _emit_error(str(err.get("message") or "ping failed"), as_json=as_json, payload=response)
        return 1

    result = response.get("result")
    if not isinstance(result, dict):
        _emit_error("malformed ping result", as_json=as_json)
        return 1
    if as_json:
        _print_json(result)
    else:
        print(f"pong pid={result.get('pid')} uptime={result.get('uptime_s')}s")
    return 0


def daemon_watch_command(args: argparse.Namespace) -> int:
    """Stream NDJSON events from ``afsd`` via ``events.subscribe``."""
    from ..daemon.client import rpc_subscribe
    from ..daemon.protocol import AfsdError, RpcError

    try:
        socket_path = _resolve_socket(args)
        for frame in rpc_subscribe(
            socket_path,
            since_seq=args.since_seq,
            limit=args.limit,
            timeout=float(args.timeout),
        ):
            print(json.dumps(frame, separators=(",", ":"), ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        return 0
    except ValueError as exc:
        print(f"afs daemon: {exc}", file=sys.stderr)
        return 2
    except RpcError as exc:
        print(f"afs daemon: {exc}", file=sys.stderr)
        return 1
    except AfsdError as exc:
        print(f"afs daemon: {exc}", file=sys.stderr)
        return 1
    return 0


def daemon_watchdog_command(args: argparse.Namespace) -> int:
    """Trigger one active watchdog reclaim sweep on ``afsd``."""
    from ..daemon.client import rpc_call
    from ..daemon.protocol import AfsdError

    as_json = bool(getattr(args, "json", False))
    try:
        socket_path = _resolve_socket(args)
        response = rpc_call(socket_path, "watchdog.run", {}, timeout=float(args.timeout))
    except ValueError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 2
    except AfsdError as exc:
        _emit_error(str(exc), as_json=as_json)
        return 1

    if not response.get("ok"):
        err = _dict_field(response, "error")
        _emit_error(str(err.get("message") or "watchdog failed"), as_json=as_json, payload=response)
        return 1

    result = response.get("result")
    if not isinstance(result, dict):
        _emit_error("malformed watchdog result", as_json=as_json)
        return 1
    if as_json:
        _print_json(result)
    else:
        print(
            f"reclaimed leases={result.get('leases', 0)} "
            f"work_claims={result.get('work_claims', 0)}"
        )
    return 0


def _add_target_args(parser: argparse.ArgumentParser, *, include_pid: bool = False) -> None:
    parser.add_argument("--context", help="Explicit AFS context directory.")
    parser.add_argument("--config", help="Config path.")
    parser.add_argument("--path", help="Project or working path.")
    parser.add_argument("--context-root", help="Context root override.")
    parser.add_argument("--context-dir", help="Context directory name.")
    parser.add_argument(
        "--socket",
        help="Unix socket path override (default: AFS_DAEMON_SOCKET or <context>/.afs/afsd.sock).",
    )
    if include_pid:
        parser.add_argument(
            "--pid-file",
            help="PID lock file path override (default: <context>/.afs/afsd.pid).",
        )


def register_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``afs daemon`` command parsers."""
    daemon_parser = subparsers.add_parser("daemon", help=DAEMON_COMMAND_HELP)
    daemon_sub = daemon_parser.add_subparsers(dest="daemon_command")

    start_parser = daemon_sub.add_parser("start", help="Start afsd (detached by default).")
    _add_target_args(start_parser, include_pid=True)
    start_parser.add_argument(
        "--foreground",
        action="store_true",
        help="Run in the foreground instead of detaching.",
    )
    start_parser.add_argument(
        "--watchdog-interval",
        type=float,
        default=30.0,
        help="Watchdog sweep interval in seconds (0 disables; default: 30).",
    )
    start_parser.add_argument(
        "--watch-interval",
        type=float,
        default=2.0,
        help="File watcher debounce/poll interval in seconds (0 disables; default: 2).",
    )
    start_parser.add_argument(
        "--no-watch",
        action="store_true",
        help="Disable the background file watcher.",
    )
    start_parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for detached startup readiness (default: 5).",
    )
    start_parser.add_argument("--json", action="store_true", help="Output JSON.")
    start_parser.set_defaults(func=daemon_start_command, _skip_cli_history=True)

    stop_parser = daemon_sub.add_parser("stop", help="Stop a running afsd instance.")
    _add_target_args(stop_parser, include_pid=True)
    stop_parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for graceful shutdown (default: 5).",
    )
    stop_parser.add_argument("--json", action="store_true", help="Output JSON.")
    stop_parser.set_defaults(func=daemon_stop_command, _skip_cli_history=True)

    status_parser = daemon_sub.add_parser("status", help="Show afsd status.")
    _add_target_args(status_parser)
    status_parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="RPC timeout in seconds (default: 2).",
    )
    status_parser.add_argument("--json", action="store_true", help="Output JSON.")
    status_parser.set_defaults(func=daemon_status_command, _skip_cli_history=True)

    ping_parser = daemon_sub.add_parser("ping", help="Ping afsd over its Unix socket.")
    _add_target_args(ping_parser)
    ping_parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="RPC timeout in seconds (default: 2).",
    )
    ping_parser.add_argument("--json", action="store_true", help="Output JSON.")
    ping_parser.set_defaults(func=daemon_ping_command, _skip_cli_history=True)

    watch_parser = daemon_sub.add_parser("watch", help="Stream NDJSON events from afsd.")
    _add_target_args(watch_parser)
    watch_parser.add_argument(
        "--since-seq",
        type=int,
        default=None,
        help="Replay buffered events strictly after this sequence number.",
    )
    watch_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Exit cleanly after emitting this many events.",
    )
    watch_parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Initial connect/ack timeout in seconds (default: 5).",
    )
    watch_parser.set_defaults(func=daemon_watch_command, _skip_cli_history=True)

    watchdog_parser = daemon_sub.add_parser(
        "watchdog", help="Trigger one active watchdog reclaim sweep."
    )
    _add_target_args(watchdog_parser)
    watchdog_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="RPC timeout in seconds (default: 30).",
    )
    watchdog_parser.add_argument("--json", action="store_true", help="Output JSON.")
    watchdog_parser.set_defaults(func=daemon_watchdog_command, _skip_cli_history=True)
