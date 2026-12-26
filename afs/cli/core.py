"""Core CLI commands: init, plugins, status, services, agents, orchestrator, studio."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ..config import load_runtime_config_model
from ..context_paths import resolve_mount_root
from ..event_log import read_agent_events
from ..history import query_events
from ..memory_consolidation import consolidate_history_to_memory
from ..models import MountType
from ..runtime_paths import _safe_resolve, safe_cwd
from ._utils import (
    build_config,
    ensure_context_root,
    load_manager,
    resolve_context_paths,
    resolve_studio_root,
    run_command,
    studio_binary_name,
    studio_binary_path,
    studio_build,
    studio_build_dir,
    write_config,
)


def _hint(text: str) -> str:
    """Format a contextual hint, dimmed when color is supported."""
    if sys.stdout.isatty() and os.getenv("NO_COLOR") is None:
        return f"  \033[2m{text}\033[0m"
    return f"  {text}"


def _load_service_manager(args: argparse.Namespace):
    from ..services import ServiceManager

    explicit_config_path = (
        _safe_resolve(Path(args.config)) if getattr(args, "config", None) else None
    )
    config, config_path = load_runtime_config_model(
        config_path=explicit_config_path,
        merge_user=True,
        start_dir=safe_cwd(),
    )
    return ServiceManager(config=config, config_path=config_path)


def _resolve_command_context(args: argparse.Namespace) -> Path:
    config_path = (
        _safe_resolve(Path(args.config)) if getattr(args, "config", None) else None
    )
    if not hasattr(args, "path"):
        args.path = None
    if not hasattr(args, "context_root"):
        args.context_root = None
    if not hasattr(args, "context_dir"):
        args.context_dir = None
    manager = load_manager(config_path)
    _project_path, context_path, _context_root, _context_dir = resolve_context_paths(args, manager)
    return context_path


def _load_manager_context_and_config_path(
    args: argparse.Namespace,
):
    from ..manager import AFSManager

    requested_path = getattr(args, "path", None)
    start_dir = (
        _safe_resolve(Path(requested_path))
        if isinstance(requested_path, str) and requested_path.strip()
        else safe_cwd()
    )
    explicit_config_path = (
        _safe_resolve(Path(args.config)) if getattr(args, "config", None) else None
    )
    config, resolved_config_path = load_runtime_config_model(
        config_path=explicit_config_path,
        merge_user=True,
        start_dir=start_dir,
    )
    if not hasattr(args, "path"):
        args.path = None
    if not hasattr(args, "context_root"):
        args.context_root = None
    if not hasattr(args, "context_dir"):
        args.context_dir = None
    manager = AFSManager(config=config)
    _project_path, context_path, _context_root, _context_dir = resolve_context_paths(args, manager)
    return manager, context_path, resolved_config_path


def init_command(args: argparse.Namespace) -> int:
    """Initialize AFS context/root."""
    from ..config import load_config_model
    from ..profiles import (
        WORK_LITE_ENV_DEFAULTS,
        WORK_LITE_PROFILE_NAME,
        apply_work_lite_preset,
    )
    from ..runtime_paths import default_config_root, default_workspace_root
    from ..schema import GeneralConfig

    profile_arg = str(getattr(args, "profile", None) or "").strip()
    if profile_arg and profile_arg != WORK_LITE_PROFILE_NAME:
        print(
            f"unknown init profile {profile_arg!r}; supported: {WORK_LITE_PROFILE_NAME}",
            file=sys.stderr,
        )
        return 2
    is_work_lite = profile_arg == WORK_LITE_PROFILE_NAME

    config_path: Path | None = Path(args.config) if args.config else Path.cwd() / "afs.toml"
    if args.no_config:
        config_path = None

    workspace_path = None
    if args.workspace_path or args.workspace_name:
        workspace_path = Path(args.workspace_path) if args.workspace_path else Path.cwd()

    existing_config = None
    if config_path and config_path.exists() and not args.force:
        existing_config = load_config_model(config_path=config_path, merge_user=False)

    if args.context_root:
        context_root = Path(args.context_root).expanduser().resolve()
    elif existing_config:
        context_root = existing_config.general.context_root
    else:
        context_root = GeneralConfig().context_root

    if is_work_lite:
        from ..context_layout import scaffold_v2

        scaffold_v2(context_root)
    else:
        ensure_context_root(context_root)

    if args.link_context:
        link_path = (workspace_path or Path.cwd()).resolve() / ".context"
        if not link_path.exists():
            link_path.symlink_to(context_root, target_is_directory=True)

    if config_path:
        if config_path.exists() and not args.force:
            print(f"Config exists, not modified: {config_path}")
        else:
            config = build_config(context_root, workspace_path, args.workspace_name)
            if is_work_lite:
                apply_work_lite_preset(config)
            write_config(config_path, config)
            print(f"Wrote config: {config_path}")

    print(f"Context root: {context_root}")
    if is_work_lite:
        import shlex

        config_home = (
            config_path.expanduser().resolve().parent
            if config_path is not None
            else default_config_root()
        )
        workspace_root = (
            workspace_path.expanduser().resolve()
            if workspace_path is not None
            else default_workspace_root()
        )
        print()
        print("Shell exports (work-lite):")
        print(f"export AFS_CONFIG_HOME={shlex.quote(str(config_home))}")
        print(f"export AFS_CONTEXT_ROOT={shlex.quote(str(context_root))}")
        print(f"export AFS_WORKSPACE_ROOT={shlex.quote(str(workspace_root))}")
        for key, value in WORK_LITE_ENV_DEFAULTS:
            print(f"export {key}={shlex.quote(value)}")
    print()
    print(_hint("Next steps:"))
    print(_hint("  afs status                      # verify context health"))
    print(_hint("  afs context discover --path .    # index this project"))
    print(_hint("  afs profile current              # check active profile"))
    print(_hint("  afs skills list                  # see available skills"))

    return 0


def plugins_command(args: argparse.Namespace) -> int:
    """List or load plugins."""
    from ..config import load_config_model
    from ..plugins import (
        discover_plugins,
        extension_load_report,
        load_plugins,
        resolve_extensions_config,
        resolve_plugins_config,
    )

    check = bool(getattr(args, "check", False))
    manifest_arg = getattr(args, "manifest", None)
    if manifest_arg:
        from ..extensions import ExtensionManifestError, load_extension_manifest

        manifest_path = Path(manifest_arg).expanduser().resolve()
        if manifest_path.is_dir():
            manifest_path /= "extension.toml"
        try:
            manifest = load_extension_manifest(manifest_path)
        except (ExtensionManifestError, OSError) as exc:
            if args.json:
                print(json.dumps({"manifest": str(manifest_path), "error": str(exc)}, indent=2))
            else:
                print(str(exc), file=sys.stderr)
            return 1
        payload = {
            "name": manifest.name,
            "manifest": str(manifest.manifest_path),
            "api_version": manifest.api_version,
            "cli_modules": manifest.cli_modules,
            "mcp_modules": [module for module in (manifest.mcp_tools_module, manifest.mcp_server_module) if module],
            "context_sources": [source["name"] for source in manifest.context_sources],
            "warnings": manifest.warnings,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"{manifest.name}: valid extension API v{manifest.api_version} ({manifest.manifest_path})")
            for warning in manifest.warnings:
                print(f"warning: {warning}")
        return 0

    config_path = Path(args.config) if args.config else None
    config = load_config_model(config_path=config_path, merge_user=True)
    plugins_config = resolve_plugins_config(config)
    plugin_names = discover_plugins(plugins_config)
    extensions_config = resolve_extensions_config(config)
    extension_report = extension_load_report(config=config)
    extension_warnings = {
        entry["name"]: entry["warnings"]
        for entry in extension_report["extensions"]
        if entry["warnings"]
    }
    loaded = {}
    if args.load:
        loaded = load_plugins(plugin_names, plugins_config.plugin_dirs)
    check_failed = check and bool(extension_report["errors"])
    if check and args.load:
        check_failed = check_failed or any(name not in loaded for name in plugin_names)

    if args.json:
        payload = {
            "plugin_dirs": [str(path) for path in plugins_config.plugin_dirs],
            "enabled_plugins": list(plugins_config.enabled_plugins),
            "auto_discover": plugins_config.auto_discover,
            "auto_discover_prefixes": list(plugins_config.auto_discover_prefixes),
            "plugins": [
                {
                    "name": name,
                    "status": "ok" if name in loaded else "failed" if args.load else "unknown",
                }
                for name in plugin_names
            ],
            "extension_dirs": [str(path) for path in extensions_config.extension_dirs],
            "enabled_extensions": list(extensions_config.enabled_extensions),
            "extensions": [
                {
                    "name": entry["name"],
                    "manifest": entry["path"],
                    "status": "ok" if entry["enabled"] else "discovered",
                    "warnings": entry["warnings"],
                }
                for entry in extension_report["extensions"]
            ],
            "extension_errors": extension_report["errors"],
        }
        print(json.dumps(payload, indent=2))
        return int(check_failed)

    if args.details:
        plugin_dirs = (
            ", ".join(str(path) for path in plugins_config.plugin_dirs)
            if plugins_config.plugin_dirs
            else "(none)"
        )
        enabled = (
            ", ".join(plugins_config.enabled_plugins)
            if plugins_config.enabled_plugins
            else "(none)"
        )
        prefixes = (
            ", ".join(plugins_config.auto_discover_prefixes)
            if plugins_config.auto_discover_prefixes
            else "(none)"
        )
        print(f"plugin_dirs: {plugin_dirs}")
        print(f"enabled_plugins: {enabled}")
        print(f"auto_discover: {str(plugins_config.auto_discover).lower()}")
        print(f"auto_discover_prefixes: {prefixes}")
        extension_dirs = (
            ", ".join(str(path) for path in extensions_config.extension_dirs)
            if extensions_config.extension_dirs
            else "(none)"
        )
        enabled_extensions = (
            ", ".join(extensions_config.enabled_extensions)
            if extensions_config.enabled_extensions
            else "(none)"
        )
        print(f"extension_dirs: {extension_dirs}")
        print(f"enabled_extensions: {enabled_extensions}")
        for name, warnings in sorted(extension_warnings.items()):
            for warning in warnings:
                print(f"extension {name}: warning: {warning}")
    if args.details or check:
        for entry in extension_report["errors"]:
            print(f"extension manifest error: {entry['error']}", file=sys.stderr)
    if check and not check_failed:
        print(f"Extension manifests checked: {len(extension_report['extensions'])}")

    if args.load:
        for name in plugin_names:
            status = "ok" if name in loaded else "failed"
            print(f"{name}\t{status}")
    else:
        for name in plugin_names:
            print(name)
    return int(check_failed)


def services_list_command(args: argparse.Namespace) -> int:
    """List service definitions."""
    manager = _load_service_manager(args)
    for definition in manager.list_definitions():
        print(f"{definition.name}\t{definition.label}")
    return 0


def services_render_command(args: argparse.Namespace) -> int:
    """Render service unit."""
    manager = _load_service_manager(args)
    print(manager.render_unit(args.name))
    return 0


def services_start_command(args: argparse.Namespace) -> int:
    """Start a service."""
    manager = _load_service_manager(args)
    try:
        if manager.start(args.name, foreground=args.foreground):
            print(f"Started: {args.name}")
            return 0
        print(f"Failed to start: {args.name}")
        return 1
    except KeyError as e:
        print(str(e))
        return 1


def services_install_command(args: argparse.Namespace) -> int:
    """Install a managed service unit."""
    manager = _load_service_manager(args)
    try:
        unit_path = manager.install(args.name, enable=args.enable)
    except (KeyError, RuntimeError) as exc:
        print(str(exc))
        return 1
    print(f"Installed: {args.name}")
    print(f"  unit: {unit_path}")
    return 0


def services_uninstall_command(args: argparse.Namespace) -> int:
    """Uninstall a managed service unit."""
    manager = _load_service_manager(args)
    try:
        removed = manager.uninstall(args.name, disable=not args.keep_enabled)
    except (KeyError, RuntimeError) as exc:
        print(str(exc))
        return 1
    print(f"{'Removed' if removed else 'Not installed'}: {args.name}")
    return 0


def services_enable_command(args: argparse.Namespace) -> int:
    """Enable a managed service unit."""
    manager = _load_service_manager(args)
    try:
        manager.enable(args.name)
    except (KeyError, RuntimeError) as exc:
        print(str(exc))
        return 1
    print(f"Enabled: {args.name}")
    return 0


def services_disable_command(args: argparse.Namespace) -> int:
    """Disable a managed service unit."""
    manager = _load_service_manager(args)
    try:
        manager.disable(args.name)
    except (KeyError, RuntimeError) as exc:
        print(str(exc))
        return 1
    print(f"Disabled: {args.name}")
    return 0


def services_stop_command(args: argparse.Namespace) -> int:
    """Stop a service."""
    manager = _load_service_manager(args)
    try:
        if manager.stop(args.name):
            print(f"Stopped: {args.name}")
            return 0
        print(f"Failed to stop: {args.name}")
        return 1
    except KeyError as e:
        print(str(e))
        return 1


def services_status_command(args: argparse.Namespace) -> int:
    """Get service status."""
    manager = _load_service_manager(args)

    if args.name:
        if args.system:
            try:
                payload = manager.system_status(args.name)
            except KeyError as exc:
                print(str(exc))
                return 1
            if args.json:
                print(json.dumps(payload, indent=2))
                return 0
            print(
                f"{payload['name']}: installed={str(payload['installed']).lower()} enabled={str(payload['enabled']).lower()} active={str(payload['active']).lower()}"
            )
            print(f"  unit: {payload['unit_path']}")
            print(f"  stdout_log: {payload['stdout_log']}")
            print(f"  stderr_log: {payload['stderr_log']}")
            if payload.get("detail"):
                print(f"  detail: {payload['detail']}")
            return 0
        status = manager.status(args.name)
        if args.json:
            print(json.dumps(status.to_dict(), indent=2))
            return 0
        symbol = "●" if status.state.value == "running" else "○"
        color = "\033[32m" if status.state.value == "running" else "\033[31m"
        reset = "\033[0m"
        print(f"{color}{symbol}{reset} {status.name}: {status.state.value}")
        if status.pid:
            print(f"  PID: {status.pid}")
        if status.last_started:
            print(f"  Started: {status.last_started.isoformat()}")
        print(f"  Installed: {'yes' if status.installed else 'no'}")
        if status.unit_path:
            print(f"  Unit: {status.unit_path}")
        if status.stdout_log:
            print(f"  Stdout: {status.stdout_log}")
        if status.stderr_log:
            print(f"  Stderr: {status.stderr_log}")
    else:
        if args.system:
            payload = []
            for definition in manager.list_definitions():
                payload.append(manager.system_status(definition.name))
            if args.json:
                print(json.dumps(payload, indent=2))
                return 0
            for item in payload:
                print(
                    f"{item['name']}: installed={str(item['installed']).lower()} "
                    f"enabled={str(item['enabled']).lower()} active={str(item['active']).lower()}"
                )
            return 0
        # Show all services
        if args.json:
            payload = [
                manager.status(definition.name).to_dict()
                for definition in manager.list_definitions()
            ]
            print(json.dumps(payload, indent=2))
            return 0
        for definition in manager.list_definitions():
            status = manager.status(definition.name)
            symbol = "●" if status.state.value == "running" else "○"
            color = "\033[32m" if status.state.value == "running" else "\033[31m"
            reset = "\033[0m"
            print(f"{color}{symbol}{reset} {definition.name}: {status.state.value}")

    return 0


def services_restart_command(args: argparse.Namespace) -> int:
    """Restart a service."""
    manager = _load_service_manager(args)
    try:
        if manager.restart(args.name):
            print(f"Restarted: {args.name}")
            return 0
        print(f"Failed to restart: {args.name}")
        return 1
    except KeyError as e:
        print(str(e))
        return 1


def services_logs_command(args: argparse.Namespace) -> int:
    """Show captured stdout/stderr logs for a service."""
    manager = _load_service_manager(args)
    try:
        payload = manager.logs(args.name, lines=args.lines)
    except KeyError as exc:
        print(str(exc))
        return 1
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"stdout_log: {payload['stdout_log']}")
    for line in payload["stdout"]:
        print(line)
    print()
    print(f"stderr_log: {payload['stderr_log']}")
    for line in payload["stderr"]:
        print(line)
    return 0


def agents_list_command(args: argparse.Namespace) -> int:
    """List available agents."""
    from ..agents import list_agents

    agents = list_agents()
    if not agents:
        print("no agents registered")
        print(_hint("agents are defined in config or extensions"))
        return 0
    for agent in agents:
        if agent.description:
            print(f"{agent.name}\t{agent.description}")
        else:
            print(agent.name)
    print(_hint(f"{len(agents)} agents available  |  afs agents run <name>  |  afs agents ps"))
    return 0


def agents_ps_command(args: argparse.Namespace) -> int:
    """List running background agents."""
    from ..agents.supervisor import AgentSupervisor

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    supervisor = AgentSupervisor(config=manager.config)
    agents = supervisor.list_agents()
    if not args.all:
        agents = [agent for agent in agents if agent.state == "running"]
    if not agents:
        print("no matching agents")
        print(_hint("spawn agents with: afs agents run <name>"))
        print(_hint("or via MCP: agent.spawn / agent.ps / agent.stop"))
        return 0
    if args.json:
        payload = [
            {
                "name": agent.name,
                "state": agent.state,
                "pid": agent.pid,
                "started_at": agent.started_at,
                "module": agent.module,
                "session_id": agent.session_id,
                "launch_reason": agent.launch_reason,
                "last_event": agent.last_event,
                "last_error": agent.last_error,
                "manually_stopped": agent.manually_stopped,
            }
            for agent in agents
        ]
        print(json.dumps(payload, indent=2))
        return 0
    for agent in agents:
        pid = agent.pid or "-"
        extra = []
        if agent.last_event:
            extra.append(f"event={agent.last_event}")
        if agent.session_id:
            extra.append(f"session={agent.session_id}")
        if agent.manually_stopped:
            extra.append("manual-stop")
        if agent.last_error:
            extra.append(f"error={agent.last_error}")
        suffix = f"\t{' '.join(extra)}" if extra else ""
        print(f"{agent.name}\t{agent.state}\tpid={pid}\t{agent.started_at}{suffix}")
    return 0


def _wait_target_names(
    agents: list[Any],
    *,
    agent_name: str | None,
    include_all: bool,
    session_id: str,
) -> list[str]:
    filtered = [
        agent
        for agent in agents
        if not session_id or getattr(agent, "session_id", "") == session_id
    ]
    if agent_name:
        filtered = [agent for agent in filtered if agent.name == agent_name]
    elif include_all:
        filtered = [agent for agent in filtered if agent.state == "running"]
    else:
        return []
    return [agent.name for agent in filtered]


def _format_agent_event(event: dict[str, Any], agent_name: str) -> str:
    timestamp = str(event.get("timestamp", ""))[:19] or "?"
    op = str(event.get("op", "") or "-")
    value = event.get("metadata")
    metadata = value if isinstance(value, dict) else {}
    detail = str(metadata.get("detail", "") or "")
    if detail:
        return f"{timestamp}  {agent_name}  {op}  {detail}"
    return f"{timestamp}  {agent_name}  {op}"


def _event_agent_name(event: dict[str, Any]) -> str:
    value = event.get("metadata")
    metadata = value if isinstance(value, dict) else {}
    agent_name = str(metadata.get("agent_name", "") or metadata.get("agent", "")).strip()
    if agent_name:
        return agent_name
    source = str(event.get("source", "") or "")
    if source.startswith("agent."):
        return source.split(".", 1)[1]
    return ""


def _stream_agent_events(
    context_path: Path,
    *,
    config: Any,
    session_id: str,
    agent_name: str | None,
    since: str | None,
) -> list[dict[str, Any]]:
    if session_id:
        history_root = resolve_mount_root(context_path, MountType.HISTORY, config=config)
        events = query_events(
            history_root,
            event_types={"agent_progress", "agent_lifecycle"},
            since=since,
            limit=0,
            session_id=session_id,
        )
        if agent_name:
            events = [event for event in events if _event_agent_name(event) == agent_name]
        return events
    if agent_name:
        return read_agent_events(
            context_path,
            agent_name=agent_name,
            limit=200,
            config=config,
        )
    history_root = resolve_mount_root(context_path, MountType.HISTORY, config=config)
    return query_events(
        history_root,
        event_types={"agent_progress", "agent_lifecycle"},
        since=since,
        limit=0,
    )


def agents_wait_command(args: argparse.Namespace) -> int:
    """Wait for one or more background agents to settle."""
    from ..agents.supervisor import AgentSupervisor

    if not args.name and not args.all:
        print("specify an agent name or --all")
        return 2

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    supervisor = AgentSupervisor(config=manager.config)
    session_id = str(getattr(args, "session_id", "") or "").strip()
    target_names = _wait_target_names(
        supervisor.list_agents(),
        agent_name=getattr(args, "name", None),
        include_all=bool(getattr(args, "all", False)),
        session_id=session_id,
    )

    if not target_names:
        if getattr(args, "name", None):
            print("no matching running agents")
        elif args.json:
            print(json.dumps({"matched": [], "states": {}, "timed_out": False}, indent=2))
        return 0

    seen_event_ids: dict[str, set[str]] = {}
    for name in target_names:
        seen_event_ids[name] = {
            str(event.get("id", "")).strip()
            for event in read_agent_events(
                context_path,
                agent_name=name,
                limit=max(args.limit, 50),
                config=manager.config,
            )
            if str(event.get("id", "")).strip()
        }

    state_by_name: dict[str, str] = {}
    start_monotonic = time.monotonic()

    if not args.json:
        scope = f" session={session_id}" if session_id else ""
        print(f"waiting for {len(target_names)} agent(s){scope}: {', '.join(target_names)}")

    while True:
        current_states: dict[str, str] = {}
        for name in target_names:
            events = read_agent_events(
                context_path,
                agent_name=name,
                limit=max(args.limit, 50),
                config=manager.config,
            )
            for event in events:
                event_id = str(event.get("id", "")).strip()
                if event_id and event_id in seen_event_ids[name]:
                    continue
                if event_id:
                    seen_event_ids[name].add(event_id)
                if not args.json:
                    print(_format_agent_event(event, name))

            agent = supervisor.status(name)
            state = agent.state if agent is not None else "unknown"
            if state_by_name.get(name) and state_by_name[name] != state and not args.json:
                print(f"{datetime.now().isoformat()[:19]}  {name}  state={state}")
            state_by_name[name] = state
            current_states[name] = state

        active = [name for name, state in current_states.items() if state == "running"]
        if not active:
            if args.json:
                print(
                    json.dumps(
                        {
                            "matched": target_names,
                            "states": current_states,
                            "timed_out": False,
                            "session_id": session_id or None,
                        },
                        indent=2,
                    )
                )
            return 0

        if args.timeout and (time.monotonic() - start_monotonic) >= args.timeout:
            if args.json:
                print(
                    json.dumps(
                        {
                            "matched": target_names,
                            "states": current_states,
                            "timed_out": True,
                            "session_id": session_id or None,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"timeout waiting for agents: {', '.join(active)}")
            return 124

        time.sleep(max(0.05, float(args.poll_interval)))


def agents_monitor_command(args: argparse.Namespace) -> int:
    """Stream session-scoped background agent events."""
    if not args.name and not args.session_id and not args.all:
        print("specify an agent name, --session-id, or --all")
        return 2

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    session_id = str(getattr(args, "session_id", "") or "").strip()
    agent_name = getattr(args, "name", None)
    seen_event_ids: set[str] = set()
    since: str | None = None
    start_monotonic = time.monotonic()

    if not args.json:
        scope_parts = []
        if session_id:
            scope_parts.append(f"session={session_id}")
        if agent_name:
            scope_parts.append(f"agent={agent_name}")
        elif args.all:
            scope_parts.append("all-agents")
        scope = " ".join(scope_parts)
        print(f"monitoring background agent events {scope}".strip())

    while True:
        events = _stream_agent_events(
            context_path,
            config=manager.config,
            session_id=session_id,
            agent_name=agent_name,
            since=since,
        )

        for event in events:
            event_id = str(event.get("id", "")).strip()
            if event_id and event_id in seen_event_ids:
                continue
            if event_id:
                seen_event_ids.add(event_id)

            current_agent = _event_agent_name(event) or agent_name or "agent"
            if args.json:
                print(json.dumps({"agent": current_agent, "event": event}, indent=None))
            else:
                print(_format_agent_event(event, current_agent))

            timestamp = str(event.get("timestamp", "")).strip()
            if timestamp:
                since = timestamp

        if args.timeout and (time.monotonic() - start_monotonic) >= args.timeout:
            return 0

        time.sleep(max(0.05, float(args.poll_interval)))


def agents_watch_command(args: argparse.Namespace) -> int:
    """Show recent progress events for an agent."""
    agent_name = args.name
    limit = args.limit
    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    _project_path, context_path, _context_root, _context_dir = resolve_context_paths(args, manager)
    history_dir = resolve_mount_root(context_path, MountType.HISTORY)
    if not history_dir.exists():
        print("no history directory")
        return 1
    events = read_agent_events(
        context_path,
        agent_name=agent_name,
        limit=limit,
        config=manager.config,
    )
    if not events:
        print(f"no events for {agent_name}")
        return 0
    for event in events:
        ts = event.get("timestamp", "")[:19]
        op = event.get("op", "")
        detail = (event.get("metadata") or {}).get("detail", "")
        print(f"{ts}  {op}  {detail}")
    return 0


def _task_queue(args: argparse.Namespace):
    from ..scopes import resolve_scope
    from ..tasks import TaskQueue

    config = Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    project, context, _override, _directory = resolve_context_paths(args, load_manager(config))
    scope = resolve_scope(context, requester_path=project, common=project == context)
    return TaskQueue(context, scope_id=scope.scope_id)


def tasks_create_command(args: argparse.Namespace) -> int:
    dependencies: list[dict[str, str]] = []
    for target in getattr(args, "blocks", None) or ():
        dependencies.append({"type": "blocks", "target": str(target)})
    for target in getattr(args, "parent", None) or ():
        dependencies.append({"type": "parent-child", "target": str(target)})
    for target in getattr(args, "related", None) or ():
        dependencies.append({"type": "related", "target": str(target)})
    for target in getattr(args, "discovered_from", None) or ():
        dependencies.append({"type": "discovered-from", "target": str(target)})
    task = _task_queue(args).create(
        args.title.strip(),
        created_by=args.created_by,
        priority=args.priority,
        due=args.due,
        dependencies=dependencies or None,
    )
    print(json.dumps(task.to_dict(), indent=2) if args.json else f"created: {task.id} {task.title}")
    return 0


def tasks_ready_command(args: argparse.Namespace) -> int:
    """List pending tasks with no unfinished ``blocks`` deps and no active claim."""
    tasks = _task_queue(args).ready()
    if args.json:
        print(json.dumps([t.to_dict() for t in tasks], indent=2))
        return 0
    if not tasks:
        print("no ready tasks")
        return 0
    for task in tasks:
        due = f"\tdue {task.due}" if task.due else ""
        print(f"{task.id}\t[ready]\tp{task.priority}\t{task.title}{due}")
    return 0


def session_quota_command(args: argparse.Namespace) -> int:
    from ..agents.guardrails import QuotaTracker

    tracker = QuotaTracker()
    providers = {
        name: {**usage, "can_call": tracker.can_call(name)}
        for name, usage in tracker.usage_summary().items()
    }
    if args.json:
        print(json.dumps({"source": "local_afs_guardrails", "providers": providers}, indent=2))
        return 0
    print("Local AFS guardrail usage (UTC windows)")
    for name, usage in providers.items():
        if name == "local":
            continue
        decision = "available" if usage["can_call"] else "limit reached"
        print(
            f"{name}: {usage['calls_this_hour']}/{usage['hourly_limit']} hourly, "
            f"{usage['calls_today']}/{usage['daily_limit']} daily, "
            f"${usage['cost_today_usd']:.2f}/${usage['cost_ceiling_usd']:.2f} recorded; {decision}"
        )
    return 0


def tasks_complete_command(args: argparse.Namespace) -> int:
    task = _task_queue(args).complete(args.task_id)
    print(json.dumps(task.to_dict(), indent=2) if args.json else f"completed: {task.id}")
    return 0


def tasks_list_command(args: argparse.Namespace) -> int:
    """List tasks from the items queue."""
    tasks = _task_queue(args).list(
        status=args.status, due_by=args.due_by, assigned_to=args.assigned_to
    )
    if args.json:
        print(json.dumps([t.to_dict() for t in tasks], indent=2))
        return 0
    if not tasks:
        print("no tasks")
        print(_hint('create a task with: afs tasks create "Review project notes"'))
        return 0
    for task in tasks:
        assigned = f" -> {task.assigned_to}" if task.assigned_to else ""
        due = f"\tdue {task.due}" if task.due else ""
        print(f"{task.id}\t[{task.status}]\tp{task.priority}\t{task.title}{assigned}{due}")
    return 0


def tasks_claim_command(args: argparse.Namespace) -> int:
    """Atomically claim a pending task (SQLite gate + markdown queue)."""
    from ..work_claims import WorkClaimConflict, WorkClaimStore

    queue = _task_queue(args)
    context_path = _resolve_command_context(args)
    lease_seconds = int(getattr(args, "lease_seconds", 3600) or 3600)
    store = WorkClaimStore(context_path)
    try:
        with store.claiming(args.agent, "task", args.task_id, lease_seconds=lease_seconds) as work_claim:
            task = queue.claim(args.task_id, args.agent)
    except WorkClaimConflict as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": "conflict", "existing": exc.existing}, indent=2))
        else:
            print(f"conflict: {exc}")
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1
    payload = task.to_dict()
    payload["work_claim"] = work_claim.to_dict()
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        print(f"claimed: {task.id} -> {task.assigned_to}")
    return 0


def _compat_message_bus(args: argparse.Namespace, manager, *, all_projects: bool = False):
    """Build a scope-aware message view for the deprecated CLI surface."""
    from ..context_layout import LAYOUT_VERSION, detect_layout_version
    from ..messages import MessageBus
    from ..scopes import resolve_scope

    project_path, context_path, _context_root, _context_dir = resolve_context_paths(args, manager)
    scoped = resolve_scope(context_path, requester_path=project_path)
    bus = MessageBus(
        context_path,
        scope_id=scoped.scope_id,
        config=manager.config,
        all_projects=all_projects,
        include_legacy=detect_layout_version(context_path) != LAYOUT_VERSION,
    )
    return bus, context_path


def hivemind_list_command(args: argparse.Namespace) -> int:
    """List scoped messages through the deprecated command spelling."""

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    bus, _context_path = _compat_message_bus(args, manager)
    topic = getattr(args, "topic", None)
    messages = bus.read(limit=args.limit if hasattr(args, "limit") else 20, topic=topic)
    if not messages:
        print("no messages")
        print(_hint("preferred command: afs messages list/send"))
        print(_hint("or shell: afs-say my-agent finding key=value"))
        return 0
    for msg in messages:
        to_part = f" -> {msg.to}" if msg.to else ""
        topic_part = f" #{msg.topic}" if msg.topic else ""
        print(f"{msg.timestamp[:19]}  [{msg.msg_type}]  {msg.from_agent}{to_part}{topic_part}")
        if msg.payload:
            for key, value in msg.payload.items():
                print(f"  {key}: {value}")
    return 0


def hivemind_subscribe_command(args: argparse.Namespace) -> int:
    """Subscribe an agent to topics."""

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    bus, _context_path = _compat_message_bus(args, manager)
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    if not topics:
        print("no topics specified")
        return 1
    sub = bus.subscribe(args.agent, topics, ttl_hours=getattr(args, "ttl_hours", None))
    print(f"subscribed {args.agent} to {', '.join(sub.topics)}")
    return 0


def hivemind_unsubscribe_command(args: argparse.Namespace) -> int:
    """Unsubscribe an agent from topics."""

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    bus, _context_path = _compat_message_bus(args, manager)
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    if not topics:
        print("no topics specified")
        return 1
    sub = bus.unsubscribe(args.agent, topics)
    remaining = ", ".join(sub.topics) if sub.topics else "(none)"
    print(f"unsubscribed {args.agent}; remaining topics: {remaining}")
    return 0


def hivemind_reap_command(args: argparse.Namespace) -> int:
    """Reap expired messages through the deprecated command spelling."""

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    bus, context_path = _compat_message_bus(args, manager, all_projects=True)
    from ..context_layout import LAYOUT_VERSION, detect_layout_version

    if detect_layout_version(context_path) == LAYOUT_VERSION and not bool(
        getattr(args, "all_projects", False)
    ):
        print("message cleanup is queue-wide; pass --all-projects (preferred: afs messages clean)")
        return 1
    summary = bus.reap(
        max_age_hours=getattr(args, "max_age_hours", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )

    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2))
        return 0

    print(f"removed: {summary['removed_count']}")
    print(f"remaining: {summary['remaining_count']}")
    if summary.get("expired_count") is not None:
        print(f"expired: {summary['expired_count']}")
    if summary.get("aged_out_count") is not None:
        print(f"aged_out: {summary['aged_out_count']}")
    return 0


def memory_consolidate_command(args: argparse.Namespace) -> int:
    """Consolidate recent history into durable memory entries."""
    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    result = consolidate_history_to_memory(
        context_path,
        config=manager.config,
        max_events_per_run=args.max_events,
        max_events_per_entry=args.max_events_per_entry,
        include_event_types=args.event_types,
        write_markdown=not args.no_markdown,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    age = "n/a"
    if result.last_timestamp:
        try:
            normalized = result.last_timestamp.replace("Z", "+00:00")
            last_seen = datetime.fromisoformat(normalized)
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            age = str(int((datetime.now(timezone.utc) - last_seen).total_seconds()))
        except ValueError:
            age = "n/a"

    print(f"context_root: {result.context_root}")
    print(f"history_root: {result.history_root}")
    print(f"memory_root: {result.memory_root}")
    print(f"entries_path: {result.entries_path}")
    print(f"checkpoint: {result.checkpoint_path}")
    print()
    print(
        "consolidation: "
        f"scanned={result.scanned_events} "
        f"consolidated={result.consolidated_events} "
        f"entries={result.entries_written} "
        f"markdown={result.markdown_written} "
        f"last_age={age}s"
    )
    if result.notes:
        print("notes:")
        for note in result.notes:
            print(f"  - {note}")
    return 0


def memory_status_command(args: argparse.Namespace) -> int:
    """Show memory pipeline status."""
    from ..memory_consolidation import memory_status

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    status = memory_status(context_path, config=manager.config)
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    print(f"entries: {status['entries_count']}")
    print(f"cursor: {status['cursor_timestamp'] or '(none)'}")
    age = status["cursor_age_seconds"]
    print(f"cursor_age: {int(age)}s" if age is not None else "cursor_age: n/a")
    print(f"stale: {status['stale']}")
    if status["latest_summary_path"]:
        print(f"latest_summary: {status['latest_summary_path']}")
    return 0


def memory_project_command(args: argparse.Namespace) -> int:
    from ..memory_consolidation import coordination_summary, record_memory

    manager = load_manager(Path(args.config).expanduser().resolve() if args.config else None)
    project, context, _, _ = resolve_context_paths(args, manager)
    try:
        if args.memory_command == "record":
            entry = record_memory(
                context, config=manager.config, project_path=project, subject=args.subject,
                text=args.text, evidence=args.evidence, verified=args.verified, supersedes=args.supersedes,
            )
        else:
            entry = coordination_summary(context, config=manager.config, project_path=project, write=args.write)
    except ValueError as exc:
        print(str(exc))
        return 1
    print(json.dumps(entry, indent=2))
    return 0


def memory_search_command(args: argparse.Namespace) -> int:
    """Search memory entries."""
    from ..memory_consolidation import search_memory

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    project = Path(args.path) if args.path else Path.cwd()
    results = search_memory(context_path, args.query, config=manager.config, limit=args.limit, project_path=project)
    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    if not results:
        print("(no matches)")
        return 0
    for entry in results:
        entry_id = entry.get("id", "?")
        instruction = str(entry.get("instruction", ""))[:80]
        verification = entry.get("verification", "unverified")
        print(f"  {entry_id} [{verification}] {instruction}")
    return 0


def session_bootstrap_command(args: argparse.Namespace) -> int:
    """Build a proactive session bootstrap packet for the active context."""
    from ..session_bootstrap import (
        build_session_bootstrap,
        render_session_bootstrap,
        resolve_bootstrap_agent_name,
        run_engage_prediction,
        write_session_bootstrap_artifacts,
    )

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    project_path = (
        Path(args.path).expanduser().resolve()
        if isinstance(getattr(args, "path", None), str) and args.path.strip()
        else None
    )
    summary = build_session_bootstrap(
        manager,
        context_path,
        project_path=project_path,
        task_limit=args.task_limit,
        message_limit=args.message_limit,
        agent_name=resolve_bootstrap_agent_name(getattr(args, "agent_name", None)),
        record_event=not args.no_write_artifacts,
        skills_prompt=str(getattr(args, "skills_prompt", "") or ""),
        skills_top_k=int(getattr(args, "skills_top_k", 5) or 0),
        short=bool(getattr(args, "short", False)),
        native_skills=bool(getattr(args, "native_skills", False)),
        token_budget=int(getattr(args, "token_budget", 0) or 0),
    )
    if args.no_write_artifacts:
        args._skip_cli_history = True
    if not args.no_write_artifacts and not getattr(args, "short", False):
        summary["artifact_paths"] = write_session_bootstrap_artifacts(
            manager,
            context_path,
            summary,
        )

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    if getattr(args, "engage", False):
        run_engage_prediction(context_path, summary, config=manager.config)

    print(render_session_bootstrap(summary))
    return 0


def session_context_command(args: argparse.Namespace) -> int:
    """Render provider-neutral AFS grounding for an interactive harness."""
    from ..session_grounding import build_session_grounding

    manager, context_path, _config_path = _load_manager_context_and_config_path(args)
    project_path = (
        _safe_resolve(Path(args.path))
        if isinstance(getattr(args, "path", None), str) and args.path.strip()
        else None
    )
    try:
        context = build_session_grounding(
            manager,
            context_path,
            project_path=project_path,
            event=args.event,
            prompt=args.prompt or "",
            skills_prompt=args.skills_prompt,
            include_skills=not args.no_skills,
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "event": args.event,
                    "context_path": str(context_path),
                    "context": context,
                },
                indent=2,
            )
        )
    elif context:
        print(context)
    return 0


def session_pack_command(args: argparse.Namespace) -> int:
    """Build a token-budgeted context pack for a target model."""
    from ..context_pack import (
        build_context_pack,
        render_context_pack,
        write_context_pack_artifacts,
    )

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    project_path = (
        Path(args.path).expanduser().resolve()
        if isinstance(getattr(args, "path", None), str) and args.path.strip()
        else None
    )
    pack = build_context_pack(
        manager,
        context_path,
        project_path=project_path,
        query=args.query or "",
        task=args.task or "",
        model=args.model,
        workflow=args.workflow,
        tool_profile=args.tool_profile,
        pack_mode=args.pack_mode,
        token_budget=args.token_budget,
        include_content=args.include_content,
        semantic=bool(getattr(args, "semantic", False)),
        max_query_results=args.max_query_results,
        max_embedding_results=args.max_embedding_results,
    )
    if not args.no_write_artifacts and not bool((pack.get("cache") or {}).get("hit")):
        pack["artifact_paths"] = write_context_pack_artifacts(
            manager,
            context_path,
            pack,
        )

    if args.json:
        print(json.dumps(pack, indent=2))
        return 0

    print(render_context_pack(pack))
    return 0


def session_prepare_client_command(args: argparse.Namespace) -> int:
    """Build a reusable session payload for client wrappers and IDE harnesses."""
    from ..session_harness import build_client_session_payload

    manager, context_path, config_path = _load_manager_context_and_config_path(args)
    changed_paths_arg = vars(args).get("changed_path")
    skills_prompt = args.skills_prompt
    if skills_prompt is None:
        skills_prompt = args.task or args.query or ""

    payload = build_client_session_payload(
        manager,
        context_path,
        client=args.client,
        session_id=args.session_id or os.getenv("AFS_SESSION_ID", "").strip(),
        config_path=config_path,
        cwd=Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd(),
        query=args.query or "",
        task=args.task or "",
        model=args.model,
        workflow=args.workflow,
        tool_profile=args.tool_profile,
        pack_mode=args.pack_mode,
        token_budget=args.token_budget,
        include_content=args.include_content,
        semantic=bool(getattr(args, "semantic", False)),
        max_query_results=args.max_query_results,
        max_embedding_results=args.max_embedding_results,
        include_pack=not args.no_session_pack,
        skills_prompt=skills_prompt,
        include_skills=not args.no_skills_match,
        skills_top_k=args.skills_top_k,
        changed_paths=list(changed_paths_arg) if changed_paths_arg else None,
        verification_profile=str(getattr(args, "verification_profile", "") or "").strip(),
        write_artifacts=not args.no_write_artifacts,
    )

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"client: {payload['client']}")
    print(f"session_id: {payload['session_id']}")
    print(f"context_path: {payload['context_path']}")
    bootstrap_paths = (payload.get("bootstrap") or {}).get("artifact_paths") or {}
    if bootstrap_paths.get("markdown"):
        print(f"bootstrap: {bootstrap_paths['markdown']}")
    pack_paths = (payload.get("pack") or {}).get("artifact_paths") or {}
    if pack_paths.get("markdown"):
        print(f"pack: {pack_paths['markdown']}")
    skill_paths = (payload.get("skills") or {}).get("artifact_paths") or {}
    if skill_paths.get("json"):
        print(f"skills: {skill_paths['json']}")
    prompt_paths = (payload.get("prompt") or {}).get("artifact_paths") or {}
    if prompt_paths.get("text"):
        print(f"system_prompt: {prompt_paths['text']}")
    payload_paths = payload.get("artifact_paths") or {}
    if payload_paths.get("json"):
        print(f"payload: {payload_paths['json']}")
    cli_hints = payload.get("cli_hints") or {}
    if cli_hints.get("query_shortcut"):
        print(f"query_hint: {cli_hints['query_shortcut']}")
    if cli_hints.get("query_canonical"):
        print(f"canonical_query_hint: {cli_hints['query_canonical']}")
    if cli_hints.get("index_rebuild"):
        print(f"index_hint: {cli_hints['index_rebuild']}")
    if cli_hints.get("agent_jobs_inbox"):
        print(f"agent_jobs_inbox_hint: {cli_hints['agent_jobs_inbox']}")
    if cli_hints.get("work_summary"):
        print(f"work_hint: {cli_hints['work_summary']}")
    if cli_hints.get("work_approvals"):
        print(f"work_approvals_hint: {cli_hints['work_approvals']}")
    if cli_hints.get("work_communication"):
        print(f"work_communication_hint: {cli_hints['work_communication']}")
    if cli_hints.get("verify_plan"):
        print(f"verify_plan_hint: {cli_hints['verify_plan']}")
    if cli_hints.get("verify_run"):
        print(f"verify_run_hint: {cli_hints['verify_run']}")
    return 0


def _load_optional_json_payload(raw_path: str | None) -> tuple[dict[str, Any], Path | None]:
    if not raw_path:
        return {}, None
    payload_path = Path(raw_path).expanduser().resolve()
    return json.loads(payload_path.read_text(encoding="utf-8")), payload_path


def _session_prompt_text(args: argparse.Namespace) -> str:
    prompt = str(getattr(args, "prompt", "") or "").strip()
    prompt_file = str(getattr(args, "prompt_file", "") or "").strip()
    if prompt_file:
        return Path(prompt_file).expanduser().resolve().read_text(encoding="utf-8")
    return prompt


def _emit_session_event(
    *,
    manager,
    context_path: Path,
    config_path: Path | None,
    event_name: str,
    client: str,
    session_id: str,
    cwd: Path,
    payload_file: Path | None,
    prompt: str = "",
    turn_id: str = "",
    task_id: str = "",
    task_title: str = "",
    summary: str = "",
    status: str = "",
    reason: str = "",
    exit_code: int | None = None,
    verification_status: str = "",
    verification_command: str = "",
    seed_payload: dict[str, Any] | None = None,
    update_activity: bool = True,
) -> dict[str, Any]:
    from ..grounding_hooks import run_grounding_hooks
    from ..history import log_session_event
    from ..session_harness import (
        build_session_activity_snapshot,
        record_client_session_activity,
    )

    payload = dict(seed_payload or {})
    payload["context_path"] = str(context_path)
    payload["client"] = client
    payload["session_id"] = session_id
    payload["config_path"] = str(config_path) if config_path else ""
    payload["cwd"] = str(cwd)
    if prompt:
        payload["prompt"] = prompt
    if turn_id:
        payload["turn_id"] = turn_id
    if task_id:
        payload["task_id"] = task_id
    if task_title:
        payload["task_title"] = task_title
    if summary:
        payload["summary"] = summary
    if status:
        payload["status"] = status
    if reason:
        payload["reason"] = reason
    if exit_code is not None:
        payload["exit_code"] = exit_code
    if verification_status:
        payload["verification_status"] = verification_status
    if verification_command:
        payload["verification_command"] = verification_command

    run_grounding_hooks(
        event=event_name,
        payload=payload,
        config=manager.config,
    )

    updated_payload = None
    if update_activity and client:
        updated_payload = record_client_session_activity(
            manager,
            context_path,
            client=client,
            event_name=event_name,
            event_payload=payload,
            payload_file=payload_file,
            session_id=session_id,
            config_path=config_path,
            cwd=cwd,
        )
    activity_snapshot = build_session_activity_snapshot(
        updated_payload,
        event_name=event_name,
    )
    if activity_snapshot:
        payload["workflow_snapshot"] = activity_snapshot

    metadata: dict[str, Any] = {
        "client": client,
        "turn_id": turn_id,
        "task_id": task_id,
        "task_title": task_title,
        "status": status,
        "reason": reason,
        "exit_code": exit_code,
        "summary": summary[:160] if summary else "",
        "prompt_preview": prompt[:180] if prompt else "",
    }
    try:
        from ..context_layout import LAYOUT_VERSION, detect_layout_version
        from ..models import ContextCategory
        from ..project_registry import ProjectRegistry
        from ..scopes import resolve_scope

        if detect_layout_version(context_path) == LAYOUT_VERSION and (
            cwd == context_path or cwd.is_relative_to(context_path)
        ):
            relative = cwd.relative_to(context_path)
            category_names = {category.value for category in ContextCategory}
            if relative == Path(".") or (
                len(relative.parts) >= 2
                and relative.parts[0] in category_names
                and relative.parts[1] == "common"
            ):
                scoped = resolve_scope(context_path, requester_path=cwd, common=True)
            elif (
                len(relative.parts) >= 3
                and relative.parts[0] in category_names
                and relative.parts[1] == "projects"
            ):
                project_id = relative.parts[2]
                record = next(
                    (
                        item
                        for item in ProjectRegistry(context_path).all_records()
                        if item.project_id == project_id
                    ),
                    None,
                )
                if record is None:
                    raise PermissionError(f"context project scope is not registered: {project_id}")
                metadata["scope_id"] = record.scope_id
                metadata["project_id"] = record.project_id
                metadata["scope_attribution"] = "registry"
                scoped = None
            else:
                raise PermissionError("context-internal path has no explicit data scope")
        else:
            scoped = resolve_scope(context_path, requester_path=cwd)
    except (OSError, PermissionError, ValueError):
        # Event logging must remain best-effort, but unattributed v2 events
        # must never be guessed into a project by later reflection jobs.
        metadata["scope_attribution"] = "unregistered"
    else:
        if scoped is not None:
            metadata["scope_id"] = scoped.scope_id
            metadata["scope_attribution"] = "registry" if scoped.project_id else "common"
            if scoped.project_id:
                metadata["project_id"] = scoped.project_id
    if activity_snapshot:
        metadata.update(
            {
                "workflow": activity_snapshot.get("workflow", ""),
                "tool_profile": activity_snapshot.get("tool_profile", ""),
                "pack_mode": activity_snapshot.get("pack_mode", ""),
                "workflow_steps": activity_snapshot.get("workflow_steps", []),
                "matched_skills": activity_snapshot.get("matched_skills", []),
                "outcome": activity_snapshot.get("outcome", ""),
                "completed_events": activity_snapshot.get("completed_events", 0),
                "failed_events": activity_snapshot.get("failed_events", 0),
                "verification_status": activity_snapshot.get("verification_status", ""),
                "verification_required": activity_snapshot.get("verification_required", False),
                "verification_record_count": activity_snapshot.get("verification_record_count", 0),
            }
        )
        if not metadata.get("prompt_preview"):
            metadata["prompt_preview"] = str(activity_snapshot.get("prompt_preview", "")).strip()
    metadata = {key: value for key, value in metadata.items() if value not in ("", None, [], {})}
    log_session_event(
        event_name,
        session_id=session_id or None,
        metadata=metadata,
        payload={
            key: value
            for key, value in payload.items()
            if key
            not in {
                "context_path",
                "config_path",
                "cwd",
            }
        },
        context_root=context_path,
    )
    payload_file_value = str(payload_file) if payload_file else ""
    if isinstance(updated_payload, dict):
        artifact_paths = updated_payload.get("artifact_paths")
        if isinstance(artifact_paths, dict) and artifact_paths.get("json"):
            payload_file_value = str(artifact_paths["json"])

    return {
        "event": event_name,
        "client": client,
        "session_id": session_id,
        "payload_file": payload_file_value,
        "payload": payload,
        "updated_payload": updated_payload,
    }


def session_hook_command(args: argparse.Namespace) -> int:
    """Run session lifecycle hooks with a harness-prepared payload."""

    manager, context_path, config_path = _load_manager_context_and_config_path(args)
    payload, payload_path = _load_optional_json_payload(args.payload_file)
    client = (
        args.client or str(payload.get("client") or os.getenv("AFS_SESSION_CLIENT", "")).strip()
    )
    session_id = (
        args.session_id or str(payload.get("session_id") or os.getenv("AFS_SESSION_ID", "")).strip()
    )
    cwd = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd()

    try:
        result = _emit_session_event(
            manager=manager,
            context_path=context_path,
            config_path=config_path,
            event_name=args.event,
            client=client,
            session_id=session_id,
            cwd=cwd,
            payload_file=payload_path,
            reason=args.reason or "",
            exit_code=args.exit_code,
            seed_payload=payload,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary for extension hooks
        print(str(exc), file=sys.stderr)
        return 1

    updated_payload = result.get("updated_payload") or {}
    activity = updated_payload.get("activity") if isinstance(updated_payload, dict) else {}
    verification = activity.get("verification") if isinstance(activity, dict) else {}
    verification = verification if isinstance(verification, dict) else {}
    verification_mode = (
        str(
            getattr(args, "verification_mode", None)
            or os.getenv("AFS_SESSION_VERIFICATION_MODE", "warn")
        )
        .strip()
        .lower()
    )
    if verification_mode not in {"off", "warn", "error"}:
        verification_mode = "warn"
    verification = dict(verification)
    if verification_mode != "off":
        verification["mode"] = verification_mode

    gate_warning = (
        args.event == "session_end"
        and verification_mode != "off"
        and bool(verification.get("required"))
        and str(verification.get("status", "")).strip()
        in {"missing", "failed", "blocked", "skipped"}
    )
    gate_error = (
        args.event == "session_end"
        and verification_mode == "error"
        and bool(verification.get("required"))
        and str(verification.get("status", "")).strip() in {"missing", "failed", "blocked"}
    )

    if gate_warning:
        message = str(verification.get("message", "")).strip() or "Verification gate warning."
        print(f"verification gate: {message}", file=sys.stderr)

    if args.json:
        response_status = "ok"
        if gate_warning:
            response_status = "warning"
        if gate_error:
            response_status = "error"
        print(
            json.dumps(
                {
                    "event": result["event"],
                    "client": result["client"],
                    "session_id": result["session_id"],
                    "payload_file": result["payload_file"],
                    "status": response_status,
                    "verification": verification,
                    "verification_mode": verification_mode,
                },
                indent=2,
            )
        )
        return 2 if gate_error else 0

    print(f"{result['event']}: client={result['client']} session={result['session_id']}")
    return 2 if gate_error else 0


def session_event_command(args: argparse.Namespace) -> int:
    """Record prompt/turn/task lifecycle events for a client harness."""
    manager, context_path, config_path = _load_manager_context_and_config_path(args)
    payload, payload_path = _load_optional_json_payload(args.payload_file)
    client = (
        args.client or str(payload.get("client") or os.getenv("AFS_SESSION_CLIENT", "")).strip()
    )
    session_id = (
        args.session_id or str(payload.get("session_id") or os.getenv("AFS_SESSION_ID", "")).strip()
    )
    cwd = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd()
    prompt = _session_prompt_text(args)
    turn_id = str(args.turn_id or payload.get("turn_id") or "").strip()
    task_id = str(args.task_id or "").strip()
    task_title = str(args.task_title or "").strip()
    summary = str(args.summary or "").strip()
    status = str(args.status or "").strip()
    reason = str(args.reason or "").strip()
    verification_status = str(getattr(args, "verification_status", "") or "").strip()
    verification_command = str(getattr(args, "verification_command", "") or "").strip()

    try:
        result = _emit_session_event(
            manager=manager,
            context_path=context_path,
            config_path=config_path,
            event_name=args.event,
            client=client,
            session_id=session_id,
            cwd=cwd,
            payload_file=payload_path,
            prompt=prompt,
            turn_id=turn_id,
            task_id=task_id,
            task_title=task_title,
            summary=summary,
            status=status,
            reason=reason,
            exit_code=args.exit_code,
            verification_status=verification_status,
            verification_command=verification_command,
            seed_payload=payload,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary for extension hooks
        print(str(exc), file=sys.stderr)
        return 1

    if args.json:
        updated_payload = result.get("updated_payload") or {}
        value = updated_payload.get("activity") if isinstance(updated_payload, dict) else {}
        activity = value if isinstance(value, dict) else {}
        print(
            json.dumps(
                {
                    "event": result["event"],
                    "client": result["client"],
                    "session_id": result["session_id"],
                    "payload_file": result["payload_file"],
                    "last_event": activity.get("last_event", {}),
                    "active_tasks": activity.get("active_tasks", []),
                    "verification": activity.get("verification", {}),
                    "status": "ok",
                },
                indent=2,
            )
        )
        return 0

    print(f"{result['event']}: client={result['client']} session={result['session_id']}")
    return 0


def session_handoff_command(args: argparse.Namespace) -> int:
    """Create a handoff packet."""
    store = _session_handoff_store(args)

    accomplished = [s.strip() for s in (args.accomplished or "").split(";") if s.strip()]
    blocked = [s.strip() for s in (args.blocked or "").split(";") if s.strip()]
    next_steps = [s.strip() for s in (getattr(args, "next", None) or "").split(";") if s.strip()]

    packet = store.create(
        agent_name=getattr(args, "agent_name", None) or "cli",
        accomplished=accomplished,
        blocked=blocked,
        next_steps=next_steps,
    )

    if getattr(args, "json", False):
        print(json.dumps(packet.to_dict(), indent=2))
    else:
        print(f"handoff created: {packet.session_id}")
    return 0


def session_handoff_list_command(args: argparse.Namespace) -> int:
    """List handoff packets."""
    store = _session_handoff_store(args)
    packets = store.list(limit=args.limit)

    if getattr(args, "json", False):
        print(json.dumps([p.to_dict() for p in packets], indent=2))
        return 0

    for p in packets:
        print(f"{p.timestamp[:19]}  {p.session_id}  {p.agent_name}")
    return 0


def session_handoff_read_command(args: argparse.Namespace) -> int:
    """Read a handoff packet."""
    store = _session_handoff_store(args)
    packet = store.read(session_id=getattr(args, "session_id", None))

    if packet is None:
        print("no handoff packet found")
        return 1

    if getattr(args, "json", False):
        print(json.dumps(packet.to_dict(), indent=2))
    else:
        print(f"session_id: {packet.session_id}")
        print(f"agent: {packet.agent_name}")
        print(f"timestamp: {packet.timestamp}")
        if packet.accomplished:
            print("accomplished:")
            for item in packet.accomplished:
                print(f"  - {item}")
        if packet.blocked:
            print("blocked:")
            for item in packet.blocked:
                print(f"  - {item}")
        if packet.next_steps:
            print("next_steps:")
            for item in packet.next_steps:
                print(f"  - {item}")
    return 0


def _session_handoff_store(args: argparse.Namespace):
    """Resolve the compatibility handoff command to its authorized scope."""
    from ..context_layout import LAYOUT_VERSION, detect_layout_version
    from ..handoff import HandoffStore
    from ..project_registry import ProjectRegistry

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    project_path, context_path, _context_root, _context_dir = resolve_context_paths(
        args,
        manager,
    )
    scope_id = None
    if detect_layout_version(context_path) == LAYOUT_VERSION:
        record = ProjectRegistry(context_path).resolve(project_path)
        if record is None:
            raise PermissionError(f"project is not registered in central context: {project_path}")
        scope_id = record.scope_id
    return HandoffStore(
        context_path,
        config=manager.config,
        scope_id=scope_id,
    )


def session_replay_command(args: argparse.Namespace) -> int:
    """Replay session timeline."""
    from ..event_log import build_session_timeline

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    timeline = build_session_timeline(
        context_path,
        session_id=args.session_id,
        since=args.since,
        limit=args.limit,
        config=manager.config,
    )
    if args.json:
        print(json.dumps(timeline, indent=2))
        return 0
    if not timeline["timeline"]:
        print("(no events)")
        return 0
    for event in timeline["timeline"]:
        ts = event["timestamp"][:19] if event["timestamp"] else "?"
        print(f"  {ts} [{event['type']}] {event['summary']}")
    return 0


def session_replay_list_command(args: argparse.Namespace) -> int:
    """List available sessions."""
    from ..event_log import list_sessions

    config_path = (
        Path(args.config).expanduser().resolve() if getattr(args, "config", None) else None
    )
    manager = load_manager(config_path)
    context_path = _resolve_command_context(args)
    sessions = list_sessions(context_path, limit=args.limit, config=manager.config)
    if args.json:
        print(json.dumps(sessions, indent=2))
        return 0
    if not sessions:
        print("(no sessions)")
        return 0
    for session in sessions:
        print(
            f"  {session['session_id']}: {session['event_count']} events ({', '.join(session['event_types'][:3])})"
        )
    return 0


def agents_run_command(args: argparse.Namespace) -> int:
    """Run a built-in agent."""
    from ..agents import get_agent

    agent = get_agent(args.name)
    if not agent:
        print(f"unknown agent: {args.name}")
        return 1
    agent_args = list(args.agent_args or [])
    if agent_args and agent_args[0] == "--":
        agent_args = agent_args[1:]
    return agent.entrypoint(agent_args)


def agents_capabilities_command(args: argparse.Namespace) -> int:
    """List agent capabilities."""
    from ..agents import list_agents

    agents = list_agents()
    results = []
    for spec in agents:
        entry: dict[str, Any] = {"name": spec.name, "description": spec.description}
        if spec.capabilities:
            entry["capabilities"] = {
                "tools": spec.capabilities.tools,
                "topics": spec.capabilities.topics,
                "mount_types": spec.capabilities.mount_types,
                "description": spec.capabilities.description,
            }
        else:
            entry["capabilities"] = None
        if args.agent and spec.name != args.agent:
            continue
        results.append(entry)

    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    for entry in results:
        caps = entry["capabilities"]
        if caps:
            print(f"{entry['name']}:")
            print(f"  tools: {', '.join(caps['tools']) or '(none)'}")
            print(f"  topics: {', '.join(caps['topics']) or '(none)'}")
            print(f"  mounts: {', '.join(caps['mount_types']) or '(none)'}")
        else:
            print(f"{entry['name']}: (no capabilities declared)")
    return 0


def orchestrator_list_command(args: argparse.Namespace) -> int:
    """List orchestrator agents."""
    from ..orchestration import Orchestrator

    orchestrator = Orchestrator()
    for agent in orchestrator.list_agents():
        tags = ",".join(agent.tags) if agent.tags else "-"
        print(f"{agent.name}\t{agent.role}\t{agent.backend}\t{tags}")
    return 0


def orchestrator_plan_command(args: argparse.Namespace) -> int:
    """Plan task execution."""
    from ..orchestration import Orchestrator, TaskRequest

    orchestrator = Orchestrator()
    request = TaskRequest(summary=args.summary, tags=args.tag or [], role=args.role)
    plan = orchestrator.plan(request)
    if plan.notes:
        for note in plan.notes:
            print(f"note: {note}")
    for agent in plan.agents:
        tags = ",".join(agent.tags) if agent.tags else "-"
        print(f"{agent.name}\t{agent.role}\t{agent.backend}\t{tags}")
    return 0


def studio_build_command(args: argparse.Namespace) -> int:
    """Build AFS studio."""
    try:
        root = resolve_studio_root()
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    build_dir = studio_build_dir(root, args.build_dir)
    status = studio_build(root, build_dir, args.build_type, args.config)
    if status == 0:
        print(f"build_dir: {build_dir}")
    return status


def studio_run_command(args: argparse.Namespace) -> int:
    """Run AFS studio."""
    try:
        root = resolve_studio_root()
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    build_dir = studio_build_dir(root, args.build_dir)
    binary = studio_binary_path(build_dir, args.config)
    if not binary.exists() and args.build:
        status = studio_build(root, build_dir, args.build_type, args.config)
        if status != 0:
            return status
        binary = studio_binary_path(build_dir, args.config)
    if not binary.exists():
        print(f"binary not found: {binary}")
        return 1
    cmd = [str(binary)]
    if args.args:
        cmd.extend(args.args)
    return run_command(cmd)


def studio_install_command(args: argparse.Namespace) -> int:
    """Install AFS studio."""
    try:
        root = resolve_studio_root()
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    build_dir = studio_build_dir(root, args.build_dir)
    if not build_dir.exists():
        print(f"build dir missing: {build_dir}")
        return 1
    prefix = Path(args.prefix).expanduser().resolve() if args.prefix else Path.home() / ".local"
    cmd = ["cmake", "--install", str(build_dir), "--prefix", str(prefix)]
    if args.config:
        cmd.extend(["--config", args.config])
    status = run_command(cmd)
    if status == 0:
        print(f"installed: {prefix / 'bin' / studio_binary_name()}")
    return status


def studio_path_command(args: argparse.Namespace) -> int:
    """Show studio binary path."""
    try:
        root = resolve_studio_root()
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    build_dir = studio_build_dir(root, args.build_dir)
    binary = studio_binary_path(build_dir, args.config)
    print(binary)
    return 0


def studio_alias_command(args: argparse.Namespace) -> int:
    """Print shell aliases for studio."""
    try:
        studio_root = resolve_studio_root()
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    afs_root = (
        Path(os.getenv("AFS_ROOT") or Path(__file__).resolve().parents[2]).expanduser().resolve()
    )
    print(f'export AFS_ROOT="{afs_root}"')
    if studio_root.resolve() != (afs_root / "apps" / "studio").resolve():
        print(f'export AFS_STUDIO_ROOT="{studio_root}"')
    print('alias afs-studio="$AFS_ROOT/scripts/afs-studio"')
    print('alias afs-studio-build="$AFS_ROOT/scripts/afs-studio-build"')
    return 0


def _count_mount_files(mount_dir: Path) -> int:
    """Count files in a mount directory, including symlinked directories."""
    from ..context_index import count_mount_files

    return count_mount_files(mount_dir)


def _human_size(size_bytes: float) -> str:
    """Format bytes as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size_bytes) < 1024:
            return f"{size_bytes:.1f} {unit}" if unit != "B" else f"{size_bytes} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def status_command(args: argparse.Namespace) -> int:
    """Show AFS status."""
    from ..core import find_root, resolve_context_root
    from ..health.afs_status import _maintenance_health
    from ..manager import AFSManager
    from ..models import MountType
    from ..scopes import resolve_scope, visible_mount_roots, visible_scope_prefixes
    from ..session_bootstrap import build_agent_discovery_path

    start_dir = Path(args.start_dir).expanduser().resolve() if args.start_dir else None
    root = find_root(start_dir)
    config, _resolved_config_path = load_runtime_config_model(
        merge_user=True,
        start_dir=start_dir or Path.cwd(),
    )
    context_root = resolve_context_root(config, root)
    manager = AFSManager(config=config)
    try:
        scoped = resolve_scope(
            context_root,
            requester_path=start_dir or Path.cwd().resolve(),
        )
    except PermissionError:
        if start_dir is not None:
            raise
        scoped = resolve_scope(context_root, common=True)

    mount_health = manager.context_health(context_root)
    maintenance = _maintenance_health(config, context_root)

    missing = list(mount_health["missing_dirs"])

    # Gather mount counts
    mount_counts: dict[str, int] = {}
    total_files = 0
    for mount_type in MountType:
        mount_dir = manager.resolve_mount_root(context_root, mount_type)
        count = sum(
            _count_mount_files(visible_root)
            for visible_root in visible_mount_roots(
                mount_dir,
                mount_type=mount_type,
                scoped=scoped,
            )
            if visible_root.exists()
        )
        if count > 0:
            mount_counts[mount_type.value] = count
            total_files += count

    # Gather index stats
    index_stats: dict[str, Any] = {"available": False}
    db_path = (
        manager.resolve_mount_root(context_root, MountType.GLOBAL)
        / config.context_index.db_filename
    )
    if config.context_index.enabled and db_path.exists():
        try:
            from ..context_index import ContextSQLiteIndex

            index = ContextSQLiteIndex(manager, context_root)
            prefixes = visible_scope_prefixes(scoped) if scoped.layout_version == 2 else None
            total_entries = (
                index.count_entries_scoped(scoped)
                if scoped.layout_version == 2
                else index.count_entries(relative_prefixes=prefixes)
            )
            has_entries = total_entries > 0
            index_stats = {
                "available": True,
                "db_path": str(db_path),
                "db_size": db_path.stat().st_size,
                "has_entries": has_entries,
                "stale": (
                    bool(
                        index.diff(
                            mount_types=index.health_mount_types(),
                            relative_prefixes=prefixes,
                            scoped=(scoped if scoped.layout_version == 2 else None),
                        )["total_changes"]
                    )
                    if has_entries
                    else False
                ),
            }
            index_stats["total_entries"] = total_entries
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            logging.getLogger(__name__).debug("Context index status unavailable", exc_info=True)

    # Active profile
    active_profile = config.profiles.active_profile

    if args.json:
        payload: dict[str, Any] = {
            "context_root": str(context_root),
            "linked_root": str(root) if root else None,
            "missing_dirs": missing,
            "valid": not missing,
            "active_profile": active_profile,
            "scope_id": scoped.scope_id,
            "project_id": scoped.project_id,
            "mount_counts": mount_counts,
            "total_files": total_files,
            "mount_health": mount_health,
            "index": index_stats,
            "maintenance": maintenance,
            "discovery_path": build_agent_discovery_path(context_root),
        }
        print(json.dumps(payload, indent=2))
        return 0

    # Pretty-print
    print(f"  context_root: {context_root}")
    print(f"  linked_root:  {root if root else '(none)'}")
    print(f"  profile:      {active_profile}")
    print(f"  valid:        {'yes' if not missing else 'no — missing: ' + ', '.join(missing)}")
    print()

    # Mount summary
    if mount_counts:
        print("  mounts:")
        for mount_name, count in sorted(mount_counts.items()):
            print(f"    {mount_name:12s}  {count:>5} files")
        print(f"    {'total':12s}  {total_files:>5} files")
    else:
        print("  mounts: (empty)")
    print()

    mount_issues = []
    if mount_health["broken_mounts"]:
        mount_issues.append(f"broken={len(mount_health['broken_mounts'])}")
    if mount_health["duplicate_mount_sources"]:
        mount_issues.append(f"duplicates={len(mount_health['duplicate_mount_sources'])}")
    profile_info = mount_health["profile"]
    if profile_info["missing_mounts"]:
        mount_issues.append(f"profile_missing={len(profile_info['missing_mounts'])}")
    if profile_info["missing_sources"]:
        mount_issues.append(f"profile_sources_missing={len(profile_info['missing_sources'])}")
    if profile_info["mismatched_mounts"]:
        mount_issues.append(f"profile_mismatched={len(profile_info['mismatched_mounts'])}")
    if mount_issues:
        print("  mount_health: " + ", ".join(mount_issues))
        if mount_health["suggested_actions"]:
            print("  actions:     " + "; ".join(mount_health["suggested_actions"]))
        print()

    # Index summary
    if index_stats.get("available"):
        stale_label = "stale" if index_stats.get("stale") else "fresh"
        db_size = _human_size(index_stats.get("db_size", 0))
        entries = index_stats.get("total_entries", "?")
        print(f"  index: {entries} entries, {db_size}, {stale_label}")
    elif config.context_index.enabled:
        print("  index: enabled but not yet built")
    else:
        print("  index: disabled")

    # Running agents
    supervisor_audit = maintenance.get("supervisor", {})
    counts = supervisor_audit.get("counts", {})
    print()
    print(
        "  agents: "
        f"running={counts.get('running', 0)} "
        f"failed={counts.get('recent_failed', counts.get('failed', 0))} "
        f"historical_failed={counts.get('historical_failed', 0)} "
        f"stopped={counts.get('stopped', 0)} "
        f"manual_stop={counts.get('manual_stop', 0)}"
    )
    if supervisor_audit.get("active_issues"):
        print("  agent_issues: " + ", ".join(supervisor_audit["active_issues"]))
    historical_failures = supervisor_audit.get("historical_failures", [])
    if historical_failures:
        print(
            f"  agent_history: {len(historical_failures)} old failed record(s) "
            "(afs agents ps --all)"
        )

    warm = maintenance["reports"]["context_warm"]
    watch = maintenance["reports"]["context_watch"]
    agent_supervisor = maintenance["reports"]["agent_supervisor"]
    history_memory = maintenance["reports"]["history_memory"]
    print()
    print(
        "  maintenance: "
        f"context_warm={warm['status'] or 'unknown'} "
        f"context_watch={watch['status'] or 'unknown'} "
        f"agent_supervisor={agent_supervisor['status'] or 'unknown'} "
        f"history_memory={history_memory['status'] or 'unknown'} "
        f"degraded_contexts={maintenance['degraded_contexts']} "
        f"remapped_mounts={maintenance['remapped_mounts']}"
    )
    brief = maintenance["reports"]["gemini_workspace_brief"]
    if brief["available"]:
        print(
            "  gemini_brief: "
            f"{brief['status'] or 'unknown'} "
            f"age={brief['age_seconds'] if brief['age_seconds'] is not None else 'n/a'}s"
        )

    # Contextual hints based on state
    hints: list[str] = []
    if missing:
        hints.append("afs init --link-context  # fix missing mount dirs")
    if not mount_counts:
        hints.append("afs context discover --path .  # index this project")
    if not index_stats.get("available"):
        hints.append("afs index rebuild --path .  # build context index")
    elif index_stats.get("stale"):
        hints.append("afs index rebuild --path .  # refresh stale index")
    if (
        counts.get("recent_failed", counts.get("failed", 0)) > 0
        or counts.get("circuit_open", 0) > 0
    ):
        hints.append("afs agents ps --all  # check failed agents")
    if hints:
        print()
        for hint in hints:
            print(_hint(hint))

    print()
    print(
        _hint("discovery: context.status -> context.query -> context.read/list -> routed CLI flows")
    )
    print(_hint("router: afs next --intent continue --path .  # exact next AFS action"))

    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    """Register core command parsers."""

    def add_context_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", help="Config path.")
        parser.add_argument("--path", help="Project path.")
        parser.add_argument("--context-root", help="Context root override.")
        parser.add_argument("--context-dir", help="Context directory name.")

    # init
    init_parser = subparsers.add_parser(
        "init",
        help="Initialize config and a v1 root, or preserve an existing v2 root.",
    )
    init_parser.add_argument("--context-root", help="Context root path.")
    init_parser.add_argument("--config", help="Path to write afs.toml.")
    init_parser.add_argument("--no-config", action="store_true", help="Do not write config.")
    init_parser.add_argument("--force", action="store_true", help="Overwrite config if it exists.")
    init_parser.add_argument("--workspace-path", help="Workspace path to register.")
    init_parser.add_argument("--workspace-name", help="Workspace label/description.")
    init_parser.add_argument(
        "--link-context", action="store_true", help="Symlink .context to context root."
    )
    init_parser.add_argument(
        "--profile",
        help="Optional profile preset (e.g. work-lite for fail-closed v2 defaults).",
    )
    init_parser.set_defaults(func=init_command)

    # plugins
    plugins_parser = subparsers.add_parser("plugins", help="List or load plugins.")
    plugins_parser.add_argument("--config", help="Config path for plugin discovery.")
    plugins_parser.add_argument("--load", action="store_true", help="Attempt to import plugins.")
    plugins_parser.add_argument("--check", action="store_true", help="Fail on manifest discovery or validation errors.")
    plugins_parser.add_argument("--manifest", help="Validate one extension.toml file or extension directory.")
    plugins_parser.add_argument(
        "--details", action="store_true", help="Show resolved plugin configuration."
    )
    plugins_parser.add_argument("--json", action="store_true", help="Output JSON.")
    plugins_parser.set_defaults(func=plugins_command)

    # status
    status_parser = subparsers.add_parser("status", help="Show AFS status.")
    status_parser.add_argument("--start-dir", help="Starting directory.")
    status_parser.add_argument("--json", action="store_true", help="Output JSON.")
    status_parser.set_defaults(func=status_command)

    # services
    services_parser = subparsers.add_parser("services", help="Service definitions.")
    services_sub = services_parser.add_subparsers(dest="services_command")

    services_list = services_sub.add_parser("list", help="List service definitions.")
    services_list.add_argument("--config", help="Config path.")
    services_list.set_defaults(func=services_list_command)

    services_render = services_sub.add_parser("render", help="Render service unit.")
    services_render.add_argument("--config", help="Config path.")
    services_render.add_argument("name", help="Service name.")
    services_render.set_defaults(func=services_render_command)

    services_install = services_sub.add_parser("install", help="Install a managed service unit.")
    services_install.add_argument("--config", help="Config path.")
    services_install.add_argument(
        "--enable", action="store_true", help="Enable/load the service after installing."
    )
    services_install.add_argument("name", help="Service name.")
    services_install.set_defaults(func=services_install_command)

    services_uninstall = services_sub.add_parser("uninstall", help="Remove a managed service unit.")
    services_uninstall.add_argument("--config", help="Config path.")
    services_uninstall.add_argument(
        "--keep-enabled",
        action="store_true",
        help="Skip disable/unload before removing the unit file.",
    )
    services_uninstall.add_argument("name", help="Service name.")
    services_uninstall.set_defaults(func=services_uninstall_command)

    services_enable = services_sub.add_parser("enable", help="Enable/load a managed service unit.")
    services_enable.add_argument("--config", help="Config path.")
    services_enable.add_argument("name", help="Service name.")
    services_enable.set_defaults(func=services_enable_command)

    services_disable = services_sub.add_parser(
        "disable", help="Disable/unload a managed service unit."
    )
    services_disable.add_argument("--config", help="Config path.")
    services_disable.add_argument("name", help="Service name.")
    services_disable.set_defaults(func=services_disable_command)

    services_start = services_sub.add_parser("start", help="Start a service.")
    services_start.add_argument("--config", help="Config path.")
    services_start.add_argument("name", help="Service name.")
    services_start.add_argument(
        "--foreground", "-f", action="store_true", help="Run in foreground."
    )
    services_start.set_defaults(func=services_start_command)

    services_stop = services_sub.add_parser("stop", help="Stop a service.")
    services_stop.add_argument("--config", help="Config path.")
    services_stop.add_argument("name", help="Service name.")
    services_stop.set_defaults(func=services_stop_command)

    services_status = services_sub.add_parser("status", help="Get service status.")
    services_status.add_argument("--config", help="Config path.")
    services_status.add_argument("--json", action="store_true", help="Output JSON.")
    services_status.add_argument(
        "--system", action="store_true", help="Inspect installed OS-level service state."
    )
    services_status.add_argument(
        "name", nargs="?", help="Service name (optional, shows all if omitted)."
    )
    services_status.set_defaults(func=services_status_command)

    services_restart = services_sub.add_parser("restart", help="Restart a service.")
    services_restart.add_argument("--config", help="Config path.")
    services_restart.add_argument("name", help="Service name.")
    services_restart.set_defaults(func=services_restart_command)

    services_logs = services_sub.add_parser("logs", help="Show captured service logs.")
    services_logs.add_argument("--config", help="Config path.")
    services_logs.add_argument("--json", action="store_true", help="Output JSON.")
    services_logs.add_argument(
        "--lines", type=int, default=50, help="Number of lines per log stream."
    )
    services_logs.add_argument("name", help="Service name.")
    services_logs.set_defaults(func=services_logs_command)

    # agents
    agents_parser = subparsers.add_parser("agents", help="Run built-in agents.")
    agents_sub = agents_parser.add_subparsers(dest="agents_command")

    agents_list = agents_sub.add_parser("list", help="List available agents.")
    agents_list.set_defaults(func=agents_list_command)

    agents_ps = agents_sub.add_parser("ps", help="List background agent processes.")
    agents_ps.add_argument("--config", help="Config path.")
    agents_ps.add_argument("--all", action="store_true", help="Include failed/stopped agent state.")
    agents_ps.add_argument("--json", action="store_true", help="Output JSON.")
    agents_ps.set_defaults(func=agents_ps_command)

    agents_watch = agents_sub.add_parser("watch", help="Show recent progress events for an agent.")
    add_context_args(agents_watch)
    agents_watch.add_argument("name", help="Agent name.")
    agents_watch.add_argument("--limit", type=int, default=20, help="Max events to show.")
    agents_watch.set_defaults(func=agents_watch_command)

    agents_monitor = agents_sub.add_parser("monitor", help="Stream background agent events.")
    add_context_args(agents_monitor)
    agents_monitor.add_argument("name", nargs="?", help="Optional agent name.")
    agents_monitor.add_argument(
        "--all", action="store_true", help="Monitor all matching agent events."
    )
    agents_monitor.add_argument("--session-id", help="Restrict to a specific AFS session id.")
    agents_monitor.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Stop after N seconds (0 = run until interrupted).",
    )
    agents_monitor.add_argument(
        "--poll-interval", type=float, default=0.25, help="Polling interval in seconds."
    )
    agents_monitor.add_argument("--json", action="store_true", help="Emit NDJSON event objects.")
    agents_monitor.set_defaults(func=agents_monitor_command)

    agents_wait = agents_sub.add_parser("wait", help="Wait for background agents to settle.")
    add_context_args(agents_wait)
    agents_wait.add_argument("name", nargs="?", help="Agent name.")
    agents_wait.add_argument(
        "--all", action="store_true", help="Wait for all currently running agents."
    )
    agents_wait.add_argument("--session-id", help="Restrict matches to a specific AFS session id.")
    agents_wait.add_argument(
        "--timeout", type=float, default=30.0, help="Maximum seconds to wait (default: 30)."
    )
    agents_wait.add_argument(
        "--poll-interval", type=float, default=0.25, help="Polling interval in seconds."
    )
    agents_wait.add_argument("--limit", type=int, default=50, help="Max events to scan per poll.")
    agents_wait.add_argument("--json", action="store_true", help="Output JSON.")
    agents_wait.set_defaults(func=agents_wait_command)

    agents_run = agents_sub.add_parser("run", help="Run a built-in agent.")
    agents_run.add_argument("name", help="Agent name.")
    agents_run.add_argument(
        "agent_args",
        nargs=argparse.REMAINDER,
        help="Arguments for the agent (prefix with -- to pass through).",
    )
    agents_run.set_defaults(func=agents_run_command)

    agents_caps = agents_sub.add_parser("capabilities", help="List agent capabilities.")
    agents_caps.add_argument("--agent", help="Filter by agent name.")
    agents_caps.add_argument("--json", action="store_true", help="Output JSON.")
    agents_caps.set_defaults(func=agents_capabilities_command)

    # tasks
    tasks_parser = subparsers.add_parser("tasks", help="Task queue operations.")
    tasks_sub = tasks_parser.add_subparsers(dest="tasks_command")
    tasks_ls = tasks_sub.add_parser("list", help="List tasks.")
    add_context_args(tasks_ls)
    tasks_ls.add_argument("--status", help="Filter by status.")
    tasks_ls.add_argument("--assigned-to", help="Filter by owner.")
    tasks_ls.add_argument("--due-by", type=date.fromisoformat, help="Open tasks due on or before YYYY-MM-DD.")
    tasks_ls.add_argument("--json", action="store_true", help="Output JSON.")
    tasks_ls.set_defaults(func=tasks_list_command)

    tasks_create = tasks_sub.add_parser(
        "create", aliases=("add",), help="Record a task in the current scope."
    )
    add_context_args(tasks_create)
    tasks_create.add_argument("title")
    tasks_create.add_argument("--created-by", default="")
    tasks_create.add_argument("--priority", type=int, choices=range(1, 11), default=5)
    tasks_create.add_argument("--due", type=date.fromisoformat, help="Due date (YYYY-MM-DD).")
    tasks_create.add_argument(
        "--blocks",
        action="append",
        default=[],
        metavar="TASK_ID",
        help="Task ID that blocks this task until done (repeatable).",
    )
    tasks_create.add_argument(
        "--parent",
        action="append",
        default=[],
        metavar="TASK_ID",
        help="Parent task ID (parent-child edge; repeatable).",
    )
    tasks_create.add_argument(
        "--related",
        action="append",
        default=[],
        metavar="TASK_ID",
        help="Related task ID (repeatable).",
    )
    tasks_create.add_argument(
        "--discovered-from",
        action="append",
        default=[],
        dest="discovered_from",
        metavar="TASK_ID",
        help="Originating task ID (discovered-from edge; repeatable).",
    )
    tasks_create.add_argument("--json", action="store_true", help="Output JSON.")
    tasks_create.set_defaults(func=tasks_create_command)

    tasks_ready = tasks_sub.add_parser(
        "ready", help="List pending, unblocked, unclaimed tasks."
    )
    add_context_args(tasks_ready)
    tasks_ready.add_argument("--json", action="store_true", help="Output JSON.")
    tasks_ready.set_defaults(func=tasks_ready_command)

    tasks_complete = tasks_sub.add_parser("complete", help="Complete a task in the current scope.")
    add_context_args(tasks_complete)
    tasks_complete.add_argument("task_id")
    tasks_complete.add_argument("--json", action="store_true", help="Output JSON.")
    tasks_complete.set_defaults(func=tasks_complete_command)

    tasks_claim = tasks_sub.add_parser(
        "claim", help="Claim a pending task (atomic SQLite gate + items queue)."
    )
    add_context_args(tasks_claim)
    tasks_claim.add_argument("task_id")
    tasks_claim.add_argument("--agent", required=True)
    tasks_claim.add_argument("--lease-seconds", type=int, default=3600)
    tasks_claim.add_argument("--json", action="store_true", help="Output JSON.")
    tasks_claim.set_defaults(func=tasks_claim_command)

    # memory
    memory_parser = subparsers.add_parser("memory", help="Durable memory maintenance.")
    memory_sub = memory_parser.add_subparsers(dest="memory_command")
    memory_consolidate = memory_sub.add_parser(
        "consolidate",
        help="Consolidate recent history into durable memory entries.",
    )
    add_context_args(memory_consolidate)
    memory_consolidate.add_argument(
        "--max-events",
        type=int,
        help="Maximum history events to consolidate.",
    )
    memory_consolidate.add_argument(
        "--max-events-per-entry",
        type=int,
        help="Maximum history events per memory entry.",
    )
    memory_consolidate.add_argument(
        "--event-type",
        action="append",
        dest="event_types",
        help="Limit consolidation to specific history event types.",
    )
    memory_consolidate.add_argument(
        "--no-markdown",
        action="store_true",
        help="Skip writing markdown summaries.",
    )
    memory_consolidate.add_argument("--json", action="store_true", help="Output JSON.")
    memory_consolidate.set_defaults(func=memory_consolidate_command)

    memory_status_p = memory_sub.add_parser("status", help="Show memory pipeline status.")
    add_context_args(memory_status_p)
    memory_status_p.add_argument("--json", action="store_true", help="Output JSON.")
    memory_status_p.set_defaults(func=memory_status_command)

    record = memory_sub.add_parser("record", help="Append an evidence-backed project decision.")
    add_context_args(record)
    record.add_argument("subject")
    record.add_argument("--text", required=True)
    record.add_argument("--evidence", action="append", required=True)
    record.add_argument("--verified", action="store_true", help="Attest that the evidence was checked.")
    record.add_argument("--supersedes", action="append", default=[])
    record.set_defaults(func=memory_project_command)
    coordination = memory_sub.add_parser("coordination", help="Summarize project message metadata.")
    add_context_args(coordination)
    coordination.add_argument("--write", action="store_true", help="Refresh the project snapshot.")
    coordination.set_defaults(func=memory_project_command)

    memory_search_p = memory_sub.add_parser("search", help="Search memory entries.")
    add_context_args(memory_search_p)
    memory_search_p.add_argument("query", help="Search query.")
    memory_search_p.add_argument("--limit", type=int, default=10, help="Max results.")
    memory_search_p.add_argument("--json", action="store_true", help="Output JSON.")
    memory_search_p.set_defaults(func=memory_search_command)

    # session
    session_parser = subparsers.add_parser(
        "session",
        help="Session bootstrap and handoff helpers.",
    )
    session_sub = session_parser.add_subparsers(dest="session_command")
    session_quota = session_sub.add_parser("quota", help="Inspect local AFS provider guardrail usage.")
    session_quota.add_argument("--json", action="store_true", help="Output JSON.")
    session_quota.set_defaults(func=session_quota_command)
    session_bootstrap = session_sub.add_parser(
        "bootstrap",
        help="Build a startup packet from context health, scratchpad, tasks, messages, and memory.",
    )
    add_context_args(session_bootstrap)
    session_bootstrap.add_argument(
        "--short", action="store_true", help="Read a compact brief without scans or artifact writes."
    )
    session_bootstrap.add_argument(
        "--native-skills", action="store_true", help="List skill roots without matching skill bodies."
    )
    session_bootstrap.add_argument(
        "--token-budget", type=int, default=0, help="Approximate full packet token budget (0: unlimited)."
    )
    session_bootstrap.add_argument(
        "--task-limit",
        type=int,
        default=10,
        help="Maximum queued tasks to include.",
    )
    session_bootstrap.add_argument(
        "--message-limit",
        type=int,
        default=10,
        help="Maximum hivemind messages to include.",
    )
    session_bootstrap.add_argument(
        "--agent-name",
        help=(
            "Agent whose messages and handoffs to show (default: $AFS_AGENT_NAME, else cli). "
            "A bare name such as 'reviewer' also receives mail sent to 'reviewer-<id>'."
        ),
    )
    session_bootstrap.add_argument(
        "--skills-prompt",
        default="",
        help="Optional task prompt used to match and include bounded skill bodies.",
    )
    session_bootstrap.add_argument(
        "--skills-top-k",
        type=int,
        default=5,
        help="Maximum skill matches to retain, capped at 10 (default: 5).",
    )
    session_bootstrap.add_argument(
        "--no-write-artifacts",
        action="store_true",
        help="Do not update the scoped session bootstrap artifacts.",
    )
    session_bootstrap.add_argument(
        "--engage",
        action="store_true",
        help="Predict-before-reveal: guess the top queued item before the packet "
        "is shown; the prediction is logged to the calibration trail.",
    )
    session_bootstrap.add_argument("--json", action="store_true", help="Output JSON.")
    session_bootstrap.set_defaults(func=session_bootstrap_command)

    session_context = session_sub.add_parser(
        "context",
        help="Render provider-neutral session grounding for OpenCode and other harnesses.",
    )
    add_context_args(session_context)
    session_context.add_argument(
        "--event",
        choices=["SessionStart", "UserPromptSubmit"],
        default="SessionStart",
        help="Grounding event to render (default: SessionStart).",
    )
    session_context.add_argument(
        "--prompt",
        default="",
        help="Prompt text used by UserPromptSubmit communication checks.",
    )
    session_context.add_argument(
        "--skills-prompt",
        default=None,
        help="Optional task prompt used to select a bounded skill excerpt.",
    )
    session_context.add_argument(
        "--no-skills",
        action="store_true",
        help="Skip skill discovery for faster startup.",
    )
    session_context.add_argument("--json", action="store_true", help="Output JSON.")
    session_context.set_defaults(func=session_context_command)

    session_pack = session_sub.add_parser(
        "pack",
        help="Build a token-budgeted context pack for Gemini, Claude, Codex, or generic clients.",
    )
    add_context_args(session_pack)
    session_pack.add_argument("query", nargs="?", help="Optional retrieval query.")
    session_pack.add_argument(
        "--task",
        help="Explicit task statement to place at the end of the rendered pack.",
    )
    session_pack.add_argument(
        "--model",
        default="generic",
        choices=["generic", "gemini", "claude", "codex"],
        help="Target model profile (default: generic).",
    )
    session_pack.add_argument(
        "--workflow",
        default="general",
        choices=[
            "general",
            "scan_fast",
            "edit_fast",
            "review_deep",
            "root_cause_deep",
        ],
        help="Execution workflow profile to encode into the pack.",
    )
    session_pack.add_argument(
        "--tool-profile",
        default="default",
        choices=[
            "default",
            "context_readonly",
            "context_repair",
            "edit_and_verify",
            "handoff_only",
        ],
        help="Preferred AFS surface mix to encode into the pack.",
    )
    session_pack.add_argument(
        "--pack-mode",
        default="focused",
        choices=["focused", "retrieval", "full_slice"],
        help="Context shaping mode: focused, retrieval, or full_slice.",
    )
    session_pack.add_argument(
        "--token-budget",
        type=int,
        help="Approximate token budget (defaults depend on model).",
    )
    session_pack.add_argument(
        "--include-content",
        action="store_true",
        help="Include indexed file content instead of excerpts when available.",
    )
    session_pack.add_argument(
        "--semantic",
        action="store_true",
        help="Explicitly permit remote query embeddings for semantic retrieval.",
    )
    session_pack.add_argument(
        "--max-query-results",
        type=int,
        default=6,
        help="Maximum indexed hits to include.",
    )
    session_pack.add_argument(
        "--max-embedding-results",
        type=int,
        default=4,
        help="Maximum embedding hits to include.",
    )
    session_pack.add_argument(
        "--no-write-artifacts",
        action="store_true",
        help="Do not update the scoped session pack artifacts.",
    )
    session_pack.add_argument("--json", action="store_true", help="Output JSON.")
    session_pack.set_defaults(func=session_pack_command)

    session_prepare = session_sub.add_parser(
        "prepare-client",
        help="Build session bootstrap/pack/skill artifacts for a client harness.",
    )
    add_context_args(session_prepare)
    session_prepare.add_argument(
        "--client", required=True, help="Client label (for example: codex, claude, gemini)."
    )
    session_prepare.add_argument(
        "--session-id", help="Session ID override (defaults to AFS_SESSION_ID)."
    )
    session_prepare.add_argument("--cwd", help="Working directory to encode into the payload.")
    session_prepare.add_argument(
        "--query", default="", help="Optional retrieval query for the session pack."
    )
    session_prepare.add_argument("--task", help="Optional task statement for the session pack.")
    session_prepare.add_argument(
        "--model",
        default="generic",
        choices=["generic", "gemini", "claude", "codex"],
        help="Target model profile for the generated context pack.",
    )
    session_prepare.add_argument(
        "--workflow",
        default="general",
        choices=[
            "general",
            "scan_fast",
            "edit_fast",
            "review_deep",
            "root_cause_deep",
        ],
        help="Execution workflow profile to encode into the pack.",
    )
    session_prepare.add_argument(
        "--tool-profile",
        default="default",
        choices=[
            "default",
            "context_readonly",
            "context_repair",
            "edit_and_verify",
            "handoff_only",
        ],
        help="Preferred AFS surface mix to encode into the pack.",
    )
    session_prepare.add_argument(
        "--pack-mode",
        default="focused",
        choices=["focused", "retrieval", "full_slice"],
        help="Context shaping mode: focused, retrieval, or full_slice.",
    )
    session_prepare.add_argument("--token-budget", type=int, help="Approximate token budget.")
    session_prepare.add_argument(
        "--include-content",
        action="store_true",
        help="Include indexed file content instead of excerpts when available.",
    )
    session_prepare.add_argument(
        "--semantic",
        action="store_true",
        help="Explicitly permit remote query embeddings for the session pack.",
    )
    session_prepare.add_argument(
        "--max-query-results",
        type=int,
        default=6,
        help="Maximum indexed hits to include in the session pack.",
    )
    session_prepare.add_argument(
        "--max-embedding-results",
        type=int,
        default=4,
        help="Maximum embedding hits to include in the session pack.",
    )
    session_prepare.add_argument(
        "--skills-prompt",
        help="Prompt to score against discovered skills (defaults to --task, then --query).",
    )
    session_prepare.add_argument(
        "--skills-top-k",
        type=int,
        default=10,
        help="Maximum skill matches to retain, capped at 10.",
    )
    session_prepare.add_argument(
        "--changed-path",
        action="append",
        default=[],
        help="Explicit changed path relative to repo root. Repeat to override git auto-detection.",
    )
    session_prepare.add_argument(
        "--verification-profile",
        help="Verification profile name from afs.toml.",
    )
    session_prepare.add_argument(
        "--no-session-pack",
        action="store_true",
        help="Skip session-pack generation for this prepared payload.",
    )
    session_prepare.add_argument(
        "--no-skills-match",
        action="store_true",
        help="Skip skill-match generation for this prepared payload.",
    )
    session_prepare.add_argument(
        "--no-write-artifacts",
        action="store_true",
        help="Do not update scoped client session or skill artifacts.",
    )
    session_prepare.add_argument("--json", action="store_true", help="Output JSON.")
    session_prepare.set_defaults(func=session_prepare_client_command)

    session_hook = session_sub.add_parser(
        "hook",
        help="Run session lifecycle hooks for client wrappers and harnesses.",
    )
    add_context_args(session_hook)
    session_hook.add_argument(
        "event",
        choices=["session_start", "session_end"],
        help="Hook event name.",
    )
    session_hook.add_argument("--client", help="Client label override.")
    session_hook.add_argument("--session-id", help="Session ID override.")
    session_hook.add_argument("--cwd", help="Working directory override.")
    session_hook.add_argument(
        "--payload-file",
        help="JSON payload file produced by `afs session prepare-client`.",
    )
    session_hook.add_argument("--exit-code", type=int, help="Client exit code for session_end.")
    session_hook.add_argument("--reason", help="Optional end-of-session reason.")
    session_hook.add_argument(
        "--verification-mode",
        choices=["off", "warn", "error"],
        help="Session-end verification gate mode. Defaults to AFS_SESSION_VERIFICATION_MODE or warn.",
    )
    session_hook.add_argument("--json", action="store_true", help="Output JSON.")
    session_hook.set_defaults(func=session_hook_command)

    session_event = session_sub.add_parser(
        "event",
        help="Record prompt, turn, or task lifecycle activity for a client session.",
    )
    add_context_args(session_event)
    session_event.add_argument(
        "event",
        choices=[
            "session_start",
            "session_end",
            "user_prompt_submit",
            "turn_started",
            "turn_completed",
            "turn_failed",
            "task_created",
            "task_progress",
            "task_completed",
            "task_failed",
            "verification_recorded",
        ],
        help="Event name.",
    )
    session_event.add_argument("--client", help="Client label override.")
    session_event.add_argument("--session-id", help="Session ID override.")
    session_event.add_argument("--cwd", help="Working directory override.")
    session_event.add_argument(
        "--payload-file",
        help="JSON payload file produced by `afs session prepare-client`.",
    )
    session_event.add_argument("--turn-id", help="Turn identifier.")
    session_event.add_argument("--task-id", help="Task identifier.")
    session_event.add_argument("--task-title", help="Task title.")
    session_event.add_argument("--summary", help="Short event summary or progress text.")
    session_event.add_argument("--status", help="Explicit status override.")
    session_event.add_argument("--reason", help="Optional failure/end reason.")
    session_event.add_argument(
        "--verification-status",
        choices=["passed", "failed", "skipped"],
        help="Structured verification result associated with this event.",
    )
    session_event.add_argument(
        "--verification-command",
        help="Verification command or check description associated with this event.",
    )
    session_event.add_argument("--prompt", help="Prompt text for user_prompt_submit.")
    session_event.add_argument(
        "--prompt-file",
        help="Read prompt text from a file instead of the command line.",
    )
    session_event.add_argument("--exit-code", type=int, help="Exit code for terminal events.")
    session_event.add_argument("--json", action="store_true", help="Output JSON.")
    session_event.set_defaults(func=session_event_command)

    session_handoff = session_sub.add_parser("handoff", help="Create or read handoff packets.")
    session_handoff_sub = session_handoff.add_subparsers(dest="handoff_command")

    handoff_create = session_handoff_sub.add_parser("create", help="Create a handoff packet.")
    add_context_args(handoff_create)
    handoff_create.add_argument("--accomplished", help="Semicolon-separated accomplished items.")
    handoff_create.add_argument("--blocked", help="Semicolon-separated blocked items.")
    handoff_create.add_argument("--next", help="Semicolon-separated next steps.")
    handoff_create.add_argument("--agent-name", help="Agent name (default: cli).")
    handoff_create.add_argument("--json", action="store_true", help="Output JSON.")
    handoff_create.set_defaults(func=session_handoff_command)

    handoff_list = session_handoff_sub.add_parser("list", help="List handoff packets.")
    add_context_args(handoff_list)
    handoff_list.add_argument("--limit", type=int, default=10, help="Max packets.")
    handoff_list.add_argument("--json", action="store_true", help="Output JSON.")
    handoff_list.set_defaults(func=session_handoff_list_command)

    handoff_read = session_handoff_sub.add_parser("read", help="Read a handoff packet.")
    add_context_args(handoff_read)
    handoff_read.add_argument("--session-id", help="Session ID (latest if omitted).")
    handoff_read.add_argument("--json", action="store_true", help="Output JSON.")
    handoff_read.set_defaults(func=session_handoff_read_command)

    session_replay = session_sub.add_parser("replay", help="Replay session timeline.")
    add_context_args(session_replay)
    session_replay.add_argument("--session-id", help="Filter by session ID (date).")
    session_replay.add_argument("--since", help="Filter events after this datetime.")
    session_replay.add_argument("--limit", type=int, default=100, help="Max events.")
    session_replay.add_argument("--json", action="store_true", help="Output JSON.")
    session_replay.set_defaults(func=session_replay_command)

    session_replay_list = session_sub.add_parser("replay-list", help="List available sessions.")
    add_context_args(session_replay_list)
    session_replay_list.add_argument("--limit", type=int, default=20, help="Max sessions.")
    session_replay_list.add_argument("--json", action="store_true", help="Output JSON.")
    session_replay_list.set_defaults(func=session_replay_list_command)

    # hivemind
    hivemind_parser = subparsers.add_parser(
        "hivemind",
        help="Deprecated compatibility spelling; prefer `afs messages`.",
    )
    hivemind_sub = hivemind_parser.add_subparsers(dest="hivemind_command")
    hivemind_ls = hivemind_sub.add_parser("list", help="List recent messages.")
    add_context_args(hivemind_ls)
    hivemind_ls.add_argument("--limit", type=int, default=20, help="Max messages.")
    hivemind_ls.add_argument("--topic", help="Filter by topic.")
    hivemind_ls.set_defaults(func=hivemind_list_command)

    hivemind_sub_cmd = hivemind_sub.add_parser("subscribe", help="Subscribe agent to topics.")
    add_context_args(hivemind_sub_cmd)
    hivemind_sub_cmd.add_argument("--agent", required=True, help="Agent name.")
    hivemind_sub_cmd.add_argument("--topics", required=True, help="Comma-separated topics.")
    hivemind_sub_cmd.add_argument("--ttl-hours", type=int, help="Optional subscription TTL window.")
    hivemind_sub_cmd.set_defaults(func=hivemind_subscribe_command)

    hivemind_unsub_cmd = hivemind_sub.add_parser(
        "unsubscribe", help="Unsubscribe agent from topics."
    )
    add_context_args(hivemind_unsub_cmd)
    hivemind_unsub_cmd.add_argument("--agent", required=True, help="Agent name.")
    hivemind_unsub_cmd.add_argument("--topics", required=True, help="Comma-separated topics.")
    hivemind_unsub_cmd.set_defaults(func=hivemind_unsubscribe_command)

    hivemind_reap_cmd = hivemind_sub.add_parser(
        "reap",
        help="Remove expired or stale hivemind messages.",
    )
    add_context_args(hivemind_reap_cmd)
    hivemind_reap_cmd.add_argument("--max-age-hours", type=int, help="Override retention window.")
    hivemind_reap_cmd.add_argument(
        "--dry-run", action="store_true", help="Report removals without deleting."
    )
    hivemind_reap_cmd.add_argument(
        "--all-projects",
        action="store_true",
        help="Confirm queue-wide cleanup for central context layout v2.",
    )
    hivemind_reap_cmd.add_argument("--json", action="store_true", help="Output JSON.")
    hivemind_reap_cmd.set_defaults(func=hivemind_reap_command)

    # orchestrator
    orch_parser = subparsers.add_parser("orchestrator", help="Orchestrator helpers.")
    orch_sub = orch_parser.add_subparsers(dest="orchestrator_command")

    orch_list = orch_sub.add_parser("list", help="List configured agents.")
    orch_list.set_defaults(func=orchestrator_list_command)

    orch_plan = orch_sub.add_parser("plan", help="Generate a task plan.")
    orch_plan.add_argument("summary", help="Task summary.")
    orch_plan.add_argument("--tag", action="append", help="Task tags.")
    orch_plan.add_argument("--role", help="Required role.")
    orch_plan.set_defaults(func=orchestrator_plan_command)

    # studio
    studio_parser = subparsers.add_parser(
        "studio",
        help="AFS Studio tooling (build/install/path/alias).",
    )
    studio_sub = studio_parser.add_subparsers(dest="studio_command")

    studio_build_p = studio_sub.add_parser("build", help="Build AFS Studio.")
    studio_build_p.add_argument("--build-dir", help="Custom build directory.")
    studio_build_p.add_argument("--build-type", help="CMake build type.")
    studio_build_p.add_argument("--config", help="Build configuration (multi-config).")
    studio_build_p.set_defaults(func=studio_build_command)

    studio_install_p = studio_sub.add_parser("install", help="Install AFS Studio.")
    studio_install_p.add_argument("--build-dir", help="Custom build directory.")
    studio_install_p.add_argument("--prefix", help="Installation prefix.")
    studio_install_p.add_argument("--config", help="Build configuration.")
    studio_install_p.set_defaults(func=studio_install_command)

    studio_path_p = studio_sub.add_parser("path", help="Print binary path.")
    studio_path_p.add_argument("--build-dir", help="Custom build directory.")
    studio_path_p.add_argument("--config", help="Build configuration.")
    studio_path_p.set_defaults(func=studio_path_command)

    studio_alias_p = studio_sub.add_parser("alias", help="Print shell aliases.")
    studio_alias_p.set_defaults(func=studio_alias_command)
