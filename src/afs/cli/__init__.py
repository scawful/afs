"""AFS command-line interface package.

Core ``afs`` exposes context/runtime primitives plus the built-in training
workflow surfaces that now depend on those primitives. Legacy benchmark,
gateway, and other domain-specific extensions remain extension-owned.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ..schema import AFSConfig

logger = logging.getLogger(__name__)

# Canonical command registry: (name, aliases, module_path, register_fn, help).
# Kept in registration order so top-level ``afs --help`` matches a full build
# without eagerly importing all CLI modules.
_BUILTIN_COMMANDS: tuple[tuple[str, tuple[str, ...], str, str, str], ...] = (
    ("init", (), "afs.cli.core", "register_parsers", "Initialize config and a v1 root, or preserve an existing v2 root."),
    ("plugins", (), "afs.cli.core", "register_parsers", "List or load plugins."),
    ("status", (), "afs.cli.core", "register_parsers", "Show AFS status."),
    ("services", (), "afs.cli.core", "register_parsers", "Service definitions."),
    ("agents", (), "afs.cli.core", "register_parsers", "Run built-in agents."),
    ("tasks", (), "afs.cli.core", "register_parsers", "Task queue operations."),
    ("memory", (), "afs.cli.core", "register_parsers", "Durable memory maintenance."),
    ("session", (), "afs.cli.core", "register_parsers", "Session bootstrap and handoff helpers."),
    ("hivemind", (), "afs.cli.core", "register_parsers", "Deprecated compatibility spelling; prefer `afs messages`."),
    ("orchestrator", (), "afs.cli.core", "register_parsers", "Orchestrator helpers."),
    ("studio", (), "afs.cli.core", "register_parsers", "AFS Studio tooling (build/install/path/alias)."),
    ("setup", (), "afs.cli.setup_wizard", "register_parsers", "Run the guided AFS setup wizard."),
    ("guide", (), "afs.cli.guide", "register_parsers", "Show friendly workflow guides."),
    ("manager", (), "afs.cli.manager_gui", "register_parsers", "Open the friendly AFS Manager GUI."),
    ("next", (), "afs.cli.next_action", "register_parsers", "Route an agent intent to the next deterministic AFS action."),
    ("start", (), "afs.cli.friendly", "register_parsers", "Start or resume work with the current scoped context."),
    ("search", (), "afs.cli.friendly", "register_parsers", "Search the current project and shared context with scoped hybrid retrieval."),
    ("projects", (), "afs.cli.friendly", "register_parsers", "Inspect projects registered with the central context."),
    ("notes", (), "afs.cli.friendly", "register_parsers", "Create durable notes and manage temporary drafts."),
    ("handoff", (), "afs.cli.friendly", "register_parsers", "Create and follow immutable cross-session handoff threads."),
    ("messages", (), "afs.cli.friendly", "register_parsers", "Send and read scoped inter-agent messages."),
    ("lease", (), "afs.cli.coordination", "register_parsers", "Machine-wide resource leases (directory locks such as /tmp/oos-heavy.lock)."),
    ("coord", (), "afs.cli.coordination", "register_parsers", "Swarm coordination helpers (status poll across mail, jobs, approvals)."),
    ("inbox", (), "afs.cli.coordination", "register_parsers", "Read or append the scratchpad inbox.md (one line per ask, claim or release)."),
    ("board", (), "afs.cli.coordination", "register_parsers", "Read or update the scratchpad agent_board.md (one section per owner)."),
    ("worktrees", (), "afs.cli.coordination", "register_parsers", "Report linked git worktrees and removal candidates (read-only)."),
    ("claims", (), "afs.cli.claims", "register_parsers", "Path/repo claims with leases (SQLite under .afs/claims.sqlite3)."),
    ("insights", (), "afs.cli.insights", "register_parsers", "Research locally, reflect on attributed history, and review insights."),
    ("digest", (), "afs.cli.digest", "register_parsers", "Build a read-only activity digest and memory stewardship summary."),
    ("pickup", (), "afs.cli.pickup", "register_parsers", "Read-only snapshot of AFS pickup inbox, open handoffs, and active tasks."),
    ("approvals", (), "afs.cli.approvals", "register_parsers", "Manage agent approval requests."),
    ("work", (), "afs.cli.work", "register_parsers", "Manage work-assistant people, review routes, approvals, and activity."),
    ("agent-manifest", (), "afs.cli.agent_ops", "register_parsers", "Inspect the agent harness manifest."),
    ("agent-hooks", (), "afs.cli.agent_ops", "register_parsers", "Install shell and background hooks for agent harnesses."),
    ("agent-runs", (), "afs.cli.agent_ops", "register_parsers", "Record and inspect agent run records."),
    ("agent-jobs", ("jobs",), "afs.cli.agent_ops", "register_parsers", "Manage markdown background jobs (friendly alias: jobs)."),
    ("cache", (), "afs.cli.cache", "register_parsers", "Manage session pack cache."),
    ("storage", (), "afs.cli.storage", "register_parsers", "Audit storage/model retention and apply narrow, human-confirmed cleanup plans."),
    ("context", (), "afs.cli.context", "register_parsers", "Manage project contexts."),
    ("query", (), "afs.cli.context", "register_parsers", "Shortcut for `afs context query`."),
    ("index", (), "afs.cli.context", "register_parsers", "Indexed context search and rebuild helpers."),
    ("graph", (), "afs.cli.context", "register_parsers", "Project graph operations."),
    ("workspace", (), "afs.cli.context", "register_parsers", "Manage workspaces."),
    ("layout", (), "afs.cli.layout", "register_parsers", "Audit, migrate, activate, or rollback a versioned context layout."),
    ("fs", ("files",), "afs.cli.fs", "register_parsers", "Read and manage context files (friendly alias: files)."),
    ("embeddings", (), "afs.cli.embeddings", "register_parsers", "Embedding index management (optional; requires AFS_ENABLE_EMBEDDINGS or afs[embeddings])."),
    ("eval", (), "afs.cli.evals", "register_parsers", "Run and compare AFS agentic evaluations (retrieval, context_pack, safety, trajectory)."),
    ("gemini", (), "afs.cli.gemini", "register_parsers", "Gemini integration management."),
    ("antigravity", (), "afs.cli.antigravity", "register_parsers", "Manage Antigravity CLI integration."),
    ("mcp", (), "afs.cli.mcp", "register_parsers", "MCP server operations."),
    ("profile", (), "afs.cli.profile", "register_parsers", "Inspect and switch active profile."),
    ("personal", (), "afs.cli.personal", "register_parsers", "Load personal context (opt-in, requires explicit mode)."),
    ("briefing", (), "afs.cli.briefing", "register_parsers", "Morning briefing — git velocity, tasks, project health."),
    ("gws", (), "afs.cli.gws_cli", "register_parsers", "Google Workspace integration."),
    ("review", (), "afs.cli.review", "register_parsers", "Review and manage context-local draft documents."),
    ("calibration", (), "afs.cli.calibration", "register_parsers", "Review past decisions with their rationales and score outcomes."),
    ("skills", (), "afs.cli.skills", "register_parsers", "Skill metadata and trigger utilities."),
    ("schema", (), "afs.cli.schema", "register_parsers", "Inspect and validate AFS structured-response schemas."),
    ("optimize", (), "afs.cli.optimize", "register_parsers", "Compare versioned optimization evidence without executing candidates."),
    ("execution", (), "afs.cli.execution", "register_parsers", "Inspect typed execution requests without launching them."),
    ("mission", ("missions",), "afs.cli.missions", "register_parsers", "Track durable background missions across sessions."),
    ("sources", (), "afs.cli.sources", "register_parsers", "Manage generic context source providers."),
    ("bundle", (), "afs.cli.bundle", "register_parsers", "Profile bundle management."),
    ("health", ("check",), "afs.health.cli", "register_parsers", "Check system health (friendly alias: check)"),
    ("events", (), "afs.cli.events", "register_parsers", "Query the AFS event log."),
    ("history", (), "afs.cli.history", "register_parsers", "History and scratchpad retention hygiene."),
    ("claude", (), "afs.cli.claude", "register_parsers", "Claude Code log analysis."),
    ("doctor", ("repair",), "afs.cli.doctor", "register_parsers", "Diagnose and repair common AFS issues (friendly alias: repair)."),
    ("training", (), "afs.cli.training", "register_parsers", "Training utilities (optional; requires AFS_ENABLE_TRAINING or afs[training])."),
    ("verify", (), "afs.cli.verify", "register_parsers", "Build and run repo-aware verification plans."),
    ("watch", (), "afs.cli.watch", "register_parsers", "Watch context directories for changes and trigger index rebuilds."),
    ("daemon", (), "afs.cli.daemon", "register_parsers", "Manage the local AFS control-plane daemon (afsd)."),
)

_COMMAND_TO_REGISTRAR: dict[str, tuple[str, str]] = {}
_COMMAND_ALIASES: dict[str, str] = {}
_BUILTIN_REGISTRARS: list[tuple[str, str]] = []
for _name, _aliases, _module, _fn, _help in _BUILTIN_COMMANDS:
    _pair = (_module, _fn)
    _COMMAND_TO_REGISTRAR[_name] = _pair
    for _alias in _aliases:
        _COMMAND_TO_REGISTRAR[_alias] = _pair
        _COMMAND_ALIASES[_alias] = _name
    if _pair not in _BUILTIN_REGISTRARS:
        _BUILTIN_REGISTRARS.append(_pair)

# Built-in commands that still need plugins/extensions loaded.
_FULL_BUILD_COMMANDS: frozenset[str] = frozenset({"plugins", "help"})

# Per-invocation cache populated only while ``main()`` runs.
_INVOCATION_CONFIG_CACHE: dict[Path | None, AFSConfig | None] | None = None


def log_cli_invocation(argv: Iterable[str], exit_code: int) -> None:
    """Append a CLI invocation to the history log when enabled."""
    if os.getenv("AFS_HISTORY_DISABLED") == "1":
        return
    from ..history import log_cli_invocation as _log_cli_invocation

    _log_cli_invocation(argv, exit_code)


def _load_runtime_config(config_path: Path | None) -> AFSConfig | None:
    if _INVOCATION_CONFIG_CACHE is not None and config_path in _INVOCATION_CONFIG_CACHE:
        return _INVOCATION_CONFIG_CACHE[config_path]
    from ..config import load_runtime_config_model
    from ..runtime_paths import safe_cwd

    config, _resolved_config_path = load_runtime_config_model(
        config_path=config_path,
        merge_user=True,
        start_dir=safe_cwd(),
    )
    if _INVOCATION_CONFIG_CACHE is not None:
        _INVOCATION_CONFIG_CACHE[config_path] = config
    return config


@contextmanager
def _extension_import_path(extension_root: Path) -> Iterator[None]:
    candidates = [
        str(extension_root),
        str(extension_root.parent),
    ]
    original = list(sys.path)
    sys.path = [entry for entry in candidates if Path(entry).exists()] + original
    try:
        yield
    finally:
        sys.path = original


def _path_within_roots(path: Path, roots: Iterable[Path]) -> bool:
    resolved = path.expanduser().resolve()
    for root in roots:
        candidate = root.expanduser().resolve()
        if resolved == candidate or resolved.is_relative_to(candidate):
            return True
    return False


def _purge_import_cache(module_name: str, search_roots: Iterable[Path]) -> None:
    roots = list(search_roots)
    related_names = {
        ".".join(parts)
        for parts in (
            module_name.split(".")[:index]
            for index in range(1, len(module_name.split(".")) + 1)
        )
    }
    prefixes = tuple(f"{name}." for name in related_names)
    for loaded_name, loaded_module in list(sys.modules.items()):
        if loaded_name not in related_names and not loaded_name.startswith(prefixes):
            continue
        module_file = getattr(loaded_module, "__file__", None)
        if isinstance(module_file, str) and _path_within_roots(Path(module_file), roots):
            continue
        sys.modules.pop(loaded_name, None)


def _register_cli_module(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    module_name: str,
    *,
    search_roots: Iterable[Path] = (),
) -> None:
    roots = [root for root in search_roots if root.exists()]
    with (
        _extension_import_path(roots[0])
        if len(roots) == 1
        else _multi_extension_import_path(roots)
    ):
        _purge_import_cache(module_name, roots)
        module = importlib.import_module(module_name)
    if roots:
        from ..extensions import register_extension_import_roots

        register_extension_import_roots(roots)
    register = getattr(module, "register_parsers", None)
    if not callable(register):
        register = getattr(module, "register_cli", None)
    if callable(register):
        register(subparsers)
    else:
        logger.warning(
            "Extension CLI module %r defines neither register_parsers nor register_cli",
            module_name,
        )


@contextmanager
def _multi_extension_import_path(search_roots: Iterable[Path]) -> Iterator[None]:
    candidates: list[str] = []
    for root in search_roots:
        candidates.extend([str(root), str(root.parent)])
    original = list(sys.path)
    sys.path = [entry for entry in candidates if Path(entry).exists()] + original
    try:
        yield
    finally:
        sys.path = original


def _extract_config_argument(argv: Iterable[str] | None) -> Path | None:
    if argv is None:
        return None
    tokens = list(argv)
    for index, token in enumerate(tokens):
        if token == "--config" and index + 1 < len(tokens):
            return Path(tokens[index + 1]).expanduser().resolve()
        if token.startswith("--config="):
            _, _, value = token.partition("=")
            if value:
                return Path(value).expanduser().resolve()
    return None


def _extract_command_token(tokens: tuple[str, ...]) -> str | None:
    for token in tokens:
        if token == "--no-history":
            continue
        if token.startswith("-"):
            return None
        return token
    return None


def _cli_history_disabled(args: argparse.Namespace) -> bool:
    if getattr(args, "_skip_cli_history", False) or getattr(args, "no_history", False):
        return True
    raw = os.environ.get("AFS_NO_CLI_HISTORY", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _add_root_global_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-history",
        action="store_true",
        default=False,
        help="Skip recording this CLI invocation in history.",
    )


def _attach_global_flags(parser: argparse.ArgumentParser) -> None:
    """Propagate ``--no-history`` to registered subparsers so callers may place it anywhere."""
    visited: set[int] = set()

    def _visit(current: argparse.ArgumentParser, *, is_root: bool) -> None:
        if id(current) in visited:
            return
        visited.add(id(current))
        if not is_root and "--no-history" not in current._option_string_actions:
            current.add_argument(
                "--no-history",
                action="store_true",
                default=argparse.SUPPRESS,
                help=argparse.SUPPRESS,
            )
        sub_action = _get_subparser_action(current)
        if sub_action is None:
            return
        for child in sub_action.choices.values():
            _visit(child, is_root=False)

    _visit(parser, is_root=True)


def _completion_mode() -> str | None:
    for env_name in ("_AFS_COMPLETE", "AFS_COMPLETE"):
        value = os.getenv(env_name)
        if value:
            return value.strip()
    return None


def _completion_array_name(path: tuple[str, ...]) -> str:
    if not path:
        return "_afs_cmds_root"
    safe = "".join(ch if ch.isalnum() else "_" for ch in "_".join(path))
    return f"_afs_cmds_{safe}"


def _iter_completion_nodes(
    tree: dict[str, dict[str, object]],
    prefix: tuple[str, ...] = (),
) -> Iterable[tuple[tuple[str, ...], dict[str, dict[str, object]]]]:
    yield prefix, tree
    for name, node in tree.items():
        children = node.get("children")
        if isinstance(children, dict) and children:
            yield from _iter_completion_nodes(children, prefix + (name,))


def _render_zsh_completion(parser: argparse.ArgumentParser) -> str:
    import shlex

    from ._help import _build_command_tree

    tree = _build_command_tree(parser)
    lines = ["#compdef afs", ""]

    nodes = list(_iter_completion_nodes(tree))
    for path, children in nodes:
        array_name = _completion_array_name(path)
        lines.append(f"typeset -ga {array_name}")
        lines.append(f"{array_name}=(")
        for name, node in children.items():
            help_text = str(node.get("help") or "").replace(":", ";").replace("\n", " ").strip()
            entry = f"{name}:{help_text}" if help_text else name
            lines.append(f"  {shlex.quote(entry)}")
        lines.append(")")
        lines.append("")

    lines.extend(
        [
            "_afs() {",
            "  local path",
            "  path=\"${(j: :)${words[@]:2:$((CURRENT-2))}}\"",
            "  case \"$path\" in",
        ]
    )

    for path, _children in nodes:
        array_name = _completion_array_name(path)
        label = "afs" if not path else f"afs {' '.join(path)}"
        case_label = shlex.quote(" ".join(path)) if path else "''"
        lines.append(
            f"    {case_label}) _describe -t commands {shlex.quote(f'{label} command')} {array_name}; return ;;"
        )

    lines.extend(
        [
            "  esac",
            "}",
            "",
            "compdef _afs afs",
        ]
    )
    return "\n".join(lines) + "\n"


def _register_builtin(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    module_name: str,
    fn_name: str,
) -> None:
    module = importlib.import_module(module_name)
    getattr(module, fn_name)(subparsers)


def _register_help_subparser(
    parser: argparse.ArgumentParser,
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    help_parser = subparsers.add_parser("help", help="Show help for commands.")
    help_parser.add_argument(
        "topic",
        nargs=argparse.REMAINDER,
        help="Command path to show help for (e.g., context init).",
    )

    def _run_topic_help(args: argparse.Namespace) -> int:
        from ._help import render_topic_help

        return render_topic_help(parser, args.topic)

    help_parser.set_defaults(func=_run_topic_help)


def _build_top_level_help_parser() -> argparse.ArgumentParser:
    """Build a stub parser for fast ``afs --help`` without importing modules."""
    parser = argparse.ArgumentParser(prog="afs")
    _add_root_global_flags(parser)
    subparsers = parser.add_subparsers(dest="command")
    for name, aliases, _module, _fn, help_text in _BUILTIN_COMMANDS:
        subparsers.add_parser(name, aliases=list(aliases), help=help_text)
    subparsers.add_parser("help", help="Show help for commands.")
    return parser


def _build_single_command_parser(command: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="afs")
    _add_root_global_flags(parser)
    subparsers = parser.add_subparsers(dest="command")
    module_name, fn_name = _COMMAND_TO_REGISTRAR[command]
    _register_builtin(subparsers, module_name, fn_name)
    _attach_global_flags(parser)
    return parser


def build_parser(
    argv: Iterable[str] | None = None,
    *,
    command: str | None = None,
) -> argparse.ArgumentParser:
    """Build the main argument parser.

    When *command* names a built-in command (or *argv* invokes one directly),
    only that command's module is imported and plugin/extension discovery is
    skipped. Calling ``build_parser()`` with no arguments registers the full
    command surface including enabled plugins and extensions.
    """
    tokens = tuple(argv) if argv is not None else ()
    if (
        command is not None
        and command in _COMMAND_TO_REGISTRAR
        and command not in _FULL_BUILD_COMMANDS
    ):
        return _build_single_command_parser(command)

    parser = argparse.ArgumentParser(prog="afs")
    _add_root_global_flags(parser)
    subparsers = parser.add_subparsers(dest="command")

    for module_name, fn_name in _BUILTIN_REGISTRARS:
        _register_builtin(subparsers, module_name, fn_name)
    _register_help_subparser(parser, subparsers)

    if _extract_command_token(tokens) == "plugins" and (
        "--check" in tokens
        or any(
            token == "--manifest" or token.startswith("--manifest=")
            for token in tokens
        )
    ):
        _attach_global_flags(parser)
        return parser

    # Allow plugins to extend the CLI surface. Plugin hooks and extension CLI
    # modules are isolated failure domains: a broken plugin cannot abort
    # extension registration or vice versa.
    config: AFSConfig | None = None
    try:
        config_path = _extract_config_argument(tokens)
        config = _load_runtime_config(config_path)
    except Exception as exc:  # noqa: BLE001 - optional CLI extension boundary.
        logger.debug(
            "CLI plugin/extension registration skipped: config load failed (%s)",
            type(exc).__name__,
        )

    if config is not None:
        try:
            from ..plugins import call_plugin_hook, load_enabled_plugins

            plugins = load_enabled_plugins(config=config)
            call_plugin_hook("register_cli", subparsers, plugins=plugins.values())
            call_plugin_hook("register_parsers", subparsers, plugins=plugins.values())
        except Exception as exc:  # noqa: BLE001 - optional plugin boundary.
            logger.warning(
                "Plugin CLI registration failed (%s)", type(exc).__name__
            )

        try:
            from ..plugins import load_enabled_extensions
            from ..profiles import resolve_active_profile

            extensions = load_enabled_extensions(config=config)
            resolved_profile = resolve_active_profile(config)
            extension_roots: dict[str, list[Path]] = {}
            for extension in extensions.values():
                for module_name in extension.cli_modules:
                    extension_roots.setdefault(module_name, []).extend(
                        extension.import_roots
                    )

            for module_name in resolved_profile.cli_modules:
                try:
                    _register_cli_module(
                        subparsers,
                        module_name,
                        search_roots=extension_roots.get(module_name, []),
                    )
                except Exception as exc:  # noqa: BLE001 - isolate each extension.
                    logger.warning(
                        "Extension CLI module %r failed to register (%s)",
                        module_name,
                        type(exc).__name__,
                    )
                    continue
        except Exception as exc:  # noqa: BLE001 - optional extension boundary.
            logger.warning(
                "Extension CLI registration failed (%s)", type(exc).__name__
            )

    _attach_global_flags(parser)
    return parser


def _get_subparser_action(
    parser: argparse.ArgumentParser,
) -> argparse._SubParsersAction[argparse.ArgumentParser] | None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _get_command_parser(
    parser: argparse.ArgumentParser, command: str
) -> argparse.ArgumentParser | None:
    sub_action = _get_subparser_action(parser)
    if not sub_action:
        return None
    return sub_action.choices.get(command)


def _requires_subcommand(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> bool:
    if getattr(args, "_allow_missing_subcommand", False):
        return False
    command = getattr(args, "command", None)
    if not command:
        return False
    command_parser = _get_command_parser(parser, command)
    if not command_parser:
        return False
    sub_action = _get_subparser_action(command_parser)
    if not sub_action:
        return False
    return not getattr(args, sub_action.dest, None)


def main(argv: Iterable[str] | None = None) -> int:
    """Main CLI entry point."""
    global _INVOCATION_CONFIG_CACHE
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    completion_mode = _completion_mode()

    previous_cache = _INVOCATION_CONFIG_CACHE
    _INVOCATION_CONFIG_CACHE = {}
    try:
        if completion_mode:
            parser = build_parser(argv_list)
            if completion_mode in {"zsh_source", "source_zsh"}:
                print(_render_zsh_completion(parser), end="")
                return 0
            return 1

        if argv_list in (["-h"], ["--help"]):
            _build_top_level_help_parser().parse_args(argv_list)
            return 0

        parser = build_parser(
            argv_list,
            command=_extract_command_token(tuple(argv_list)),
        )
        args = parser.parse_args(argv_list)

        if not getattr(args, "command", None):
            from ._help import render_default_help

            cached_config = _INVOCATION_CONFIG_CACHE.get(_extract_config_argument(argv_list))
            render_default_help(parser, config=cached_config)
            return 1

        if _requires_subcommand(parser, args):
            command_parser = _get_command_parser(parser, args.command)
            if command_parser:
                command_parser.print_help()
            else:
                parser.print_help()
            return 1

        try:
            exit_code = cast(int, args.func(args))
        except ImportError as exc:
            print(f"afs: missing dependency: {exc}", file=sys.stderr)
            print("  hint: run `afs doctor` to diagnose", file=sys.stderr)
            return 1
        except FileNotFoundError as exc:
            print(f"afs: file not found: {exc}", file=sys.stderr)
            print("  hint: run `afs doctor --fix` to repair", file=sys.stderr)
            return 1
        except PermissionError as exc:
            print(f"afs: permission denied: {exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130
        except Exception as exc:  # noqa: BLE001 - top-level CLI failure boundary.
            print(f"afs: {type(exc).__name__}: {exc}", file=sys.stderr)
            print("  hint: run `afs doctor` to diagnose", file=sys.stderr)
            return 1

        if not _cli_history_disabled(args):
            try:
                log_cli_invocation(argv_list, exit_code)
            except Exception:  # noqa: BLE001 - telemetry must not change command status.
                logger.debug("Unable to record CLI invocation", exc_info=True)
        return exit_code
    finally:
        _INVOCATION_CONFIG_CACHE = previous_cache


def __getattr__(name: str) -> Any:
    if name == "health_cli":
        module = importlib.import_module("afs.health.cli")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["build_parser", "main"]
