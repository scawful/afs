"""Guided setup wizard for approachable AFS onboarding."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..runtime_paths import default_config_root, default_context_root
from ..toml_compat import tomllib


def _display_command(command: list[str]) -> str:
    if os.name == "nt":
        return "& " + " ".join("'" + word.replace("'", "''") + "'" for word in command)
    return shlex.join(command)


@dataclass(frozen=True)
class SetupStep:
    title: str
    command: list[str]
    note: str = ""
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "command": list(self.command),
            "shell": _display_command(self.command),
            "note": self.note,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class SetupPlan:
    workspace: Path
    context_root: Path
    config_path: Path
    config_scope: str
    context_mode: str
    upgrade: bool
    steps: list[SetupStep]
    next_commands: list[list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace": str(self.workspace),
            "context_root": str(self.context_root),
            "config_path": str(self.config_path),
            "config_scope": self.config_scope,
            "context_mode": self.context_mode,
            "upgrade": self.upgrade,
            "steps": [step.to_dict() for step in self.steps],
            "next_commands": [
                {"command": list(command), "shell": _display_command(command)}
                for command in self.next_commands
            ],
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _afs_command() -> list[str]:
    env_cli = os.getenv("AFS_CLI", "").strip()
    if env_cli:
        return [env_cli]
    return [sys.executable, "-m", "afs"]


def _default_config_path(workspace: Path, scope: str) -> Path:
    if scope == "user":
        return default_config_root() / "config.toml"
    return workspace / "afs.toml"


def _default_context_root(workspace: Path, mode: str) -> Path:
    if mode == "project":
        return workspace / ".context"
    return default_context_root()


def _ask_text(prompt: str, default: str) -> str:
    answer = input(f"{prompt} [{default}]: ").strip()
    return answer or default


def _ask_choice(prompt: str, choices: list[str], default: str) -> str:
    options = "/".join(choice.upper() if choice == default else choice for choice in choices)
    while True:
        answer = input(f"{prompt} ({options}): ").strip().lower()
        if not answer:
            return default
        matches = [choice for choice in choices if choice.startswith(answer)]
        if len(matches) == 1:
            return matches[0]
        print("Please choose one of: " + ", ".join(choices))


def _ask_bool(prompt: str, default: bool) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt} [{suffix}]: ").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer yes or no.")


def _interactive(args: argparse.Namespace) -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty() and not args.yes and not args.json)


def _collect_answers(args: argparse.Namespace) -> dict[str, Any]:
    interactive = _interactive(args) and not args.upgrade
    workspace_default = str(Path(args.workspace or Path.cwd()).expanduser().resolve())
    workspace = (
        Path(
            _ask_text("Workspace or project path", workspace_default)
            if interactive and not args.workspace
            else workspace_default
        )
        .expanduser()
        .resolve()
    )

    config_scope = args.config_scope or "project"
    if interactive and not args.config_scope:
        config_scope = _ask_choice(
            "Where should AFS write configuration",
            ["project", "user"],
            "project",
        )

    context_mode = args.context_mode or ("project" if config_scope == "project" else "shared")
    if interactive and not args.context_mode:
        context_mode = _ask_choice(
            "Where should context files live",
            ["project", "shared"],
            context_mode,
        )

    config_default = (
        os.environ.get("AFS_CONFIG_PATH") if args.upgrade else None
    ) or str(_default_config_path(workspace, config_scope))
    config_path = (
        Path(
            _ask_text("Config path", config_default)
            if interactive and not args.config
            else (args.config or config_default)
        )
        .expanduser()
        .resolve()
    )
    if not workspace.is_dir():
        raise NotADirectoryError(f"workspace is not a directory: {workspace}")

    existing_root = None
    if config_path.is_file() and not args.force:
        with config_path.open("rb") as stream:
            existing_root = tomllib.load(stream).get("general", {}).get("context_root")
    if args.upgrade and not config_path.is_file():
        raise FileNotFoundError(f"existing AFS config required for upgrade: {config_path}")
    context_default = str(existing_root or _default_context_root(workspace, context_mode))
    selected_root = (
        _ask_text("Context root", context_default)
        if interactive and not args.context_root and existing_root is None
        else args.context_root or context_default
    )
    context_root = Path(os.path.expandvars(selected_root)).expanduser().resolve()
    if existing_root and Path(os.path.expandvars(existing_root)).expanduser().resolve() != context_root:
        raise ValueError("existing config uses a different context root; use --force to replace it")
    if args.upgrade and not context_root.is_dir():
        raise FileNotFoundError(f"existing AFS context required for upgrade: {context_root}")

    link_default = bool(os.name != "nt" and not args.upgrade and
                        context_mode == "shared" and config_scope == "project")
    if args.link_context is not None:
        link_context = bool(args.link_context)
    elif interactive:
        link_context = _ask_bool("Create a .context link in the workspace", link_default)
    else:
        link_context = link_default

    shell_mode = args.shell
    if interactive and shell_mode == "ask":
        shell_mode = _ask_choice(
            "Install shell helpers",
            ["none", "helpers", "agent-hooks"],
            "none",
        )
    elif shell_mode == "ask":
        shell_mode = "none"

    mcp_mode = args.mcp
    if interactive and mcp_mode == "ask":
        mcp_mode = _ask_choice(
            "Register AFS with local MCP clients",
            ["none", "claude", "gemini", "antigravity", "both", "all"],
            "none",
        )
    elif mcp_mode == "ask":
        mcp_mode = "none"

    gws_mode = args.google_workspace
    if interactive and gws_mode == "ask":
        gws_mode = _ask_choice(
            "Google Workspace helper",
            ["skip", "check", "setup"],
            "skip",
        )
    elif gws_mode == "ask":
        gws_mode = "skip"

    worker = args.worker
    if worker is None:
        worker = _ask_bool("Install background job worker", False) if interactive else False

    return {
        "workspace": workspace,
        "context_root": context_root,
        "config_path": config_path,
        "config_scope": config_scope,
        "context_mode": context_mode,
        "link_context": link_context,
        "shell_mode": shell_mode,
        "mcp_mode": mcp_mode,
        "gws_mode": gws_mode,
        "worker": worker,
    }


def build_setup_plan(
    *,
    workspace: Path,
    context_root: Path,
    config_path: Path,
    config_scope: str,
    context_mode: str,
    link_context: bool,
    shell_mode: str,
    mcp_mode: str,
    gws_mode: str,
    worker: bool,
    force: bool = False,
    upgrade: bool = False,
    rebuild_index: bool = False,
    afs_command: list[str] | None = None,
) -> SetupPlan:
    afs = afs_command or _afs_command()
    root = _repo_root()
    workspace_name = workspace.name or "workspace"
    init_cmd = [
        *afs,
        "init",
        "--context-root",
        str(context_root),
        "--config",
        str(config_path),
        "--workspace-path",
        str(workspace),
        "--workspace-name",
        workspace_name,
    ]
    if link_context:
        init_cmd.append("--link-context")
    if force:
        init_cmd.append("--force")

    context_args = ["--path", str(workspace), "--context-root", str(context_root),
                    "--config", str(config_path)]
    steps: list[SetupStep] = []
    if not upgrade:
        steps.extend([
            SetupStep("Write AFS config", init_cmd),
            SetupStep("Ensure workspace context", [*afs, "context", "ensure", *context_args]),
        ])
    steps.append(SetupStep(
        "Verify the workspace bootstrap",
        [*afs, "session", "bootstrap", *context_args, "--short"],
    ))
    if upgrade:
        steps.append(SetupStep(
            "Validate extension manifests", [*afs, "plugins", "--config", str(config_path), "--check"],
        ))
    if rebuild_index:
        steps.append(SetupStep(
            "Rebuild the workspace index", [*afs, "index", "rebuild", *context_args],
        ))

    if shell_mode in {"helpers", "agent-hooks"}:
        shell_cmd = [
            *afs,
            "agent-hooks",
            "install-shell",
            "--afs-root",
            str(root),
            "--apply",
        ]
        if shell_mode == "helpers":
            shell_cmd.insert(-1, "--helpers-only")
        steps.append(
            SetupStep(
                "Install shell helpers",
                shell_cmd,
                note=(
                    "helpers-only keeps aliases/completion without routing AI harness commands"
                    if shell_mode == "helpers"
                    else "full hooks route supported AI harness commands through AFS wrappers"
                ),
            )
        )

    if worker:
        steps.append(
            SetupStep(
                "Install background job worker",
                [
                    *afs,
                    "agent-hooks",
                    "install-worker",
                    "--afs-root",
                    str(root),
                    "--path",
                    str(workspace),
                    "--apply",
                    "--load",
                ],
                optional=True,
            )
        )

    if mcp_mode in {"claude", "both", "all"}:
        steps.append(
            SetupStep(
                "Register Claude-compatible MCP config",
                [*afs, "claude", "setup", "--scope", config_scope, "--path", str(workspace)],
                optional=True,
            )
        )
    if mcp_mode in {"gemini", "both", "all"}:
        gemini_cmd = [*afs, "gemini", "setup", "--scope", config_scope]
        if config_scope == "project":
            gemini_cmd.extend(["--project-path", str(workspace)])
        steps.append(
            SetupStep(
                "Register Gemini MCP config",
                gemini_cmd,
                optional=True,
            )
        )

    if mcp_mode in {"antigravity", "all"}:
        antigravity_cmd = [*afs, "antigravity", "setup", "--scope", config_scope]
        if config_scope == "project":
            antigravity_cmd.extend(["--project-path", str(workspace)])
        steps.append(
            SetupStep(
                "Preview Antigravity CLI MCP config",
                antigravity_cmd,
                note="Add --apply to write the Antigravity settings file after reviewing the plan.",
                optional=True,
            )
        )

    if gws_mode == "check":
        steps.append(
            SetupStep("Check Google Workspace auth", [*afs, "gws", "status"], optional=True)
        )
    elif gws_mode == "setup":
        gws_script = root / "scripts" / "setup_gws.sh"
        steps.append(
            SetupStep(
                "Run Google Workspace helper setup",
                [str(gws_script)],
                note="Uses user-provided OAuth/client credentials and scopes.",
                optional=True,
            )
        )

    next_commands = [
        [*afs, "guide", "work"],
        [*afs, "plugins", "--config", str(config_path), "--check"],
    ]
    return SetupPlan(
        workspace=workspace,
        context_root=context_root,
        config_path=config_path,
        config_scope=config_scope,
        context_mode=context_mode,
        upgrade=upgrade,
        steps=steps,
        next_commands=next_commands,
    )


def _print_plan(plan: SetupPlan) -> None:
    print("AFS setup plan")
    print(f"  workspace:    {plan.workspace}")
    print(f"  context_root: {plan.context_root}")
    print(f"  config_path:  {plan.config_path}")
    print(f"  config_scope: {plan.config_scope}")
    print(f"  context_mode: {plan.context_mode}")
    print()
    print("Steps")
    for index, step in enumerate(plan.steps, start=1):
        marker = "optional" if step.optional else "write"
        print(f"{index}. {step.title} ({marker})")
        print(f"   {_display_command(step.command)}")
        if step.note:
            print(f"   note: {step.note}")
    print()
    print("After setup")
    for command in plan.next_commands:
        print(f"  {_display_command(command)}")


def _run_step(step: SetupStep, *, workspace: Path, quiet: bool) -> subprocess.CompletedProcess[str]:
    if not quiet:
        print(f"+ {_display_command(step.command)}")
    return subprocess.run(
        step.command, cwd=workspace, check=False, capture_output=quiet, text=True, errors="replace"
    )


def setup_command(args: argparse.Namespace) -> int:
    answers = _collect_answers(args)
    if args.upgrade and (args.force or answers["link_context"]):
        raise ValueError("--upgrade preserves config and context links")
    if os.name == "nt" and answers["shell_mode"] != "none":
        raise ValueError("shell helpers require a POSIX shell; use --shell none in PowerShell")
    if answers["worker"] and sys.platform != "darwin":
        raise ValueError("the setup worker uses a macOS LaunchAgent")
    checkout_helpers = (
        answers["shell_mode"] != "none" or answers["worker"] or answers["gws_mode"] == "setup"
    )
    if checkout_helpers and not (_repo_root() / "scripts" / "afs").is_file():
        raise ValueError("shell, worker, and Google Workspace setup helpers require an AFS source checkout")
    plan = build_setup_plan(
        workspace=answers["workspace"],
        context_root=answers["context_root"],
        config_path=answers["config_path"],
        config_scope=answers["config_scope"],
        context_mode=answers["context_mode"],
        link_context=answers["link_context"],
        shell_mode=answers["shell_mode"],
        mcp_mode=answers["mcp_mode"],
        gws_mode=answers["gws_mode"],
        worker=answers["worker"],
        force=bool(args.force),
        upgrade=args.upgrade,
        rebuild_index=args.rebuild_index,
    )

    if not args.json:
        _print_plan(plan)
    apply = bool(args.apply and not args.dry_run)
    if not apply and not args.dry_run and _interactive(args):
        print()
        apply = _ask_bool("Apply these steps now", False)

    if not apply:
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
            return 0
        print()
        print("Dry run only. Re-run with --apply to execute the plan.")
        return 0

    if not args.json:
        print()
        print("Applying setup")
    for step in plan.steps:
        result = _run_step(step, workspace=plan.workspace, quiet=args.json)
        if result.returncode != 0:
            if args.json:
                print(json.dumps({
                    **plan.to_dict(), "status": "failed", "failed_step": step.title,
                    "error": (result.stderr or result.stdout or "")[-2000:].strip(),
                }, indent=2))
            else:
                print(f"step failed: {step.title}", file=sys.stderr)
            return result.returncode
    if args.json:
        print(json.dumps({**plan.to_dict(), "status": "completed"}, indent=2))
        return 0
    print()
    print("Setup complete. Useful next commands:")
    for command in plan.next_commands:
        print(f"  {_display_command(command)}")
    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("setup", help="Run the guided AFS setup wizard.")
    parser.add_argument("--workspace", help="Workspace/project path (default: current directory).")
    parser.add_argument("--context-root", help="Context root path.")
    parser.add_argument("--config", help="Config path to write.")
    parser.add_argument("--config-scope", choices=["project", "user"], help="Config scope.")
    parser.add_argument(
        "--context-mode", choices=["project", "shared"], help="Where context files live."
    )
    parser.add_argument(
        "--link-context",
        dest="link_context",
        action="store_true",
        help="Create a .context link in the workspace.",
    )
    parser.add_argument(
        "--no-link-context",
        dest="link_context",
        action="store_false",
        help="Do not create a .context link.",
    )
    parser.set_defaults(link_context=None)
    parser.add_argument(
        "--shell",
        choices=["ask", "none", "helpers", "agent-hooks"],
        default="ask",
        help="Shell integration level.",
    )
    parser.add_argument(
        "--mcp",
        choices=["ask", "none", "claude", "gemini", "antigravity", "both", "all"],
        default="ask",
        help="MCP client registration.",
    )
    parser.add_argument(
        "--google-workspace",
        choices=["ask", "skip", "check", "setup"],
        default="ask",
        help="Optional Google Workspace helper handling.",
    )
    parser.add_argument(
        "--worker", dest="worker", action="store_true", help="Install background job worker."
    )
    parser.add_argument(
        "--no-worker", dest="worker", action="store_false", help="Skip background job worker."
    )
    parser.set_defaults(worker=None)
    parser.add_argument("--apply", action="store_true", help="Execute the generated setup plan.")
    parser.add_argument("--upgrade", action="store_true", help="Verify an existing workspace after updating AFS.")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild the workspace index during apply.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the setup plan without executing it."
    )
    parser.add_argument(
        "--yes", "-y", action="store_true", help="Accept defaults and do not prompt."
    )
    parser.add_argument("--force", action="store_true", help="Overwrite config when running init.")
    parser.add_argument("--json", action="store_true", help="Print the setup plan as JSON.")
    parser.set_defaults(func=setup_command)
