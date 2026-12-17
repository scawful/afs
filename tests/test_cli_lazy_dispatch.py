"""Tests for PEP 562 lazy package exports and lazy CLI command dispatch."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def test_import_afs_is_lazy_and_exports_match_all() -> None:
    code = (
        "import json, sys, afs\n"
        "before = {m for m in sys.modules if m.startswith('afs.')}\n"
        "names = set(dir(afs))\n"
        "missing = [n for n in afs.__all__ if n not in names]\n"
        "ver = afs.__version__\n"
        "print(json.dumps({'before': sorted(before), 'missing': missing, 'ver': bool(ver)}))\n"
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(SRC)}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["before"] == []
    assert payload["missing"] == []
    assert payload["ver"] is True


def test_builtin_command_table_matches_full_registrars() -> None:
    from afs.cli import _BUILTIN_COMMANDS, _BUILTIN_REGISTRARS

    parser = argparse.ArgumentParser(prog="afs")
    subparsers = parser.add_subparsers(dest="command")
    for mod_name, fn_name in _BUILTIN_REGISTRARS:
        mod = importlib.import_module(mod_name)
        getattr(mod, fn_name)(subparsers)

    help_by_name = {act.dest: act.help for act in subparsers._choices_actions}
    by_parser: dict[int, list[str]] = {}
    for name, sub in subparsers.choices.items():
        by_parser.setdefault(id(sub), []).append(name)

    actual = [(names[0], tuple(names[1:]), help_by_name.get(names[0])) for names in by_parser.values()]
    expected = [(name, aliases, help_text) for name, aliases, _m, _f, help_text in _BUILTIN_COMMANDS]
    assert expected == actual


def test_single_command_build_skips_unrelated_cli_modules() -> None:
    code = (
        "import json, sys\n"
        "from afs.cli import build_parser\n"
        "p = build_parser(command='doctor')\n"
        "args = p.parse_args(['doctor', '--json'])\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('afs.cli.'))\n"
        "print(json.dumps({'cmd': args.command, 'loaded': loaded, 'numpy': 'numpy' in sys.modules}))\n"
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(SRC)}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["cmd"] == "doctor"
    assert "afs.cli.doctor" in payload["loaded"]
    assert "afs.cli.training" not in payload["loaded"]
    assert "afs.cli.friendly" not in payload["loaded"]
    assert payload["numpy"] is False


def test_cli_no_history_flag_and_env_skip_log_cli_invocation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import afs.cli as cli_module

    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\nauto_discover = false\n[plugins]\nauto_discover = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("AFS_NO_CLI_HISTORY", raising=False)

    logged: list[tuple[list[str], int]] = []
    monkeypatch.setattr(
        cli_module,
        "log_cli_invocation",
        lambda argv, code: logged.append((list(argv), code)),
    )

    assert cli_module.main(["--no-history", "guide", "context"]) == 0
    assert cli_module.main(["guide", "context", "--no-history"]) == 0
    assert cli_module.main(["guide", "--no-history", "context"]) == 0
    assert logged == []

    for value in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv("AFS_NO_CLI_HISTORY", value)
        assert cli_module.main(["guide", "context"]) == 0
    assert logged == []

    monkeypatch.delenv("AFS_NO_CLI_HISTORY", raising=False)
    assert cli_module.main(["guide", "context"]) == 0
    assert len(logged) == 1
    assert logged[0][1] == 0


def test_no_history_preserves_lazy_single_command_dispatch() -> None:
    code = (
        "import json, sys\n"
        "from afs.cli import _extract_command_token, _get_subparser_action, build_parser\n"
        "tok = _extract_command_token(('--no-history', 'doctor', '--json'))\n"
        "p = build_parser(command=tok)\n"
        "sub = _get_subparser_action(p)\n"
        "a1 = p.parse_args(['--no-history', 'doctor', '--json'])\n"
        "a2 = p.parse_args(['doctor', '--no-history', '--json'])\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('afs.cli.'))\n"
        "print(json.dumps({\n"
        "    'tok': tok,\n"
        "    'choices': sorted(sub.choices.keys()) if sub else [],\n"
        "    'a1': a1.no_history,\n"
        "    'a2': a2.no_history,\n"
        "    'loaded': loaded,\n"
        "    'numpy': 'numpy' in sys.modules,\n"
        "}))\n"
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(SRC)}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["tok"] == "doctor"
    assert payload["choices"] == ["doctor", "repair"]
    assert payload["a1"] is True
    assert payload["a2"] is True
    assert "afs.cli.doctor" in payload["loaded"]
    assert "afs.cli.training" not in payload["loaded"]
    assert "afs.cli.friendly" not in payload["loaded"]
    assert payload["numpy"] is False


def test_conftest_isolates_cli_history_without_disabling_log_event(tmp_path: Path) -> None:
    from afs.history import log_event, query_events

    assert os.environ.get("AFS_NO_CLI_HISTORY") == "1"
    assert os.environ.get("AFS_HISTORY_DISABLED") is None

    context_root = tmp_path / ".context"
    (context_root / "history").mkdir(parents=True)
    event_id = log_event(
        "custom",
        "test",
        op="check",
        context_root=context_root,
    )
    assert event_id is not None
    events = query_events(context_root / "history")
    assert any(event.get("op") == "check" for event in events)
