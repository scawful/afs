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
