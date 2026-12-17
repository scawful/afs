"""Tests never write the real agent registry (see the autouse fixture in conftest.py)."""

from __future__ import annotations

from pathlib import Path

from afs.agent_registry import AgentRegistry, agent_registry_path


def test_agent_registry_path_is_per_test(tmp_path: Path) -> None:
    isolated = (tmp_path / "isolated-agent-registry.json").resolve()
    assert agent_registry_path() == isolated
    assert agent_registry_path() != (Path.home() / ".afs" / "agent_registry.json").resolve()


def test_default_registry_writes_land_in_tmp(tmp_path: Path) -> None:
    registry = AgentRegistry()
    assert registry.path == (tmp_path / "isolated-agent-registry.json").resolve()
