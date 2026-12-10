"""Tests for afs coord status aggregation and slim catalog growth."""

from __future__ import annotations

import json
from pathlib import Path

from afs.cli import main
from afs.coord_status import build_coord_status, render_coord_status
from afs.manager import AFSManager
from afs.mcp.catalog import FROZEN_SLIM_MCP_TOOLS
from afs.schema import AFSConfig, GeneralConfig
from afs.tasks import TaskQueue


def _manager(tmp_path: Path) -> tuple[AFSManager, Path, Path]:
    context_root = tmp_path / "context"
    project_path = tmp_path / "project"
    project_path.mkdir()
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    manager.ensure(path=project_path, context_root=context_root)
    return manager, project_path, context_root


def test_frozen_slim_includes_swarm_coord_tools() -> None:
    assert {
        "handoff.ack",
        "approvals.list",
        "task.list",
    } <= FROZEN_SLIM_MCP_TOOLS
    assert len(FROZEN_SLIM_MCP_TOOLS) == 19


def test_build_coord_status_includes_open_tasks(tmp_path: Path) -> None:
    manager, project_path, context_path = _manager(tmp_path)
    task = TaskQueue(context_path).create("wire coord status", created_by="tester")
    status = build_coord_status(
        manager,
        context_path,
        project_path=project_path,
        agent_name="cursor",
    )
    assert status["context_path"] == str(context_path)
    assert status["agent"] == "cursor"
    assert status["pending"]["tasks"]["total"] >= 1
    ids = {item["id"] for item in status["pending"]["tasks"]["items"]}
    assert task.id in ids
    assert "agent_jobs" in status["pending"]
    assert "approvals" in status["pending"]
    text = render_coord_status(status)
    assert "AFS coord:" in text
    assert "Tasks" in text or task.id in text


def test_cli_coord_status_json(tmp_path: Path, capsys, monkeypatch) -> None:
    manager, project_path, context_path = _manager(tmp_path)
    TaskQueue(context_path).create("cli poll", created_by="tester")
    monkeypatch.chdir(project_path)
    code = main(
        [
            "coord",
            "status",
            "--path",
            str(project_path),
            "--context-root",
            str(tmp_path / "context"),
            "--agent",
            "cursor",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pending"]["tasks"]["total"] >= 1
    assert "guidance" in payload
