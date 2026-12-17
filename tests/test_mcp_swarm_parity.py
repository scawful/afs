"""Tests for MCP slim swarm parity, discovery, hidden aliases, and protocol updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from afs.manager import AFSManager
from afs.mcp.catalog import (
    FROZEN_SLIM_MCP_TOOLS,
    HIDDEN_ALIAS_MCP_TOOLS,
    MCP_TOOL_CATALOG_ENV,
)
from afs.mcp_server import _handle_request, build_mcp_registry
from afs.schema import AFSConfig, GeneralConfig
from afs.tasks import TaskQueue


def _make_manager(tmp_path: Path) -> tuple[AFSManager, Path, Path]:
    context_root = tmp_path / "context"
    project_path = tmp_path / "project"
    project_path.mkdir()
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    manager.ensure(path=project_path, context_root=context_root)
    return manager, context_root, project_path


def _call(
    manager: AFSManager,
    name: str,
    arguments: dict[str, Any],
    *,
    registry: Any = None,
) -> dict[str, Any]:
    response = _handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
        manager,
        registry=registry,
    )
    assert response is not None
    return response


def test_slim_catalog_budget_and_swarm_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MCP_TOOL_CATALOG_ENV, raising=False)
    monkeypatch.delenv("AFS_ALLOWED_TOOLS", raising=False)
    monkeypatch.delenv("AFS_TOOL_PROFILE", raising=False)
    monkeypatch.delenv("AFS_MCP_TOOL_NAME_STYLE", raising=False)
    manager, _ctx, _proj = _make_manager(tmp_path)
    response = _handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, manager
    )
    assert response is not None
    tools = response["result"]["tools"]
    names = {tool["name"] for tool in tools}
    assert names == FROZEN_SLIM_MCP_TOOLS
    assert len(tools) <= 28
    # Keep the slim schema payload comfortably bounded for agent prompt budgets.
    encoded_bytes = len(json.dumps(tools, ensure_ascii=True).encode("utf-8"))
    assert encoded_bytes < 24_000


def test_coord_status_and_claim_lifecycle_and_is_error(tmp_path: Path) -> None:
    manager, ctx, _proj = _make_manager(tmp_path)
    registry = build_mcp_registry(manager)

    acquired = _call(
        manager,
        "claim.acquire",
        {"context_path": str(ctx), "agent": "alice", "paths": ["src/core"]},
        registry=registry,
    )
    payload = acquired["result"]["structuredContent"]
    assert payload["agent"] == "alice"
    assert payload["fencing_token"] == 1
    claim_id = payload["claim_id"]

    # Overlapping claim from another agent returns MCP isError: true.
    conflict = _call(
        manager,
        "claim.acquire",
        {"context_path": str(ctx), "agent": "bob", "paths": ["src/core/a.py"]},
        registry=registry,
    )
    assert conflict["result"]["isError"] is True
    assert "conflict" in conflict["result"]["content"][0]["text"].lower()

    listed = _call(
        manager, "claim.list", {"context_path": str(ctx)}, registry=registry
    )
    assert [c["claim_id"] for c in listed["result"]["structuredContent"]["claims"]] == [
        claim_id
    ]

    status = _call(
        manager,
        "coord.status",
        {"context_path": str(ctx), "agent": "alice"},
        registry=registry,
    )
    assert status["result"]["structuredContent"]["pending"]["claims"]["total"] == 1

    # Stale fencing token returns isError: true.
    stale = _call(
        manager,
        "claim.release",
        {
            "context_path": str(ctx),
            "claim_id": claim_id,
            "agent": "alice",
            "fencing_token": 999,
        },
        registry=registry,
    )
    assert stale["result"]["isError"] is True

    released = _call(
        manager,
        "claim.release",
        {
            "context_path": str(ctx),
            "claim_id": claim_id,
            "agent": "alice",
            "fencing_token": 1,
        },
        registry=registry,
    )
    assert released["result"]["structuredContent"]["status"] == "released"


def test_work_ready_claim_update_roundtrip(tmp_path: Path) -> None:
    manager, ctx, _proj = _make_manager(tmp_path)
    task = TaskQueue(ctx).create("Implement widget", priority=2)
    registry = build_mcp_registry(manager)

    ready = _call(
        manager, "work.ready", {"context_path": str(ctx), "kind": "task"}, registry=registry
    )
    assert [item["id"] for item in ready["result"]["structuredContent"]["items"]] == [
        task.id
    ]

    claimed = _call(
        manager,
        "work.claim",
        {"context_path": str(ctx), "kind": "task", "work_id": task.id, "agent": "worker-1"},
        registry=registry,
    )
    assert claimed["result"]["structuredContent"]["item"]["status"] == "claimed"
    assert claimed["result"]["structuredContent"]["work_claim"]["fencing_token"] == 1

    ready_after = _call(
        manager, "work.ready", {"context_path": str(ctx), "kind": "task"}, registry=registry
    )
    assert ready_after["result"]["structuredContent"]["items"] == []

    updated = _call(
        manager,
        "work.update",
        {
            "context_path": str(ctx),
            "kind": "task",
            "work_id": task.id,
            "status": "done",
            "result": {"ok": True},
        },
        registry=registry,
    )
    assert updated["result"]["structuredContent"]["item"]["status"] == "done"


def test_afs_discover_hidden_aliases_and_feature_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MCP_TOOL_CATALOG_ENV, raising=False)
    monkeypatch.setenv("AFS_ENABLE_TRAINING", "0")
    monkeypatch.setenv("AFS_ENABLE_EMBEDDINGS", "0")
    manager, ctx, _proj = _make_manager(tmp_path)
    registry = build_mcp_registry(manager)

    # Full tools/list hides duplicate aliases and disabled feature tools.
    monkeypatch.setenv(MCP_TOOL_CATALOG_ENV, "full")
    full_resp = _handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, manager, registry=registry
    )
    assert full_resp is not None
    full_names = {tool["name"] for tool in full_resp["result"]["tools"]}
    assert not HIDDEN_ALIAS_MCP_TOOLS.intersection(full_names)
    assert "training.antigravity.status" not in full_names
    assert "embeddings.index" not in full_names

    # Enabling feature flags exposes the gated tools in full mode.
    monkeypatch.setenv("AFS_ENABLE_TRAINING", "1")
    monkeypatch.setenv("AFS_ENABLE_EMBEDDINGS", "1")
    enabled_resp = _handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, manager, registry=registry
    )
    assert enabled_resp is not None
    enabled_names = {tool["name"] for tool in enabled_resp["result"]["tools"]}
    assert "training.antigravity.status" in enabled_names
    assert "embeddings.index" in enabled_names

    # afs.discover returns non-alias matches and omits hidden aliases.
    monkeypatch.delenv(MCP_TOOL_CATALOG_ENV, raising=False)
    discovered = _call(
        manager,
        "afs.discover",
        {"query": "replay", "include_schema": True, "limit": 5},
        registry=registry,
    )
    found = discovered["result"]["structuredContent"]["tools"]
    assert any(item["name"] == "session.replay" for item in found)
    assert all("inputSchema" in item for item in found)

    no_aliases = _call(
        manager, "afs.discover", {"domain": "hivemind"}, registry=registry
    )
    assert no_aliases["result"]["structuredContent"]["tools"] == []

    # Hidden hivemind.* alias remains callable by name.
    sent = _call(
        manager,
        "hivemind.send",
        {
            "context_path": str(ctx),
            "from": "alice",
            "type": "status",
            "payload": {"msg": "still works"},
        },
        registry=registry,
    )
    assert sent["result"]["structuredContent"]["from"] == "alice"


def test_resources_templates_list(tmp_path: Path) -> None:
    manager, _ctx, _proj = _make_manager(tmp_path)
    response = _handle_request(
        {"jsonrpc": "2.0", "id": 7, "method": "resources/templates/list"}, manager
    )
    assert response is not None
    templates = response["result"]["resourceTemplates"]
    assert any(
        tpl["uriTemplate"] == "afs://context/{path}/{view}" for tpl in templates
    )
