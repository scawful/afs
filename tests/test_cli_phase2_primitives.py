"""Tests for Phase 2C CLI primitives: DAG edges, ready, query --mode, schema command, handoff scaffold."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from afs.agent_jobs import AgentJobQueue
from afs.cli import main
from afs.manager import AFSManager
from afs.mcp_server import _handle_request
from afs.schema import AFSConfig, GeneralConfig
from afs.tasks import TaskQueue
from afs.work_claims import WorkClaimStore


def _setup_context(tmp_path: Path) -> tuple[AFSManager, Path, Path]:
    ctx = tmp_path / "context"
    proj = tmp_path / "project"
    proj.mkdir()
    manager = AFSManager(config=AFSConfig(general=GeneralConfig(context_root=ctx)))
    manager.ensure(path=proj, context_root=ctx)
    return manager, proj, ctx


def test_task_dag_edges_ready_and_cli(tmp_path: Path, capsys) -> None:
    manager, proj, ctx = _setup_context(tmp_path)
    queue = TaskQueue(ctx)

    # Legacy JSON without `dependencies` still loads cleanly.
    legacy_path = ctx / "items" / "task-legacy1.json"
    legacy_path.write_text(
        json.dumps({"id": "legacy1", "title": "Old task", "status": "pending"}),
        encoding="utf-8",
    )
    loaded = queue.get("legacy1")
    assert loaded is not None
    assert loaded.dependencies == []

    # Invalid edge type fails closed.
    with pytest.raises(ValueError, match="invalid dependency type"):
        queue.create("Bad", dependencies=[{"type": "unknown", "target": "legacy1"}])

    # Create blocker via `afs tasks add`.
    assert (
        main(
            [
                "tasks",
                "add",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "Build artifact",
                "--priority",
                "1",
                "--json",
            ]
        )
        == 0
    )
    blocker = json.loads(capsys.readouterr().out)

    # Create dependent task with typed edges.
    assert (
        main(
            [
                "tasks",
                "add",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "Deploy artifact",
                "--blocks",
                blocker["id"],
                "--parent",
                "legacy1",
                "--related",
                "legacy1",
                "--discovered-from",
                blocker["id"],
                "--json",
            ]
        )
        == 0
    )
    dependent = json.loads(capsys.readouterr().out)
    assert len(dependent["dependencies"]) == 4

    # Claim legacy1 via WorkClaimStore so it is excluded from ready().
    WorkClaimStore(ctx).claim_work("alice", "task", "legacy1")
    job = AgentJobQueue(ctx).create("Verify build", "echo ok", priority=2)

    assert (
        main(
            ["tasks", "ready", "--path", str(proj), "--context-root", str(ctx), "--json"]
        )
        == 0
    )
    ready_tasks = json.loads(capsys.readouterr().out)
    assert [t["id"] for t in ready_tasks] == [blocker["id"]]

    assert (
        main(
            ["work", "ready", "--path", str(proj), "--context-root", str(ctx), "--json"]
        )
        == 0
    )
    ready_work = json.loads(capsys.readouterr().out)
    assert [(i["kind"], i["id"]) for i in ready_work["items"]] == [
        ("task", blocker["id"]),
        ("agent_job", job.id),
    ]

    # MCP work.ready also omits blocked tasks.
    mcp_resp = _handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "work.ready",
                "arguments": {"context_path": str(ctx), "kind": "task"},
            },
        },
        manager,
    )
    assert mcp_resp is not None
    assert [i["id"] for i in mcp_resp["result"]["structuredContent"]["items"]] == [
        blocker["id"]
    ]

    # Completing blocker unblocks dependent.
    queue.complete(blocker["id"])
    assert [t.id for t in queue.ready()] == [dependent["id"]]


def test_query_mode_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _manager, proj, ctx = _setup_context(tmp_path)
    (ctx / "scratchpad" / "note.md").write_text("alpha needle token\n", encoding="utf-8")

    # Default / fts mode.
    assert (
        main(
            [
                "query",
                "needle",
                "--mode",
                "fts",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "--json",
            ]
        )
        == 0
    )
    fts_payload = json.loads(capsys.readouterr().out)
    assert fts_payload["count"] >= 1

    # Memory mode.
    monkeypatch.setattr(
        "afs.memory_consolidation.search_memory",
        lambda *_a, **_kw: [{"id": "mem-1", "instruction": "use needle"}],
    )
    assert (
        main(
            [
                "query",
                "needle",
                "--mode",
                "memory",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "--json",
            ]
        )
        == 0
    )
    mem_payload = json.loads(capsys.readouterr().out)
    assert mem_payload["mode"] == "memory"
    assert mem_payload["count"] == 1

    # Hybrid & vector modes delegate to search_scoped with expected flags.
    seen_requests: list[tuple[str, bool]] = []

    class _FakeResult:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def to_dict(self) -> dict[str, object]:
            return {"mode": self._mode, "results": []}

    def _fake_search(request, **_kw):
        seen_requests.append((request.mode, request.semantic))
        return _FakeResult(request.mode)

    monkeypatch.setattr("afs.search_service.search_scoped", _fake_search)
    for mode in ("hybrid", "vector"):
        assert (
            main(
                [
                    "query",
                    "needle",
                    "--mode",
                    mode,
                    "--path",
                    str(proj),
                    "--context-root",
                    str(ctx),
                    "--json",
                ]
            )
            == 0
        )
        out = json.loads(capsys.readouterr().out)
        assert "mode" in out
    assert seen_requests == [("text", False), ("text", True)]


def test_schema_command_introspection(capsys) -> None:
    assert main(["schema", "command", "tasks", "create"]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["command"] == "tasks create"
    priority = next(opt for opt in spec["options"] if opt["dest"] == "priority")
    assert priority["choices"] == list(range(1, 11))
    assert priority["type"] == "integer"
    blocks = next(opt for opt in spec["options"] if opt["dest"] == "blocks")
    assert blocks["type"] == "array"

    assert main(["schema", "command", "tasks", "does-not-exist"]) == 2
    assert "unknown subcommand" in capsys.readouterr().err


def test_handoff_scaffold_readonly_and_write(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    ctx = tmp_path / "uncreated-context"
    subprocess.run(["git", "-C", str(proj), "init", "-q"], check=True)
    (proj / "dirty.txt").write_text("hello\n", encoding="utf-8")

    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                "not-json",
                json.dumps({"role": "user", "content": "Ship phase 2"}),
                json.dumps({"role": "assistant", "summary": "Wired DAG edges"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        main(
            [
                "handoff",
                "scaffold",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "--title",
                "Phase 2 handoff",
                "--from-transcript",
                str(transcript),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert not ctx.exists()
    assert payload["git"]["available"] is True
    assert any("dirty.txt" in line for line in payload["git"]["status"])
    assert len(payload["transcript_tail"]) == 2
    assert "# Phase 2 handoff" in payload["markdown"]

    out_file = tmp_path / "draft.md"
    assert (
        main(
            [
                "handoff",
                "scaffold",
                "--path",
                str(proj),
                "--context-root",
                str(ctx),
                "--write",
                "--output",
                str(out_file),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert out_file.is_file()
    assert "# Session handoff" in out_file.read_text(encoding="utf-8")
