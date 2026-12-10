#!/usr/bin/env python3
"""Exercise a wheel-installed AFS through the same CLI and MCP a user runs."""

from __future__ import annotations

import json
import os
import subprocess
import sysconfig
import tempfile
from pathlib import Path


def run_workflow(root: Path, repo: Path) -> None:
    bin_dir = Path(sysconfig.get_path("scripts"))
    afs = bin_dir / ("afs.exe" if os.name == "nt" else "afs")
    env = {key: value for key, value in os.environ.items() if not key.startswith("AFS_")}
    env.pop("PYTHONPATH", None)
    env.update({
        "AFS_CONFIG_HOME": str(root / "afs config"),
        "AFS_CONTEXT_ROOT": str(root / "afs shared"),
        "PYTHONUTF8": "1",
    })
    workspace = root / "project with spaces"
    workspace.mkdir()
    config_file = workspace / "afs.toml"
    context = workspace / ".context"

    def run(*args: str, cwd: Path = workspace, status: int = 0, stdin: str | None = None) -> str:
        result = subprocess.run(
            [str(afs), *args], cwd=cwd, env=env, input=stdin,
            encoding="utf-8", errors="replace", capture_output=True, timeout=45, check=False,
        )
        if result.returncode != status:
            raise RuntimeError(
                f"afs {list(args)} returned {result.returncode}, expected {status}\n"
                f"{result.stdout}\n{result.stderr}"
            )
        return result.stdout

    setup = ("setup", "--workspace", str(workspace), "--yes", "--json")
    plan = json.loads(run(*setup, cwd=root))
    assert Path(plan["context_root"]) == context
    assert not config_file.exists() and not context.exists()
    receipt = json.loads(run(*setup, "--apply", cwd=root))
    assert receipt["status"] == "completed"
    assert config_file.is_file() and (context / "scratchpad").is_dir()
    assert not list(context.rglob("context_index.sqlite3"))

    task = json.loads(run("tasks", "create", "Review kickoff notes", "--due", "2027-01-15", "--json"))
    run("tasks", "claim", task["id"], "--agent", "coordinator")
    conflict = json.loads(run("tasks", "claim", task["id"], "--agent", "other", "--json", status=1))
    assert conflict["existing"]["claimant"] == "coordinator"
    pending = json.loads(run("coord", "status", "--agent", "coordinator", "--json"))["pending"]
    assert any(entry["id"] == task["id"] for entry in pending["tasks"]["items"])
    assert any(entry["work_id"] == task["id"] for entry in pending["work_claims"]["items"])
    due = json.loads(run("tasks", "list", "--due-by", "2027-01-15", "--json"))
    assert [entry["id"] for entry in due] == [task["id"]]
    run("tasks", "complete", task["id"])
    assert json.loads(run("tasks", "list", "--due-by", "2027-01-15", "--json")) == []

    note = context / "scratchpad" / "state.md"
    note.write_text("Preserve this workspace through the upgrade.\n", encoding="utf-8")
    original_config = config_file.read_bytes()
    original_note = note.read_bytes()
    work_extension = repo / "extensions" / "example_work"
    hello_extension = repo / "examples" / "extension_hello_world"
    manifest = json.loads(run("plugins", "--manifest", str(work_extension), "--json"))
    assert manifest["context_sources"] == ["example_work_tasks"]
    env["AFS_EXTENSION_DIRS"] = os.pathsep.join(map(str, (work_extension, hello_extension)))
    env["AFS_ENABLED_EXTENSIONS"] = "example_work,afs_hello_extension"
    check = json.loads(run("plugins", "--check", "--json"))
    assert not check["extension_errors"] and len(check["extensions"]) == 2
    assert run("hello-extension").strip() == "hello from an AFS extension"
    source = json.loads(run("sources", "sync", "--provider", "example_work_tasks", "--json", "--apply"))
    assert len(source["records"]) == 1
    assert "Review kickoff notes" in Path(source["target_dir"], "task-kickoff-review.md").read_text(
        encoding="utf-8"
    )

    upgrade = json.loads(run(*setup, "--upgrade", "--apply", cwd=root))
    assert upgrade["status"] == "completed"
    assert config_file.read_bytes() == original_config and note.read_bytes() == original_note
    assert not list(context.rglob("context_index.sqlite3"))
    assert json.loads(run(*setup, "--upgrade", "--apply", "--rebuild-index", cwd=root))["status"] == "completed"

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "context.query", "arguments": {"query": "preserve", "auto_index": False}},
        },
    ]
    output = run("mcp", "serve", "--tool-catalog", "core",
                 stdin="".join(json.dumps(request) + "\n" for request in requests))
    catalog, result = [json.loads(line)["result"] for line in output.splitlines()]
    assert {tool["name"] for tool in catalog["tools"]} == {
        "context.status", "context.query", "context.read", "context.list", "context.write",
    }
    assert any(entry["relative_path"] == "state.md" for entry in result["structuredContent"]["entries"])

    env["AFS_ENABLED_EXTENSIONS"] += ",missing_adapter"
    failed = json.loads(run(*setup, "--upgrade", "--apply", cwd=root, status=1))
    assert failed["failed_step"] == "Validate extension manifests"
    assert "missing_adapter" in failed["error"]
    print("Installed setup, task coordination, extension CLI and source, and upgrade/MCP passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="afs installed workflow ") as temp:
        run_workflow(Path(temp).resolve(), Path(__file__).resolve().parents[1])
