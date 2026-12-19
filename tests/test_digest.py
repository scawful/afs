"""Unit and CLI tests for read-only `afs digest`."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from afs.agent_jobs import AgentJobQueue
from afs.cli import main as cli_main
from afs.context_layout import scaffold_v2
from afs.digest import (
    DigestRequest,
    build_activity_digest,
    render_digest_markdown,
    render_digest_text,
    summarize_digest_via_endpoint,
)
from afs.project_registry import ProjectRegistry
from afs.scratchpad import ScratchpadStore


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def test_digest_v1_read_only_and_stewardship(tmp_path: Path) -> None:
    ctx = tmp_path / ".context"
    ctx.mkdir()
    (ctx / "scratchpad").mkdir()
    (ctx / "scratchpad" / "state.md").write_text("# State\nActive work\n", encoding="utf-8")

    # Seed one failed agent job
    queue = AgentJobQueue(ctx)
    job = queue.create("Broken nightly job", prompt="run check")
    queue.move(job.id, "failed")

    before = _snapshot_tree(ctx)
    digest = build_activity_digest(DigestRequest(context_root=ctx, days=7))
    after = _snapshot_tree(ctx)

    # Strictly read-only
    assert before == after
    assert digest.read_only is True
    assert digest.layout_version == 1
    assert digest.jobs["included"] is True
    assert digest.jobs["counts"].get("failed") == 1
    assert any(s.category == "jobs" for s in digest.stewardship)
    assert "AFS Activity Digest" in render_digest_text(digest)
    assert "# AFS Activity Digest" in render_digest_markdown(digest)


def test_digest_v2_scope_isolation(tmp_path: Path) -> None:
    ctx = tmp_path / "central_context"
    scaffold_v2(ctx)

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    registry = ProjectRegistry(ctx)
    rec_a = registry.register(proj_a)
    rec_b = registry.register(proj_b)

    ScratchpadStore(ctx, scope_id=rec_a.scope_id).create(
        title="Alpha Draft", body="Project A only"
    )
    ScratchpadStore(ctx, scope_id=rec_b.scope_id).create(
        title="Beta Draft", body="Project B secret"
    )

    before = _snapshot_tree(ctx)
    digest_a = build_activity_digest(DigestRequest(context_root=ctx, project_path=proj_a))
    after = _snapshot_tree(ctx)

    assert before == after
    titles = [d["title"] for d in digest_a.scratchpad["active_drafts"]]
    assert "Alpha Draft" in titles
    assert "Beta Draft" not in titles
    assert digest_a.jobs["included"] is False

    # Common scope includes shared jobs queue
    digest_common = build_activity_digest(
        DigestRequest(context_root=ctx, project_path=proj_a, common=True)
    )
    assert digest_common.scope_id == "common"
    assert digest_common.jobs["included"] is True


def test_digest_cli_json_and_optional_magi_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = tmp_path / ".context"
    ctx.mkdir()
    (ctx / "scratchpad").mkdir()

    rc = cli_main(["digest", "--context-root", str(ctx), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["read_only"] is True
    assert payload["window_days"] == 7

    # Spin up tiny loopback fake MAGI router for opt-in --summarize-url
    received: dict[str, Any] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            received["strategy"] = self.headers.get("X-MAGI-Strategy")
            received["auth"] = self.headers.get("Authorization")
            received["body"] = json.loads(self.rfile.read(size))
            out = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "1) Active Pulse: quiet.\n2) Needs Attention: none.",
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("MAGI_TOKEN_JUSTIN", "tok-test")
        digest = build_activity_digest(DigestRequest(context_root=ctx))
        summary = summarize_digest_via_endpoint(
            digest,
            endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="robin-fast",
            strategy="local-only",
        )
        assert "Active Pulse" in summary
        assert received["strategy"] == "local-only"
        assert received["auth"] == "Bearer tok-test"
        assert received["body"]["model"] == "robin-fast"
    finally:
        srv.shutdown()
        srv.server_close()
