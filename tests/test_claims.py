"""Tests for path/repo ClaimStore."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from afs.claims import ClaimConflict, ClaimStore, paths_overlap
from afs.cli import main
from afs.coord_status import build_coord_status
from afs.manager import AFSManager
from afs.schema import AFSConfig, GeneralConfig


def _context(tmp_path: Path) -> Path:
    context_root = tmp_path / "context"
    project = tmp_path / "project"
    project.mkdir()
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    manager.ensure(path=project, context_root=context_root)
    return context_root


def test_paths_overlap_prefix_and_exact() -> None:
    assert paths_overlap(["src/afs"], ["src/afs/claims.py"])
    assert paths_overlap(["a/b"], ["a/b"])
    assert not paths_overlap(["src/a"], ["src/b"])


def test_claim_conflict_and_same_agent_merge(tmp_path: Path) -> None:
    store = ClaimStore(_context(tmp_path))
    first = store.claim("cursor", ["src/afs"], repo="lab/afs", branch="main")
    assert first.status == "active"
    with pytest.raises(ClaimConflict):
        store.claim("codex", ["src/afs/claims.py"])
    merged = store.claim("cursor", ["src/afs/cli"])
    assert merged.claim_id == first.claim_id
    assert "src/afs" in (merged.paths or [])
    assert "src/afs/cli" in (merged.paths or [])


def test_claim_expire_renew_release(tmp_path: Path, monkeypatch) -> None:
    store = ClaimStore(_context(tmp_path))
    claim = store.claim("cursor", ["docs"], lease_seconds=60)
    renewed = store.renew(claim.claim_id, agent="cursor", lease_seconds=120)
    assert renewed.lease_until != claim.lease_until
    # Force expiry by rewriting lease_until into the past.
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    import sqlite3

    conn = sqlite3.connect(str(store.path))
    conn.execute(
        "UPDATE claims SET lease_until=? WHERE claim_id=?",
        (past, claim.claim_id),
    )
    conn.commit()
    conn.close()
    assert store.list_active() == []
    again = store.claim("codex", ["docs"])
    assert again.agent == "codex"
    released = store.release(again.claim_id, agent="codex")
    assert released.status == "released"


def test_coord_status_includes_claims(tmp_path: Path) -> None:
    context_root = _context(tmp_path)
    store = ClaimStore(context_root)
    store.claim("cursor", ["src/x"])
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    status = build_coord_status(
        manager, context_root, project_path=tmp_path / "project", agent_name="cursor"
    )
    assert status["pending"]["claims"]["total"] >= 1


def test_cli_claims_roundtrip(tmp_path: Path, capsys) -> None:
    context_root = _context(tmp_path)
    project = tmp_path / "project"
    code = main(
        [
            "claims",
            "claim",
            "--path",
            str(project),
            "--context-root",
            str(context_root),
            "--agent",
            "cursor",
            "src/afs",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["agent"] == "cursor"
    code = main(
        [
            "claims",
            "list",
            "--path",
            str(project),
            "--context-root",
            str(context_root),
            "--json",
        ]
    )
    assert code == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["claims"]
