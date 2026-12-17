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


def test_claim_fencing_token_and_release_guards(tmp_path: Path) -> None:
    import sqlite3

    from afs.state_machines import InvalidStateTransition

    store = ClaimStore(_context(tmp_path))
    assert store.list_active() == []
    assert not store.path.exists()

    first = store.claim("alice", ["src/a"], lease_seconds=60)
    assert first.fencing_token == 1
    assert first.to_dict()["fencing_token"] == 1

    # Same-agent merge bumps the fencing token; stale token is rejected.
    merged = store.claim("alice", ["src/a/sub"], lease_seconds=60)
    assert merged.claim_id == first.claim_id
    assert merged.fencing_token == 2
    with pytest.raises(ClaimConflict):
        store.renew(first.claim_id, agent="alice", fencing_token=1)
    with pytest.raises(ClaimConflict):
        store.release(first.claim_id, agent="alice", fencing_token=1)

    renewed = store.renew(first.claim_id, agent="alice", fencing_token=2)
    assert renewed.fencing_token == 2

    released = store.release(first.claim_id, agent="alice", fencing_token=2)
    assert released.status == "released"
    with pytest.raises(InvalidStateTransition):
        store.release(first.claim_id, agent="alice")

    # Expired claim cannot be released.
    expiring = store.claim("bob", ["src/b"], lease_seconds=60)
    assert expiring.fencing_token == 3
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    conn = sqlite3.connect(str(store.path))
    conn.execute(
        "UPDATE claims SET lease_until=? WHERE claim_id=?",
        (past, expiring.claim_id),
    )
    conn.commit()
    conn.close()
    with pytest.raises(InvalidStateTransition):
        store.release(expiring.claim_id, agent="bob")


def test_claim_v1_readonly_and_migration(tmp_path: Path) -> None:
    import sqlite3

    store = ClaimStore(_context(tmp_path))
    store.state_dir.mkdir(parents=True, exist_ok=True)
    future = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    conn = sqlite3.connect(str(store.path))
    conn.executescript(
        f"""
        CREATE TABLE claims (
            claim_id TEXT PRIMARY KEY,
            agent TEXT NOT NULL,
            repo TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            paths_json TEXT NOT NULL,
            lease_until TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO claims VALUES (
            'claim-old', 'alice', '', '', '["src/old"]', '{future}',
            'active', '{future}', '{future}'
        );
        PRAGMA user_version = 1;
        """
    )
    conn.close()

    active = store.list_active()
    assert [c.claim_id for c in active] == ["claim-old"]
    assert active[0].fencing_token == 0

    new_claim = store.claim("bob", ["src/new"])
    assert new_claim.fencing_token == 1
    conn = sqlite3.connect(str(store.path))
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    conn.close()
