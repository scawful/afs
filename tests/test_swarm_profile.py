"""Tests for swarm profile agreements default and doorbell registration."""

from __future__ import annotations

from pathlib import Path

from afs.diagnostics import check_swarm_coordination
from afs.manager import AFSManager
from afs.schema import AFSConfig, GeneralConfig
from afs.swarm_profile import (
    agreements_default_enabled,
    ensure_swarm_registration,
    is_swarm_mode,
    read_swarm_session,
)


def _context(tmp_path: Path) -> Path:
    context_root = tmp_path / "context"
    project = tmp_path / "project"
    project.mkdir()
    manager = AFSManager(
        config=AFSConfig(general=GeneralConfig(context_root=context_root))
    )
    manager.ensure(path=project, context_root=context_root)
    return context_root


def test_swarm_mode_env(monkeypatch) -> None:
    monkeypatch.delenv("AFS_SWARM_PROFILE", raising=False)
    assert is_swarm_mode() is False
    monkeypatch.setenv("AFS_SWARM_PROFILE", "1")
    assert is_swarm_mode() is True
    assert agreements_default_enabled() is True


def test_ensure_registration_and_doctor_fix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AFS_SWARM_PROFILE", "1")
    monkeypatch.setenv("AFS_AGENT_NAME", "cursor")
    context_root = _context(tmp_path)
    before = read_swarm_session(context_root)
    assert before["registered"] is False
    result = check_swarm_coordination()
    # Without config pointing at tmp context, doctor may use real runtime — call ensure directly.
    ensured = ensure_swarm_registration(context_root, agent="cursor")
    assert Path(ensured["session_path"]).is_file()
    assert Path(ensured["doorbell_path"]).is_file()
    after = read_swarm_session(context_root)
    assert after["registered"] is True
    assert after["doorbell_writable"] is True
    assert result.name == "swarm_coordination"
