"""Swarm coordination profile helpers.

When swarm mode is on (``AFS_SWARM_PROFILE=1`` or active profile name ``swarm``),
accepted agreements are the default write/read surface for new agreement ops,
and doctor ensures doorbell/session registration stubs exist.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write_text, secure_mkdir
from .context_layout import AFS_STATE_DIR
from .path_safety import assert_no_linklike_components

SWARM_ENV = "AFS_SWARM_PROFILE"
SWARM_DIRNAME = "swarm"
SESSION_FILE = "session.json"
DOORBELL_FILE = "doorbell"


def is_swarm_mode(*, config: Any = None, profile_name: str | None = None) -> bool:
    raw = os.environ.get(SWARM_ENV, "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    name = (profile_name or "").strip()
    if not name and config is not None:
        try:
            from .profiles import resolve_active_profile

            name = resolve_active_profile(config).name
        except Exception:  # noqa: BLE001 - swarm detection must stay fail-open to false
            name = ""
    return name.lower() == "swarm"


def agreements_default_enabled(*, config: Any = None, profile_name: str | None = None) -> bool:
    """Accepted agreements are the default surface under swarm profile."""
    return is_swarm_mode(config=config, profile_name=profile_name)


def swarm_state_dir(context_path: Path) -> Path:
    return context_path.expanduser().resolve() / AFS_STATE_DIR / SWARM_DIRNAME


def session_registration_path(context_path: Path) -> Path:
    return swarm_state_dir(context_path) / SESSION_FILE


def doorbell_path(context_path: Path) -> Path:
    return swarm_state_dir(context_path) / DOORBELL_FILE


def ensure_swarm_registration(
    context_path: Path,
    *,
    agent: str = "",
    host: str = "cursor",
) -> dict[str, Any]:
    """Create writable session + doorbell stubs for swarm doorbell hooks."""
    root = swarm_state_dir(context_path)
    assert_no_linklike_components(root)
    secure_mkdir(root)
    assert_no_linklike_components(root, allow_missing=False)
    session_path = assert_no_linklike_components(root / SESSION_FILE, boundary=root)
    doorbell = assert_no_linklike_components(root / DOORBELL_FILE, boundary=root)
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "registered": True,
        "host": host or "cursor",
        "agent": agent or "",
        "registered_at": now,
        "updated_at": now,
    }
    if session_path.exists():
        try:
            existing = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload = {**existing, **payload, "registered_at": existing.get("registered_at") or now}
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    atomic_write_text(session_path, json.dumps(payload, indent=2) + "\n", mode=0o600)
    atomic_write_text(doorbell, f"ready {now}\n", mode=0o600)
    return {
        "session_path": str(session_path),
        "doorbell_path": str(doorbell),
        "session": payload,
    }


def read_swarm_session(context_path: Path) -> dict[str, Any]:
    path = session_registration_path(context_path)
    doorbell = doorbell_path(context_path)
    result: dict[str, Any] = {
        "registered": False,
        "session_path": str(path),
        "doorbell_path": str(doorbell),
        "doorbell_writable": False,
        "last_doorbell_at": "",
    }
    for candidate in (path, doorbell):
        try:
            assert_no_linklike_components(candidate)
        except (OSError, ValueError):
            return result
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                result["registered"] = bool(data.get("registered", True))
                result["session"] = data
                result["registered_at"] = data.get("registered_at") or ""
        except (OSError, json.JSONDecodeError, ValueError):
            result["registered"] = False
    if doorbell.exists():
        try:
            with doorbell.open("rb") as stream:
                stream.seek(max(0, doorbell.stat().st_size - 4096))
                text = stream.read(4096).decode("utf-8", errors="replace")
            result["doorbell_writable"] = os.access(doorbell, os.W_OK)
            for line in reversed(text.splitlines()):
                if line.strip():
                    # "ping ISO" or "ready ISO"
                    parts = line.split()
                    if len(parts) >= 2:
                        result["last_doorbell_at"] = parts[-1]
                    break
        except OSError:
            result["doorbell_writable"] = False
    return result
