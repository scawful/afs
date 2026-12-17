"""Core AFS helpers."""

from __future__ import annotations

import os
from pathlib import Path

from .schema import AFSConfig


def _context_authorizes_path(context_root: Path, path: Path) -> bool:
    """Keep central v2 discovery behind the project registry boundary."""

    from .context_layout import LAYOUT_VERSION, detect_layout_version

    if detect_layout_version(context_root) != LAYOUT_VERSION:
        return True
    from .project_registry import ProjectRegistry

    try:
        return ProjectRegistry(context_root).resolve(path) is not None
    except (OSError, ValueError):
        return False


def find_root(start_dir: Path | None = None) -> Path | None:
    """Find a .context directory by walking upward."""
    if start_dir is None:
        start_dir = Path.cwd()
    current = start_dir.resolve()
    for parent in [current, *current.parents]:
        candidate = parent / ".context"
        if candidate.exists() and candidate.is_dir():
            if _context_authorizes_path(candidate, current):
                return candidate
            continue
        if (parent / "afs.toml").exists():
            return parent / ".context"
    return None


def worktree_main_root(marker: Path) -> Path | None:
    """Map a linked worktree's ``.git`` file to its main checkout.

    Reads the link instead of running git because the message hook calls this
    after every tool call. Submodules, bare repositories and unreadable links
    have no main checkout here and return ``None``.
    """
    try:
        text = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    raw_gitdir = text.removeprefix("gitdir:").strip()
    if not raw_gitdir:
        return None
    # Git can write the link relative to the worktree (worktree.useRelativePaths).
    gitdir = Path(os.path.normpath(marker.parent / raw_gitdir))
    if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
        return None
    return gitdir.parent.parent.parent


def find_existing_root(start_dir: Path | None = None) -> Path | None:
    """Find the existing .context directory for a path.

    The nearest one found by walking upward wins, with one exception: a linked
    git worktree uses its main checkout's .context when the walk only finds the
    home context or one that also covers the main checkout (for example
    ``~/src/.context``).
    """
    if start_dir is None:
        start_dir = Path.cwd()
    current = start_dir.resolve()
    main_root: Path | None = None
    found: Path | None = None
    for parent in [current, *current.parents]:
        candidate = parent / ".context"
        if candidate.exists() and candidate.is_dir():
            # A central v2 root (commonly ~/.context) is not inherited merely
            # because a checkout lives below its parent directory.  Only a
            # registered project may resolve it.
            if _context_authorizes_path(candidate, current):
                found = candidate
                break
        if main_root is None and (parent / ".git").is_file():
            main_root = worktree_main_root(parent / ".git")
    if main_root is None:
        return found
    main_root = main_root.resolve()
    if (
        found is not None
        and not main_root.is_relative_to(found.parent)
        and found.parent != Path.home().resolve()
    ):
        return found
    main_context = main_root / ".context"
    if main_context.is_dir() and _context_authorizes_path(main_context, current):
        return main_context
    return found


def resolve_context_root(config: AFSConfig | None, linked_root: Path | None) -> Path:
    """Resolve the active context root for this machine."""
    env_root = os.environ.get("AFS_CONTEXT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    if linked_root:
        return linked_root.resolve()
    if config:
        return config.general.context_root
    return (Path.home() / ".context").resolve()
