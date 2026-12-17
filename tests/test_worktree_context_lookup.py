"""Context lookup from linked git worktrees that carry no ``.context`` of their own."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from afs.context_layout import scaffold_v2
from afs.core import find_existing_root
from afs.message_doorbell import resolve_message_bus

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = (tmp_path / "home").resolve()
    (home / ".context").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name in list(os.environ):
        if name.startswith(("AFS_", "GIT_")):
            monkeypatch.delenv(name)
    return home


@pytest.fixture
def main_checkout(home: Path) -> Path:
    main = home / "src" / "repo"
    main.mkdir(parents=True)
    _git(main, "init", "-q")
    _git(main, "commit", "-q", "--allow-empty", "-m", "start")
    project_context = home / ".context" / "projects" / "repo"
    project_context.mkdir(parents=True)
    (main / ".context").symlink_to(project_context, target_is_directory=True)
    return main


def _worktree(main: Path, path: Path) -> Path:
    _git(main, "worktree", "add", "-q", "--detach", str(path))
    return path


def test_linked_worktree_uses_main_checkout_context(home: Path, main_checkout: Path) -> None:
    worktree = _worktree(main_checkout, home / ".codex" / "worktrees" / "7c3e" / "repo")
    nested = worktree / "a" / "b"
    nested.mkdir(parents=True)

    assert find_existing_root(worktree) == main_checkout / ".context"
    assert find_existing_root(nested) == main_checkout / ".context"


def test_main_checkout_beats_a_shared_parent_context(home: Path, main_checkout: Path) -> None:
    # ~/src/.context covers every repo below it, so it is no more specific than home.
    (home / "src" / ".context").mkdir()
    worktree = _worktree(main_checkout, home / "src" / "repo-worktrees" / "topic")

    assert find_existing_root(worktree) == main_checkout / ".context"


def test_worktree_outside_home_uses_main_checkout_context(
    tmp_path: Path, main_checkout: Path
) -> None:
    worktree = _worktree(main_checkout, tmp_path.resolve() / "elsewhere")

    assert find_existing_root(worktree) == main_checkout / ".context"


def test_home_context_yields_to_a_main_checkout_outside_home(home: Path, tmp_path: Path) -> None:
    main = tmp_path.resolve() / "volume" / "repo"
    (main / ".context").mkdir(parents=True)
    _git(main, "init", "-q")
    _git(main, "commit", "-q", "--allow-empty", "-m", "start")
    worktree = _worktree(main, home / "worktrees" / "repo")

    assert find_existing_root(worktree) == main / ".context"


def test_relative_worktree_link_uses_main_checkout_context(
    home: Path, main_checkout: Path
) -> None:
    worktree = _worktree(main_checkout, home / ".codex" / "repo")
    gitdir = (worktree / ".git").read_text(encoding="utf-8").removeprefix("gitdir:").strip()
    relative = os.path.relpath(gitdir, worktree)
    (worktree / ".git").write_text(f"gitdir: {relative}\n", encoding="utf-8")

    assert find_existing_root(worktree) == main_checkout / ".context"


def test_explicit_worktree_context_wins(home: Path, main_checkout: Path) -> None:
    worktree = _worktree(main_checkout, home / ".codex" / "repo")
    own = home / ".context" / "projects" / "own"
    own.mkdir()
    (worktree / ".context").symlink_to(own, target_is_directory=True)

    assert find_existing_root(worktree) == worktree / ".context"


def test_context_dedicated_to_the_worktree_folder_wins(home: Path, main_checkout: Path) -> None:
    group = home / "src" / "repo-worktrees"
    (group / ".context").mkdir(parents=True)
    worktree = _worktree(main_checkout, group / "topic")

    assert find_existing_root(worktree) == group / ".context"


def test_main_checkout_without_context_keeps_the_normal_result(
    home: Path, main_checkout: Path
) -> None:
    (main_checkout / ".context").unlink()
    worktree = _worktree(main_checkout, home / ".codex" / "repo")

    assert find_existing_root(worktree) == home / ".context"


def test_folders_that_are_not_linked_worktrees_keep_the_normal_result(
    home: Path, main_checkout: Path
) -> None:
    plain = home / "plain"
    plain.mkdir()
    broken = home / "broken"
    broken.mkdir()
    (broken / ".git").write_text("not a git link\n", encoding="utf-8")
    empty_link = home / ".git" / "worktrees" / "empty-link"
    empty_link.mkdir(parents=True)
    (empty_link / ".git").write_text("gitdir:   \n", encoding="utf-8")
    clone = home / "clone"
    _git(home, "clone", "-q", str(main_checkout), str(clone))

    for folder in (plain, broken, empty_link, clone):
        assert find_existing_root(folder) == home / ".context"
    assert find_existing_root(main_checkout) == main_checkout / ".context"


def test_unregistered_worktree_does_not_inherit_a_v2_project_context(
    home: Path, main_checkout: Path
) -> None:
    (main_checkout / ".context").unlink()
    scaffold_v2(main_checkout / ".context")
    worktree = _worktree(main_checkout, home / ".codex" / "repo")

    assert find_existing_root(worktree) == home / ".context"


def test_worktree_receives_messages_sent_from_the_main_checkout(
    home: Path, main_checkout: Path
) -> None:
    worktree = _worktree(main_checkout, home / ".codex" / "repo")
    sent = resolve_message_bus(main_checkout).send(
        "codex", "blocker", {"text": "build withdrawn"}, to="claude"
    )

    inbox = resolve_message_bus(worktree).inbox("claude")

    assert [entry["id"] for entry in inbox] == [sent.id]
