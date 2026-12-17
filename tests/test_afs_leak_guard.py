"""Tests for scripts/harness/afs-leak-guard."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "scripts" / "harness" / "afs-leak-guard"
ZERO_OID = "0" * 40


def _run_guard(
    args: list[str],
    *,
    cwd: Path,
    stdin: str = "",
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(cwd),
    }
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(GUARD), *args],
        cwd=str(cwd),
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _git(cwd: Path, *args: str) -> str:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(cwd),
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def _write_patterns(path: Path) -> Path:
    path.write_text(
        "# Comment line to ignore\n\nSECRET_TOKEN_[A-Z]+\nFORBIDDEN_HOST_EXAMPLE\n",
        encoding="utf-8",
    )
    return path


def test_missing_patterns_file_behavior(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.txt"

    ok = _run_guard(["--mode", "stdin", "--patterns", str(missing)], cwd=tmp_path)
    assert ok.returncode == 0
    assert ok.stderr == ""

    fail = _run_guard(
        ["--mode", "stdin", "--patterns", str(missing), "--require-patterns"],
        cwd=tmp_path,
    )
    assert fail.returncode == 1
    assert "patterns file not found" in fail.stderr


def test_stdin_diff_blocks_added_and_ignores_removed_and_context(tmp_path: Path) -> None:
    patterns = _write_patterns(tmp_path / "deny.txt")

    clean_diff = (
        "diff --git a/demo.py b/demo.py\n"
        "--- a/demo.py\n"
        "+++ b/demo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " keep = 'SECRET_TOKEN_XYZ'\n"
        "-old = 'FORBIDDEN_HOST_EXAMPLE'\n"
        "+new = 'harmless_value'\n"
    )
    res_clean = _run_guard(
        ["--mode", "stdin", "--patterns", str(patterns)],
        cwd=tmp_path,
        stdin=clean_diff,
    )
    assert res_clean.returncode == 0

    bad_diff = (
        "diff --git a/demo.py b/demo.py\n"
        "--- a/demo.py\n"
        "+++ b/demo.py\n"
        "@@ -10,0 +11,2 @@\n"
        "+safe = 1\n"
        "+leaked = 'secret_token_xyz'\n"
    )
    res_bad = _run_guard(
        ["--mode", "stdin", "--patterns", str(patterns)],
        cwd=tmp_path,
        stdin=bad_diff,
    )
    assert res_bad.returncode == 1
    assert "demo.py:12" in res_bad.stderr
    assert "SECRET_TOKEN_[A-Z]+" in res_bad.stderr


def test_pre_commit_and_pre_push_in_temp_git_repo(tmp_path: Path) -> None:
    patterns = _write_patterns(tmp_path / "deny.txt")
    remote = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    remote.mkdir()
    repo.mkdir()

    _git(remote, "init", "--bare", "-b", "main")
    _git(repo, "init", "-b", "main")
    _git(repo, "remote", "add", "origin", str(remote))

    (repo / "notes.txt").write_text("initial line\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-m", "initial commit")
    _git(repo, "push", "-u", "origin", "main")
    base_oid = _git(repo, "rev-parse", "HEAD")

    # Pre-commit ignores unstaged matches, blocks staged matches.
    (repo / "notes.txt").write_text("initial line\nSECRET_TOKEN_ABC\n", encoding="utf-8")
    assert _run_guard(["--mode", "pre-commit", "--patterns", str(patterns)], cwd=repo).returncode == 0

    _git(repo, "add", "notes.txt")
    blocked = _run_guard(["--mode", "pre-commit", "--patterns", str(patterns)], cwd=repo)
    assert blocked.returncode == 1
    assert "notes.txt:2" in blocked.stderr

    # Commit the secret on a new branch and verify pre-push (--not --remotes) catches it.
    _git(repo, "checkout", "-b", "feature/leak")
    _git(repo, "commit", "-m", "add feature file")
    leak_oid = _git(repo, "rev-parse", "HEAD")

    push_new_leak = f"refs/heads/feature/leak {leak_oid} refs/heads/feature/leak {ZERO_OID}\n"
    res_new_leak = _run_guard(
        ["--mode", "pre-push", "--patterns", str(patterns)],
        cwd=repo,
        stdin=push_new_leak,
    )
    assert res_new_leak.returncode == 1
    assert "notes.txt:2" in res_new_leak.stderr

    # New branch with clean diff passes, even though feature/leak exists locally.
    _git(repo, "checkout", "main")
    _git(repo, "checkout", "-b", "feature/clean")
    (repo / "clean.txt").write_text("all clear\n", encoding="utf-8")
    _git(repo, "add", "clean.txt")
    _git(repo, "commit", "-m", "add clean file")
    clean_oid = _git(repo, "rev-parse", "HEAD")

    push_new_clean = f"refs/heads/feature/clean {clean_oid} refs/heads/feature/clean {ZERO_OID}\n"
    res_new_clean = _run_guard(
        ["--mode", "pre-push", "--patterns", str(patterns)],
        cwd=repo,
        stdin=push_new_clean,
    )
    assert res_new_clean.returncode == 0

    # Existing remote ref update catches leak in commit message too.
    (repo / "clean2.txt").write_text("still clear\n", encoding="utf-8")
    _git(repo, "add", "clean2.txt")
    _git(repo, "commit", "-m", "mention FORBIDDEN_HOST_EXAMPLE in log")
    msg_oid = _git(repo, "rev-parse", "HEAD")

    push_update = f"refs/heads/main {msg_oid} refs/heads/main {base_oid}\n"
    res_msg = _run_guard(
        ["--mode", "pre-push", "--patterns", str(patterns)],
        cwd=repo,
        stdin=push_update,
    )
    assert res_msg.returncode == 1
    assert f"commit:{msg_oid[:10]}" in res_msg.stderr

    # Branch deletion is ignored.
    push_delete = f"(delete) {ZERO_OID} refs/heads/feature/clean {clean_oid}\n"
    assert (
        _run_guard(["--mode", "pre-push", "--patterns", str(patterns)], cwd=repo, stdin=push_delete).returncode
        == 0
    )
