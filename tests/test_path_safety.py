"""Path safety helpers, including Windows junction / extended-path forms."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from afs.path_safety import (
    _normalize_windows_path_text,
    assert_no_linklike_components,
    is_linklike,
    lexical_absolute,
    path_is_linklike,
)


def test_lexical_absolute_strips_extended_prefix() -> None:
    assert _normalize_windows_path_text(r"\\?\C:\Users\x") == r"C:\Users\x"
    assert _normalize_windows_path_text(r"\\?\UNC\server\share") == r"\\server\share"
    if os.name == "nt":
        extended = Path("\\\\?\\" + str(Path.cwd()))
        assert lexical_absolute(extended) == Path.cwd()


@pytest.mark.skipif(os.name != "nt", reason="requires a native Windows junction")
def test_junction_rejected(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(link), str(target)], check=True)
    try:
        with pytest.raises(ValueError, match="symbolic link|reparse"):
            assert_no_linklike_components(link / "child", boundary=tmp_path)
    finally:
        link.rmdir()


def test_symlink_rejected(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="symbolic link|reparse"):
        assert_no_linklike_components(link / "child", boundary=tmp_path)


def test_path_is_linklike_false_for_regular(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    assert path_is_linklike(file_path) is False
    assert is_linklike(os.lstat(file_path)) is False
