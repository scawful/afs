import os
import sys

import pytest

from afs import snapshot_copy as sc


def test_independent_copy(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    src = base / "src"
    src.mkdir()
    (src / "a").write_bytes(os.urandom(65536))
    (src / "a").chmod(0o755)
    (src / "cache").mkdir()
    (src / "cache" / "escape").symlink_to(base)
    dest = base / "copy"
    info = sc.snapshot(src, dest, exclude=("cache",))
    assert not (dest / "cache").exists()
    assert info["copied"] + info["cloned"] == 1
    assert not (dest / "a").samefile(src / "a")
    assert (dest / "a").stat().st_mode == (src / "a").stat().st_mode
    (dest / "a").write_bytes(b"edit")
    assert (src / "a").stat().st_size == 65536
    for path in (dest, src / "inside", src):
        with pytest.raises(ValueError):
            sc.snapshot(src, path)
    with pytest.raises(ValueError):
        sc.snapshot(src, base / "unsafe")
    monkeypatch.setattr(sc, "_clone", lambda *_: False)
    with pytest.raises(OSError):
        sc.snapshot(src / "a", base / "required", require_clone=True)
    assert sc.snapshot(src / "a", base / "fallback")["copied"] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS APFS")
def test_real_clone(tmp_path):
    d = tmp_path.resolve()
    (d / "src").write_bytes(os.urandom(131072))
    assert sc.snapshot(d / "src", d / "out", require_clone=True)["cloned"] == 1


def test_source_changes_and_existing_symlink(tmp_path, monkeypatch):
    d = tmp_path.resolve()
    src = d / "src"
    src.write_text("before")
    (d / "link").symlink_to(d)
    with pytest.raises(ValueError):
        sc.snapshot(src, d / "link" / "copy")

    def changed(s, dest):
        dest.write_bytes(s.read_bytes())
        s.write_text("modified")
        return True

    monkeypatch.setattr(sc, "_clone", changed)
    with pytest.raises(OSError, match="mismatch"):
        sc.snapshot(src, d / "out")
