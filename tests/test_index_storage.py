from pathlib import Path

import pytest

from afs.index_storage import fsync_file


def test_flush_generated_index_does_not_truncate_or_create_a_file(tmp_path: Path) -> None:
    path = tmp_path / "live index.sqlite"
    with pytest.raises(FileNotFoundError):
        fsync_file(path)
    assert not path.exists()
    payload = b"before publication\x00"
    path.write_bytes(payload)
    fsync_file(path)
    assert path.read_bytes() == payload


def test_flush_failure_stays_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(descriptor: int) -> None:
        raise OSError("unavailable disk")

    path = tmp_path / "live index.sqlite"
    path.write_bytes(b"sample")
    monkeypatch.setattr("afs.index_storage.os.fsync", reject)
    with pytest.raises(OSError, match="unavailable disk"):
        fsync_file(path)
