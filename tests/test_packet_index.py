from pathlib import Path

import pytest

from afs import packet_index
from afs.source_pack import _paths


def test_windows_never_persists_a_packet_based_on_posix_mode_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setattr(packet_index.sys, "platform", "win32")
    _, stats = packet_index.search_snapshot(tmp_path, {}, "reports", cache)
    assert stats["in_memory"] == 1
    assert not cache.exists()


@pytest.mark.parametrize("bad", ["C:project", "C:/work/topic", r"\folder", "//host/share", "src/../notes"])
def test_sources_keep_their_project_boundary(bad: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        _paths([bad])
