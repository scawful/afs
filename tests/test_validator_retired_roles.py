"""`afs context validate` treats messages/ as the successor of the retired hivemind role."""

from __future__ import annotations

from pathlib import Path

from afs.models import OPTIONAL_MOUNT_TYPES, MountType
from afs.schema import DirectoryConfig, default_directory_configs
from afs.validator import AFSValidator


def _context(tmp_path: Path, *, skip: set[MountType], extra: tuple[str, ...] = ()) -> Path:
    root = tmp_path / ".context"
    root.mkdir()
    for mount_type in MountType:
        if mount_type not in OPTIONAL_MOUNT_TYPES and mount_type not in skip:
            (root / mount_type.value).mkdir()
    for name in extra:
        (root / name).mkdir()
    return root


def _remap(role: MountType, name: str) -> list[DirectoryConfig]:
    return [
        DirectoryConfig(
            name=name if directory.role == role else directory.name,
            policy=directory.policy,
            description=directory.description,
            role=directory.role,
        )
        for directory in default_directory_configs()
    ]


def test_messages_dir_satisfies_retired_hivemind_role(tmp_path: Path) -> None:
    root = _context(tmp_path, skip={MountType.HIVEMIND}, extra=("messages",))
    assert AFSValidator(root).check_integrity() == {"valid": True, "missing": [], "errors": []}


def test_legacy_hivemind_dir_still_valid(tmp_path: Path) -> None:
    root = _context(tmp_path, skip=set())
    assert AFSValidator(root).check_integrity()["valid"] is True


def test_missing_mail_dir_is_reported_as_messages(tmp_path: Path) -> None:
    root = _context(tmp_path, skip={MountType.HIVEMIND})
    result = AFSValidator(root).check_integrity()
    assert result["valid"] is False
    assert result["missing"] == ["messages"]


def test_custom_hivemind_mapping_is_still_required(tmp_path: Path) -> None:
    root = _context(tmp_path, skip={MountType.HIVEMIND}, extra=("messages",))
    result = AFSValidator(root, afs_directories=_remap(MountType.HIVEMIND, "bus")).check_integrity()
    assert result["valid"] is False
    assert result["missing"] == ["bus"]
