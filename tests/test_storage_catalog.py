import pytest

from afs.cli import build_parser
from afs.storage_catalog import catalog, record_many


def test_inventory_respects_hold_and_dependency(tmp_path):
    db = tmp_path.resolve() / "local.sqlite3"
    a = {"path": "/example/a", "project": "a", "kind": "build", "hold": "review"}
    b = {"path": "/example/b", "project": "b", "kind": "run", "uses": [a["path"]]}
    assert not catalog(database=db)
    record_many([a, b], database=db)
    record_many([b, {**a, "origin": "scan", "hold": "unknown"}], database=db)
    hits = catalog(project="a", database=db)
    assert len(hits) == 2
    assert hits[0]["used_by"] == ["/example/b"]
    assert catalog("review", database=db)[0]["hold"] == "review"
    assert not db.stat().st_mode & 0o077
    with pytest.raises(ValueError):
        record_many([{**a, "hold": "oops"}, {}], database=db)
    assert catalog("review", database=db)


def test_exclude_symlink_database(tmp_path):
    dest = tmp_path.resolve() / "db"
    dest.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError):
        record_many([], database=dest)


def test_record_parser():
    args = build_parser().parse_args(
        [
            "storage",
            "record",
            "folder",
            "--project",
            "p",
            "--kind",
            "build",
            "--owner",
            "test",
            "--uses",
            "a",
        ]
    )
    assert args.uses == ["a"] and args._skip_cli_history


def test_discovery_does_not_duplicate_more_specific_record(tmp_path):
    db = tmp_path.resolve() / "catalog"
    a = {"path": "/model", "kind": "model", "project": "afs", "origin": "discovery"}
    record_many([a, {**a, "origin": "retention", "hold": "active"}], database=db)
    assert [r["hold"] for r in catalog(database=db)] == ["active"]
