from __future__ import annotations

from pathlib import Path

from afs.context_index import ContextSQLiteIndex
from afs.manager import AFSManager
from afs.models import MountType
from afs.schema import AFSConfig, GeneralConfig


def _make_manager(tmp_path: Path) -> tuple[AFSManager, Path]:
    context_root = tmp_path / ".context"
    manager = AFSManager(config=AFSConfig(general=GeneralConfig(context_root=context_root)))
    project_path = tmp_path / "project"
    project_path.mkdir()
    manager.ensure(path=project_path, context_root=context_root)
    return manager, context_root


def test_org_files_in_knowledge_mount_are_indexed_with_content(tmp_path: Path) -> None:
    manager, context_root = _make_manager(tmp_path)
    wiki = context_root / "knowledge" / "common" / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    (wiki / "concept.org").write_text(
        ":PROPERTIES:\n:ID: 0000\n:END:\n#+title: Concept\n\n"
        "* In one line\norg-wiki-marker lives here.\n",
        encoding="utf-8",
    )

    index = ContextSQLiteIndex(manager, context_root)
    index.rebuild(mount_types=[MountType.KNOWLEDGE], include_content=True)

    hits = index.query(
        query="org-wiki-marker",
        mount_types=[MountType.KNOWLEDGE],
        include_content=True,
    )
    org_hits = [hit for hit in hits if hit["relative_path"].endswith("concept.org")]
    assert org_hits, hits
    assert "org-wiki-marker" in org_hits[0]["content"]
