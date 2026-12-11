"""Private, rebuildable text index per checkout. No prompts or vectors are stored."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

from . import hybrid_search as hs
from .index_storage import index_file_lock
from .path_safety import assert_no_linklike_components


def update(
    root: Path, tree: Path, cache: Path, query: str, contents: dict[str, bytes]
) -> tuple[list[hs.HybridSearchHit], dict[str, int]]:
    """Reconcile current allowed content with one SQLite transaction per checkout."""
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in contents.items()}
    key = hashlib.sha256(str(root).encode()).hexdigest()
    base = assert_no_linklike_components(cache / key)
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.stat().st_mode & 0o077:
        raise ValueError("Index directory must be private")
    path = assert_no_linklike_components(base / "text-v1.sqlite3")
    lock = assert_no_linklike_components(base / "index.lock")
    with index_file_lock(lock), closing(sqlite3.connect(path)) as db, db:
        path.chmod(0o600)
        db.row_factory = sqlite3.Row
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise ValueError("Unsupported packet index version")
        if version == 0:
            hs._create_schema(db)
            db.executescript("""
                CREATE INDEX by_path ON documents(relative_path);
                CREATE TABLE files(path TEXT PRIMARY KEY, digest TEXT NOT NULL);
                PRAGMA user_version=1;
            """)
        old = dict(db.execute("SELECT path,digest FROM files"))
        changed = {p for p in hashes if hashes[p] != old.get(p)}
        removed = old.keys() - hashes.keys()
        if changed:
            # Reuse the standard hybrid builder's content filters and stable IDs.
            delta = tree.parent / "delta"
            delta.mkdir()
            for rel in sorted(changed):
                target = delta / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents[rel])
            engine = hs.HybridSearchEngine(tree.parent / "index")
            build = engine.build(
                [hs.HybridSource(delta, "common", identity_root=root)],
                chunk_tokens=120,
                chunk_overlap=24,
            )
            if build.errors or build.capped_sources:
                raise RuntimeError("Incomplete packet delta")
            db.execute("ATTACH DATABASE ? AS incoming", (str(engine.database_path),))
        for rel in sorted(removed | changed):
            db.execute(
                "DELETE FROM documents_fts WHERE rowid IN (SELECT row_id FROM documents WHERE relative_path=?)",
                (rel,),
            )
            db.execute("DELETE FROM documents WHERE relative_path=?", (rel,))
            db.execute("DELETE FROM files WHERE path=?", (rel,))
        if changed:
            last_id = db.execute("SELECT coalesce(max(row_id),0) FROM documents").fetchone()[0]
            db.execute(
                """INSERT INTO documents
                SELECT row_id+?,doc_id,? || relative_path,relative_path,scope_id,project_id,
                title,body,symbols,project_terms,text_preview,chunk_index,line_start,line_end,vector_row
                FROM incoming.documents""",
                (last_id, str(root) + "/"),
            )
            db.execute(
                """INSERT INTO documents_fts(rowid,body,title,path,symbols,project_terms)
                SELECT row_id,body,title,relative_path,symbols,project_terms FROM documents WHERE row_id>?""",
                (last_id,),
            )
            db.executemany(
                "INSERT INTO files VALUES (?,?)", [(p, hashes[p]) for p in sorted(changed)]
            )
        docs = hs._load_scoped_documents(db, None)
        ranks = hs._association_ranks(query, docs, include_project=True)
        ranks["text"] = hs._fts_rank(db, query, None)
        hits = hs._rrf_fuse(ranks, {doc.doc_id: doc for doc in docs}, top_k=300)
        return hits, {
            "indexed": len({doc.relative_path for doc in docs}),
            "changed": len(changed),
            "removed": len(removed),
            "reused": len(hashes) - len(changed),
        }
