"""Search an allowed source snapshot in memory or in a private per-checkout cache."""

from __future__ import annotations

import errno
import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from . import hybrid_search as hs
from .index_storage import index_file_lock
from .path_safety import assert_no_linklike_components


def search_snapshot(
    root: Path, contents: dict[str, bytes], query: str, cache: Path | None
) -> tuple[list[hs.HybridSearchHit], dict[str, int]]:
    """A read-only harness can still search current bytes, even with a stale cache."""
    # POSIX mode bits cannot establish a private cache on Windows. Keep the
    # allowed snapshot in RAM there, even when a caller requests reuse.
    if cache is not None and sys.platform != "win32":
        try:
            return _cached_search(root, contents, query, cache)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
        except sqlite3.OperationalError as exc:
            if not getattr(exc, "sqlite_errorname", "").startswith("SQLITE_READONLY"):
                raise

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        hits, stats = _search(db, root, contents, query)
    return hits, {"indexed": stats["indexed"], "in_memory": 1}


def _cached_search(
    root: Path, contents: dict[str, bytes], query: str, cache: Path
) -> tuple[list[hs.HybridSearchHit], dict[str, int]]:
    key = hashlib.sha256(str(root).encode()).hexdigest()
    base = assert_no_linklike_components(cache / key)
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.stat().st_mode & 0o077:
        raise ValueError("Index directory must be private")
    path = assert_no_linklike_components(base / "text-v1.sqlite3")
    lock = assert_no_linklike_components(base / "index.lock")
    with index_file_lock(lock), closing(sqlite3.connect(path)) as db, db:
        path.chmod(0o600)
        return _search(db, root, contents, query)


def _search(
    db: sqlite3.Connection, root: Path, contents: dict[str, bytes], query: str
) -> tuple[list[hs.HybridSearchHit], dict[str, int]]:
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
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in contents.items()}
    old = dict(db.execute("SELECT path,digest FROM files"))
    changed = {p for p in hashes if hashes[p] != old.get(p)}
    removed = old.keys() - hashes.keys()
    for rel in sorted(removed | changed):
        if rel not in old:
            continue
        db.execute(
            "DELETE FROM documents_fts WHERE rowid IN "
            "(SELECT row_id FROM documents WHERE relative_path=?)",
            (rel,),
        )
        db.execute("DELETE FROM documents WHERE relative_path=?", (rel,))
        db.execute("DELETE FROM files WHERE path=?", (rel,))
    if changed:
        next_id = db.execute("SELECT coalesce(max(row_id),0)+1 FROM documents").fetchone()[0]
        source = hs.HybridSource(root, "common")
        result = hs.HybridBuildResult()
        for rel in sorted(changed):
            raw = contents[rel]
            if b"\x00" in raw or not hs._path_allowed(root / rel, root, rel, source.policy, []):
                continue
            for row in hs._source_documents(
                source, root, root / rel, rel, raw.decode("utf-8", errors="replace"),
                result, first_id=next_id, chunk_tokens=120, chunk_overlap=24,
            ):
                hs._insert_document(db, row)
                next_id += 1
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
