"""Bounded local passage vectors for the single-user shortlist worker."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import stat
import struct
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from .path_safety import assert_no_linklike_components

MAX_ROWS = 4096
_VECTOR = struct.Struct("<1024f")


def model_identity(folder: Path, device: str) -> bytes:
    # Bump this format if pooling, preprocessing or encoder semantics change.
    digest = hashlib.sha256(f"qwen3:passage:v1:256:compact:{device}".encode())
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        with (folder / name).open("rb") as stream:
            file_hash = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                file_hash.update(chunk)
            digest.update(file_hash.digest())
    return digest.digest()


class PassageCache:
    def __init__(self, folder: Path, identity: bytes):
        # The worker has already checked ownership and mode of the parent.
        path = assert_no_linklike_components(folder / "passages.sqlite3")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_nlink != 1
                or info.st_mode & 0o077
            ):
                raise ValueError("Unsafe Qwen cache file")
        finally:
            os.close(fd)
        self.path = path
        self.identity = identity
        self.hits = self.misses = self.errors = 0
        with closing(self._open()) as db:
            db.execute("CREATE TABLE IF NOT EXISTS passages (key BLOB UNIQUE, data BLOB)")

    def _open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=0.05)

    def vector(self, text: str, encode: Callable[[str], list[float]]) -> list[float]:
        key = hashlib.sha256(self.identity + text.encode()).digest()
        try:
            with closing(self._open()) as db:
                row = db.execute("SELECT data FROM passages WHERE key=?", (key,)).fetchone()
            if row:
                data = row[0]
                if isinstance(data, bytes) and len(data) == 32 + _VECTOR.size:
                    raw = data[32:]
                    if data[:32] == hashlib.sha256(key + raw).digest():
                        values = _VECTOR.unpack(raw)
                        if all(map(math.isfinite, values)):
                            self.hits += 1
                            return list(values)
                self.errors += 1
        except sqlite3.Error:
            self.errors += 1
        self.misses += 1
        result = encode(text)
        if len(result) != 1024 or not all(map(math.isfinite, result)):
            return result
        raw = _VECTOR.pack(*result)
        data = hashlib.sha256(key + raw).digest() + raw
        try:
            with closing(self._open()) as db, db:
                db.execute("INSERT OR REPLACE INTO passages VALUES (?, ?)", (key, data))
                db.execute(
                    "DELETE FROM passages WHERE rowid IN "
                    "(SELECT rowid FROM passages ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                    (MAX_ROWS,),
                )
        except sqlite3.Error:
            self.errors += 1
        return result
