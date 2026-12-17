"""Create independent scratch copies, preferring copy-on-write on macOS."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

from .path_safety import assert_no_linklike_components, is_linklike


def _clone(src: Path, dest: Path) -> bool:
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "clonefile"):
        return False
    if libc.clonefile(os.fsencode(src), os.fsencode(dest), 1) == 0:
        return True
    code = ctypes.get_errno()
    if code not in (errno.EXDEV, errno.ENOTSUP, errno.ENOSYS):
        raise OSError(code, os.strerror(code), str(dest))
    return False


def _digest(p: Path) -> str:
    with p.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
        return digest.hexdigest()


def snapshot(
    source: Path, destination: Path, *, require_clone: bool = False, exclude: tuple[str, ...] = ()
) -> dict[str, Any]:
    src = assert_no_linklike_components(source, allow_missing=False)
    dest = assert_no_linklike_components(destination)
    if dest.exists() or dest.is_relative_to(src) or src.is_relative_to(dest):
        raise ValueError("Choose an absent destination outside the source")
    if not src.is_dir() and not src.is_file():
        raise ValueError("Snapshot source must be a directory or regular file")
    if any(not name or Path(name).name != name or name in (".", "..") for name in exclude):
        raise ValueError("Exclusions must be exact file or directory names")

    def inventory() -> dict[Path, tuple[int, int, int, int, int]]:
        pending = [src]
        seen = {}
        while pending:
            p = pending.pop()
            s = p.lstat()
            if is_linklike(s) or not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode)):
                raise ValueError(f"Unsupported link or special file: {p}")
            seen[p.relative_to(src)] = (
                s.st_ino,
                s.st_mode,
                s.st_size,
                s.st_mtime_ns,
                s.st_ctime_ns,
            )
            if stat.S_ISDIR(s.st_mode):
                pending.extend(child for child in p.iterdir() if child.name not in exclude)
        return seen

    initial = inventory()
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = cloned = copied = 0
    digest = hashlib.sha256()
    for rel, info in sorted(initial.items()):
        p = src / rel
        out = dest / rel
        if stat.S_ISDIR(info[1]):
            out.mkdir(mode=0o700)
            continue
        if _clone(p, out):
            cloned += 1
        else:
            if require_clone:
                raise OSError("Copy-on-write unavailable for this destination")
            with p.open("rb") as read, out.open("xb") as write:
                shutil.copyfileobj(read, write, 1024**2)
            shutil.copystat(p, out)
            copied += 1
        if out.is_symlink() or p.samefile(out) or out.stat().st_size != info[2]:
            raise OSError(f"Copy is not independent: {out}")
        sha = _digest(out)
        if _digest(p) != sha:
            raise OSError(f"Snapshot readback mismatch: {out}")
        digest.update(os.fsencode(rel) + b"\0" + sha.encode("ascii"))
        total += info[2]
    if inventory() != initial:
        raise OSError("Source changed during copy. Do not use the incomplete snapshot.")
    return {
        "path": str(dest),
        "source": str(src),
        "cloned": cloned,
        "copied": copied,
        "bytes": total,
        "file_manifest_sha256": digest.hexdigest(),
        "excluded_names": list(exclude),
    }


def snapshot_command(args: argparse.Namespace) -> int:
    from .storage_catalog import record_many

    row = snapshot(
        Path(args.source),
        Path(args.destination),
        require_clone=args.require_clone,
        exclude=tuple(args.exclude),
    )
    row.update(
        kind="snapshot",
        owner=args.owner,
        project=args.project,
        origin="snapshot",
        hold="Owner review before removal",
    )
    record_many([row])
    print(json.dumps(row, indent=2))
    return 0
