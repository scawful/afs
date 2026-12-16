#!/usr/bin/env python3
"""Run a disposable source lookup through a local or installed AFS CLI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path


def check_packet(executable: str, root: Path) -> None:
    """Use a tracked Unicode fixture. A second invocation must see new source bytes."""
    workspace = root / "project with spaces"
    folder = workspace / "src" / "notes"
    folder.mkdir(parents=True)
    source = folder / "calendar.py"
    key = source.relative_to(workspace).as_posix()
    source.write_text('def café_schedule():\n    return "Monday · matin"\n', encoding="utf-8")
    (folder / "draft.py").write_text("def café_schedule(): pass", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(workspace)], check=True, timeout=10)
    subprocess.run(["git", "-C", str(workspace), "add", key], check=True, timeout=10)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AFS_")}
    env.update({
        "AFS_CONFIG_HOME": str(root / "config"),
        "AFS_CONTEXT_ROOT": str(root / "context"),
        "HOME": str(root),
        "USERPROFILE": str(root),
        "PYTHONUTF8": "1",
    })

    def query(incremental: bool, native: bool) -> dict:
        args = [executable, "context", "packet", "--path", str(workspace)]
        if incremental:
            args.append("--incremental")
        args += ["--source", str(Path("src", "notes")) if native else "src/notes",
                 "--json", "--", "What does café_schedule return?"]
        result = subprocess.run(
            args, check=False, text=True, encoding="utf-8", env=env, cwd=workspace,
            capture_output=True, timeout=60,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError(" ".join(detail[-5:]) if detail else f"AFS exited with {result.returncode}")
        payload = json.loads(result.stdout)
        assert [entry["path"] for entry in payload["entries"]] == [key]
        assert payload["routing"]["external_requests"] is False
        return payload

    plain = query(False, False)
    assert "Monday · matin" in plain["packet"]
    print("Tracked Unicode source passed.", flush=True)
    first = query(True, False)
    assert "Monday · matin" in first["packet"]
    print("Incremental request passed.", flush=True)
    source.write_text('def café_schedule():\n    return "Tuesday · après-midi"\n', encoding="utf-8")
    changed = query(True, True)
    assert "Tuesday · après-midi" in changed["packet"]
    assert "Monday · matin" not in changed["packet"]
    assert changed["entries"][0]["sha256"] != first["entries"][0]["sha256"]
    print("Native path and edited source passed.", changed["index"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afs", default=str(Path(sysconfig.get_path("scripts")) /
                                            ("afs.exe" if os.name == "nt" else "afs")))
    parsed = parser.parse_args()
    command = shutil.which(parsed.afs)
    if command is None:
        parser.error("Choose an installed afs executable with --afs.")
    with tempfile.TemporaryDirectory(prefix="afs packet ") as scratch:
        check_packet(str(Path(command).absolute()), Path(scratch).resolve())
