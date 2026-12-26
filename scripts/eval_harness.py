"""Run a disposable AFS startup, routing and durable retrieval regression check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def evaluate(work: Path) -> dict[str, object]:
    from afs.message_store import MessageStore

    context = work / ".context"
    for mount in ("hivemind", "scratchpad", "memory"):
        (context / mount).mkdir(parents=True)
    store = MessageStore(context / "hivemind")
    with closing(store._connect()) as db:
        db.execute("BEGIN")
        db.executemany(
            """INSERT INTO messages
            (id,from_agent,from_norm,to_raw,msg_type,payload_json,timestamp,scope_id)
            VALUES (?, 'peer','peer','codex-task',?,'{}',?,'common')""",
            ((f"msg-{i:05}", kind, "2001-01-01T00:00:00Z" if i < 2 else "2090-01-01T00:00:00Z")
             for i, kind in enumerate(["request", "handoff"] + ["status"] * 5853)),
        )
        db.execute("INSERT INTO message_recipients SELECT id,'codex-task','codex' FROM messages")
        db.execute("COMMIT")

    env = {key: value for key, value in os.environ.items() if not key.startswith("AFS_")}
    env.update(HOME=str(work), PYTHONPATH=str(ROOT), AFS_CONTEXT_ROOT=str(context))

    def run(*args: str):
        output = subprocess.check_output(
            [sys.executable, "-m", "afs", *args, "--path", str(work)],
            cwd=work, env=env, timeout=10,
        )
        return json.loads(output)

    times = []
    for _ in range(3):
        start = time.monotonic()
        brief = run("session", "bootstrap", "--short", "--agent-name", "codex", "--json")
        times.append(round(time.monotonic() - start, 3))
    size = len(json.dumps(brief).encode())
    page = brief["pending"]["messages"]
    protected = {item["type"] for item in page["items"]}
    old = run("memory", "record", "gate route", "--text", "obsolete bypass", "--evidence", "old")
    new = run("memory", "record", "gate route", "--text", "verified bridge", "--evidence",
              "smoke", "--verified", "--supersedes", old["id"])
    run("memory", "record", "gate route", "--text", "speculation", "--evidence", "draft")
    run("memory", "coordination", "--write")
    results = run("memory", "search", "gate route", "--limit", "1", "--json")
    stale = run("memory", "search", "obsolete", "--json")
    summary = run("memory", "search", "domain:coordination", "--json")
    checks = {
        "startup": max(times) < 5,
        "size": size < 8192,
        "paging": page["total"] == 5855 and len(page["items"]) == 5,
        "protected": {"request", "handoff"} <= protected,
        "verified_first": bool(results) and results[0]["id"] == new["id"],
        "stale_rejected": not stale,
        "summary": len(summary) == 1 and sum(g["count"] for g in summary[0]["groups"]) == 5855,
    }
    return {"seconds": times, "brief_bytes": size, "checks": checks, "passed": all(checks.values())}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        result = evaluate(Path(directory).resolve())
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
