"""Compare the unmodified AFS core questions over source only, without touching live indexes."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from afs.schema import AFSConfig
from afs.search_service import ScopedSearchRequest, search_scoped


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    suite = root / "configs/evals/afs_core_eval.jsonl"
    cases = [json.loads(line) for line in suite.read_text().splitlines() if line.strip()]
    cases = [case for case in cases if case["kind"] == "retrieval"]
    if not cases:
        raise ValueError("No retrieval cases")
    config = AFSConfig()
    with TemporaryDirectory(prefix="afs-retrieval-") as folder:
        for mode in ("text", "files", "qwen"):
            local = mode == "qwen"
            ranks = []
            for case in cases:
                start = monotonic()
                result = search_scoped(
                    ScopedSearchRequest(
                        project_path=root / "src",
                        context_root=Path(folder),
                        query=case["query"],
                        limit=5,
                        mode="text" if local else mode,
                        local_qwen=local,
                    ),
                    config=config,
                )
                hits = [f"src/{hit.relative_path}" for hit in result.response.results]
                rank = next(
                    (i for i, name in enumerate(hits, 1) if name in case["expected_paths"]), None
                )
                ranks.append(rank)
                print(
                    json.dumps(
                        {
                            "id": case["id"],
                            "mode": result.response.mode,
                            "paths": hits,
                            "rank": rank,
                            "seconds": round(monotonic() - start, 3),
                        }
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    {
                        "strategy": mode,
                        "count": len(ranks),
                        "top1": ranks.count(1),
                        "top5": len(ranks) - ranks.count(None),
                        "mrr5": sum(1 / r for r in ranks if r) / len(ranks),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
