"""Bounded question decomposition and auditable lexical evidence checks."""

from __future__ import annotations

import re
from collections.abc import Callable

from .grounded_answers import evidence_rows

_SPLIT = re.compile(
    r"(?:[?;!\n]+|\.\s+|,\s+|\s+(?:and|versus|vs\.?|then|through|compared with)\s+)", re.I
)
_FILLER = set(
    "what when where which why does how can who show explain compare trace find check using".split()
)


def parts(question: str, focus: list[str]) -> list[str]:
    """Keep user-supplied subqueries first and fold overflow into the last search."""
    if focus:
        return list(dict.fromkeys(focus))
    clauses = list(
        dict.fromkeys(clean for item in _SPLIT.split(question) if (clean := item.strip(" .?")))
    )
    if not clauses:
        return [question]
    return clauses[:2] + ([" ".join(clauses[2:])] if len(clauses) > 2 else [])


def assess(
    questions: list[str], entries: list[dict], concepts: Callable[[str], set[str]]
) -> list[dict]:
    """Report candidate lines only. Lexical coverage cannot establish correctness."""
    rows = evidence_rows(entries)
    indexed = [(row, concepts(row["text"])) for row in rows]
    checks = []
    for question in questions:
        terms = concepts(question) - _FILLER
        missing = terms.copy()
        refs = []
        for _ in range(3):
            if not missing or not indexed:
                break
            row, words = max(
                indexed, key=lambda pair: (len(pair[1] & missing), len(pair[1] & terms))
            )
            if not words & missing:
                break
            refs.append({"path": row["path"], "line": row["line"]})
            missing -= words
        checks.append(
            {
                "question": question,
                "status": "candidate" if refs and not missing else "unresolved",
                "missing": sorted(missing),
                "references": refs,
            }
        )
    return checks
