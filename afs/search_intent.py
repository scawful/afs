"""Map everyday descriptions to related search terms without expanding source scope."""

from __future__ import annotations

import re


def additional_terms(question: str) -> str:
    """Recognize edits that may race or overwrite a newer version.

    Require both a write and an indication of competing versions. Leave
    ordinary notes, save locations and unrelated scheduling questions alone.
    """
    words = set(re.findall(r"[a-z]+", question.lower()))
    writes = words.intersection({
        "save", "saves", "saved", "saving", "edit", "edits", "edited", "editing",
        "write", "writes", "writer", "writers", "writing", "overwrite", "overwriting",
        "update", "updates", "updating", "clobber",
    })
    if not writes:
        return ""
    simultaneous = words.intersection({
        "concurrent", "concurrently", "simultaneously", "simultaneous", "stale",
        "conflict", "conflicts", "newer", "racing", "mismatch", "optimistic",
    }) or {"same", "time"} <= words
    other = words.intersection({"someone", "another", "else", "other", "second", "two", "both"})
    shared = words.intersection({"same", "changed", "since", "changes", "overwriting", "overwrite"})
    outdated = {"changed", "since"} <= words or {"lost", "update"} <= words
    if simultaneous or (other and shared) or outdated:
        return "conditional write conflict digest if_match expected mismatch version"
    return ""
