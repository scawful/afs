"""Resolve simple Swift member calls within the filtered packet snapshot."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from .hybrid_search import HybridSearchHit

_BIND = re.compile(r"\b(\w+)\s*:\s*(?:inout\s+)?([A-Z]\w*)\b")
_CALL = re.compile(r"\b(\w+)\??\.(\w+)\s*\(")
_TYPE = re.compile(
    r"^(\s*)(?:(?:public|private|final|internal|fileprivate)\s+)*(?:struct|enum|actor|class|extension)\s+(\w+)"
)
_FUNC = re.compile(r"\bfunc\s+(\w+)\s*\(")


def linked_hits(
    root: Path,
    contents: dict[str, bytes],
    hits: list[HybridSearchHit],
    terms: set[str],
    concepts: Callable[[str], set[str]],
) -> list[HybridSearchHit]:
    calls: dict[tuple[str, str], int] = {}
    for hit in hits[:6]:
        if not hit.relative_path.endswith(".swift"):
            continue
        source = contents[hit.relative_path].decode("utf-8", "replace")
        types: dict[str, set[str]] = {}
        for line in source.splitlines():
            code = line.partition("//")[0]
            for var, name in _BIND.findall(code):
                types.setdefault(var, set()).add(name)
            for var, member in _CALL.findall(code):
                names = {var} if var[0].isupper() else types.get(var, set())
                if len(names) != 1:
                    continue
                owner = next(iter(names))
                matched = concepts(member) & terms
                if matched and concepts(owner) & terms:
                    calls[owner, member] = len(matched)
    if not calls:
        return []
    definitions: dict[tuple[str, str], list[tuple[str, int]]] = {}
    remaining = 4_000_000
    for path, data in contents.items():
        if not path.endswith(".swift"):
            continue
        remaining -= len(data)
        if remaining < 0:
            return []  # Unscanned overloads could make the link ambiguous.
        owner = ""
        indent = 0
        for i, line in enumerate(data.decode("utf-8", "replace").splitlines()):
            if declaration := _TYPE.match(line):
                owner = declaration[2]
                indent = len(declaration[1])
            if line.startswith("}", indent):
                owner = ""
            if owner and (method := _FUNC.search(line.partition("//")[0])):
                key = (owner, method[1])
                if key in calls:
                    definitions.setdefault(key, []).append((path, i))
    results: dict[str, HybridSearchHit] = {}
    for key in sorted(definitions, key=lambda k: -calls[k]):
        if len(definitions[key]) != 1:
            continue
        path, start = definitions[key][0]
        if path in results:
            continue
        lines = contents[path].decode("utf-8", "replace").splitlines()[start : start + 24]
        results[path] = HybridSearchHit(
            doc_id=f"swift:{path}:{start + 1}",
            score=1.0,
            source_path=str(root / path),
            relative_path=path,
            scope_id="project",
            project_id=None,
            text_preview="\n".join(lines)[:2400],
            chunk_index=0,
            line_start=start + 1,
            line_end=start + len(lines),
        )
        if len(results) == 2:
            break
    return list(results.values())
