"""Bounded follow-up search within the first pass's filtered source files."""

from __future__ import annotations

import re
from collections.abc import Callable

_NAME = re.compile(r"\b[a-zA-Z_]\w{2,}\b")
_ASSIGN = re.compile(r"^\s*(?:(?:let|var|auto|const|bool)\s+)*(\w+)\s*(?::[^=]+)?=(?!=)")
_BRANCH = re.compile(r"^\s*(?:if|elif|guard|while|case|switch)\b")
_BOUNDARY = re.compile(
    r"^\s*(?:(?:async |static |private |public )*(?:def|func|class)\s|[\w:<>]+\s+\w+::\w+\()"
)
_ITERABLE = re.compile(r"^\s*for\b[^\n]*?(?:\s+in\s+|\s+:\s*)(\w+)\b")
_ACTION = re.compile(r"\b(?:return|raise|throw|yield|continue|break)\b|\w+\s*\(|\[:\d+")
_IGNORE = frozenset(
    "and return not true false elif else for from with self none let var const auto".split()
)


def dependencies(lines: list[str], at: int) -> set[int]:
    """Follow nearby assignments, an enclosing guard, and a use or outcome."""
    result = {at}
    needed = set(_NAME.findall(lines[at][:1200])) - _IGNORE
    indent = len(lines[at]) - len(lines[at].lstrip())
    for i in range(at - 1, max(-1, at - 25), -1):
        line = lines[i][:1200]
        if _BOUNDARY.match(line) or line.strip() == "}":
            break
        depth = len(line) - len(line.lstrip())
        assign = _ASSIGN.match(line)
        if _BRANCH.match(line) and depth < indent:
            indent = depth
        elif not (assign and assign[1] in needed and depth <= indent):
            continue
        result.add(i)
        needed.update(set(_NAME.findall(line)) - _IGNORE)
        if len(result) == 4:
            break
    source = _ASSIGN.match(lines[at][:1200])
    for j in range(at + 1, min(at + 9, len(lines))):
        next_line = lines[j][:1200]
        if _BOUNDARY.match(next_line) or next_line.strip() == "}":
            break
        if source and source[1] in _NAME.findall(next_line):
            result.add(j)
            break
        if _BRANCH.match(lines[at]) and _ACTION.search(next_line):
            if len(next_line) - len(next_line.lstrip()) > len(lines[at]) - len(lines[at].lstrip()):
                result.add(j)
            break
    return result


def ranges(indices: set[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for i in sorted(indices):
        if spans and spans[-1][1] == i:
            spans[-1] = (spans[-1][0], i + 1)
        else:
            spans.append((i + 1, i + 1))
    return spans


def refine(
    lines: list[str],
    spans: list[tuple[int, int]],
    centers: list[int],
    terms: set[str],
    concepts: Callable[[str], set[str]],
    room: int,
) -> list[tuple[int, int]]:
    """Recover missing query concepts and data flow without changing paths or budget."""
    if not terms or len(lines) > 30000 or room < 260:
        return spans
    original = {i for a, b in spans for i in range(a - 1, b)}
    active = {i: concepts(lines[i][:1200]) & terms for i in original}
    covered = set().union(*active.values())
    missing = terms - covered
    required = original.intersection(centers)
    # Keep a witness for each concept already found.
    for term in sorted(covered):
        required.add(
            max((i for i in original if term in active[i]), key=lambda i: (len(active[i]), -i))
        )
    if not required:
        return spans
    proposals: list[tuple[int, int]] = []
    for i, raw in enumerate(lines):
        line = raw[:1200]
        if not line.strip() or line.lstrip().startswith(("#", "//", "import ", "from ")):
            continue
        words = active[i] if i in original else concepts(line) & terms
        if not words:
            continue
        if i not in original and not words & missing:
            continue
        if not (_BRANCH.match(line) or _ACTION.search(line) or _ASSIGN.match(line)):
            continue
        score = len(words) + 3 * len(words & missing) + 2 * bool(_BRANCH.match(line))
        proposals.append((score, i))

    def fits(indices: set[int]) -> bool:
        groups = ranges(indices)
        return len(groups) <= 5 and (
            sum(len(lines[i]) + 1 for i in indices) - 1 + 26 * (len(groups) - 1) <= room
        )

    kept = required.copy()
    added = 0
    for _, i in sorted(proposals, key=lambda pair: (-pair[0], pair[1]))[:16]:
        bundle = dependencies(lines, i)
        if bundle <= original or bundle <= kept:
            continue
        if fits(kept | bundle):
            kept.update(bundle)
            added += 1
            if added == 2:
                break
    if not added:
        return spans
    # Fill the smallest gaps first, then grow around the retained evidence.
    neighbors = {j for i in kept for j in (i - 1, i + 1) if 0 <= j < len(lines)}
    for i in sorted(
        (original | neighbors) - kept,
        key=lambda i: (
            -(i - 1 in kept and i + 1 in kept),
            -len(active.get(i, set())),
            i not in original,
            i,
        ),
    ):
        if (i - 1 in kept or i + 1 in kept) and fits(kept | {i}):
            kept.add(i)
    # Dropping an adjacent guard can make a conditional return or error
    # look unconditional. Preserve the original pair across refinement.
    for i in kept:
        if (
            i in original
            and i - 1 in original
            and i - 1 not in kept
            and _BRANCH.match(lines[i - 1])
            and re.match(r"^\s*(?:return|raise|throw|continue|break)\b", lines[i])
        ):
            return spans
    # A loop over a computed collection needs its local producer.
    for i in kept:
        loop = _ITERABLE.match(lines[i][:1200])
        if loop:
            for j in range(i - 1, max(-1, i - 25), -1):
                if _BOUNDARY.match(lines[j][:1200]):
                    break
                assignment = _ASSIGN.match(lines[j][:1200])
                if assignment and assignment[1] == loop[1]:
                    if j in original and j not in kept:
                        return spans
                    break
    return ranges(kept)
