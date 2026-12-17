"""Select source-backed, line-addressable excerpts within one character budget."""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import evidence_pass
from .hybrid_search import HybridSearchHit

_DECL = re.compile(
    r"^\s*(?:(?:public|private|static|override|internal|mutating|final)\s+)*"
    r"(?:func\s+\w+|var\s+body\b|[\w:<>]+\s+\w+::\w+\s*\()"
)
_EXACT = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)+")
_SKIP = set(
    "use where then why before after compare trace code implementation command function".split()
)


def _regions(lines: list[str], suffix: str) -> list[tuple[int, int]]:
    if suffix == ".py":
        try:
            tree = ast.parse("\n".join(lines))
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return []
        return sorted(
            (n.lineno - 1, n.end_lineno or n.lineno)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    if suffix not in {".swift", ".cc", ".cpp", ".h", ".hpp"}:
        return []
    starts = [i for i, line in enumerate(lines) if _DECL.match(line)]
    if not starts:
        return []
    return list(zip(starts, starts[1:] + [len(lines)], strict=True))


@dataclass
class Plan:
    lines: list[str]
    centers: list[int]
    weight: float
    lower: int = 0
    declaration: bool = False
    stop: int | None = None


def _plan(
    hit: HybridSearchHit,
    lines: list[str],
    concepts: Callable[[str], set[str]],
    intent: set[str],
    focus: set[str],
    exact: set[str],
    fields: frozenset[str] = frozenset(),
) -> Plan:
    start = min(len(lines) - 1, hit.line_start - 1)
    suffix = Path(hit.relative_path).suffix
    if not intent or len(lines) > 30000:
        return Plan(lines, [start], 1)
    # Adjacent named columns are often the entire mapping the user needs.
    # Keep the pair together even when the broader routine scores higher.
    if len(fields) >= 2 and not hit.doc_id.startswith("handler:"):
        prev: set[str] = set()
        for i, line in enumerate(lines):
            present = fields.intersection(re.findall(r"\b[A-Za-z_]\w*\b", line[:1600].upper()))
            if prev and present and prev != present and len(prev | present) >= 2:
                return Plan(lines, [i - 1, i], 1.8)
            prev = set(present)
    matches = [concepts(line[:1600]) & intent for line in lines]
    freq = Counter(t for words in matches for t in words)
    weights = {
        t: (1.25 if t in focus else 1) * min(4, 1 + math.log(len(lines) / n) / 2)
        for t, n in freq.items()
    }
    bonuses = [0.0] * len(lines)
    regions = _regions(lines, suffix)
    # An explicitly named operation may appear as a dotted protocol method
    # and a prefixed snake_case handler. Keep a unique small body together.
    if suffix == ".py":
        names = {s.replace(".", "_").replace("-", "_") for s in exact}
        direct = []
        for lo, hi in regions:
            definition = re.match(r"\s*(?:async )?def (\w+)\(", lines[lo])
            if not definition:
                continue
            if any(definition[1] == key or definition[1].endswith("_" + key) for key in names):
                direct.append((lo, hi))
        if len(direct) == 1:
            lo, hi = direct[0]
            if sum(len(line) + 1 for line in lines[lo:hi]) <= 850:
                return Plan(lines, [(lo + hi) // 2], 2.7, lo, True, hi)
    for lo, hi in regions:
        strength = min(5.0, sum(weights[t] for t in sorted(matches[lo])) * 0.6)
        if lo <= start < hi:
            strength += 5 if hit.doc_id.startswith(("handler:", "swift:")) else 2
        for j in range(lo, hi):
            bonuses[j] = max(bonuses[j], strength)
    fixed = hit.doc_id.startswith(("handler:", "python:", "swift:"))
    bounded = fixed and suffix != ".py"
    lower = start if bounded else 0
    upper = len(lines)
    if fixed and suffix in {".cc", ".cpp"}:
        upper = next((i + 1 for i in range(start, len(lines)) if lines[i] == "}"), len(lines))
        # Short handlers sometimes delegate directly to an earlier free function.
        for line in lines[start : min(start + 10, upper)]:
            if line == "}":
                break
            delegate = re.match(r"\s*return (\w+)\(", line)
            if delegate:
                definition_re = re.compile(r"^[\w:<>]+\s+" + re.escape(delegate[1]) + r"\(")
                definitions = [i for i, text in enumerate(lines) if definition_re.match(text)]
                if len(definitions) == 1:
                    lo = definitions[0]
                    end = next((i for i in range(lo, len(lines)) if lines[i] == "}"), lo)
                    for j in range(lo, end):
                        bonuses[j] += 7
                    lower, upper = min(lower, lo), max(upper, end)
                break
    if fixed and "make_unique<" in lines[start]:
        return Plan(lines, [start], 0.32, start)
    literals: dict[int, set[str]] = {}
    for i, line in enumerate(lines):
        if not matches[i]:
            continue
        if re.search(r"\b(?:if|guard|case|return|else|for)\b|==|!=|\[:\d+", line[:1600]):
            bonuses[i] += 1.6
        if line.lstrip().startswith(("if ", "guard ", "case ")) and len(matches[i]) >= 2:
            bonuses[i] += 3
        if start <= i < hit.line_end:
            bonuses[i] += 1.5
        if suffix in {".cc", ".cpp"} and ('Field("' in line or 'BeginArray("' in line):
            bonuses[i] += 5 if 'BeginArray("' in line else 3
        tokens = _EXACT.findall(line[:1600].lower())
        if overlap := exact.intersection(tokens):
            literals[i] = overlap
        # Reward a compound identifier containing several query concepts.
        if suffix in {".cc", ".cpp"} and len(matches[i]) >= 2:
            if any(
                len(concepts(name) & intent) >= 2
                for name in re.findall(r"\b[A-Z]\w+\(", line[:1600])
            ):
                bonuses[i] += 5
        if len(matches[i]) >= 2 and any(
            len(concepts(t) & intent) >= 2 for t in tokens if "-" not in t
        ):
            bonuses[i] += 4
    centers = [start] if fixed else []
    top = 0.0
    covered: set[str] = set()
    seen: set[str] = set()
    for _ in range(4 - len(centers)):
        best, at = 0.0, -1
        for i, words in enumerate(matches):
            if (not lower <= i < upper) or not words or any(abs(i - pos) < 5 for pos in centers):
                continue
            score = bonuses[i] + sum(
                weights[t] * (0.38 if t in covered else 1) for t in sorted(words)
            )
            nearby = matches[max(0, i - 2) : i + 3]
            context = set().union(*nearby) - words - covered
            if literals.get(i, set()) - seen:
                score += 30 if suffix == ".md" else 16
            score += 0.55 * sum(weights[t] for t in sorted(context))
            score += 0.35 * sum(len(w) for w in nearby)
            if lines[i].lstrip().startswith(("import ", "from ")):
                score *= 0.5
            if lines[i].lstrip().startswith(("#", "//")):
                score *= 0.75
            if score > best:
                best, at = score, i
        if at < 0 or (centers and best < 5):
            break
        top = max(top, best)
        centers.append(at)
        seen.update(literals.get(at, set()))
        covered.update(*matches[max(0, at - 2) : at + 3])
    # Avoid splitting a short implementation when its body already contains
    # the strongest line. Never discard distinct literal identifiers elsewhere.
    if suffix == ".py" and centers and not fixed:
        for lo, hi in regions:
            if not lo <= centers[0] < hi or hi - lo > 16:
                continue
            if any(not lo <= pos < hi for pos in literals):
                continue
            definition = re.match(r"\s*(?:async )?def (\w+)\(", lines[lo])
            if not definition or len(concepts(definition[1]) & intent) < 2:
                continue
            if sum(len(line) + 1 for line in lines[lo:hi]) <= 850:
                return Plan(lines, [(lo + hi) // 2], 2.7, lo, True, hi)
    weight = min(1.8, 0.45 + top / 18)
    if fixed:
        weight *= 1.65
    return Plan(lines, centers or [start], weight, lower, fixed)


def allocate(plans: list[Plan], available: int) -> list[int]:
    """Share spare space among remaining excerpts after short ones saturate."""
    sizes = [0] * len(plans)
    caps = [min(2200, sum(len(s) + 1 for s in p.lines[p.lower : p.stop])) for p in plans]
    while available > 0:
        active = [i for i in range(len(plans)) if sizes[i] < caps[i]]
        if not active:
            break
        total = sum(plans[i].weight for i in active)
        pool = available
        for i in active:
            amount = min(available, caps[i] - sizes[i], max(1, int(pool * plans[i].weight / total)))
            sizes[i] += amount
            available -= amount
    return sizes


def _excerpt(plan: Plan, room: int) -> tuple[str, list[tuple[int, int]]]:
    lines = plan.lines
    chosen: set[int] = set()
    centers = plan.centers[: max(1 + int(plan.declaration), (room + 110) // 260)]
    left = room
    # Account for an explicit continuation label at each gap.
    for at in centers:
        cost = len(lines[at]) + (26 if chosen else 0)
        if cost <= left:
            chosen.add(at)
            left -= cost
    if not chosen:
        at = centers[0]
        return lines[at][: room - 1] + "…", [(at + 1, at + 1)]
    for radius in range(1, 81):
        grew = False
        for at in centers:
            # Retain a linked declaration without spending half the slot on setup.
            if (
                plan.declaration
                and at == centers[0]
                and len(centers) > 1
                and radius > 1
                and not lines[at].lstrip().startswith(("def ", "func "))
            ):
                continue
            for i in (at + radius, at - radius):
                if i in chosen or not plan.lower <= i < (plan.stop or len(lines)):
                    continue
                if i - 1 not in chosen and i + 1 not in chosen:
                    continue
                if len(lines[i]) + 1 <= left:
                    left -= len(lines[i]) + 1
                    chosen.add(i)
                    grew = True
        if not grew:
            break
    spans = evidence_pass.ranges(chosen)
    return _join(lines, spans), spans


def _join(lines: list[str], spans: list[tuple[int, int]]) -> str:
    text = "".join(
        (f"\n… [lines {a}-{b}]\n" if k else "") + "\n".join(lines[a - 1 : b])
        for k, (a, b) in enumerate(spans)
    )
    return text


def render(
    header: str,
    picks: list[HybridSearchHit],
    contents: dict[str, bytes],
    docs: set[str],
    query: str,
    focus: list[str],
    budget: int,
    concepts: Callable[[str], set[str]],
) -> tuple[list[str], list[dict[str, Any]]]:
    focused = " ".join(focus)
    terms = concepts(query + " " + focused) - _SKIP
    exact = set(_EXACT.findall((query + " " + focused).lower()))
    fields = frozenset(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", query + " " + focused))
    plans: list[Plan] = []
    labels: list[tuple[str, str]] = []
    available = budget - len(header)
    for hit in picks:
        path = hit.relative_path
        lines = contents[path].decode("utf-8", "replace").splitlines() or [""]
        kind = "Reference" if path in docs else "Source"
        overhead = len(kind) + len(path) + 7 + 2 * len(str(len(lines)))
        if available - overhead < 24 * (len(plans) + 1):
            continue
        available -= overhead
        labels.append((path, kind))
        plans.append(_plan(hit, lines, concepts, terms, concepts(focused), exact, fields))
    for i, plan in enumerate(plans):
        plan.weight *= 1.15 if i < 2 else 0.9
        if concepts(Path(labels[i][0]).stem) & terms:
            plan.weight *= 1.2
    sections = [header]
    entries = []
    for (path, kind), plan, size in zip(labels, plans, allocate(plans, available), strict=True):
        snippet, spans = _excerpt(plan, size)
        if kind == "Source" and plan.stop is None and not snippet.endswith("…"):
            spans = evidence_pass.refine(plan.lines, spans, plan.centers, terms, concepts, size)
            snippet = _join(plan.lines, spans)
        first, last = spans[0][0], spans[-1][1]
        sections.append(f"{kind}  {path}:{first}-{last}\n" + snippet)
        entries.append(
            {
                "kind": kind,
                "path": path,
                "sha256": hashlib.sha256(contents[path]).hexdigest(),
                "start": first,
                "end": last,
                "ranges": spans,
                "excerpt": snippet,
            }
        )
    return sections, entries
