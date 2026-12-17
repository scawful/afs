"""One-hop Python call links inside a packet's filtered source snapshot."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

from .hybrid_search import HybridSearchHit


def _parse(data: bytes) -> ast.Module | None:
    # Decode explicitly so a source encoding directive cannot load a codec.
    try:
        return ast.parse(data.decode("utf-8-sig"))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None


def _calls(tree: ast.Module) -> Iterator[tuple[int, str, str]]:
    """Resolve import aliases and direct calls, skipping ambiguous bindings."""
    imports: dict[str, set[tuple[int, str]]] = defaultdict(set)
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name.split(".")[0]
                imports[alias.asname or name].add((0, alias.name if alias.asname else name))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                target = f"{node.module}.{alias.name}" if node.module else alias.name
                imports[alias.asname or alias.name].add((node.level, target))
        elif isinstance(node, ast.Call):
            fn = node.func
            parts = []
            while isinstance(fn, ast.Attribute):
                parts.append(fn.attr)
                fn = fn.value
            if isinstance(fn, ast.Name):
                calls.add(".".join([fn.id, *reversed(parts)]))
    for call in sorted(calls):
        head, _, tail = call.partition(".")
        bound = imports.get(head)
        if bound and len(bound) == 1:
            level, target = next(iter(bound))
            module, _, symbol = (target + ("." + tail if tail else "")).rpartition(".")
            if module:
                yield level, module, symbol


def linked_hits(
    root: Path, contents: dict[str, bytes], hits: list[HybridSearchHit],
    terms: set[str], concepts: Callable[[str], set[str]],
) -> list[HybridSearchHit]:
    """Choose at most two linked callers or definitions matching the question."""
    if not terms or not any(h.relative_path.endswith(".py") for h in hits[:12]):
        return []
    modules: dict[str, list[str]] = defaultdict(list)
    for path in contents:
        if path.endswith(".py"):
            modules[Path(path).stem].append(path)
    leading = {h.relative_path for h in hits[:3]}
    matches: list[tuple[int, int, str, str, str]] = []
    sources: dict[str, HybridSearchHit] = {}
    remaining = 2_000_000
    for rank, hit in enumerate(hits[:12]):
        path = hit.relative_path
        if not path.endswith(".py") or len(contents[path]) > remaining:
            continue
        remaining -= len(contents[path])
        sources[path] = hit
        tree = _parse(contents[path])
        if not tree:
            continue
        for level, module, symbol in _calls(tree):
            overlap = len(terms & concepts(symbol))
            if overlap < 2:
                continue
            suffix = module.replace(".", "/") + ".py"
            if level:
                parents = Path(path).parents
                if level > len(parents):
                    continue
                target = str(parents[level - 1] / suffix)
                paths = [target] if target in contents else []
            else:
                paths = [p for p in modules[Path(suffix).stem]
                         if p == suffix or p.endswith("/" + suffix)]
            if len(paths) != 1 or paths[0] == path:
                continue
            # Follow a leading candidate to its definition, or recover a lower
            # ranked caller when the definition already leads the shortlist.
            target = paths[0]
            if target in leading and path not in leading:
                matches.append((-overlap, rank, target, symbol, path))
            elif rank < 6 and target not in leading:
                matches.append((-overlap, rank, target, symbol, ""))
    found: dict[str, HybridSearchHit] = {}
    for _, _, path, symbol, caller in sorted(matches)[:12]:
        if (caller or path) in found or len(contents[path]) > remaining:
            continue
        data = contents[path]
        remaining -= len(data)
        tree = _parse(data)
        if not tree:
            continue
        definitions = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == symbol
        ]
        if len(definitions) != 1:
            continue
        if caller:
            found[caller] = sources[caller]
            if len(found) == 2:
                break
            continue
        node = definitions[0]
        start = node.lineno
        end = min(node.end_lineno or start, start + 23)
        lines = data.decode("utf-8-sig").splitlines()[start - 1:end]
        found[path] = HybridSearchHit(
            doc_id=f"python:{path}:{start}", score=1.0, source_path=str(root / path),
            relative_path=path, scope_id="project", project_id=None,
            text_preview="\n".join(lines)[:2400], chunk_index=0,
            line_start=start, line_end=end,
        )
        if len(found) == 2:
            break
    return list(found.values())
