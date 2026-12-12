"""Look through simple return-value delegation inside the filtered source snapshot."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from pathlib import Path

from .hybrid_search import HybridSearchHit
from .python_links import _parse

_RETURN = re.compile(r"^\s*return\s+(?:\w+::)*(\w+)\s*\(")
_DEF = re.compile(r"^(?:static\s+)?[\w:<>]+\s+(\w+)\s*\(")


def _producer(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Recognize return f(...) and a single local assignment immediately returned."""
    if not fn.body or not isinstance(fn.body[-1], ast.Return):
        return None
    value = fn.body[-1].value
    if isinstance(value, ast.Name) and len(fn.body) >= 2:
        prev = fn.body[-2]
        if (
            isinstance(prev, ast.Assign)
            and len(prev.targets) == 1
            and isinstance(prev.targets[0], ast.Name)
            and prev.targets[0].id == value.id
        ):
            value = prev.value
    if isinstance(value, ast.Await):
        value = value.value
    if isinstance(value, ast.Call):
        target = value.func
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            return f"{target.value.id}.{target.attr}"
    return None


def follow(
    root: Path,
    contents: dict[str, bytes],
    seeds: list[HybridSearchHit],
    terms: set[str],
    concepts: Callable[[str], set[str]],
) -> list[HybridSearchHit]:
    """Follow at most two explicit Python wrappers or C++ handler delegates."""
    found: dict[str, HybridSearchHit] = {}
    remaining = 2_000_000
    modules: dict[str, list[str]] = {}
    for path in contents:
        if path.endswith(".py"):
            modules.setdefault(Path(path).name, []).append(path)
    pending: set[str] = set()

    def add(path: str, start: int, end: int, kind: str) -> None:
        end = min(end, start + 23)
        lines = contents[path].decode("utf-8", "replace").splitlines()[start - 1 : end]
        found[path] = HybridSearchHit(
            doc_id=f"{kind}:{path}:{start}",
            source_path=str(root / path),
            relative_path=path,
            score=1.0,
            scope_id="project",
            project_id=None,
            text_preview="\n".join(lines)[:2400],
            chunk_index=0,
            line_start=start,
            line_end=start + len(lines) - 1,
        )

    # Lexical hits can already include the right file with an unrelated window.
    occupied = {
        h.relative_path
        for h in seeds
        if getattr(h, "doc_id", "").startswith(("handler:", "python:", "swift:"))
    }
    for hit in seeds[:8]:
        path = hit.relative_path
        if path.endswith((".cc", ".cpp")) and hit.doc_id.startswith("handler:"):
            for line in hit.text_preview.splitlines()[:12]:
                if line == "}":
                    break
                match = _RETURN.match(line)
                if match and len(concepts(match[1]) & terms) >= 2:
                    pending.add(match[1])
            continue
        if not path.endswith(".py") or len(contents[path]) > remaining:
            continue
        remaining -= len(contents[path])
        tree = _parse(contents[path])
        if not tree:
            continue
        for fn in tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if len(concepts(fn.name) & terms) < 2:
                continue
            producer = _producer(fn)
            if not producer:
                continue
            name, _, member = producer.partition(".")
            if any(
                (isinstance(n, ast.arg) and n.arg == name)
                or (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name)
                for n in ast.walk(fn)
            ):
                continue
            bindings = []
            for stmt in [*tree.body, *fn.body]:
                if not isinstance(stmt, (ast.ImportFrom, ast.Import)):
                    continue
                for alias in stmt.names:
                    if (alias.asname or alias.name) != name:
                        continue
                    if isinstance(stmt, ast.ImportFrom):
                        prefix = [stmt.module] if stmt.module else []
                        module = ".".join([*prefix, alias.name]) if member else stmt.module
                        bindings.append((stmt.level, module, member or alias.name))
                    else:
                        bindings.append((0, alias.name, member))
            if len(bindings) != 1:
                continue
            level, module, symbol = bindings[0]
            if not module or not symbol:
                continue
            suffix = module.replace(".", "/") + ".py"
            if level:
                parents = Path(path).parents
                if level > len(parents):
                    continue
                target = str(parents[level - 1] / suffix)
                paths = [target] if target in contents else []
            else:
                paths = [
                    p
                    for p in modules.get(Path(suffix).name, [])
                    if p == suffix or p.endswith("/" + suffix)
                ]
            if len(paths) != 1 or paths[0] == path or paths[0] in occupied or paths[0] in found:
                continue
            target = paths[0]
            if len(contents[target]) > remaining:
                continue
            remaining -= len(contents[target])
            dep = _parse(contents[target])
            if not dep:
                continue
            defs = [
                n
                for n in dep.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == symbol
            ]
            if len(defs) == 1:
                node = defs[0]
                add(target, node.lineno, node.end_lineno or node.lineno, "python")
                if len(found) == 2:
                    return list(found.values())
    if pending:
        matches: dict[str, list[tuple[str, int]]] = {}
        needles = [name.encode() for name in sorted(pending)]
        scan = 32_000_000
        for path, data in sorted(contents.items()):
            if not path.endswith((".cpp", ".cc")):
                continue
            scan -= len(data)
            if scan < 0:
                return list(found.values())
            if not any(needle in data for needle in needles):
                continue
            if len(data) > remaining:
                return list(found.values())  # Uniqueness cannot be established.
            remaining -= len(data)
            for i, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                match = _DEF.match(line[:512])
                if match and match[1] in pending:
                    matches.setdefault(match[1], []).append((path, i))
        for locations in matches.values():
            if len(locations) == 1:
                path, start = locations[0]
                if path not in occupied and path not in found:
                    add(path, start, start + 23, "handler")
                    if len(found) == 2:
                        break
    return list(found.values())
