"""Resolve literal z3ed commands within an already filtered packet snapshot."""

from __future__ import annotations

import re
from pathlib import Path

from .hybrid_search import HybridSearchHit

_COMMAND = re.compile(r"(?<![\w-])[a-z][a-z0-9]*(?:-[a-z0-9]+)+(?![\w-])")
_CLASS = re.compile(rb"(?m)^\s*class\s+(\w+CommandHandler)\b")
_NAME = re.compile(rb'\bGetName\s*\(\s*\)\s*(?:const\s*)?(?:override\s*)?\{\s*return\s*"([\w-]+)"')
_METHOD = re.compile(rb"(?m)^[ \t]*(?:[\w:]+\s+)?(\w+CommandHandler)::(ExecuteWithContext|Execute)\s*\(")
_REGISTER = re.compile(rb"(?m)^[ \t]*handlers\.push_back\(\s*std::make_unique<([\w:]+)>")
_PREFIX = "src/cli/handlers/"


def handler_hits(
    root: Path, contents: dict[str, bytes], queries: list[str],
) -> dict[str, list[HybridSearchHit]]:
    """Join GetName, execution and registration by class for requested commands."""
    wanted = set(_COMMAND.findall(" ".join(queries).lower()))
    if not wanted:
        return {}
    names: dict[bytes, str] = {}
    for path, data in contents.items():
        if not path.startswith(_PREFIX) or not path.endswith((".h", ".hpp")):
            continue
        classes = list(_CLASS.finditer(data))
        for i, cls in enumerate(classes):
            end = classes[i + 1].start() if i + 1 < len(classes) else len(data)
            name = _NAME.search(data, cls.end(), end)
            if name and name[1].decode() in wanted:
                names[cls[1]] = name[1].decode()
    if not names:
        return {}
    locations: dict[str, dict[str, tuple[str, int]]] = {}
    for path, data in sorted(contents.items()):
        if not path.startswith(_PREFIX) or not path.endswith((".cc", ".cpp")):
            continue
        for regex in (_METHOD, _REGISTER):
            for match in regex.finditer(data):
                command = names.get(match[1].split(b"::")[-1])
                if command:
                    role = "registry" if regex is _REGISTER else match[2].decode()
                    locations.setdefault(command, {}).setdefault(role, (path, match.start()))
    results: dict[str, list[HybridSearchHit]] = {}
    for command, roles in locations.items():
        for role in ("ExecuteWithContext", "Execute", "registry"):
            if role not in roles or (role == "Execute" and "ExecuteWithContext" in roles):
                continue
            path, offset = roles[role]
            data = contents[path]
            start = data.count(b"\n", 0, offset) + 1
            lines = data[offset:offset + 2400].decode("utf-8", "replace").splitlines()[:24]
            if role == "registry":
                lines = lines[:3]
            results.setdefault(command, []).append(HybridSearchHit(
                doc_id=f"handler:{path}:{start}", score=1.0, source_path=str(root / path),
                relative_path=path, scope_id="project", project_id=None,
                text_preview="\n".join(lines), chunk_index=0,
                line_start=start, line_end=start + len(lines) - 1,
            ))
    return results


def resolve(index: dict[str, list[HybridSearchHit]], query: str) -> list[HybridSearchHit]:
    return [hit for cmd in _COMMAND.findall(query.lower()) for hit in index.get(cmd, [])]
