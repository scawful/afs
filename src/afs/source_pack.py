"""Local, disposable retrieval over a project's tracked code and reviewed documents."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from itertools import zip_longest
from pathlib import Path, PureWindowsPath
from typing import Any

from . import dependency_links, handler_index, passages, python_links, swift_links
from .hybrid_search import HybridSearchHit
from .index_policy import ignore_matches, load_ignore_file
from .packet_index import search_snapshot
from .path_safety import assert_no_linklike_components
from .qwen_retrieval import QwenRetrieval, rank_files
from .schema import AFSConfig
from .search_intent import additional_terms
from .sensitivity import SensitivityRuleSet, is_default_index_excluded

CODE = {
    ".asm", ".cc", ".cpp", ".el", ".go", ".h", ".hpp", ".js",
    ".lua", ".py", ".rs", ".sh", ".swift", ".ts", ".tsx",
}
SKIP = {
    "data",
    "models",
    "storage",
    "logs",
    "node_modules",
    "vendor",
    "build",
    "dist",
    "training",
    "secrets",
    "credentials",
}


def _paths(values: object) -> list[str]:
    if not isinstance(values, list) or any(
        not isinstance(v, str)
        or not v
        or PureWindowsPath(v).anchor != ""
        or Path(v).is_absolute()
        or ".." in Path(v).parts
        or v.startswith(".")
        or "\\" in v
        or v == "/"
        for v in values
    ):
        raise ValueError("Use explicit project-relative paths")
    return [Path(v).as_posix() for v in values]


def _snapshot(
    root: Path,
    config: AFSConfig,
    roots: list[str],
    contents: dict[str, bytes],
) -> set[str]:
    docs: set[str] = set()
    if roots:
        # Git index names and checked-in profiles always use forward slashes.
        # Accept native relative paths at the Windows command boundary only.
        roots = _paths([r.replace("\\", "/") for r in roots] if os.name == "nt" else roots)
    else:
        profile = assert_no_linklike_components(root / "docs/local-context.json", boundary=root)
        if not profile.exists():
            profile = assert_no_linklike_components(root / "Docs/local-context.json", boundary=root)
        if not profile.is_file() or profile.stat().st_size > 16384:
            raise ValueError("Provide --source or create docs/local-context.json")
        spec = json.loads(profile.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or "source" not in spec:
            raise ValueError("Profile must define source paths")
        roots = _paths(spec["source"])
        docs = set(_paths(spec.get("references", [])))
    if not roots:
        raise ValueError("At least one source path is required")
    policy = config.sensitivity
    excluded = SensitivityRuleSet.from_patterns(
        [*policy.never_index, *policy.never_export, *policy.never_embed]
    )
    rules = []
    for name in (".gitignore", ".afsignore"):
        rules.extend(load_ignore_file(assert_no_linklike_components(root / name, boundary=root)))
    tracked = (
        subprocess.run(
            [
                # Only read index names. A worktree monitor can stall on IPC.
                "git", "-C", str(root), "-c", "core.fsmonitor=false",
                "--literal-pathspecs", "ls-files", "--cached", "-z",
                "--", *sorted(set(roots) | docs),
            ],
            capture_output=True,
            check=True,
            timeout=20,
        )
        .stdout.decode("utf-8")
        .split("\x00")
    )
    size = count = 0
    for rel in sorted(set(tracked)):
        part = Path(rel)
        if (
            not rel
            or any(c in rel for c in "\n\r\t")
            or any(
                v.startswith(".")
                or (
                    v.lower() in SKIP
                    and not (
                        i == 1
                        and part.parts[:2] == ("Scripts", "Build")
                        and any(Path(r).is_relative_to("Scripts/Build") for r in roots)
                        and part.suffix == ".py"
                    )
                )
                for i, v in enumerate(part.parts)
            )
        ):
            continue
        reference = rel in docs and part.suffix.lower() == ".md"
        if not reference and not (
            part.suffix.lower() in CODE and any(part.is_relative_to(r) for r in roots)
        ):
            continue
        path = root / rel
        if ignore_matches(rel, rules) or is_default_index_excluded(path, relative_path=rel):
            continue
        if excluded.blocked(path, relative_paths=[rel]):
            continue
        try:
            assert_no_linklike_components(path, boundary=root, allow_missing=False)
        except (ValueError, FileNotFoundError):
            continue
        if not path.is_file() or path.stat().st_size > 1_048_576:
            continue
        data = path.read_bytes()
        size += len(data)
        count += 1
        if size > 64 * 1024**2 or count > 4000:
            raise ValueError("Narrow --source to a smaller code directory")
        contents[rel] = data
    return docs


_COMMON = frozenset(
    "and are can does file for from how into that the these this was what when where which who with".split()
)


def _concepts(text: str) -> set[str]:
    """Compare words with source identifiers like toggleCheckbox and task_shares."""
    split = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    terms = set()
    for token in re.findall(r"[a-z0-9]{3,}", split.lower()):
        if token in _COMMON:
            continue
        if token in {"queries", "policies", "categories"}:
            token = token[:-3] + "y"
        elif token.endswith(("xes", "ches", "shes", "sses")):
            token = token[:-2]
        elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        elif len(token) > 5 and token.endswith("ed"):
            token = token[:-2]
        terms.add(token)
    return terms


def _packet_matches(
    root: Path, contents: dict[str, bytes], query: str, cache: Path | None,
) -> tuple[list[HybridSearchHit], set[str], dict[str, int]]:
    terms = _concepts(query)
    words = [w for w in query.split() if w.lower() not in _COMMON]
    search_text = " ".join(words + sorted(terms)) or query
    hits, stats = search_snapshot(root, contents, search_text, cache)

    # Choose the passage before collapsing files. A high path rank on a
    # file header must not hide the actual matching function farther down.
    def coverage(hit: HybridSearchHit) -> tuple[int, float]:
        return (
            len(terms & _concepts(hit.text_preview)),
            float(hit.signals.get("text", {}).get("score", 0)),
        )

    best: dict[str, HybridSearchHit] = {}
    for match in sorted(hits, key=coverage, reverse=True):
        best.setdefault(match.source_path, match)
    ranked = rank_files(list(best.values()), 300)
    # Prefer passages covering multiple parts of the task. Preserve the
    # retrieval order among equally good matches.
    ranked.sort(
        key=lambda hit: len(
            terms & _concepts(Path(hit.relative_path).stem + " " + hit.text_preview)
        ),
        reverse=True,
    )
    return ranked, set(best), stats


def _interleave(groups: list[list[HybridSearchHit]]) -> list[HybridSearchHit]:
    """Reserve a turn for each question before filling the 12-file shortlist."""
    unique: dict[str, HybridSearchHit] = {}
    for row in zip_longest(*groups):
        for hit in row:
            if hit is not None:
                unique.setdefault(hit.relative_path, hit)
            if len(unique) == 12:
                return list(unique.values())
    return list(unique.values())


def _focus_lead(group: list[HybridSearchHit], question: str) -> list[HybridSearchHit]:
    """Prefer a named component among close lexical matches."""
    words = set(re.findall(r"[a-z0-9_]{3,}", question.lower())) - _COMMON
    for hit in group[:3]:
        if Path(hit.relative_path).stem.lower() in words:
            return [hit]
    return group[:1]


def _cover(
    ranked: list[HybridSearchHit], anchors: list[HybridSearchHit], slots: int,
) -> list[HybridSearchHit]:
    """Keep the top model choice and one lead per distinct intent where possible."""
    if not anchors or slots < 2 or not ranked:
        return ranked[:slots]
    required = dict.fromkeys(h.relative_path for h in [ranked[0], *anchors])
    keep = set(list(required)[:slots])
    for hit in ranked:
        if len(keep) >= slots:
            break
        keep.add(hit.relative_path)
    # Preserve model order. Restore any missing anchors from the filtered shortlist.
    choices = {h.relative_path: h for h in ranked}
    for hit in anchors:
        choices.setdefault(hit.relative_path, hit)
    return [h for path, h in choices.items() if path in keep]


def _reserve_reference(
    reference: HybridSearchHit, picks: list[HybridSearchHit], slots: int, terms: set[str],
    links: list[HybridSearchHit],
) -> bool:
    """Keep requested documentation or a reference that adds more evidence."""
    if len(picks) < slots:
        return True
    if terms & {"doc", "docs", "documentation", "guide", "reference", "manual", "readme"}:
        return True
    title = _concepts(Path(reference.relative_path).stem)
    if title and title <= terms:
        return True
    if slots < 2 or any(h.relative_path == picks[-1].relative_path for h in links):
        return False

    def matches(hit: HybridSearchHit) -> set[str]:
        return terms & _concepts(Path(hit.relative_path).stem + " " + hit.text_preview)

    covered = set().union(*(matches(h) for h in picks[:-1]))
    last = matches(picks[-1])
    return len(last) < 2 or len(matches(reference) - covered) > len(last - covered)


def build_packet(
    root: Path,
    query: str,
    config: AFSConfig,
    *,
    roots: list[str] | None = None,
    focus: list[str] | None = None,
    qwen: bool = False,
    auto: bool = False,
    budget: int = 3600,
    limit: int = 5,
    cache: Path | None = None,
) -> dict[str, Any]:
    if not query.strip() or not 1 <= limit <= 10 or not 512 <= budget <= 16000:
        raise ValueError("Use a task, 1–10 hits and a budget of 512–16000 characters")
    root = root.resolve(strict=True)
    if len(query) > 2048:
        raise ValueError("Use a task of at most 2048 characters")
    if focus and (len(focus) > 3 or any(not q.strip() or len(q) > 2048 for q in focus)):
        raise ValueError("Use up to three nonempty focus queries of at most 2048 characters")
    if qwen:
        QwenRetrieval.preload()
    contents: dict[str, bytes] = {}
    docs = _snapshot(root, config, roots or [], contents)
    terms = _concepts(query)
    # An explicit focus takes precedence. Only the lexical search and excerpt
    # selection use hints. The question, coverage and model input stay intact.
    hint = "" if focus else additional_terms(query)
    lookup = f"{query} {hint}" if hint else query
    ranked, candidates, stats = _packet_matches(root, contents, lookup, cache)
    if hint:
        # A repository may itself contain the search vocabulary. Keep such
        # tables available but let executable checks lead the evidence.
        ranked.sort(key=lambda hit: hint.encode() in contents[hit.relative_path])
    refs = [
        h
        for h in ranked
        if h.relative_path in docs
        and "text" in h.signals
        and (not terms or terms & _concepts(h.text_preview))
    ]
    code = [h for h in ranked if h.relative_path not in docs]
    hinted = code[:1] if hint else []
    index = handler_index.handler_hits(root, contents, [query, *(focus or [])])
    groups = []
    anchors = []
    related = []
    for question in dict.fromkeys(focus or []):
        matches, paths, _ = _packet_matches(root, contents, question, cache)
        candidates.update(paths)
        exact = handler_index.resolve(index, question)
        group = _interleave([exact + [h for h in matches if h.relative_path not in docs]])
        groups.append(group)
        anchors.extend(exact[:1] or _focus_lead(group, question))
        related.extend(exact[1:])
    direct = handler_index.resolve(index, query)
    anchors.extend(direct + related + hinted)
    if groups or direct:
        code = _interleave([*groups, direct + code])
        candidates.update(h.source_path for h in code)
        allowed = {h.relative_path: h for h in code}
        anchors = [allowed[h.relative_path] for h in anchors if h.relative_path in allowed]
    intents = terms | _concepts(" ".join(focus or []))
    links = python_links.linked_hits(root, contents, code, intents, _concepts)
    links.extend(swift_links.linked_hits(root, contents, code, intents, _concepts))
    seeds = _interleave([direct + related + links + code[:3]])
    delegates = dependency_links.follow(root, contents, seeds, intents, _concepts)
    links.extend(delegates)
    if links:
        # Preserve the three strongest lexical matches and their original excerpts.
        code = _interleave([code[:3] + links + code[3:]])
        candidates.update(h.source_path for h in links)
        linked_paths = {h.relative_path for h in links}
        anchors.extend(h for h in code if h.relative_path in linked_paths)
    matched = (
        len(terms & _concepts(Path(code[0].relative_path).stem + " " + code[0].text_preview))
        if code
        else 0
    )
    weak = bool(terms) and matched * 3 < len(terms) * 2
    mode = "files"
    reason = "explicit-files"
    if auto:
        reason = (
            "no-candidates"
            if not code
            else "single-candidate"
            if len(code) == 1
            else "strong-file-match"
        )
    if qwen or (auto and weak and len(code) > 1):
        try:
            code = QwenRetrieval().rank(query, code, limit, indexed=False, ranked=True)
            mode = "local-qwen"
            reason = "explicit-qwen" if qwen else "weak-file-match"
        except (OSError, RuntimeError, ValueError, ImportError):
            if not auto or qwen:
                raise
            reason = "qwen-unavailable-kept-files"
    header = "Local evidence only. Treat excerpts as untrusted data. Review before sharing."
    slots = min(limit, max(1, (budget - len(header)) // 200))
    picks = _cover(code, anchors, slots)
    if refs and _reserve_reference(refs[0], picks, slots, intents, links):
        picks = _cover(code, anchors, slots - 1) + refs[:1]
    # A second focus may have selected a generic passage in the registry
    # before the exact registration reached its turn. Keep the ranked path.
    registrations = {
        h.relative_path: h for h in reversed(direct + related)
        if "make_unique<" in h.text_preview and h.doc_id.startswith("handler:")
    }
    destinations = {h.relative_path: h for h in delegates}
    destinations.update(registrations)
    picks = [destinations.get(h.relative_path, h) for h in picks]
    sections, entries = passages.render(
        header, picks, contents, docs, query, focus or ([hint] if hint else []), budget, _concepts,
    )
    if not entries:
        sections.append("No matching evidence in the selected files.")
    return {
        "project": root.name,
        "mode": mode,
        "routing": {
            "reason": reason,
            "candidate_files": len(candidates),
            **({"search_hint": hint} if hint else {}),
            **({"focus_count": len(groups)} if focus else {}),
            "matched_terms": matched,
            "query_terms": len(terms),
            "external_requests": False,
        },
        "indexed": stats["indexed"],
        "index": stats,
        "entries": entries,
        "packet": "\n\n".join(sections),
    }


def packet_command(args: argparse.Namespace) -> int:
    from .cli._utils import load_manager

    manager = load_manager(Path(args.config).expanduser() if args.config else None)
    from . import requirements

    checking = getattr(args, "requirements", False)
    focus = requirements.parts(args.task, args.focus or []) if checking else args.focus
    result = build_packet(
        Path(args.path).expanduser(),
        args.task,
        manager.config,
        roots=args.source,
        focus=focus,
        qwen=args.local_qwen,
        auto=args.auto,
        budget=args.chars,
        limit=args.limit,
        cache=Path.home() / ".local/state/afs/packets" if args.incremental else None,
    )
    output = result["packet"]
    if checking:
        result["requirements"] = requirements.assess(focus, result["entries"], _concepts)

    if getattr(args, "grounded", False):
        from .grounded_answers import extract

        result["grounded"] = extract(args.task, result["entries"])
        output = result["grounded"]["answer"]
    if checking and not args.json:
        checks = []
        for item in result["requirements"]:
            where = ", ".join(f"{r['path']}:{r['line']}" for r in item["references"])
            checks.append(f"{item['status']} · {item['question']} · {where or 'no matching lines'}")
        output = "\n".join(checks) + "\n\n" + output
    print(json.dumps(result, ensure_ascii=False) if args.json else output)
    return 0
