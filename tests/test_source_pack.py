import json
import subprocess

import pytest

from afs.cli import build_parser
from afs.schema import AFSConfig, SensitivityConfig
from afs.source_pack import build_packet


@pytest.fixture(autouse=True)
def isolate_shortlist_worker(monkeypatch):
    # Mocked rank calls must not preload real MLX weights in a launcher shell.
    monkeypatch.setenv("AFS_QWEN_WORKER", "0")


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for directory in ("src", "docs", "data"):
        (root / directory).mkdir()
    files = {
        "src/AFSTaskExtractor.swift": "func toggleCheckbox() {\n    // markdown tasks\n}\n",
        "src/secret.py": "password = 'abc123456789' # markdown tasks",
        "src/blocked.py": "markdown tasks excluded",
        "src/hidden.py": "markdown tasks ignored",
        "src/other.py": "markdown tasks " * 200,
        "src/notes.txt": "markdown tasks private",
        "data/training.py": "markdown tasks training",
        "docs/decision.md": "Markdown tasks require an explicit checkbox.",
        ".afsignore": "src/hidden.py",
    }
    for path, data in files.items():
        (root / path).write_text(data)
    (root / "docs/local-context.json").write_text(
        json.dumps({"source": ["src", "data"], "references": ["docs/decision.md"]})
    )
    (root / "src/link.py").symlink_to(root / "data/training.py")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    (root / "src/private.py").write_text("markdown tasks untracked")
    return root


@pytest.mark.parametrize("rule", ["never_export", "never_index", "never_embed"])
def test_packet_scope_and_budget(repo, rule, monkeypatch):
    monkeypatch.setenv("AFS_QWEN_ROOT", str(repo / "absent"))
    config = AFSConfig(sensitivity=SensitivityConfig(**{rule: ["src/blocked.py"]}))
    packet = build_packet(repo, "markdown tasks checkboxes", config, budget=800)
    assert len(packet["packet"]) <= 800
    paths = [hit["path"] for hit in packet["entries"]]
    assert paths == ["src/AFSTaskExtractor.swift", "src/other.py", "docs/decision.md"]
    assert "    // markdown" in packet["packet"]
    assert packet["indexed"] == 3
    assert not (repo / ".context").exists()
    for entry in packet["entries"]:
        assert entry["end"] == entry["start"] + entry["excerpt"].count("\n")


@pytest.mark.parametrize("cached", [False, True])
def test_script_sources_remain_scoped(repo, tmp_path, cached):
    for path in ("src/menu.lua", "src/verify.sh", "src/dispatch.el", "data/private.el"):
        (repo / path).write_text("example lookup identifier")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    (repo / "src/local.sh").write_text("example lookup identifier")
    packet = build_packet(
        repo, "identifier", AFSConfig(), roots=["src", "data"],
        cache=tmp_path / "cache" if cached else None,
    )
    assert {entry["path"] for entry in packet["entries"]} == {
        "src/menu.lua", "src/verify.sh", "src/dispatch.el",
    }


def test_live_edit_and_narrow_override(repo):
    target = repo / "src/other.py"
    target.write_text("uniqueconcept")
    packet = build_packet(repo, "uniqueconcept", AFSConfig(), roots=["src/other.py"])
    assert packet["entries"][0]["path"] == "src/other.py"
    target.write_text("different")
    assert not build_packet(repo, "uniqueconcept", AFSConfig(), roots=["src/other.py"])["entries"]


@pytest.mark.parametrize("root", ["..", "/tmp", "../other", ".context", "src/../../data"])
def test_unsafe_root(repo, root):
    with pytest.raises(ValueError):
        build_packet(repo, "task", AFSConfig(), roots=[root])


def test_parser_and_explicit_reranking(repo, monkeypatch):
    args = build_parser().parse_args(
        ["context", "packet", "query", "--local-qwen", "--chars", "512"]
    )
    assert args.local_qwen and args.chars == 512 and args._skip_cli_history
    seen = []

    def rank(self, query, hits, limit, **kwargs):
        seen.extend(h.relative_path for h in hits)
        return hits[:limit]

    monkeypatch.setattr("afs.qwen_retrieval.QwenRetrieval.rank", rank)
    packet = build_packet(repo, "markdown tasks", AFSConfig(), qwen=True, budget=512)
    assert seen and all(p.startswith("src/") for p in seen)
    assert len(packet["packet"]) <= 512


def test_temp_directory_does_not_break_ties(repo):
    for name in ("apple", "pear", "mango", "grape", "fig"):
        (repo / f"src/{name}.py").write_text("samewords identical")
    subprocess.run(["git", "-C", str(repo), "add", "src"], check=True)
    packets = [build_packet(repo, "samewords", AFSConfig())["packet"] for _ in range(3)]
    assert len(set(packets)) == 1


def test_long_file_selects_evidence_before_truncation(repo):
    target = repo / "src/other.py"
    target.write_text("task = None\n" * 260 + "def revoke_task_share(owner):\n    pass\n")
    packet = build_packet(repo, "revoke task share owner", AFSConfig(), roots=["src"], budget=512)
    assert "def revoke_task_share(owner)" in packet["packet"]
    assert len(packet["packet"]) <= 512


def test_auto_reranks_only_weak_matches(repo, monkeypatch):
    calls = []

    def broken(self, query, hits, limit, **kwargs):
        calls.append(query)
        raise RuntimeError("offline weights unavailable")

    monkeypatch.setattr("afs.qwen_retrieval.QwenRetrieval.rank", broken)
    strong = build_packet(repo, "markdown tasks", AFSConfig(), auto=True)
    assert strong["mode"] == "files" and not calls
    weak = build_packet(
        repo,
        "markdown tasks toggle shopping overdue timezone reminder badge",
        AFSConfig(),
        auto=True,
    )
    assert weak["routing"]["reason"] == "qwen-unavailable-kept-files"
    assert weak["entries"] and len(calls) == 1
    with pytest.raises(RuntimeError):
        build_packet(repo, "markdown tasks", AFSConfig(), qwen=True)
    assert not build_packet(repo, "nonsensicalxyz", AFSConfig(), auto=True)["entries"]
    assert len(calls) == 2


def test_explicit_build_script_scope_not_generated_tree(repo):
    for rel in ("Scripts/Build/local_ci.py", "build/cache.py", "Scripts/Build/build/other.py"):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def materialize_workspace(): pass\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    d = build_packet(repo, "materialize workspace", AFSConfig(), roots=["Scripts/Build", "build"])
    assert [e["path"] for e in d["entries"]] == ["Scripts/Build/local_ci.py"]


def test_incremental_packet_reconciles_edits_and_policy(repo, tmp_path):
    cache = tmp_path / "cache"

    def run():
        return build_packet(repo, "markdown tasks", AFSConfig(), cache=cache)

    first = run()
    second = run()
    assert first["entries"] == second["entries"]
    assert second["index"]["changed"] == 0
    assert second["index"]["reused"] > 1
    assert all("secret" not in e["path"] for e in second["entries"])
    (repo / "src/AFSTaskExtractor.swift").write_text("markdown tasks changed")
    assert run()["index"]["changed"] == 1
    (repo / ".afsignore").write_text("src/hidden.py\nsrc/AFSTaskExtractor.swift")
    (repo / "src/other.py").unlink()
    final = run()
    assert final["index"]["removed"] == 2
    assert all(
        "Extractor" not in e["path"] and "other.py" not in e["path"] for e in final["entries"]
    )
    assert next(cache.glob("*/*.sqlite3")).stat().st_mode & 0o077 == 0


def test_unsupported_version_rejected(repo, tmp_path):
    import sqlite3
    from contextlib import closing

    cache = tmp_path / "cache"
    build_packet(repo, "markdown tasks", AFSConfig(), cache=cache)
    db_path = next(cache.glob("*/*.sqlite3"))
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA user_version=9")
    with pytest.raises(ValueError, match="Unsupported packet index version"):
        build_packet(repo, "markdown tasks", AFSConfig(), cache=cache)


def test_literal_git_scope(repo, tmp_path):
    directory = repo / "src[1]"
    directory.mkdir()
    (directory / "literal.py").write_text("markdown tasks")
    subprocess.run(["git", "-C", str(repo), "add", "--all"], check=True)
    result = build_packet(repo, "markdown tasks", AFSConfig(), roots=["src[1]"],
                          cache=tmp_path / "index")
    assert [entry["path"] for entry in result["entries"]] == ["src[1]/literal.py"]
    assert result["index"]["changed"] == 1


def test_read_only_harness_uses_current_filtered_bytes(repo, tmp_path, monkeypatch):
    from afs import packet_index

    cache = tmp_path / "cache"
    config = AFSConfig()
    build_packet(repo, "markdown tasks", config, cache=cache)
    db = next(cache.glob("*/*.sqlite3"))
    original = db.read_bytes()
    (repo / "src/AFSTaskExtractor.swift").write_text("currentIdentifier only")
    (repo / "src/other.py").write_text("password = 'abc123456789' # currentIdentifier")
    (repo / "src/hidden.py").write_text("currentIdentifier")

    def denied(_):
        raise PermissionError(13, "Read-only harness")

    monkeypatch.setattr(packet_index, "index_file_lock", denied)
    fresh = build_packet(repo, "currentIdentifier", config, cache=cache)
    assert fresh["index"]["in_memory"] == 1
    assert [entry["path"] for entry in fresh["entries"]] == ["src/AFSTaskExtractor.swift"]
    assert fresh["entries"] == build_packet(repo, "currentIdentifier", config)["entries"]
    assert db.read_bytes() == original


def test_cache_errors_other_than_read_only_are_visible(repo, tmp_path, monkeypatch):
    from afs import packet_index

    def full(_):
        raise OSError(28, "disk full")

    monkeypatch.setattr(packet_index, "index_file_lock", full)
    with pytest.raises(OSError, match="disk full"):
        build_packet(repo, "markdown", AFSConfig(), cache=tmp_path / "cache")


def test_focus_merges_filtered_candidates_before_one_rerank(repo, monkeypatch):
    args = build_parser().parse_args([
        "context", "packet", "--focus", "checkbox", "--focus", "markdown",
        "--local-qwen", "tasks",
    ])
    assert args.focus == ["checkbox", "markdown"]
    calls = []

    def rank(self, query, hits, limit, **kwargs):
        calls.append((query, [hit.relative_path for hit in hits]))
        return hits[:limit]

    monkeypatch.setattr("afs.qwen_retrieval.QwenRetrieval.rank", rank)
    config = AFSConfig(sensitivity=SensitivityConfig(never_embed=["src/blocked.py"]))
    packet = build_packet(repo, args.task, config, focus=args.focus, qwen=True, budget=800)
    assert len(calls) == 1
    query, paths = calls[0]
    assert query == "tasks" and len(set(paths)) == len(paths)
    assert set(paths) == {"src/AFSTaskExtractor.swift", "src/other.py"}
    assert len(packet["packet"]) <= 800
    assert packet["routing"]["focus_count"] == 2


@pytest.mark.parametrize("focus", [[" "], ["x" * 2049], ["a", "b", "c", "d"]])
def test_focus_rejects_unbounded_queries(repo, focus):
    with pytest.raises(ValueError, match="focus"):
        build_packet(repo, "tasks", AFSConfig(), focus=focus)


def test_focus_interleaves_per_file_with_bounded_shortlist():
    from types import SimpleNamespace

    from afs.source_pack import _interleave

    left = [SimpleNamespace(relative_path=f"file{i}") for i in range(15)]
    right = [SimpleNamespace(relative_path=f"file{i}") for i in (0, 30, 31)]
    result = _interleave([left, right, []])
    assert len(result) == 12
    assert len({h.relative_path for h in result}) == 12
    assert result[0] is left[0]
    assert result[:5] == [left[0], left[1], right[1], left[2], right[2]]


def test_coverage_preserves_winner_and_restores_missing_focus():
    from types import SimpleNamespace

    from afs.source_pack import _cover

    a, b, c, d = [SimpleNamespace(relative_path=x) for x in "abcd"]
    assert _cover([a, b, c], [c, d, d], 3) == [a, c, d]
    assert _cover([a, b, c], [d], 1) == [a]
    assert _cover([a, b, c], [], 2) == [a, b]
    assert _cover([a, b], [b, b], 3) == [a, b]


def test_command_joins_only_filtered_handler_files(repo, monkeypatch):
    folder = repo / "src/cli/handlers"
    folder.mkdir(parents=True)
    (folder / "demo.h").write_text(
        'class DemoCommandHandler {\n'
        '  std::string GetName() const override { return "example-run"; }\n};\n'
    )
    (folder / "demo.cc").write_text(
        "void DemoCommandHandler::Execute() {}\n"
        "void DemoCommandHandler::ExecuteWithContext() {}\n"
    )
    (folder / "registry.cc").write_text(
        "handlers.push_back(std::make_unique<DemoCommandHandler>());\n"
    )
    subprocess.run(["git", "-C", str(repo), "add", str(folder)], check=True)
    implementation = "src/cli/handlers/demo.cc"
    registry = "src/cli/handlers/registry.cc"
    direct = build_packet(repo, "example-run", AFSConfig())
    assert [e["path"] for e in direct["entries"]][:2] == [implementation, registry]
    assert direct["entries"][0]["start"] == 2

    def rank(self, query, hits, limit, **kwargs):
        return [h for h in hits if h.relative_path.endswith(".h")]

    monkeypatch.setattr("afs.qwen_retrieval.QwenRetrieval.rank", rank)
    focused = build_packet(repo, "demo", AFSConfig(), focus=["example-run"], qwen=True)
    assert [e["path"] for e in focused["entries"]][1:3] == [implementation, registry]
    blocked = AFSConfig(sensitivity=SensitivityConfig(never_embed=[implementation]))
    safe = build_packet(repo, "example-run", blocked)
    assert implementation not in safe["packet"] and registry in safe["packet"]
    (folder / "demo.h").unlink()
    assert registry not in build_packet(repo, "example-run", AFSConfig())["packet"]


def test_focus_lead_prefers_a_named_component_only_near_the_top():
    from types import SimpleNamespace

    from afs.source_pack import _focus_lead

    hits = [SimpleNamespace(relative_path=f"src/{x}.py") for x in ("app", "client", "api", "server")]
    assert _focus_lead(hits, "Client status") == hits[1:2]
    assert _focus_lead(hits, "server status") == hits[:1]
    assert _focus_lead(hits, "clients") == hits[:1]
    assert _focus_lead([], "app") == []


@pytest.mark.parametrize("statement", [
    "import helpers as h\nh.load_inventory()",
    "from .helpers import load_inventory as fetch\nfetch()",
    "from . import helpers as h\nh.load_inventory()",
    "from src.helpers import load_inventory\nload_inventory()",
])
def test_python_call_links_are_static_and_scoped(repo, statement):
    from types import SimpleNamespace

    from afs.python_links import linked_hits
    from afs.source_pack import _concepts

    data = {
        "src/start.py": (statement + "\nraise RuntimeError('never run')").encode(),
        "src/helpers.py": b"raise RuntimeError('never run')\ndef load_inventory():\n    pass\n",
    }
    hits = [SimpleNamespace(relative_path="src/start.py")]
    terms = _concepts("load inventory")
    linked = linked_hits(repo, data, hits, terms, _concepts)
    assert [(h.relative_path, h.line_start) for h in linked] == [("src/helpers.py", 2)]
    assert not linked_hits(repo, data, hits, {"load"}, _concepts)
    data.pop("src/helpers.py")
    assert not linked_hits(repo, data, hits, terms, _concepts)


def test_python_links_skip_ambiguous_uncalled_and_invalid_sources(repo):
    from types import SimpleNamespace

    from afs.python_links import linked_hits
    from afs.source_pack import _concepts

    source = b"def load_inventory(): pass"
    data = {"a/lib.py": source, "b/lib.py": source, "app.py": b"import lib\nlib.load_inventory()"}
    hits = [SimpleNamespace(relative_path="app.py")]

    def links():
        return linked_hits(repo, data, hits, {"load", "inventory"}, _concepts)

    assert not links()
    data.pop("b/lib.py")
    assert links()
    data["app.py"] = b"import lib\n# lib.load_inventory()"
    assert not links()
    data["app.py"] = b"import lib\nlib.load_inventory("
    assert not links()
    data["app.py"] = b"import lib\nlib.load_inventory()"
    data["a/lib.py"] = b"\xff"
    assert not links()


def test_reference_yields_to_strong_source_but_keeps_explicit_docs():
    from types import SimpleNamespace

    from afs.source_pack import _reserve_reference

    doc = SimpleNamespace(relative_path="docs/overview.md", text_preview="resolve")
    first = SimpleNamespace(relative_path="src/resolve.py", text_preview="resolve")
    last = SimpleNamespace(relative_path="src/archive.py", text_preview="resolve archive")
    terms = {"resolve", "archive"}
    assert not _reserve_reference(doc, [first, last], 2, terms, [])
    assert _reserve_reference(doc, [first, last], 2, terms | {"documentation"}, [])
    assert _reserve_reference(doc, [first, last], 2, terms | {"overview"}, [])
    assert _reserve_reference(doc, [first], 2, terms, [])
    assert not _reserve_reference(doc, [first], 1, terms, [])
    assert not _reserve_reference(doc, [first, last], 2, {"archive"}, [last])
    assert _reserve_reference(doc, [first, last], 2, {"guide"}, [last])


def test_python_links_recover_a_lower_ranked_caller(repo):
    from types import SimpleNamespace

    from afs.python_links import linked_hits
    from afs.source_pack import _concepts

    data = {"src/lib.py": b"def load_inventory(): pass"}
    data.update({f"src/module{i}.py": b"" for i in range(6)})
    data["src/start.py"] = b"from .lib import load_inventory\nload_inventory()"
    hits = [SimpleNamespace(relative_path=p) for p in data]
    assert linked_hits(repo, data, hits, {"load", "inventory"}, _concepts) == [hits[-1]]
    data["src/lib.py"] = b"def unrelated(): pass"
    assert not linked_hits(repo, data, hits, {"load", "inventory"}, _concepts)


def test_passage_ranges_reconstruct_distant_python_branches(repo):
    source = (
        "def choose_channel(mode):\n    if mode == 'offline': return cached_inventory()\n"
        + "    keep_going()\n" * 100
        + "    return refresh_inventory(mode)\n"
    )
    (repo / "src/other.py").write_text(source)
    packet = build_packet(repo, "choose channel offline cached_inventory refresh_inventory",
                          AFSConfig(), roots=["src/other.py"], budget=610)
    entry = packet["entries"][0]
    assert "cached_inventory()" in entry["excerpt"]
    assert "refresh_inventory(mode)" in entry["excerpt"]
    assert len(entry["ranges"]) >= 2
    assert len(packet["packet"]) <= 610
    for start, end in entry["ranges"]:
        assert "\n".join(source.splitlines()[start - 1:end]) in entry["excerpt"]


def test_swift_typed_calls_and_scope(repo):
    from types import SimpleNamespace

    from afs.source_pack import _concepts
    from afs.swift_links import linked_hits

    data = {
        "src/Action.swift": b"func open(_ m: Menu) { m.select() }",
        "src/Model.swift": b"struct Menu {\n  func select() { commit() }\n}",
    }
    hits = [SimpleNamespace(relative_path="src/Action.swift")]

    def links():
        return linked_hits(repo, data, hits, {"menu", "select"}, _concepts)

    assert [(h.relative_path, h.line_start) for h in links()] == [("src/Model.swift", 2)]
    data["src/Extra.swift"] = b"extension Menu {\n  func select(item: Int) {}\n}"
    assert not links()
    data.pop("src/Extra.swift")
    data.pop("src/Model.swift")
    assert not links()


def test_adaptive_space_and_hard_caps():
    from afs.passages import Plan, allocate

    short = Plan(["register(Handler)"], [0], 0.3)
    long = Plan(["work()" for _ in range(500)], [0], 1.5)
    small, large = allocate([short, long], 1200)
    assert small < 30 and large > 1150 and small + large <= 1200
    assert max(allocate([long, long], 15000)) <= 2200


def test_header_without_recognized_functions(repo):
    (repo / "src/defines.h").write_text("#define INVENTORY_MAX 12\n")
    subprocess.run(["git", "-C", str(repo), "add", "src/defines.h"], check=True)
    result = build_packet(repo, "inventory", AFSConfig(), roots=["src/defines.h"])
    assert result["entries"][0]["excerpt"] == "#define INVENTORY_MAX 12"


def test_delegating_cpp_handler_can_include_earlier_helper():
    from types import SimpleNamespace

    from afs.passages import _excerpt, _plan
    from afs.source_pack import _concepts

    lines = [
        "Status ReadItems() {", "  return inventory.list_items();", "}",
        *(["// unrelated"] * 50), "Status ListCommandHandler::Execute() {",
        "  return ReadItems();", "}",
    ]
    hit = SimpleNamespace(relative_path="demo.cc", doc_id="handler:demo.cc:54",
                          line_start=54, line_end=56)
    plan = _plan(hit, lines, _concepts, _concepts("inventory list items"), set(), set())
    text, ranges = _excerpt(plan, 375)
    assert "inventory.list_items()" in text and "ListCommandHandler::Execute" in text
    assert len(ranges) == 2


def test_named_protocol_operation_keeps_short_python_body(repo):
    source = (
        "def _tool_inventory_list(manager):\n"
        "    items = manager.read()\n"
        "    return sorted(items)\n"
        + "\n# inventory list manager status\n" * 40
    )
    (repo / "src/other.py").write_text(source)
    packet = build_packet(repo, "Which manager handles inventory.list?", AFSConfig(),
                          roots=["src/other.py"], budget=512)
    entry = packet["entries"][0]
    assert entry["ranges"] == [(1, 3)]
    assert "return sorted(items)" in entry["excerpt"]


def test_requested_field_mapping_stays_together(repo):
    lines = ["# unrelated field mapping\n"] * 90
    lines += ["    ORIGIN_X=west,\n", "    ORIGIN_Y=north,\n"]
    lines += ["# unrelated field mapping\n"] * 90
    (repo / "src/other.py").write_text("".join(lines))
    packet = build_packet(repo, "Which field mapping assigns ORIGIN_X and ORIGIN_Y?",
                          AFSConfig(), roots=["src/other.py"], budget=512)
    assert "ORIGIN_X=west,\n    ORIGIN_Y=north," in packet["packet"]


def test_passage_dependencies_include_guard_inputs_and_effect():
    from afs.evidence_pass import dependencies

    lines = [
        "shared = resident is not False",
        "lean = shared or warning",
        "if lean:",
        "    drop_embedding(model)",
    ]
    assert dependencies(lines, 3) == {0, 1, 2, 3}
    assert dependencies(lines, 2) == {0, 1, 2, 3}
    assert dependencies(["flag = old()", "def other():", "    return flag"], 2) == {2}


def test_second_pass_recovers_missing_operation_with_bounded_ranges():
    from afs.evidence_pass import refine
    from afs.passages import _join

    lines = ["return selected"] + ["# padding" * 7] * 6 + [
        "available = probe()",
        "if available:",
        "    activate()",
    ]
    args = (lines, [(1, 4)], [0], {"selected", "activate"}, lambda s: set(s.replace("()", "").split()))
    spans = refine(*args, 280)
    text = _join(lines, spans)
    assert "return selected" in text
    assert "available = probe()\nif available:\n    activate()" in text
    assert len(text) <= 280
    assert refine(*args, 200) == [(1, 4)]


@pytest.mark.parametrize("outcome", ["return []", "raise Conflict()", "throw Error()", "continue", "break"])
def test_followup_never_separates_existing_conditional_exit(outcome):
    from afs.evidence_pass import refine
    from afs.passages import _join

    lines = [
        "if unavailable:",
        f"    {outcome}",
        "result = fetch()",
        "#" * 220,
        "return resolve()  #" + "x" * 194,
    ]
    spans = refine(
        lines, [(1, 3)], [1, 2], {"fetch", "resolve"}, lambda s: set(s.replace("()", "").split()), 280
    )
    assert f"if unavailable:\n    {outcome}" in _join(lines, spans)


def test_followup_retains_the_source_of_an_iterated_collection():
    from afs.evidence_pass import refine
    from afs.passages import _join

    lines = [
        "const auto items = collect();",
        "for (auto item : items) {",
        "    render(item);",
        "#" * 220,
        "return resolve()  //" + "x" * 164,
    ]
    spans = refine(
        lines, [(1, 3)], [1, 2], {"resolve"}, lambda s: set(s.replace("()", "").split()), 280
    )
    assert "const auto items = collect();" in _join(lines, spans)


def test_delegation_follows_returned_value_in_filtered_snapshot(repo):
    from types import SimpleNamespace

    from afs.dependency_links import follow
    from afs.source_pack import _concepts

    seeds = [SimpleNamespace(relative_path="src/report.py")]
    caller = b"from .store import fetch as get\ndef inventory_report():\n    rows = get()\n    return rows\n"
    data = {"src/report.py": caller, "src/store.py": b"def fetch():\n    return 42\n"}
    terms = _concepts("inventory report")
    hits = follow(repo, data, seeds, terms, _concepts)
    assert [h.relative_path for h in hits] == ["src/store.py"]
    data["src/report.py"] = caller.replace(b"report()", b"report(get)")
    assert not follow(repo, data, seeds, terms, _concepts)
    data["src/report.py"] = caller
    del data["src/store.py"]
    assert not follow(repo, data, seeds, terms, _concepts)


def test_packet_includes_delegated_definition_without_symbol_in_question(repo):
    (repo / "src/other.py").write_text(
        "from .stock import lookup\ndef inventory_report():\n    return lookup()\n"
    )
    (repo / "src/stock.py").write_text("def lookup():\n    return 42\n")
    subprocess.run(["git", "add", "src/stock.py"], cwd=repo, check=True)
    result = build_packet(repo, "inventory report", AFSConfig(), roots=["src"])
    assert any(e["path"] == "src/stock.py" and "return 42" in e["excerpt"] for e in result["entries"])


def test_command_handler_follows_only_a_unique_cpp_delegate(repo):
    from types import SimpleNamespace

    from afs.dependency_links import follow
    from afs.source_pack import _concepts

    hit = SimpleNamespace(relative_path="main.cc", doc_id="handler:main.cc:2",
                          text_preview="return RenderDungeon(req);")
    data = {"main.cc": b"", "helper.cc": b"Status RenderDungeon(Request req) {\n}\n"}
    terms = _concepts("render dungeon")
    assert follow(repo, data, [hit], terms, _concepts)[0].relative_path == "helper.cc"
    data["duplicate.cc"] = data["helper.cc"]
    assert not follow(repo, data, [hit], terms, _concepts)


def test_grounded_answers_use_only_exact_lines_and_disjoint_ranges():
    from afs.grounded_answers import compose, evidence_rows

    entry = {"path": "module.py", "sha256": "abc", "ranges": [[2, 3], [19, 19]],
             "excerpt": "if eligible:\n    return 5\n… [lines 19-19]\nreturn 10"}
    rows = evidence_rows([entry])
    result = compose(rows, {"lines": [3, 2, 2]})
    assert result["answer"] == "[module.py:3]     return 5\n[module.py:19] return 10"
    assert result["facts"][0]["sha256"] == "abc"
    assert not compose(rows, {"lines": []})["facts"]
    for bad in ([0], [4], [True], ["2"], [-1], [1] * 13):
        with pytest.raises(ValueError):
            compose(rows, {"lines": bad})
    with pytest.raises(ValueError):
        compose(rows, {"lines": [1], "answer": "invented"})
    with pytest.raises(ValueError):
        evidence_rows([{**entry, "ranges": [[2, 3], [10, 10]]}])
    assert not evidence_rows([{**entry, "ranges": [[1, 1]], "excerpt": "partial…"}])


def test_grounded_context_preserves_selection_and_abstention():
    from afs.grounded_answers import balance

    rows = [
        {"text": "show_report()", "path": "view.py", "line": 1},
        {"text": "if count > 4: return report", "path": "store.py", "line": 42},
        {"text": "unrelated()", "path": "ignore.py", "line": 1},
    ]
    assert balance(rows, rows[:1], "report count") == rows[:2]
    assert not balance(rows, [], "report count")


def test_grounded_packet_option_is_explicit():
    parser = build_parser()
    assert not parser.parse_args(["context", "packet", "query"]).grounded
    assert parser.parse_args(["context", "packet", "--grounded", "query"]).grounded


def test_follow_returned_module_member_with_local_import(repo):
    from types import SimpleNamespace

    from afs.dependency_links import follow
    from afs.source_pack import _concepts

    seeds = [SimpleNamespace(relative_path="src/report.py")]
    data = {
        "src/report.py": b"def count_widgets():\n    from . import store as s\n    return s.count()",
        "src/store.py": b"def count():\n    return 3",
    }
    assert follow(repo, data, seeds, _concepts("count widgets"), _concepts)[0].line_start == 1


def test_return_link_recenters_a_lexical_match_already_in_the_packet(repo):
    (repo / "src/other.py").write_text(
        "from .stock import lookup\ndef inventory_report():\n    return lookup()\n"
    )
    (repo / "src/stock.py").write_text(
        "def lookup():\n    return 42\n" + "# unrelated\n" * 80 +
        "def explain():\n    return 'inventory report inventory report'\n"
    )
    subprocess.run(["git", "add", "src/stock.py"], cwd=repo, check=True)
    result = build_packet(repo, "inventory report", AFSConfig(), roots=["src"], budget=720)
    assert any(e["path"] == "src/stock.py" and "def lookup" in e["excerpt"] for e in result["entries"])


def test_requirement_checks_preserve_missing_parts_and_real_lines():
    from afs.requirements import assess, parts
    from afs.source_pack import _concepts

    split = parts("Where is route_picker? How does offline_cache work?", [])
    assert split == ["Where is route_picker", "How does offline_cache work"]
    assert parts("a;b;c;d", []) == ["a", "b", "c d"]
    assert parts("query", ["one", "two"]) == ["one", "two"]
    entry = {"path": "a.py", "sha256": "abc", "ranges": [[7, 7], [41, 41]],
             "excerpt": "route_picker()\n… [lines 41-41]\ncache()"}
    first, second = assess(split, [entry], _concepts)
    assert first["status"] == "candidate"
    assert first["references"] == [{"path": "a.py", "line": 7}]
    assert second["status"] == "unresolved" and "offline" in second["missing"]
    assert second["references"][0]["line"] == 41
    assert assess(["missing"], [], _concepts)[0]["status"] == "unresolved"
