from __future__ import annotations

from pathlib import Path

import pytest

from afs.context_layout import scaffold_v2
from afs.project_registry import COMMON_SCOPE_ID, ProjectRegistry
from afs.schema import AFSConfig, SensitivityConfig
from afs.search_service import ScopedSearchRequest, search_scoped


def _central_context(tmp_path: Path) -> tuple[Path, Path, Path, ProjectRegistry]:
    context = tmp_path / ".context"
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    alpha.mkdir()
    beta.mkdir()
    scaffold_v2(context)
    registry = ProjectRegistry(context)
    registry.register(alpha)
    registry.register(beta)
    return context, alpha, beta, registry


def _fake_embedder_factory(calls: list[str]):
    def factory(provider: str, **kwargs):
        def embed(text: str) -> list[float]:
            calls.append(text)
            return [1.0, 0.5, 0.25]

        embed._afs_embedding_provider = provider  # type: ignore[attr-defined]
        default_model = (
            "nomic-embed-text" if provider == "ollama" else "gemini-embedding-2"
        )
        embed._afs_embedding_model = kwargs.get(  # type: ignore[attr-defined]
            "model", default_model
        )
        embed._afs_embedding_dimension = 3  # type: ignore[attr-defined]
        embed._afs_embedding_instruction = kwargs.get(  # type: ignore[attr-defined]
            "task_type", "RETRIEVAL_DOCUMENT"
        )
        return embed

    return factory


def test_search_scoped_limits_v2_results_to_current_project_and_common(
    tmp_path: Path,
) -> None:
    context, alpha, beta, registry = _central_context(tmp_path)
    (alpha / "alpha.md").write_text("boundary-token alpha", encoding="utf-8")
    (beta / "beta.md").write_text("boundary-token beta-private", encoding="utf-8")
    common = context / "knowledge" / "common"
    common.mkdir(parents=True, exist_ok=True)
    (common / "shared.md").write_text("boundary-token common", encoding="utf-8")

    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="boundary-token",
            rebuild=True,
        ),
        config=AFSConfig(),
    )

    alpha_record = registry.resolve(alpha)
    assert alpha_record is not None
    assert result.project_id == alpha_record.project_id
    assert result.scope_id == alpha_record.scope_id
    assert {Path(hit.source_path).name for hit in result.response.results} == {
        "alpha.md",
        "shared.md",
    }
    payload = result.to_dict()
    assert payload["project_id"] == alpha_record.project_id
    assert payload["rebuilt"] is True
    assert payload["semantic_status"] == "not_requested"
    assert payload["semantic_requested"] is False
    assert payload["embedding_provider"] == ""
    assert payload["embedding_model"] == ""


def test_search_scoped_does_not_construct_embedder_without_semantic_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, alpha, _beta, _registry = _central_context(tmp_path)
    (alpha / "keyword.md").write_text("local-keyword", encoding="utf-8")

    def unexpected_factory(_provider: str, **_kwargs):
        raise AssertionError("embedding factory called without semantic opt-in")

    monkeypatch.setattr("afs.embeddings.create_embed_fn", unexpected_factory)
    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="local-keyword",
            rebuild=True,
            semantic=False,
        ),
        config=AFSConfig(),
    )

    assert result.response.semantic_status == "not_requested"
    assert [Path(hit.source_path).name for hit in result.response.results] == ["keyword.md"]


def test_search_request_rejects_invalid_input_before_semantic_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, alpha, _beta, _registry = _central_context(tmp_path)
    (alpha / "secret.md").write_text("must-not-be-embedded", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr("afs.embeddings.create_embed_fn", _fake_embedder_factory(calls))

    with pytest.raises(ValueError, match="query cannot be empty"):
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="  ",
            semantic=True,
        )
    assert calls == []

    with pytest.raises(ValueError, match="between 1 and 100"):
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="valid",
            limit=0,
        )


def test_search_scoped_semantic_coverage_is_current_plus_common(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, alpha, beta, registry = _central_context(tmp_path)
    (alpha / "alpha.md").write_text("alpha-semantic-canary", encoding="utf-8")
    (beta / "beta.md").write_text("beta-semantic-secret", encoding="utf-8")
    common = context / "knowledge" / "common"
    common.mkdir(parents=True, exist_ok=True)
    (common / "shared.md").write_text("common-semantic-canary", encoding="utf-8")
    embed_calls: list[str] = []
    factory = _fake_embedder_factory(embed_calls)
    monkeypatch.setattr("afs.embeddings.create_embed_fn", factory)
    monkeypatch.setattr("afs.hybrid_search.create_embed_fn", factory)

    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="semantic canary",
            semantic=True,
            embedding_provider="ollama",
        ),
        config=AFSConfig(),
    )

    alpha_record = registry.resolve(alpha)
    assert alpha_record is not None
    assert result.build is not None
    assert set(result.build.intended_scope_ids) == {
        alpha_record.scope_id,
        COMMON_SCOPE_ID,
    }
    assert set(result.build.embedded_scope_ids) == {
        alpha_record.scope_id,
        COMMON_SCOPE_ID,
    }
    assert result.response.semantic_status == "ready"
    assert result.embedding_provider == "ollama"
    assert result.embedding_model == "nomic-embed-text"
    assert result.to_dict()["embedding_model"] == "nomic-embed-text"
    transmitted = "\n".join(embed_calls)
    assert "alpha-semantic-canary" in transmitted
    assert "common-semantic-canary" in transmitted
    assert "beta-semantic-secret" not in transmitted


def test_search_scoped_enforces_sensitivity_for_index_embedding_and_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, alpha, _beta, _registry = _central_context(tmp_path)
    for name, marker in (
        ("visible.md", "policy-token visible-canary"),
        ("blocked-index.md", "policy-token index-secret"),
        ("blocked-embed.md", "policy-token embed-secret"),
        ("blocked-export.md", "policy-token export-secret"),
    ):
        (alpha / name).write_text(marker, encoding="utf-8")
    embed_calls: list[str] = []
    factory = _fake_embedder_factory(embed_calls)
    monkeypatch.setattr("afs.embeddings.create_embed_fn", factory)
    monkeypatch.setattr("afs.hybrid_search.create_embed_fn", factory)
    config = AFSConfig(
        sensitivity=SensitivityConfig(
            never_index=["blocked-index.md"],
            never_embed=["blocked-embed.md"],
            never_export=["blocked-export.md"],
        )
    )

    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="policy-token",
            rebuild=True,
            semantic=True,
        ),
        config=config,
    )

    result_names = {Path(hit.source_path).name for hit in result.response.results}
    assert "visible.md" in result_names
    assert "blocked-index.md" not in result_names
    assert "blocked-export.md" not in result_names
    transmitted = "\n".join(embed_calls)
    assert "visible-canary" in transmitted
    assert "index-secret" not in transmitted
    assert "embed-secret" not in transmitted
    assert "export-secret" not in transmitted


def test_search_scoped_excludes_exact_paths_before_index_and_embedding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, alpha, _beta, _registry = _central_context(tmp_path)
    visible = alpha / "visible.md"
    excluded = alpha / "generated-report.md"
    visible.write_text("exclusion-token visible-canary", encoding="utf-8")
    excluded.write_text(
        "exclusion-token generated-report-must-not-transmit",
        encoding="utf-8",
    )
    embed_calls: list[str] = []
    factory = _fake_embedder_factory(embed_calls)
    monkeypatch.setattr("afs.embeddings.create_embed_fn", factory)
    monkeypatch.setattr("afs.hybrid_search.create_embed_fn", factory)

    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="exclusion-token",
            rebuild=True,
            semantic=True,
            embedding_provider="ollama",
            excluded_paths=(excluded,),
        ),
        config=AFSConfig(),
    )

    assert {Path(hit.source_path).name for hit in result.response.results} == {
        "visible.md"
    }
    transmitted = "\n".join(embed_calls)
    assert "visible-canary" in transmitted
    assert "generated-report-must-not-transmit" not in transmitted


def test_search_scoped_federates_read_only_providers_with_sensitivity_and_fail_open(
    tmp_path: Path,
) -> None:
    from afs.search_service import (
        FederatedSearchContext,
        FederatedSearchHit,
        register_search_provider,
        registered_search_providers,
        unregister_search_provider,
    )

    context, alpha, _beta, _registry = _central_context(tmp_path)
    (alpha / "local.md").write_text("federation-token local-doc", encoding="utf-8")
    blocked_file = alpha / "secret-note.md"
    blocked_file.write_text("federation-token secret", encoding="utf-8")
    external_note = tmp_path / "external_graph" / "concept.org"
    external_note.parent.mkdir(parents=True)
    external_note.write_text("federation-token graph-node", encoding="utf-8")

    class _GraphProvider:
        name = "graph_idx"

        def search(self, ctx: FederatedSearchContext):
            assert ctx.query == "federation-token"
            return [
                FederatedSearchHit(
                    provider=self.name,
                    doc_id="node-1",
                    score=10.0,
                    source_path=str(external_note),
                    relative_path="concept.org",
                    text_preview="graph concept preview",
                ),
                FederatedSearchHit(
                    provider=self.name,
                    doc_id="blocked-1",
                    score=9.0,
                    source_path=str(blocked_file),
                    relative_path="secret-note.md",
                    text_preview="should be filtered",
                ),
            ]

    def _failing_provider(_ctx: FederatedSearchContext):
        raise RuntimeError("secondary db locked")

    register_search_provider("graph_idx", _GraphProvider(), priority=10)
    register_search_provider("broken_idx", _failing_provider, priority=20)
    assert registered_search_providers() == ("graph_idx", "broken_idx")

    config = AFSConfig(sensitivity=SensitivityConfig(never_export=["secret-note.md"]))
    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="federation-token",
            rebuild=True,
        ),
        config=config,
    )

    hit_paths = {Path(hit.source_path).name for hit in result.response.results}
    assert hit_paths == {"local.md", "concept.org"}
    assert "secret-note.md" not in hit_paths
    assert result.providers_queried == ("graph_idx", "broken_idx")
    assert result.provider_errors == ("broken_idx: secondary db locked",)
    payload = result.to_dict()
    assert payload["providers_queried"] == ["graph_idx", "broken_idx"]
    assert payload["provider_errors"] == ["broken_idx: secondary db locked"]

    assert unregister_search_provider("broken_idx") is True
    assert registered_search_providers() == ("graph_idx",)


def test_federated_search_blocks_sensitive_relative_only_hits(tmp_path: Path) -> None:
    from afs.search_service import FederatedSearchContext, FederatedSearchHit

    context, alpha, _beta, _registry = _central_context(tmp_path)
    (alpha / "local.md").write_text("relative-filter-token local", encoding="utf-8")

    def _provider(_ctx: FederatedSearchContext):
        return [
            FederatedSearchHit(
                provider="p1",
                doc_id="env",
                score=10.0,
                source_path="",
                relative_path="secrets/.env",
                text_preview="TOKEN=123",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="bak",
                score=9.5,
                source_path="",
                relative_path="notes/cache.bak",
                text_preview="backup contents",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="afs-internal",
                score=9.0,
                source_path="",
                relative_path=".afs/search/state.json",
                text_preview="internal state",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="events-log",
                score=8.5,
                source_path="",
                relative_path="history/common/events_20261101.jsonl",
                text_preview="audit noise",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="custom-dir",
                score=8.0,
                source_path="",
                relative_path="private/payroll.md",
                text_preview="sensitive payroll",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="custom-basename",
                score=7.5,
                source_path="",
                relative_path="nested/secret-note.md",
                text_preview="sensitive note",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="masked-source",
                score=7.2,
                source_path=str(alpha / "local.md"),
                relative_path="private/leaked.md",
                text_preview="synthetic source path with sensitive relative path",
            ),
            FederatedSearchHit(
                provider="p1",
                doc_id="clean-virtual",
                score=7.0,
                source_path="",
                relative_path="notes/public-guide.md",
                text_preview="allowed virtual hit",
            ),
        ]

    # Even with default AFSConfig(), hard-denied (.env, events_*.jsonl) and
    # default-excluded (.afs/*, *.bak*) relative-only hits are blocked.
    default_result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="relative-filter-token",
            rebuild=True,
        ),
        config=AFSConfig(),
        include_providers=False,
        providers=[("p1", _provider)],
    )
    default_ids = {hit.doc_id for hit in default_result.response.results}
    assert "p1:env" not in default_ids
    assert "p1:bak" not in default_ids
    assert "p1:afs-internal" not in default_ids
    assert "p1:events-log" not in default_ids
    assert "p1:clean-virtual" in default_ids

    # With sensitivity patterns, relative-only and masked-source hits matching
    # either directory globs or basenames are also blocked.
    configured_result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=alpha,
            query="relative-filter-token",
            rebuild=False,
        ),
        config=AFSConfig(
            sensitivity=SensitivityConfig(
                never_export=["private/*", "secret-note.md"],
            )
        ),
        include_providers=False,
        providers=[("p1", _provider)],
    )
    configured_ids = {hit.doc_id for hit in configured_result.response.results}
    assert "p1:env" not in configured_ids
    assert "p1:bak" not in configured_ids
    assert "p1:afs-internal" not in configured_ids
    assert "p1:events-log" not in configured_ids
    assert "p1:custom-dir" not in configured_ids
    assert "p1:custom-basename" not in configured_ids
    assert "p1:masked-source" not in configured_ids
    assert "p1:clean-virtual" in configured_ids


def test_v2_search_excludes_history_event_logs_and_home_root_outside_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "fake_home"
    context = fake_home / ".context"
    desktop = fake_home / "Desktop"
    desktop.mkdir(parents=True)
    (desktop / "stray.md").write_text("hygiene-token stray-desktop-file", encoding="utf-8")
    (fake_home / "tmp_script.py").write_text("# hygiene-token stray-home-file\n", encoding="utf-8")

    scaffold_v2(context)
    registry = ProjectRegistry(context)
    registry.register(fake_home)

    history_log = context / "history" / "common" / "events_20261101.jsonl"
    history_log.parent.mkdir(parents=True, exist_ok=True)
    history_log.write_text('{"op": "hygiene-token audit-noise"}\n', encoding="utf-8")

    knowledge_doc = context / "knowledge" / "common" / "guide.md"
    knowledge_doc.parent.mkdir(parents=True, exist_ok=True)
    knowledge_doc.write_text("hygiene-token clean-knowledge-doc", encoding="utf-8")

    ignored_doc = context / "scratchpad" / "common" / "draft_ignore.md"
    ignored_doc.parent.mkdir(parents=True, exist_ok=True)
    ignored_doc.write_text("hygiene-token afsignore-excluded", encoding="utf-8")
    (context / ".afsignore").write_text("scratchpad/common/draft_ignore.md\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    result = search_scoped(
        ScopedSearchRequest(
            context_root=context,
            project_path=fake_home,
            query="hygiene-token",
            rebuild=True,
        ),
        config=AFSConfig(),
    )

    hit_names = {Path(hit.source_path).name for hit in result.response.results}
    assert hit_names == {"guide.md"}
    assert "events_20261101.jsonl" not in hit_names
    assert "stray.md" not in hit_names
    assert "tmp_script.py" not in hit_names
    assert "draft_ignore.md" not in hit_names
