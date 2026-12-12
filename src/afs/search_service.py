"""Reusable project-scoped hybrid search service.

The CLI is only one consumer of scoped retrieval.  This module owns source
assembly, index readiness, semantic opt-in, and export filtering so agents and
other callers cannot accidentally bypass the same project and sensitivity
boundaries enforced by ``afs search``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .context_layout import LAYOUT_VERSION, detect_layout_version, resolve_system_path
from .embeddings import (
    DEFAULT_FASTEMBED_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LMSTUDIO_MODEL,
    DEFAULT_MLX_EMBEDDING_MODEL,
    default_text_instructions,
)
from .hybrid_search import (
    HybridBuildResult,
    HybridSearchEngine,
    HybridSearchResponse,
    HybridSource,
    SourcePolicy,
    hybrid_hit_blocked,
    source_policy_digest,
)
from .models import ContextCategory
from .path_safety import assert_no_linklike_components
from .project_registry import COMMON_SCOPE_ID, ProjectRegistry
from .schema import AFSConfig


@dataclass(frozen=True)
class ScopedSearchRequest:
    """One bounded retrieval request against a project and its visible context."""

    context_root: Path
    project_path: Path
    query: str
    mode: str = "text"
    limit: int = 10
    rebuild: bool = False
    semantic: bool = False
    embedding_provider: str = "gemini"
    embedding_model: str | None = None
    all_projects: bool = False
    excluded_paths: tuple[Path, ...] = ()
    local_qwen: bool = False

    def __post_init__(self) -> None:
        query = self.query.strip()
        if not query:
            raise ValueError("search query cannot be empty")
        if self.mode not in {"text", "symbol", "files"}:
            raise ValueError("search mode must be text, symbol or files")
        if isinstance(self.limit, bool) or not isinstance(self.limit, int):
            raise ValueError("search limit must be an integer")
        if not 1 <= self.limit <= 100:
            raise ValueError("search limit must be between 1 and 100")
        for field_name in ("rebuild", "semantic", "all_projects", "local_qwen"):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"search {field_name} must be a boolean")
        if self.mode == "files" and self.semantic:
            raise ValueError("files mode uses keyword search only")
        if self.local_qwen:
            if self.mode != "text" or self.limit > 10:
                raise ValueError("local Qwen supports text queries with limit 1 to 10")
            if self.embedding_model or self.embedding_provider not in {"gemini", "local-qwen"}:
                raise ValueError("local Qwen uses fixed local models")
        provider = self.embedding_provider.strip()
        if not provider:
            raise ValueError("embedding provider cannot be empty")
        model = self.embedding_model.strip() if self.embedding_model else None
        excluded_paths = tuple(
            path.expanduser().resolve() for path in self.excluded_paths
        )
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "embedding_provider", provider)
        object.__setattr__(self, "embedding_model", model)
        object.__setattr__(self, "excluded_paths", excluded_paths)


@dataclass(frozen=True)
class ScopedSearchSources:
    """Authorized sources and identity resolved for a search request."""

    sources: tuple[HybridSource, ...]
    scope_id: str
    project_id: str


@dataclass
class ScopedSearchResult:
    """Search response plus index and scope provenance."""

    response: HybridSearchResponse
    context_root: Path
    project_path: Path
    scope_id: str
    project_id: str
    index_root: Path
    semantic_requested: bool
    embedding_provider: str
    embedding_model: str
    build: HybridBuildResult | None = None

    @property
    def rebuilt(self) -> bool:
        return self.build is not None

    def to_dict(self) -> dict[str, Any]:
        """Return the compatibility JSON shape emitted by ``afs search``."""

        payload = self.response.to_dict()
        payload.update(
            {
                "context_root": str(self.context_root),
                "project_path": str(self.project_path),
                "project_id": self.project_id,
                "index_root": str(self.index_root),
                "semantic_requested": self.semantic_requested,
                "embedding_provider": (
                    self.embedding_provider if self.semantic_requested else ""
                ),
                "embedding_model": (
                    self.embedding_model if self.semantic_requested else ""
                ),
                "rebuilt": self.rebuilt,
                "build": _build_payload(self.build),
            }
        )
        if self.response.mode in {"qwen-shortlist", "qwen-hybrid"}:
            from .qwen_retrieval import RERANKER

            payload.update(
                embedding_provider=self.embedding_provider,
                embedding_model=self.embedding_model,
                reranker=RERANKER,
            )
        return payload


def build_scoped_sources(
    context_root: Path,
    project_path: Path,
    *,
    semantic: bool,
    all_projects: bool,
    previously_consented_scopes: frozenset[str] = frozenset(),
    never_index: tuple[str, ...] = (),
    never_embed: tuple[str, ...] = (),
    excluded_paths: tuple[Path, ...] = (),
) -> ScopedSearchSources:
    """Assemble only sources authorized for the requesting project.

    Version 2 project access comes exclusively from the central registry.
    Registered child projects are excluded from parent codebase traversal, and
    semantic transmission remains disabled unless the request opted in.
    """

    context = context_root.expanduser().resolve()
    project = project_path.expanduser().resolve()

    def policy(*prefixes: str) -> SourcePolicy:
        return SourcePolicy(
            never_index=never_index,
            never_embed=never_embed,
            sensitivity_prefixes=tuple(prefixes),
        )

    sources: list[HybridSource] = []
    current_scope = COMMON_SCOPE_ID
    current_project_id = ""
    if detect_layout_version(context) == LAYOUT_VERSION:
        registry = ProjectRegistry(context)
        current = registry.resolve(project)
        if current is None:
            raise PermissionError(f"project is not registered in central context: {project}")
        current_scope = current.scope_id
        current_project_id = current.project_id
        records = registry.all_records() if all_projects else [current]
        for record in records:
            active = record.project_id == current.project_id
            source_path = Path(record.path).expanduser().resolve()
            excluded_roots = registry.codebase_excluded_roots(
                source_path,
                project_id=record.project_id,
            )
            embed_allowed = semantic and (
                active or all_projects or record.scope_id in previously_consented_scopes
            )
            sources.append(
                HybridSource(
                    source_path,
                    scope_id=record.scope_id,
                    project_id=record.project_id,
                    project_terms=(record.name,),
                    active=active,
                    excluded_roots=(*excluded_roots, *excluded_paths),
                    policy=policy(),
                    embed_allowed=embed_allowed,
                )
            )
            for category in ContextCategory:
                scoped_root = context / category.value / "projects" / record.project_id
                try:
                    scoped_root = assert_no_linklike_components(
                        scoped_root,
                        boundary=context,
                    )
                except ValueError:
                    if active or all_projects:
                        raise
                    continue
                if scoped_root.is_dir():
                    sources.append(
                        HybridSource(
                            scoped_root,
                            scope_id=record.scope_id,
                            project_id=record.project_id,
                            project_terms=(record.name, category.value),
                            active=active,
                            excluded_roots=excluded_paths,
                            policy=policy(
                                category.value,
                                f"{category.value}/projects/{record.project_id}",
                            ),
                            embed_allowed=embed_allowed,
                        )
                    )
        for category in ContextCategory:
            common_root = assert_no_linklike_components(
                context / category.value / "common",
                boundary=context,
            )
            if common_root.is_dir():
                sources.append(
                    HybridSource(
                        common_root,
                        scope_id=COMMON_SCOPE_ID,
                        project_terms=("common", category.value),
                        embed_allowed=semantic,
                        excluded_roots=excluded_paths,
                        policy=policy(
                            category.value,
                            f"{category.value}/common",
                        ),
                    )
                )
    else:
        sources.append(
            HybridSource(
                project,
                scope_id=COMMON_SCOPE_ID,
                project_terms=(project.name,),
                embed_allowed=semantic,
                excluded_roots=excluded_paths,
                policy=policy(),
            )
        )
        for category in ContextCategory:
            category_root = context / category.value
            if category_root.is_dir():
                sources.append(
                    HybridSource(
                        category_root,
                        scope_id=COMMON_SCOPE_ID,
                        project_terms=(category.value,),
                        embed_allowed=semantic,
                        excluded_roots=excluded_paths,
                        policy=policy(category.value),
                    )
                )

    return ScopedSearchSources(
        sources=tuple(sources),
        scope_id=current_scope,
        project_id=current_project_id,
    )


def search_scoped(
    request: ScopedSearchRequest,
    *,
    config: AFSConfig,
) -> ScopedSearchResult:
    """Build or reuse the scoped index and execute one local-first search."""

    context = request.context_root.expanduser().resolve()
    project = request.project_path.expanduser().resolve()
    index_root = resolve_system_path(context, "search")
    file_search = request.local_qwen or request.mode == "files"
    qwen = None
    if request.local_qwen:
        from .qwen_retrieval import QwenRetrieval

        qwen = QwenRetrieval()
        if not request.semantic:
            qwen.preload()
    if file_search:
        index_root = index_root.with_name(
            "search-qwen-full" if request.semantic else "search-qwen"
        )
    engine = HybridSearchEngine(index_root)
    has_index = engine.current_path.is_file() or engine.metadata_path.is_file()
    resolved_provider = "local-qwen" if qwen else request.embedding_provider
    resolved_endpoint = ""
    if resolved_provider == "auto" and request.semantic:
        from .embeddings import select_auto_embedding_provider

        probe = select_auto_embedding_provider(prefer_local=True)
        if probe is None:
            raise RuntimeError(
                "No local or cloud embedding provider is available. "
                "Start LM Studio/Ollama or run `afs embeddings probe`."
            )
        resolved_provider = probe.provider
        resolved_endpoint = probe.endpoint
        auto_model = probe.recommended_model
    else:
        auto_model = ""
    default_models = {
        "gemini": DEFAULT_GEMINI_MODEL,
        "lmstudio": DEFAULT_LMSTUDIO_MODEL,
        "ollama": "nomic-embed-text",
        "openai": "text-embedding-3-small",
        "fastembed": DEFAULT_FASTEMBED_MODEL,
        "mlx": DEFAULT_MLX_EMBEDDING_MODEL,
    }
    requested_model = request.embedding_model or auto_model or default_models.get(
        resolved_provider, "nomic-embed-text"
    )

    if qwen:
        requested_model = qwen._afs_embedding_model

    previous_metadata = _read_metadata(engine) if has_index else {}
    previously_consented_scopes: frozenset[str] = frozenset()
    collection = previous_metadata.get("collection", {})
    if (
        request.semantic
        and isinstance(collection, dict)
        and collection.get("provider") == resolved_provider
        and collection.get("model") == requested_model
    ):
        previously_consented_scopes = _scope_coverage(
            previous_metadata,
            "intended_scope_ids",
        )

    scoped = build_scoped_sources(
        context,
        project,
        semantic=request.semantic,
        all_projects=request.all_projects,
        previously_consented_scopes=previously_consented_scopes,
        never_index=tuple(config.sensitivity.never_index),
        never_embed=(
            *config.sensitivity.never_embed,
            *config.sensitivity.never_export,
        ),
        excluded_paths=request.excluded_paths,
    )
    required_semantic_scopes = _required_semantic_scopes(
        scoped.sources,
        current_scope=scoped.scope_id,
        all_projects=request.all_projects,
    )
    policy_index_ready = bool(previous_metadata) and previous_metadata.get(
        "sensitivity_policy_digest"
    ) == source_policy_digest(scoped.sources)
    semantic_index_ready = _semantic_index_ready(
        previous_metadata,
        requested=request.semantic and has_index,
        provider=resolved_provider,
        model=requested_model,
        required_scopes=required_semantic_scopes,
    )

    # This is the network/privacy boundary: no embedding backend is even
    # constructed unless the caller explicitly requested semantic retrieval.
    embed_fn: Callable[[str], list[float]] | None = None
    if request.semantic and qwen:
        # Validate availability before publishing a generation.
        _ = qwen.embedding
        embed_fn = qwen
    elif request.semantic:
        # Resolve the factory at the semantic boundary instead of module import
        # time.  Besides making the opt-in explicit, this keeps provider
        # selection patchable by library consumers and tests.
        from .embeddings import create_embed_fn

        embed_kwargs: dict[str, Any] = {"model": requested_model}
        if resolved_provider in {"lmstudio", "ollama", "openai", "mlx", "fastembed"}:
            doc_inst, query_inst = default_text_instructions(requested_model)
            if doc_inst:
                embed_kwargs["task_type"] = doc_inst
            if query_inst:
                embed_kwargs["query_task_type"] = query_inst
            if resolved_endpoint and resolved_provider in {"lmstudio", "ollama", "openai"}:
                key = "host" if resolved_provider == "ollama" else "base_url"
                embed_kwargs[key] = resolved_endpoint
        embed_fn = create_embed_fn(
            resolved_provider,
            **embed_kwargs,
        )
    build: HybridBuildResult | None = None
    if (
        request.rebuild
        or not has_index
        or not policy_index_ready
        or (request.semantic and not semantic_index_ready)
    ):
        if file_search:
            # Keep the matching lines inside the reranker and preview budgets.
            build = engine.build(
                scoped.sources, embed_fn=embed_fn, chunk_tokens=120, chunk_overlap=24
            )
        else:
            build = engine.build(scoped.sources, embed_fn=embed_fn)

    response = engine.search(
        request.query,
        scope_ids=(scoped.scope_id,) if scoped.scope_id != COMMON_SCOPE_ID else (),
        include_common=True,
        all_projects=request.all_projects,
        mode="hybrid" if request.semantic else ("text" if file_search else request.mode),
        top_k=300 if file_search else request.limit,
        query_embed_fn=qwen.query_vector if qwen and request.semantic else None,
        recreate_query_embedder=request.semantic and not qwen,
        required_scope_ids=sorted(
            {source.scope_id for source in scoped.sources if source.path.exists()}
        ),
    )
    export_patterns = [
        *config.sensitivity.never_index,
        *config.sensitivity.never_export,
    ]
    response.results = [
        hit
        for hit in response.results
        if not hybrid_hit_blocked(
            hit,
            context_root=context,
            patterns=export_patterns,
        )
    ]
    if qwen:
        if request.semantic and response.semantic_status != "ready":
            raise RuntimeError(f"Local Qwen index unavailable: {response.semantic_reason}")
        eligible = [
            hit for hit in response.results
            if not hybrid_hit_blocked(
                hit, context_root=context, patterns=config.sensitivity.never_embed
            )
        ]
        response.results = qwen.rank(
            request.query, eligible, request.limit, indexed=request.semantic
        )
        response.mode = "qwen-hybrid" if request.semantic else "qwen-shortlist"
    elif request.mode == "files":
        from .qwen_retrieval import rank_files

        response.results = rank_files(response.results, request.limit)
        response.mode = "files"
    return ScopedSearchResult(
        response=response,
        context_root=context,
        project_path=project,
        scope_id=scoped.scope_id,
        project_id=scoped.project_id,
        index_root=index_root,
        semantic_requested=request.semantic,
        embedding_provider=resolved_provider,
        embedding_model=requested_model,
        build=build,
    )


def _read_metadata(engine: HybridSearchEngine) -> dict[str, Any]:
    try:
        payload = json.loads(engine.metadata_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _scope_coverage(metadata: dict[str, Any], field: str) -> frozenset[str]:
    coverage = metadata.get("scope_coverage", {})
    if not isinstance(coverage, dict):
        return frozenset()
    values = coverage.get(field, [])
    if not isinstance(values, list):
        return frozenset()
    return frozenset(value for value in values if isinstance(value, str) and value.strip())


def _required_semantic_scopes(
    sources: tuple[HybridSource, ...],
    *,
    current_scope: str,
    all_projects: bool,
) -> frozenset[str]:
    if all_projects:
        return frozenset(source.scope_id for source in sources if source.path.exists())
    required = {current_scope}
    if any(source.scope_id == COMMON_SCOPE_ID and source.path.exists() for source in sources):
        required.add(COMMON_SCOPE_ID)
    return frozenset(required)


def _semantic_index_ready(
    metadata: dict[str, Any],
    *,
    requested: bool,
    provider: str,
    model: str,
    required_scopes: frozenset[str],
) -> bool:
    if not requested:
        return False
    collection = metadata.get("collection", {})
    stats = metadata.get("stats", {})
    if not isinstance(collection, dict) or not isinstance(stats, dict):
        return False
    try:
        vector_count = int(stats.get("vectors", 0) or 0)
    except (TypeError, ValueError):
        return False
    return (
        collection.get("health") == "healthy"
        and collection.get("provider") == provider
        and collection.get("model") == model
        and vector_count > 0
        and required_scopes.issubset(_scope_coverage(metadata, "intended_scope_ids"))
    )


def _build_payload(build: HybridBuildResult | None) -> dict[str, Any] | None:
    if build is None:
        return None
    return {
        "total_files": build.total_files,
        "indexed_files": build.indexed_files,
        "chunks_written": build.chunks_written,
        "skipped": build.skipped,
        "vector_count": build.vector_count,
        "vector_dimension": build.vector_dimension,
        "semantic_status": build.semantic_status,
        "source_scope_ids": build.source_scope_ids,
        "intended_scope_ids": build.intended_scope_ids,
        "embedded_scope_ids": build.embedded_scope_ids,
        "capped_sources": build.capped_sources,
        "denied": build.denied,
        "errors": build.errors,
    }


__all__ = [
    "ScopedSearchRequest",
    "ScopedSearchResult",
    "ScopedSearchSources",
    "build_scoped_sources",
    "search_scoped",
]
