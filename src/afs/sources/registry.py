"""Discovery and loading for extension-owned context source providers."""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..atomic_io import atomic_write_text
from ..context_layout import LAYOUT_VERSION, detect_layout_version
from ..extensions import register_extension_import_roots
from ..path_safety import assert_no_linklike_components
from ..plugins import load_enabled_extensions
from ..project_registry import COMMON_SCOPE_ID, ProjectRegistry
from .models import (
    ContextSourceProvider,
    ContextSourceRecord,
    ResearchSourceProvider,
    SourceProviderSpec,
    SourceSyncResult,
    safe_source_id,
)

logger = logging.getLogger(__name__)

SourceProvider = ContextSourceProvider | ResearchSourceProvider

V2_SOURCE_SYNC_UNAVAILABLE = (
    "context source sync for layout v2 requires an explicit scope target: pass "
    "project_path (--path), scope_id (--scope project:<id>|common), or "
    "common=True (--common) to materialize under knowledge/projects/<project-id> "
    "or knowledge/common."
)


def resolve_source_target_dir(
    context_path: Path,
    provider_name: str,
    *,
    project_path: Path | None = None,
    scope_id: str | None = None,
    common: bool = False,
) -> Path:
    """Resolve the safe filesystem directory for materialized source records.

    Layout v1 writes under ``<context>/items/sources/<provider>``.
    Layout v2 requires an explicit scope target and writes under either
    ``<context>/knowledge/common/sources/<provider>`` or
    ``<context>/knowledge/projects/<project-id>/sources/<provider>``, rejecting
    unregistered projects and link-like components.
    """
    context = context_path.expanduser().resolve()
    provider_slug = safe_source_id(provider_name)
    if detect_layout_version(context) != LAYOUT_VERSION:
        return context / "items" / "sources" / provider_slug

    normalized_scope = (scope_id or "").strip()
    if common or normalized_scope == COMMON_SCOPE_ID:
        if project_path is not None:
            raise ValueError("cannot combine common scope with project_path")
        if normalized_scope and normalized_scope != COMMON_SCOPE_ID:
            raise ValueError(
                f"cannot combine common=True with conflicting scope_id {normalized_scope!r}"
            )
        target = context / "knowledge" / "common" / "sources" / provider_slug
        return assert_no_linklike_components(target, boundary=context)

    registry = ProjectRegistry(context)
    if normalized_scope:
        if not normalized_scope.startswith("project:"):
            raise ValueError(
                f"invalid layout v2 source scope_id {normalized_scope!r}; "
                "expected 'common' or 'project:<project-id>'"
            )
        requested_id = normalized_scope.removeprefix("project:")
        record = next(
            (candidate for candidate in registry.all_records() if candidate.project_id == requested_id),
            None,
        )
        if record is None:
            raise PermissionError(
                f"project scope is not registered in central context: {normalized_scope}"
            )
        if project_path is not None:
            resolved_project = project_path.expanduser().resolve()
            path_record = registry.resolve(resolved_project)
            if path_record is None or path_record.project_id != record.project_id:
                raise ValueError(
                    f"conflicting project_path {resolved_project} and scope_id {normalized_scope!r}"
                )
        target = context / "knowledge" / "projects" / record.project_id / "sources" / provider_slug
        return assert_no_linklike_components(target, boundary=context)

    if project_path is not None:
        resolved_project = project_path.expanduser().resolve()
        record = registry.resolve(resolved_project)
        if record is None:
            raise PermissionError(
                f"project is not registered in central context: {resolved_project}"
            )
        target = context / "knowledge" / "projects" / record.project_id / "sources" / provider_slug
        return assert_no_linklike_components(target, boundary=context)

    raise ValueError(V2_SOURCE_SYNC_UNAVAILABLE)


def assert_source_materialization_supported(
    context_path: Path,
    *,
    project_path: Path | None = None,
    scope_id: str | None = None,
    common: bool = False,
) -> None:
    """Validate that source records can be materialized safely into *context_path*."""
    if detect_layout_version(context_path) == LAYOUT_VERSION:
        resolve_source_target_dir(
            context_path,
            "probe",
            project_path=project_path,
            scope_id=scope_id,
            common=common,
        )


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and str(item).strip()]


def _iter_manifest_source_specs(manifest: Any) -> list[SourceProviderSpec]:
    specs = getattr(manifest, "context_sources", [])
    if not isinstance(specs, list):
        return []
    result: list[SourceProviderSpec] = []
    extension_name = str(getattr(manifest, "name", "")).strip()
    for entry in specs:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        module = str(entry.get("module", "")).strip()
        if not name or not module:
            continue
        factory = str(entry.get("factory", "register_context_source_provider")).strip()
        description = str(entry.get("description", "")).strip()
        result.append(
            SourceProviderSpec(
                name=name,
                module=module,
                factory=factory,
                description=description,
                kinds=tuple(_as_str_list(entry.get("kinds"))),
                extension=extension_name,
            )
        )
    return result


def discover_source_provider_specs(config: Any = None) -> list[SourceProviderSpec]:
    """Return manifest-declared provider specs from enabled extensions."""
    specs: list[SourceProviderSpec] = []
    for manifest in load_enabled_extensions(config=config).values():
        specs.extend(_iter_manifest_source_specs(manifest))
    return sorted(specs, key=lambda spec: (spec.extension, spec.name))


@contextmanager
def _import_roots(roots: Iterable[Path]):
    original = list(sys.path)
    candidates: list[str] = []
    for root in roots:
        candidates.extend([str(root), str(root.parent)])
    sys.path = [candidate for candidate in candidates if Path(candidate).exists()] + original
    try:
        yield
    finally:
        sys.path = original


def load_source_provider(
    spec: SourceProviderSpec,
    *,
    manifest: Any | None = None,
) -> SourceProvider:
    """Import and instantiate one provider spec."""
    roots = list(getattr(manifest, "import_roots", []) or [])
    with _import_roots(roots):
        module = importlib.import_module(spec.module)
    if roots:
        register_extension_import_roots(roots)
    factory = getattr(module, spec.factory)
    provider = factory()
    name = str(getattr(provider, "name", "")).strip()
    if not name:
        provider.name = spec.name
    if not hasattr(provider, "kinds"):
        provider.kinds = spec.kinds
    return provider


def load_source_providers(config: Any = None) -> dict[str, ContextSourceProvider]:
    """Load enabled providers that support status and sync, keyed by name.

    Research-only providers are intentionally excluded. Callers that need an
    explicitly selected research provider should use
    :func:`load_source_provider_by_name` and check ``ResearchSourceProvider``.
    """
    manifests = load_enabled_extensions(config=config)
    providers: dict[str, ContextSourceProvider] = {}
    for manifest in manifests.values():
        for spec in _iter_manifest_source_specs(manifest):
            try:
                provider = load_source_provider(spec, manifest=manifest)
            except Exception as exc:  # noqa: BLE001 - extension provider boundary; skip, don't block others
                logger.warning("Skipping source provider %s: %s", spec.name, exc)
                continue
            if not isinstance(provider, ContextSourceProvider):
                continue
            providers[str(getattr(provider, "name", spec.name))] = provider
    return dict(sorted(providers.items()))


def load_source_provider_by_name(
    name: str,
    *,
    config: Any = None,
) -> SourceProvider:
    """Load exactly one explicitly selected provider.

    Discovery reads manifests only. Non-selected provider modules are never
    imported, which keeps provider selection useful as a network-consent
    boundary for research callers.
    """

    requested = name.strip()
    if not requested:
        raise ValueError("source provider name must be non-empty")
    matches: list[tuple[SourceProviderSpec, Any]] = []
    for manifest in load_enabled_extensions(config=config).values():
        for spec in _iter_manifest_source_specs(manifest):
            if spec.name == requested:
                matches.append((spec, manifest))
    if not matches:
        raise KeyError(f"unknown enabled source provider: {requested}")
    if len(matches) > 1:
        extensions = sorted(spec.extension for spec, _manifest in matches)
        raise ValueError(
            f"source provider {requested!r} is declared by multiple extensions: "
            + ", ".join(extensions)
        )
    spec, manifest = matches[0]
    return load_source_provider(spec, manifest=manifest)


def materialize_source_records(
    *,
    context_path: Path,
    provider_name: str,
    records: Iterable[ContextSourceRecord | dict[str, Any]],
    dry_run: bool = True,
    project_path: Path | None = None,
    scope_id: str | None = None,
    common: bool = False,
) -> SourceSyncResult:
    """Write provider records under v1 ``items/sources/<provider>/`` or v2 scoped ``knowledge/``."""
    context = context_path.expanduser().resolve()
    is_v2 = detect_layout_version(context) == LAYOUT_VERSION
    provider_slug = safe_source_id(provider_name)
    target_dir = resolve_source_target_dir(
        context,
        provider_slug,
        project_path=project_path,
        scope_id=scope_id,
        common=common,
    )
    normalized: list[ContextSourceRecord] = []
    for entry in records:
        record = entry if isinstance(entry, ContextSourceRecord) else ContextSourceRecord.from_dict(entry)
        if not record.provider:
            record = ContextSourceRecord(**{**record.to_dict(), "provider": provider_slug})
        normalized.append(record)

    written: list[Path] = []
    if not dry_run:
        if is_v2:
            target_dir = assert_no_linklike_components(target_dir, boundary=context)
        target_dir.mkdir(parents=True, exist_ok=True)
        for record in normalized:
            path = target_dir / f"{safe_source_id(record.kind)}-{safe_source_id(record.id)}.md"
            if is_v2:
                path = assert_no_linklike_components(path, boundary=target_dir)
            atomic_write_text(path, record.render_markdown())
            written.append(path)

    return SourceSyncResult(
        provider=provider_slug,
        dry_run=dry_run,
        target_dir=target_dir,
        records=tuple(normalized),
        written_paths=tuple(written),
    )
