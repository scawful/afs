"""Agentic File System core package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import load_config, load_config_model
    from .core import find_root, resolve_context_root
    from .discovery import discover_contexts, get_project_stats
    from .graph import build_graph, default_graph_path, write_graph
    from .manager import AFSManager
    from .models import ContextCategory, ContextRoot, MountPoint, MountType, ProjectMetadata
    from .plugins import discover_plugins, load_plugins
    from .project_registry import COMMON_SCOPE_ID, ProjectRecord, ProjectRegistry
    from .schema import DirectoryConfig, PolicyType
    from .validator import AFSValidator
    from .version import __version__, __version_info__

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "__version__": (".version", "__version__"),
    "__version_info__": (".version", "__version_info__"),
    "load_config": (".config", "load_config"),
    "load_config_model": (".config", "load_config_model"),
    "discover_plugins": (".plugins", "discover_plugins"),
    "load_plugins": (".plugins", "load_plugins"),
    "find_root": (".core", "find_root"),
    "resolve_context_root": (".core", "resolve_context_root"),
    "discover_contexts": (".discovery", "discover_contexts"),
    "get_project_stats": (".discovery", "get_project_stats"),
    "build_graph": (".graph", "build_graph"),
    "default_graph_path": (".graph", "default_graph_path"),
    "write_graph": (".graph", "write_graph"),
    "AFSManager": (".manager", "AFSManager"),
    "AFSValidator": (".validator", "AFSValidator"),
    "MountType": (".models", "MountType"),
    "ContextCategory": (".models", "ContextCategory"),
    "MountPoint": (".models", "MountPoint"),
    "ProjectMetadata": (".models", "ProjectMetadata"),
    "ContextRoot": (".models", "ContextRoot"),
    "DirectoryConfig": (".schema", "DirectoryConfig"),
    "PolicyType": (".schema", "PolicyType"),
    "ProjectRegistry": (".project_registry", "ProjectRegistry"),
    "ProjectRecord": (".project_registry", "ProjectRecord"),
    "COMMON_SCOPE_ID": (".project_registry", "COMMON_SCOPE_ID"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
