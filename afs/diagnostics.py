"""AFS diagnostics engine — check and auto-fix common issues.

Used by ``afs doctor`` and the MCP server startup validation. Each check
function returns a :class:`DiagnosticResult` that optionally carries a
callable fix.

Usage::

    from afs.diagnostics import run_all_checks
    results = run_all_checks(auto_fix=True)
    for r in results:
        print(f"[{r.status}] {r.name}: {r.message}")
"""

from __future__ import annotations

import filecmp
import hashlib
import importlib
import json
import logging
import ntpath
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .context_layout import LAYOUT_VERSION, _atomic_write_text, detect_layout_version
from .context_paths import resolve_agent_output_root
from .models import MountType
from .path_safety import assert_no_linklike_components

if TYPE_CHECKING:
    from .mcp.registry import MCPToolRegistry

_REQUIRED_CONTEXT_MOUNTS = (
    MountType.MEMORY,
    MountType.KNOWLEDGE,
    MountType.SCRATCHPAD,
)
_SERVICE_DIAGNOSTIC_NAMES = (
    "context-warm",
    "context-watch",
    "agent-supervisor",
    "history-memory",
)
DOCTOR_SNAPSHOT_JSON = "doctor_snapshot.json"
DEFAULT_STATE_MD_MAX_CHARS = 1200
_DRIFT_WALK_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__"})
_DRIFT_MAX_WALK_ENTRIES = 5000
_DRIFT_MAX_DETAILS = 50
_SOURCE_HASH_COMMENT_RE = re.compile(
    r"<!--\s*source-hash:\s*([^\s#>]+)(?:#([^>]+?))?\s+sha256:([0-9a-fA-F]{6,64})\s*-->"
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", flags=re.DOTALL)
_HEX_HASH_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{6,64})$")
logger = logging.getLogger(__name__)


@dataclass
class DiagnosticResult:
    """Result of a single diagnostic check."""

    name: str
    status: Literal["ok", "warn", "error"]
    message: str
    fix_available: bool = False
    fix_description: str = ""
    fix_applied: bool = False
    details: list[dict[str, Any]] = field(default_factory=list)

    # Internal — not serialised.  Holds a callable that performs the fix.
    _fix_fn: Callable[[], str] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "fix_available": self.fix_available,
            "fix_description": self.fix_description,
            "fix_applied": self.fix_applied,
        }
        if self.details:
            payload["details"] = self.details
        return payload


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def _load_runtime(config_path: Path | None = None):
    from .config import load_runtime_config_model
    from .core import find_root, resolve_context_root
    from .manager import AFSManager

    config, _resolved_config_path = load_runtime_config_model(
        config_path=config_path,
        merge_user=True,
        start_dir=Path.cwd(),
    )
    linked_root = None if config_path else find_root(Path.cwd())
    context_root = resolve_context_root(config, linked_root)
    manager = AFSManager(config=config)
    return config, manager, context_root


def check_config(config_path: Path | None = None) -> DiagnosticResult:
    """Verify the AFS config loads without errors."""
    try:
        config, _manager, _context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="config",
            status="error",
            message=f"Config load failed: {exc}",
        )

    return DiagnosticResult(
        name="config",
        status="ok",
        message=(
            "Config loaded "
            f"(context_root={config.general.context_root}, "
            f"profile={config.profiles.active_profile})"
        ),
    )


def check_context_root(config_path: Path | None = None) -> DiagnosticResult:
    """Verify context root exists and has required mount directories."""
    try:
        _config, manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="context_root",
            status="error",
            message=f"Cannot resolve context root: {exc}",
        )

    if not context_root.exists():
        def _fix() -> str:
            manager.ensure(context_root=context_root)
            return f"Created context root with mount dirs at {context_root}"

        return DiagnosticResult(
            name="context_root",
            status="error",
            message=f"Context root missing: {context_root}",
            fix_available=True,
            fix_description=f"afs context init at {context_root}",
            _fix_fn=_fix,
        )

    missing: list[tuple[MountType, Path]] = []
    for mount_type in _REQUIRED_CONTEXT_MOUNTS:
        mount_dir = manager.resolve_mount_root(context_root, mount_type)
        if not mount_dir.exists():
            missing.append((mount_type, mount_dir))

    if missing:
        def _fix_mounts() -> str:
            for _mount_type, mount_dir in missing:
                mount_dir.mkdir(parents=True, exist_ok=True)
            manager._ensure_metadata(context_root, Path.cwd().resolve())
            manager._ensure_cognitive_scaffold(context_root)
            return (
                "Created missing mount dirs: "
                + ", ".join(f"{mount_type.value}={mount_dir.name}" for mount_type, mount_dir in missing)
            )

        return DiagnosticResult(
            name="context_root",
            status="warn",
            message=(
                f"Missing mount dirs in {context_root}: "
                + ", ".join(f"{mount_type.value}={mount_dir.name}" for mount_type, mount_dir in missing)
            ),
            fix_available=True,
            fix_description=(
                "Create required mount dirs "
                + ", ".join(f"{mount_type.value}={mount_dir.name}" for mount_type, mount_dir in missing)
            ),
            _fix_fn=_fix_mounts,
        )

    return DiagnosticResult(
        name="context_root",
        status="ok",
        message=f"Context root OK: {context_root}",
    )


def check_context_health(config_path: Path | None = None) -> DiagnosticResult:
    """Verify mount health, profile-managed mounts, and provenance integrity."""
    try:
        config, manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="context_health",
            status="error",
            message=f"Cannot evaluate context health: {exc}",
        )

    if not context_root.exists():
        return DiagnosticResult(
            name="context_health",
            status="warn",
            message=f"Context root missing, health check skipped: {context_root}",
        )

    try:
        health = manager.context_health(context_root)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report backend failures.
        return DiagnosticResult(
            name="context_health",
            status="error",
            message=f"Context health check failed: {exc}",
        )

    issue_counts = {
        "broken": len(health["broken_mounts"]),
        "duplicates": len(health["duplicate_mount_sources"]),
        "profile_missing": len(health["profile"]["missing_mounts"]),
        "profile_missing_sources": len(health["profile"]["missing_sources"]),
        "profile_mismatched": len(health["profile"]["mismatched_mounts"]),
        "untracked": len(health["provenance"]["untracked_mounts"]),
        "stale_provenance": len(health["provenance"]["stale_records"]),
    }
    active_issues = [f"{name}={count}" for name, count in issue_counts.items() if count]

    if not active_issues:
        return DiagnosticResult(
            name="context_health",
            status="ok",
            message=(
                f"Context health OK (profile={health['profile']['name']}, "
                f"symlink_mounts={health['symlink_mounts']})"
            ),
        )

    def _fix() -> str:
        result = manager.repair_context(
            context_root,
            rebuild_index=config.context_index.enabled,
        )
        actions = result.get("applied_actions") or result.get("actions") or []
        if actions:
            return "; ".join(actions)
        return "Repaired context state"

    major_issues = (
        issue_counts["broken"]
        or issue_counts["duplicates"]
        or issue_counts["profile_missing"]
        or issue_counts["profile_missing_sources"]
        or issue_counts["profile_mismatched"]
    )
    return DiagnosticResult(
        name="context_health",
        status="error" if major_issues else "warn",
        message="Context issues detected: " + ", ".join(active_issues),
        fix_available=True,
        fix_description="Run context repair and rebuild stale index state",
        _fix_fn=_fix,
    )


def check_dependencies() -> DiagnosticResult:
    """Check optional dependencies that enable key features."""
    missing: list[str] = []
    available: list[str] = []

    checks = [
        ("google.genai", "google-genai", "Gemini embeddings"),
        ("psutil", "psutil", "system metrics"),
        ("httpx", "httpx", "HTTP embedding fallback"),
    ]

    for module_name, package, purpose in checks:
        try:
            importlib.import_module(module_name)
            available.append(package)
        except ImportError:
            missing.append(f"{package} ({purpose})")

    if missing:
        return DiagnosticResult(
            name="dependencies",
            status="warn",
            message=f"Optional deps missing: {', '.join(missing)}",
            fix_description=f"pip install {' '.join(m.split(' ')[0] for m in missing)}",
        )

    return DiagnosticResult(
        name="dependencies",
        status="ok",
        message=f"All optional deps available ({len(available)})",
    )


def check_mcp_registration() -> DiagnosticResult:
    """Check that AFS MCP server is registered in at least one client."""
    try:
        from .health.mcp_registration import find_afs_mcp_registrations

        registrations = find_afs_mcp_registrations()
    except Exception as exc:  # noqa: BLE001 - diagnostics must report client failures.
        return DiagnosticResult(
            name="mcp_registration",
            status="warn",
            message=f"Cannot check MCP registrations: {exc}",
        )

    clients_registered = [
        client for client, paths in registrations.items() if paths
    ]

    if not clients_registered:
        return DiagnosticResult(
            name="mcp_registration",
            status="warn",
            message="AFS MCP not registered in any client",
            fix_description="Run: afs gemini setup  (or afs gemini setup --scope project)",
        )

    return DiagnosticResult(
        name="mcp_registration",
        status="ok",
        message=f"MCP registered in: {', '.join(clients_registered)}",
    )


def check_embedding_indexes(config_path: Path | None = None) -> DiagnosticResult:
    """Check embedding index health across knowledge mounts."""
    try:
        from .config import load_config_model
        from .profiles import resolve_active_profile

        config = load_config_model(config_path=config_path, merge_user=True)
        profile = resolve_active_profile(config)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report profile failures.
        return DiagnosticResult(
            name="embeddings",
            status="warn",
            message=f"Cannot resolve profile for embedding check: {exc}",
        )

    knowledge_mounts = profile.knowledge_mounts
    if not knowledge_mounts:
        return DiagnosticResult(
            name="embeddings",
            status="ok",
            message="No knowledge mounts configured",
        )

    total_indexes = 0
    stale_indexes = 0
    unhealthy_indexes: list[str] = []
    missing_indexes: list[str] = []
    import time

    for mount in knowledge_mounts:
        mount_path = Path(mount).expanduser().resolve()
        if not mount_path.exists():
            continue
        index_file = mount_path / "embedding_index.json"
        if not index_file.exists():
            missing_indexes.append(str(mount_path))
            continue
        total_indexes += 1
        try:
            payload = json.loads(index_file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                unhealthy_indexes.append(f"{index_file} (invalid root)")
            else:
                metadata = payload.get("_metadata", {})
                collection = metadata.get("collection", {}) if isinstance(metadata, dict) else {}
                if isinstance(collection, dict) and collection.get("health") == "unhealthy":
                    unhealthy_indexes.append(str(index_file))
            age = time.time() - index_file.stat().st_mtime
            if age > 7 * 24 * 3600:  # 7 days
                stale_indexes += 1
        except (OSError, json.JSONDecodeError) as exc:
            unhealthy_indexes.append(f"{index_file} ({exc})")

    if missing_indexes:
        return DiagnosticResult(
            name="embeddings",
            status="warn",
            message=f"Missing embedding indexes in: {', '.join(missing_indexes)}",
            fix_description="Run: afs embeddings index --knowledge-path <path> --provider none --include '*.md'",
        )

    if unhealthy_indexes:
        return DiagnosticResult(
            name="embeddings",
            status="warn",
            message=f"Unhealthy embedding indexes: {', '.join(unhealthy_indexes)}",
            fix_description=(
                "Rebuild the listed collection; AFS will use keyword fallback until it is healthy"
            ),
        )

    if stale_indexes:
        return DiagnosticResult(
            name="embeddings",
            status="warn",
            message=f"{stale_indexes}/{total_indexes} embedding indexes are stale (>7 days)",
            fix_description="Run: afs embeddings index --knowledge-path <path> --provider <provider> --include '*.md'",
        )

    return DiagnosticResult(
        name="embeddings",
        status="ok",
        message=f"{total_indexes} embedding index(es) healthy",
    )


def check_mcp_slim_census(config_path: Path | None = None) -> DiagnosticResult:
    """Report full-catalog MCP tools outside the frozen slim allowlist."""
    try:
        from .mcp.catalog import FROZEN_SLIM_MCP_TOOLS
        from .mcp_server import build_mcp_registry

        _config, manager, _context_root = _load_runtime(config_path)
        registry = build_mcp_registry(manager)
        all_names = set(registry.tools)
        extras = sorted(all_names - set(FROZEN_SLIM_MCP_TOOLS))
    except Exception as exc:  # noqa: BLE001 - census is advisory.
        return DiagnosticResult(
            name="mcp_slim_census",
            status="warn",
            message=f"Unable to census MCP tools: {exc}",
        )

    return DiagnosticResult(
        name="mcp_slim_census",
        status="ok",
        message=(
            f"slim={len(FROZEN_SLIM_MCP_TOOLS)} full={len(all_names)} "
            f"outside_slim={len(extras)} "
            "(set AFS_MCP_TOOL_CATALOG=full to expose non-slim tools)"
        ),
        details=[{"outside_slim": extras[:50], "outside_slim_truncated": max(0, len(extras) - 50)}],
    )


def check_storage_retention(config_path: Path | None = None) -> DiagnosticResult:
    """Dry-run history/scratchpad retention and suggest ``afs history reap``."""
    try:
        config, manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="storage_retention",
            status="warn",
            message=f"Cannot resolve retention state: {exc}",
        )

    if not context_root.exists():
        return DiagnosticResult(
            name="storage_retention",
            status="ok",
            message="Context root missing; retention check skipped",
        )

    try:
        from .context_paths import resolve_mount_root
        from .history import reap_storage

        history_root = resolve_mount_root(
            context_root, MountType.HISTORY, config=manager.config
        )
        scratchpad_root = resolve_mount_root(
            context_root, MountType.SCRATCHPAD, config=manager.config
        )
        report = reap_storage(
            history_root=history_root,
            scratchpad_root=scratchpad_root,
            history_keep_days=int(getattr(config.history, "retention_days", 30)),
            scratchpad_keep_days=int(getattr(config.scratchpad, "retention_days", 14)),
            scratchpad_protect=list(getattr(config.scratchpad, "protect", [])),
            gzip_history=bool(getattr(config.history, "gzip_older", True)),
            dry_run=True,
        )
    except Exception as exc:  # noqa: BLE001 - retention probe is advisory.
        return DiagnosticResult(
            name="storage_retention",
            status="warn",
            message=f"Retention dry-run failed: {exc}",
        )

    payload = report.to_dict()
    hist_n = int(payload.get("history_candidates") or 0)
    pad_n = int(payload.get("scratchpad_candidates") or 0)
    if hist_n == 0 and pad_n == 0:
        return DiagnosticResult(
            name="storage_retention",
            status="ok",
            message=(
                f"No retention candidates "
                f"(history_keep_days={payload['history_keep_days']}, "
                f"scratchpad_keep_days={payload['scratchpad_keep_days']})"
            ),
            details=[payload],
        )

    return DiagnosticResult(
        name="storage_retention",
        status="warn",
        message=(
            f"{hist_n} history file(s) and {pad_n} scratchpad path(s) exceed retention; "
            "preview with `afs history reap --dry-run`, apply with `--apply`"
        ),
        fix_available=False,
        fix_description="afs history reap --apply",
        details=[payload],
    )


def _heading_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


def compute_section_sha256(text: str, heading: str | None = None) -> str | None:
    """Compute a normalized SHA-256 digest for *text* or one Markdown heading section."""
    normalized_lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    if heading is not None and heading.strip():
        wanted_raw = heading.strip().casefold()
        wanted_slug = _heading_slug(heading)
        start_idx: int | None = None
        start_level = 0
        for idx, line in enumerate(normalized_lines):
            match = _HEADING_RE.match(line)
            if not match:
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            if title.casefold() == wanted_raw or (
                wanted_slug and _heading_slug(title) == wanted_slug
            ):
                start_idx = idx
                start_level = level
                break
        if start_idx is None:
            return None
        end_idx = len(normalized_lines)
        for idx in range(start_idx + 1, len(normalized_lines)):
            match = _HEADING_RE.match(normalized_lines[idx])
            if match and len(match.group(1)) <= start_level:
                end_idx = idx
                break
        section = "\n".join(normalized_lines[start_idx:end_idx]).strip()
    else:
        section = "\n".join(normalized_lines).strip()
    return hashlib.sha256(section.encode("utf-8")).hexdigest()


def _extract_source_hash_citations(text: str) -> list[tuple[str, str | None, str]]:
    """Extract ``(relpath, heading, expected_hex)`` citations from Markdown text."""
    citations: list[tuple[str, str | None, str]] = []
    frontmatter = _FRONTMATTER_RE.match(text)
    if frontmatter:
        fields: dict[str, str] = {}
        for line in frontmatter.group(1).splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip().strip("'\"")
        raw_ref = fields.get("source_ref", "")
        raw_hash = fields.get("source_hash", "")
        hash_match = _HEX_HASH_RE.fullmatch(raw_hash) if raw_hash else None
        if raw_ref and hash_match:
            if "#" in raw_ref:
                ref_path, ref_heading = raw_ref.split("#", 1)
                citations.append((ref_path.strip(), ref_heading.strip() or None, hash_match.group(1).lower()))
            else:
                citations.append((raw_ref.strip(), None, hash_match.group(1).lower()))
    for match in _SOURCE_HASH_COMMENT_RE.finditer(text):
        relpath = match.group(1).strip()
        heading = match.group(2).strip() if match.group(2) else None
        citations.append((relpath, heading, match.group(3).lower()))
    return citations


def _resolve_state_md_limit(override: int | None) -> int:
    if override is not None:
        return max(1, int(override))
    raw = os.environ.get("AFS_STATE_MD_MAX_CHARS", "").strip()
    if raw:
        try:
            parsed = int(raw)
        except ValueError:
            parsed = DEFAULT_STATE_MD_MAX_CHARS
        if parsed > 0:
            return parsed
    return DEFAULT_STATE_MD_MAX_CHARS


def check_memory_drift(
    config_path: Path | None = None,
    *,
    state_md_max_chars: int | None = None,
) -> DiagnosticResult:
    """Read-only check for drifted content-hash citations, large state.md, and broken symlinks."""
    _config, _manager, context_root = _load_runtime(config_path)
    if not context_root.exists():
        return DiagnosticResult(
            name="memory_drift",
            status="ok",
            message="context root does not exist yet (nothing to inspect)",
        )

    resolved_root = context_root.resolve()
    findings: list[dict[str, Any]] = []
    citations_checked = 0

    for subdir_name in ("memory", "knowledge"):
        scan_root = resolved_root / subdir_name
        if not scan_root.is_dir() or scan_root.is_symlink():
            continue
        for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _DRIFT_WALK_SKIP_DIRS)
            for filename in sorted(filenames):
                if not filename.endswith(".md"):
                    continue
                note_path = Path(dirpath) / filename
                if note_path.is_symlink():
                    continue
                try:
                    content = note_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rel_note = note_path.relative_to(resolved_root).as_posix()
                for relpath, heading, expected_hex in _extract_source_hash_citations(content):
                    citations_checked += 1
                    ref_label = f"{relpath}#{heading}" if heading else relpath
                    normalized_rel = relpath.replace("\\", "/")
                    if (
                        not normalized_rel
                        or normalized_rel.startswith("/")
                        or ntpath.splitdrive(normalized_rel)[0]
                        or ".." in normalized_rel.split("/")
                    ):
                        findings.append(
                            {
                                "kind": "invalid_ref",
                                "source": rel_note,
                                "ref": ref_label,
                            }
                        )
                        continue
                    target = resolved_root / normalized_rel
                    try:
                        target_resolved = target.resolve(strict=False)
                        target_resolved.relative_to(resolved_root)
                    except (OSError, ValueError):
                        findings.append(
                            {
                                "kind": "invalid_ref",
                                "source": rel_note,
                                "ref": ref_label,
                            }
                        )
                        continue
                    if not target.is_file():
                        findings.append(
                            {
                                "kind": "missing_target",
                                "source": rel_note,
                                "ref": ref_label,
                                "expected": expected_hex,
                            }
                        )
                        continue
                    try:
                        target_text = target.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        findings.append(
                            {
                                "kind": "missing_target",
                                "source": rel_note,
                                "ref": ref_label,
                                "expected": expected_hex,
                            }
                        )
                        continue
                    actual_hash = compute_section_sha256(target_text, heading=heading)
                    if actual_hash is None:
                        findings.append(
                            {
                                "kind": "missing_heading",
                                "source": rel_note,
                                "ref": ref_label,
                                "expected": expected_hex,
                            }
                        )
                    elif not actual_hash.startswith(expected_hex):
                        findings.append(
                            {
                                "kind": "hash_drift",
                                "source": rel_note,
                                "ref": ref_label,
                                "expected": expected_hex,
                                "actual": actual_hash[: len(expected_hex)],
                            }
                        )

    limit = _resolve_state_md_limit(state_md_max_chars)
    scratchpad = resolved_root / "scratchpad"
    state_candidates: list[Path] = [
        scratchpad / "state.md",
        scratchpad / "common" / "state.md",
    ]
    projects_scratch = scratchpad / "projects"
    if projects_scratch.is_dir() and not projects_scratch.is_symlink():
        for child in sorted(projects_scratch.iterdir()):
            if child.is_dir() and not child.is_symlink():
                state_candidates.append(child / "state.md")
    for candidate in state_candidates:
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            chars = len(candidate.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if chars > limit:
            findings.append(
                {
                    "kind": "state_md_oversized",
                    "path": candidate.relative_to(resolved_root).as_posix(),
                    "chars": chars,
                    "limit": limit,
                }
            )

    walked = 0
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _DRIFT_WALK_SKIP_DIRS)
        for name in (*dirnames, *filenames):
            walked += 1
            if walked > _DRIFT_MAX_WALK_ENTRIES:
                break
            entry = Path(dirpath) / name
            if entry.is_symlink() and not entry.exists():
                findings.append(
                    {
                        "kind": "broken_symlink",
                        "path": entry.relative_to(resolved_root).as_posix(),
                    }
                )
        if walked > _DRIFT_MAX_WALK_ENTRIES:
            break

    if not findings:
        return DiagnosticResult(
            name="memory_drift",
            status="ok",
            message=(
                f"{citations_checked} source-hash citation(s) verified; "
                f"state.md within {limit} chars; no broken symlinks"
            ),
        )
    return DiagnosticResult(
        name="memory_drift",
        status="warn",
        message=(
            f"{len(findings)} hygiene/drift warning(s) across "
            f"{citations_checked} source-hash citation(s)"
        ),
        details=findings[:_DRIFT_MAX_DETAILS],
    )


def check_context_index(config_path: Path | None = None) -> DiagnosticResult:
    """Check whether the active context index exists and matches filesystem state."""
    try:
        config, manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="context_index",
            status="error",
            message=f"Cannot resolve context index state: {exc}",
        )

    if not config.context_index.enabled:
        return DiagnosticResult(
            name="context_index",
            status="ok",
            message="Context index disabled in config",
        )

    if not context_root.exists():
        return DiagnosticResult(
            name="context_index",
            status="warn",
            message=f"Context root missing, index check skipped: {context_root}",
        )

    try:
        from .context_index import ContextSQLiteIndex

        index = ContextSQLiteIndex(manager, context_root, read_only=True)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report index failures.
        return DiagnosticResult(
            name="context_index",
            status="error",
            message=f"Context index unavailable: {exc}",
        )

    def _fix_rebuild() -> str:
        rebuilt = manager.rebuild_context_index(context_root)
        written = int(rebuilt.get("rows_written", 0))
        deleted = int(rebuilt.get("rows_deleted", 0))
        return f"Rebuilt context index ({written} rows written, {deleted} rows deleted)"

    def _fix_vacuum_then_rebuild_if_needed() -> str:
        writable = ContextSQLiteIndex(manager, context_root)
        vacuumed = writable.maybe_vacuum(force=True)
        parts = [
            (
                f"Vacuumed context index "
                f"({vacuumed.get('bytes_before', 0)} -> {vacuumed.get('bytes_after', 0)} bytes)"
            )
            if vacuumed.get("vacuumed")
            else "Context index VACUUM skipped"
        ]
        if writable.needs_health_refresh() or not writable.has_entries():
            parts.append(_fix_rebuild())
        return "; ".join(parts)

    max_db_bytes = int(getattr(config.context_index, "max_db_bytes", 512 * 1024 * 1024))
    db_size = index.db_size_bytes()
    freelist_bytes = index.freelist_bytes()
    oversized = db_size >= max_db_bytes
    bloated = freelist_bytes >= max(max_db_bytes // 4, 64 * 1024 * 1024)

    if not index.has_entries():
        diff = index.diff()
        pending = sum(
            len(diff.get(bucket, []))
            for bucket in ("added", "modified", "deleted")
        )
        if pending == 0 and not oversized and not bloated:
            return DiagnosticResult(
                name="context_index",
                status="ok",
                message=f"Context index empty with no indexable content yet: {index.db_path}",
            )
        if pending == 0 and (oversized or bloated):
            return DiagnosticResult(
                name="context_index",
                status="warn",
                message=(
                    f"Context index oversized/bloated "
                    f"({db_size} bytes, freelist~{freelist_bytes}): {index.db_path}"
                ),
                fix_available=True,
                fix_description="VACUUM the context index to reclaim free pages",
                _fix_fn=_fix_vacuum_then_rebuild_if_needed,
                details=[
                    {
                        "db_path": str(index.db_path),
                        "db_size_bytes": db_size,
                        "freelist_bytes": freelist_bytes,
                        "max_db_bytes": max_db_bytes,
                    }
                ],
            )
        return DiagnosticResult(
            name="context_index",
            status="warn",
            message=f"Context index is empty: {index.db_path}",
            fix_available=True,
            fix_description="Rebuild the context index",
            _fix_fn=_fix_rebuild,
        )

    if oversized or bloated:
        return DiagnosticResult(
            name="context_index",
            status="warn",
            message=(
                f"Context index oversized/bloated "
                f"({db_size} bytes, freelist~{freelist_bytes}): {index.db_path}"
            ),
            fix_available=True,
            fix_description="VACUUM the context index (then rebuild if still stale)",
            _fix_fn=_fix_vacuum_then_rebuild_if_needed,
            details=[
                {
                    "db_path": str(index.db_path),
                    "db_size_bytes": db_size,
                    "freelist_bytes": freelist_bytes,
                    "max_db_bytes": max_db_bytes,
                }
            ],
        )

    if index.needs_health_refresh():
        return DiagnosticResult(
            name="context_index",
            status="warn",
            message=f"Context index is stale: {index.db_path}",
            fix_available=True,
            fix_description="Rebuild the context index to match filesystem changes",
            _fix_fn=_fix_rebuild,
        )

    summary = index.summary()
    return DiagnosticResult(
        name="context_index",
        status="ok",
        message=f"Context index healthy ({summary.rows_written} entries at {index.db_path})",
    )


def check_extensions(config_path: Path | None = None) -> DiagnosticResult:
    """Check that discoverable extension manifests validate and load."""

    def summarize(values: list[str], *, limit: int = 5) -> str:
        bounded = [
            value if len(value) <= 512 else f"{value[:512]}..."
            for value in values[:limit]
        ]
        omitted = len(values) - len(bounded)
        if omitted:
            bounded.append(f"{omitted} more omitted")
        return "; ".join(bounded)

    try:
        from .config import load_config_model
        from .extensions import extension_load_report

        config = load_config_model(config_path=config_path, merge_user=True)
        report = extension_load_report(config)
    except Exception as exc:  # noqa: BLE001 - diagnostics isolate extension failures.
        return DiagnosticResult(
            name="extensions",
            status="warn",
            message=f"Extension diagnostics failed ({type(exc).__name__})",
        )

    extensions = report["extensions"]
    enabled_extensions = [entry for entry in extensions if entry["enabled"]]
    errors = report["errors"]
    warnings = [
        f"{entry['name']}: {warning}" for entry in extensions for warning in entry["warnings"]
    ]
    from .extension_diagnostics import extension_dispatch_warnings

    for entry in extensions:
        try:
            warnings.extend(
                f"{entry['name']}: {warning}"
                for warning in extension_dispatch_warnings(Path(entry["path"]))
            )
        except (OSError, ValueError) as exc:
            warnings.append(f"{entry['name']}: dispatch inspection failed: {type(exc).__name__}")

    if errors:
        details = summarize([entry["error"] for entry in errors])
        return DiagnosticResult(
            name="extensions",
            status="warn",
            message=(
                f"{len(errors)} extension manifest issue(s): {details}. "
                "Fix or remove the manifest; see `afs plugins --json` for the "
                "full report."
            ),
        )

    if not extensions:
        return DiagnosticResult(
            name="extensions",
            status="ok",
            message="No extensions configured",
        )

    names = summarize([entry["name"] for entry in extensions], limit=10)
    if warnings:
        return DiagnosticResult(
            name="extensions",
            status="warn",
            message=(
                f"{len(extensions)} extension manifest(s) validated ({names}) with "
                f"warnings: {summarize(warnings)}"
            ),
        )

    if not enabled_extensions:
        return DiagnosticResult(
            name="extensions",
            status="ok",
            message=(f"{len(extensions)} extension manifest(s) validated; none enabled"),
        )

    enabled_names = summarize([entry["name"] for entry in enabled_extensions], limit=10)
    return DiagnosticResult(
        name="extensions",
        status="ok",
        message=(
            f"{len(enabled_extensions)} enabled extension manifest(s) validated: {enabled_names}"
        ),
    )


def check_skills(config_path: Path | None = None) -> DiagnosticResult:
    """Report non-fatal failures while loading configured skill roots."""
    try:
        from .profiles import resolve_active_profile
        from .skills import (
            bounded_skill_diagnostics,
            discover_skills_with_diagnostics,
            escape_skill_diagnostic_text,
            resolve_skill_roots,
        )

        config, _manager, _context_root = _load_runtime(config_path)
        profile = resolve_active_profile(config)
        roots = resolve_skill_roots(list(profile.skill_roots))
        discovery = discover_skills_with_diagnostics(roots, profile=profile.name)
    except (OSError, TypeError, ValueError) as exc:
        return DiagnosticResult(
            name="skills",
            status="warn",
            message=f"Skill diagnostics failed ({type(exc).__name__})",
        )

    diagnostic_payload = bounded_skill_diagnostics(
        discovery.diagnostics,
        diagnostic_count=discovery.diagnostic_count,
        limit=20,
    )
    details = diagnostic_payload["diagnostics"]
    if details:
        diagnostic_count = discovery.diagnostic_count

        def display(value: object) -> str:
            return escape_skill_diagnostic_text(value, max_chars=512)

        examples = "; ".join(
            f"{display(item['code'])}: {display(item['path'] or item['root'])}"
            for item in details[:3]
        )
        omitted = diagnostic_count - min(diagnostic_count, 3)
        if omitted:
            examples += f"; {omitted} more"
        return DiagnosticResult(
            name="skills",
            status="warn",
            message=(
                f"{len(discovery.skills)} valid skill(s) loaded with "
                f"{diagnostic_count} warning(s): {examples}. "
                "See `afs skills list --json` for detailed diagnostics."
            ),
            details=details,
        )

    return DiagnosticResult(
        name="skills",
        status="ok",
        message=(
            f"{len(discovery.skills)} skill(s) loaded from "
            f"{len(roots)} configured root(s)"
        ),
    )


def check_services(config_path: Path | None = None) -> DiagnosticResult:
    """Check configured auto-start background services."""
    try:
        config, _manager, _context_root = _load_runtime(config_path)
        from .services.manager import ServiceManager

        service_manager = ServiceManager(config=config, config_path=config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report service failures.
        return DiagnosticResult(
            name="services",
            status="warn",
            message=f"Cannot inspect service state: {exc}",
        )

    configured: list[str] = []
    stopped: list[str] = []
    states: list[str] = []

    for name in _SERVICE_DIAGNOSTIC_NAMES:
        definition = service_manager.get_definition(name)
        if definition is None:
            continue
        if not definition.run_at_load:
            continue
        configured.append(name)
        status = service_manager.status(name)
        states.append(f"{name}={status.state.value}")
        if status.state.value != "running":
            stopped.append(name)

    if not configured:
        return DiagnosticResult(
            name="services",
            status="ok",
            message="No auto-start maintenance services configured",
        )

    if stopped:
        return DiagnosticResult(
            name="services",
            status="warn",
            message="Configured auto-start services not running: " + ", ".join(states),
            fix_description="Run `afs services status` and start or repair the stopped services",
        )

    return DiagnosticResult(
        name="services",
        status="ok",
        message="Auto-start services running: " + ", ".join(states),
    )


def check_python_environment() -> DiagnosticResult:
    """Check the Python environment is suitable for AFS."""
    version = sys.version_info
    issues: list[str] = []

    if version < (3, 10):
        issues.append(f"Python {version.major}.{version.minor} is below minimum 3.10")

    # Check that the afs package is properly installed.
    try:
        import afs  # noqa: F401
    except ImportError:
        issues.append("afs package not importable (pip install -e .)")

    # Check venv or system python.
    in_venv = (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    )
    if not in_venv:
        issues.append("Not running in a virtual environment")

    if issues:
        return DiagnosticResult(
            name="python",
            status="warn" if "below minimum" not in str(issues) else "error",
            message="; ".join(issues),
        )

    return DiagnosticResult(
        name="python",
        status="ok",
        message=f"Python {version.major}.{version.minor}.{version.micro} in venv",
    )


def check_mcp_server(
    config_path: Path | None = None,
    *,
    registry: MCPToolRegistry | None = None,
) -> DiagnosticResult:
    """Check that the MCP server module loads and can build its registry."""
    if registry is None:
        try:
            from .config import load_config_model
            from .manager import AFSManager
            from .mcp_server import build_mcp_registry

            config = load_config_model(config_path=config_path, merge_user=True)
            manager = AFSManager(config=config)
            registry = build_mcp_registry(manager)
        except Exception as exc:  # noqa: BLE001 - diagnostics isolate MCP build failures.
            return DiagnosticResult(
                name="mcp_server",
                status="error",
                message=f"MCP server build failed: {exc}",
            )

    errors = registry.load_errors
    if errors:
        error_summary = "; ".join(f"{k}: {v}" for k, v in list(errors.items())[:3])
        return DiagnosticResult(
            name="mcp_server",
            status="warn",
            message=f"{len(registry.tools)} tools, {len(errors)} load error(s): {error_summary}",
        )

    return DiagnosticResult(
        name="mcp_server",
        status="ok",
        message=f"{len(registry.tools)} tools registered",
    )


def check_swarm_coordination(config_path: Path | None = None) -> DiagnosticResult:
    """Swarm profile: session/doorbell stubs and agreements adoption hints."""
    try:
        config, _manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="swarm_coordination",
            status="warn",
            message=f"Cannot resolve context for swarm checks: {exc}",
        )
    from .swarm_profile import (
        ensure_swarm_registration,
        is_swarm_mode,
        read_swarm_session,
        session_registration_path,
    )

    if not is_swarm_mode(config=config):
        return DiagnosticResult(
            name="swarm_coordination",
            status="ok",
            message="Swarm profile off (set AFS_SWARM_PROFILE=1 or active_profile=swarm)",
        )

    session = read_swarm_session(context_root)
    fixable: list[str] = []
    advisories: list[str] = []
    if not session.get("registered"):
        fixable.append(f"session registration missing: {session_registration_path(context_root)}")
    if not session.get("doorbell_writable"):
        fixable.append(f"doorbell not writable: {session.get('doorbell_path')}")

    advisories.append(
        "swarm agreements default on: use `afs handoff agree` / `afs board accepted` "
        "(non-swarm contexts: leave profile unset)"
    )
    agent_identity = os.environ.get("AFS_AGENT_NAME", "").strip() or os.environ.get(
        "AFS_MCP_AGENT", ""
    ).strip()
    if not agent_identity:
        advisories.append("MCP/agent identity unset (export AFS_AGENT_NAME for stream-scoped mail)")

    if fixable:
        def _fix() -> str:
            result = ensure_swarm_registration(context_root, agent=agent_identity)
            return (
                f"ensured swarm session at {result['session_path']} "
                f"and doorbell at {result['doorbell_path']}"
            )

        return DiagnosticResult(
            name="swarm_coordination",
            status="warn",
            message="Swarm profile issues: " + "; ".join([*fixable, *advisories][:5]),
            fix_available=True,
            fix_description="Create .afs/swarm session + doorbell stubs",
            _fix_fn=_fix,
            details=[{"issue": item} for item in [*fixable, *advisories]],
        )
    return DiagnosticResult(
        name="swarm_coordination",
        status="ok",
        message=(
            f"Swarm OK: registered={session.get('registered')} "
            f"doorbell={session.get('last_doorbell_at') or 'ready'}; "
            + "; ".join(advisories)
        ),
        details=[{"advisory": item} for item in advisories],
    )


def check_path_claims(config_path: Path | None = None) -> DiagnosticResult:
    """Warn when distinct agents hold overlapping active path claims."""
    try:
        _config, _manager, context_root = _load_runtime(config_path)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report loader failures.
        return DiagnosticResult(
            name="path_claims",
            status="warn",
            message=f"Cannot resolve context for path claims: {exc}",
        )
    try:
        from .claims import ClaimStore, paths_overlap

        claims = ClaimStore(context_root).list_active()
    except (OSError, ValueError, RuntimeError) as exc:
        return DiagnosticResult(
            name="path_claims",
            status="warn",
            message=f"Path claims unavailable: {exc}",
        )
    if not claims:
        return DiagnosticResult(
            name="path_claims",
            status="ok",
            message="No active path claims",
        )
    overlaps: list[str] = []
    for index, left in enumerate(claims):
        for right in claims[index + 1 :]:
            if left.agent == right.agent:
                continue
            if paths_overlap(left.paths or [], right.paths or []):
                overlaps.append(
                    f"{left.agent}:{left.claim_id} overlaps {right.agent}:{right.claim_id}"
                )
    if overlaps:
        return DiagnosticResult(
            name="path_claims",
            status="warn",
            message=(
                f"{len(overlaps)} overlapping path claim(s): "
                + "; ".join(overlaps[:5])
            ),
            details=[{"overlap": item} for item in overlaps[:20]],
        )
    return DiagnosticResult(
        name="path_claims",
        status="ok",
        message=f"{len(claims)} active path claim(s), no cross-agent overlaps",
    )


def check_agent_manifest() -> DiagnosticResult:
    """Validate the shared agent harness manifest and local sync state."""
    try:
        from .agent_manifest import default_manifest_path, load_manifest, validate_manifest

        path = default_manifest_path().expanduser()
        data = load_manifest(path)
        issues = validate_manifest(data, check_paths=True)
    except Exception as exc:  # noqa: BLE001 - diagnostics must report manifest failures.
        return DiagnosticResult(
            name="agent_manifest",
            status="error",
            message=f"Agent manifest failed to load: {exc}",
        )

    errors = [issue.message for issue in issues if issue.level == "error"]
    warnings = [issue.message for issue in issues if issue.level == "warning"]

    harness_roots: dict[str, list[Path]] = {}
    for harness in data.get("harnesses", []):
        if not isinstance(harness, dict):
            continue
        name = str(harness.get("name", "")).strip()
        roots = [
            Path(str(root)).expanduser()
            for root in harness.get("skill_roots", [])
            if str(root).strip()
        ]
        if name:
            harness_roots[name] = roots

    for skill in data.get("skills", []):
        if not isinstance(skill, dict):
            continue
        name = str(skill.get("name", "")).strip()
        canonical = Path(str(skill.get("canonical_path", ""))).expanduser()
        canonical_skill = canonical / "SKILL.md"
        if not name:
            continue
        if not canonical_skill.exists():
            errors.append(f"canonical skill missing: {canonical_skill}")
            continue
        for target in skill.get("targets", []):
            for root in harness_roots.get(str(target), []):
                copied = root / name
                copied_skill = copied / "SKILL.md"
                if copied.is_symlink():
                    warnings.append(f"skill copy is symlink: {copied}")
                if not copied_skill.exists():
                    warnings.append(f"skill copy missing: {copied_skill}")
                elif not filecmp.cmp(canonical_skill, copied_skill, shallow=False):
                    warnings.append(f"skill copy drift: {copied_skill}")

    configured_text = _read_known_mcp_config_text()
    for server in data.get("mcp_servers", []):
        if not isinstance(server, dict):
            continue
        name = str(server.get("name", "")).strip()
        if name and name not in configured_text:
            warnings.append(f"MCP server not found in known client configs: {name}")

    if errors:
        return DiagnosticResult(
            name="agent_manifest",
            status="error",
            message="Agent manifest errors: " + "; ".join(errors[:5]),
        )
    if warnings:
        return DiagnosticResult(
            name="agent_manifest",
            status="warn",
            message="Agent manifest warnings: " + "; ".join(warnings[:5]),
        )
    return DiagnosticResult(
        name="agent_manifest",
        status="ok",
        message=f"Agent manifest OK: {path}",
    )


def _read_known_mcp_config_text() -> str:
    home = Path.home()
    candidates = [
        home / ".codex" / "config.toml",
        home / ".gemini" / "settings.json",
        home / "src" / ".gemini" / "settings.json",
        home / ".claude" / "settings.json",
        Path.cwd() / ".mcp.json",
    ]
    chunks: list[str] = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _run_checks(
    checks: list[tuple[str, Callable[[], DiagnosticResult]]],
    *,
    auto_fix: bool = False,
) -> list[DiagnosticResult]:
    results: list[DiagnosticResult] = []
    for name, check_fn in checks:
        try:
            result = check_fn()
        except Exception as exc:  # noqa: BLE001 - each diagnostic is isolated.
            result = DiagnosticResult(
                name=name,
                status="error",
                message=f"Check crashed: {exc}",
            )

        if auto_fix and result.fix_available and result._fix_fn is not None:
            try:
                fix_msg = result._fix_fn()
                result.fix_applied = True
                result.message = f"FIXED: {fix_msg}"
                result.status = "ok"
            except Exception as exc:  # noqa: BLE001 - auto-fixes are failure-isolated.
                result.message += f" (fix failed: {exc})"

        results.append(result)
    return results


def run_all_checks(
    config_path: Path | None = None,
    *,
    auto_fix: bool = False,
) -> list[DiagnosticResult]:
    """Run all diagnostic checks in dependency order.

    When *auto_fix* is True, applies available fixes and updates the result
    status accordingly.
    """
    checks: list[tuple[str, Callable[[], DiagnosticResult]]] = [
        ("python", lambda: check_python_environment()),
        ("config", lambda: check_config(config_path)),
        ("context_root", lambda: check_context_root(config_path)),
        ("context_health", lambda: check_context_health(config_path)),
        ("services", lambda: check_services(config_path)),
        ("dependencies", lambda: check_dependencies()),
        ("mcp_registration", lambda: check_mcp_registration()),
        ("agent_manifest", lambda: check_agent_manifest()),
        ("embeddings", lambda: check_embedding_indexes(config_path)),
        ("extensions", lambda: check_extensions(config_path)),
        ("skills", lambda: check_skills(config_path)),
        ("context_index", lambda: check_context_index(config_path)),
        ("memory_drift", lambda: check_memory_drift(config_path)),
        ("storage_retention", lambda: check_storage_retention(config_path)),
        ("path_claims", lambda: check_path_claims(config_path)),
        ("swarm_coordination", lambda: check_swarm_coordination(config_path)),
        ("mcp_slim_census", lambda: check_mcp_slim_census(config_path)),
        ("mcp_server", lambda: check_mcp_server(config_path)),
    ]
    return _run_checks(checks, auto_fix=auto_fix)


def run_startup_checks(
    config_path: Path | None = None,
    *,
    mcp_registry: MCPToolRegistry | None = None,
) -> list[DiagnosticResult]:
    """Run a lightweight subset of checks suitable for MCP server startup."""
    checks: list[tuple[str, Callable[[], DiagnosticResult]]] = [
        ("python", lambda: check_python_environment()),
        ("config", lambda: check_config(config_path)),
        ("context_root", lambda: check_context_root(config_path)),
        ("context_health", lambda: check_context_health(config_path)),
        ("dependencies", lambda: check_dependencies()),
        ("agent_manifest", lambda: check_agent_manifest()),
        ("extensions", lambda: check_extensions(config_path)),
        ("context_index", lambda: check_context_index(config_path)),
        (
            "mcp_server",
            lambda: check_mcp_server(config_path, registry=mcp_registry),
        ),
    ]
    return _run_checks(checks, auto_fix=False)


def format_results_text(results: list[DiagnosticResult]) -> str:
    """Render diagnostic results as human-readable text."""
    lines = ["AFS Doctor", ""]
    any_issues = False
    for r in results:
        icon = {"ok": "  ok", "warn": "WARN", "error": " ERR"}[r.status]
        lines.append(f"  [{icon}] {r.name}: {r.message}")
        if r.fix_available and not r.fix_applied:
            lines.append(f"         fix: {r.fix_description}")
            any_issues = True
        if r.status != "ok" and not r.fix_applied:
            any_issues = True

    lines.append("")
    if any_issues:
        lines.append("Run `afs doctor --fix` to auto-apply available fixes.")
    else:
        lines.append("All checks passed.")

    return "\n".join(lines)


def format_results_json(results: list[DiagnosticResult]) -> str:
    """Render diagnostic results as JSON."""
    return json.dumps(
        {"checks": [r.to_dict() for r in results]},
        indent=2,
    )


def write_doctor_snapshot(
    config_path: Path | None = None,
    *,
    results: list[DiagnosticResult] | None = None,
) -> Path | None:
    """Write the latest doctor snapshot into the active context agent output dir."""
    try:
        config, _manager, context_root = _load_runtime(config_path)
    except Exception:  # noqa: BLE001 - snapshot writing is optional and best-effort.
        logger.debug("Unable to resolve doctor snapshot destination", exc_info=True)
        return None

    resolved_results = results if results is not None else run_all_checks(config_path=config_path)
    counts = {
        "ok": sum(1 for result in resolved_results if result.status == "ok"),
        "warn": sum(1 for result in resolved_results if result.status == "warn"),
        "error": sum(1 for result in resolved_results if result.status == "error"),
    }
    overall_status = "ok"
    if counts["error"]:
        overall_status = "error"
    elif counts["warn"]:
        overall_status = "warn"

    output_root = resolve_agent_output_root(
        context_root,
        config=config,
        scope_id="common",
    )
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / DOCTOR_SNAPSHOT_JSON
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "name": "doctor_snapshot",
        "status": overall_status,
        "started_at": now,
        "finished_at": now,
        "duration_seconds": 0.0,
        "metrics": counts,
        "notes": [
            result.message
            for result in resolved_results
            if result.status != "ok"
        ][:5],
        "payload": {
            "checks": [result.to_dict() for result in resolved_results],
            "context_root": str(context_root),
            "config_path": str(config_path) if config_path else None,
        },
    }
    rendered = json.dumps(payload, indent=2) + "\n"
    if detect_layout_version(context_root) == LAYOUT_VERSION:
        output_root = assert_no_linklike_components(
            output_root,
            boundary=context_root.expanduser().resolve(),
            allow_missing=False,
        )
        output_path = assert_no_linklike_components(
            output_path,
            boundary=output_root,
        )
        _atomic_write_text(output_path, rendered)
    else:
        output_path.write_text(rendered, encoding="utf-8")
    return output_path
