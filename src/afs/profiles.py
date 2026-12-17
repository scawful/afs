"""Profile resolution and context mount helpers."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .agent_defaults import merge_default_agent_configs
from .context_layout import LAYOUT_VERSION, detect_layout_version
from .extensions import load_extensions
from .models import MountType
from .schema import AFSConfig, AgentConfig, ProfileConfig
from .skills import normalize_skill_root

if TYPE_CHECKING:
    from .manager import AFSManager


MEMORY_ALIAS_PREFIX = "profile-memory-"
KNOWLEDGE_ALIAS_PREFIX = "profile-knowledge-"
SKILL_ALIAS_PREFIX = "profile-skill-"
MODEL_ALIAS_PREFIX = "profile-registry-"
WORK_LITE_PROFILE_NAME = "work-lite"
WORK_LITE_ENV_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("AFS_PROFILE", WORK_LITE_PROFILE_NAME),
    ("AFS_ENABLE_TRAINING", "0"),
    ("AFS_ENABLE_EMBEDDINGS", "0"),
    ("DO_NOT_TRACK", "1"),
)


@dataclass
class ResolvedProfile:
    name: str
    memory_mounts: list[Path] = field(default_factory=list)
    knowledge_mounts: list[Path] = field(default_factory=list)
    skill_roots: list[Path] = field(default_factory=list)
    model_registries: list[Path] = field(default_factory=list)
    enabled_extensions: list[str] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)
    extension_hooks: dict[str, list[str]] = field(default_factory=dict)
    mcp_tools: list[str] = field(default_factory=list)
    mcp_server_modules: list[str] = field(default_factory=list)
    cli_modules: list[str] = field(default_factory=list)
    agent_configs: list[AgentConfig] = field(default_factory=list)


@dataclass
class ProfileApplyResult:
    profile_name: str
    mounted: dict[str, int]
    skipped_missing: list[str]


@dataclass(frozen=True)
class ProfileMountSpec:
    profile_name: str
    mount_type: MountType
    alias: str
    source: Path
    source_exists: bool


def _as_env_paths(name: str) -> list[Path]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    values: list[Path] = []
    for entry in raw.split(os.pathsep):
        if entry.strip():
            values.append(Path(entry).expanduser().resolve())
    return values


def _as_env_skill_roots() -> list[Path]:
    """Preserve lexical skill roots so discovery can diagnose bad entries."""
    raw = os.environ.get("AFS_SKILL_ROOTS", "").strip()
    if not raw:
        return []
    return [
        normalize_skill_root(entry.strip())
        for entry in raw.split(os.pathsep)
        if entry.strip()
    ]


def _as_env_list(name: str) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    return [entry.strip() for entry in re.split(r"[,\s]+", raw) if entry.strip()]


def _merge_unique_paths(*groups: list[Path]) -> list[Path]:
    merged: list[Path] = []
    seen: set[str] = set()
    for group in groups:
        for path in group:
            marker = str(path)
            if marker in seen:
                continue
            seen.add(marker)
            merged.append(path)
    return merged


def _merge_unique_str(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for value in group:
            value = value.strip()
            if not value or value in seen:
                continue
            seen.add(value)
            merged.append(value)
    return merged


def _merge_unique_agents(*groups: list[AgentConfig]) -> list[AgentConfig]:
    merged: dict[str, AgentConfig] = {}
    for group in groups:
        for agent in group:
            merged[agent.name] = agent
    return list(merged.values())


def _resolve_profile_graph(name: str, profiles: dict[str, ProfileConfig]) -> ProfileConfig:
    visited: set[str] = set()

    def _visit(current: str) -> ProfileConfig:
        if current in visited:
            return ProfileConfig()
        visited.add(current)
        profile = profiles.get(current)
        if profile is None:
            return ProfileConfig()

        merged = ProfileConfig()
        for parent in profile.inherits:
            parent_config = _visit(parent)
            merged = ProfileConfig(
                inherits=_merge_unique_str(merged.inherits, parent_config.inherits),
                memory_mounts=_merge_unique_paths(merged.memory_mounts, parent_config.memory_mounts),
                knowledge_mounts=_merge_unique_paths(merged.knowledge_mounts, parent_config.knowledge_mounts),
                skill_roots=_merge_unique_paths(merged.skill_roots, parent_config.skill_roots),
                model_registries=_merge_unique_paths(merged.model_registries, parent_config.model_registries),
                enabled_extensions=_merge_unique_str(
                    merged.enabled_extensions,
                    parent_config.enabled_extensions,
                ),
                policies=_merge_unique_str(merged.policies, parent_config.policies),
                mcp_tools=_merge_unique_str(merged.mcp_tools, parent_config.mcp_tools),
                cli_modules=_merge_unique_str(merged.cli_modules, parent_config.cli_modules),
                agent_configs=_merge_unique_agents(merged.agent_configs, parent_config.agent_configs),
            )

        return ProfileConfig(
            inherits=_merge_unique_str(merged.inherits, profile.inherits),
            memory_mounts=_merge_unique_paths(merged.memory_mounts, profile.memory_mounts),
            knowledge_mounts=_merge_unique_paths(merged.knowledge_mounts, profile.knowledge_mounts),
            skill_roots=_merge_unique_paths(merged.skill_roots, profile.skill_roots),
            model_registries=_merge_unique_paths(merged.model_registries, profile.model_registries),
            enabled_extensions=_merge_unique_str(
                merged.enabled_extensions,
                profile.enabled_extensions,
            ),
            policies=_merge_unique_str(merged.policies, profile.policies),
            mcp_tools=_merge_unique_str(merged.mcp_tools, profile.mcp_tools),
            cli_modules=_merge_unique_str(merged.cli_modules, profile.cli_modules),
            agent_configs=_merge_unique_agents(merged.agent_configs, profile.agent_configs),
        )

    return _visit(name)


def build_work_lite_profile() -> ProfileConfig:
    """Return the fail-closed ``work-lite`` profile (no personal mounts/extensions)."""
    return ProfileConfig(
        inherits=[],
        memory_mounts=[],
        knowledge_mounts=[],
        skill_roots=[],
        model_registries=[],
        enabled_extensions=[],
        policies=[],
        mcp_tools=[],
        cli_modules=[],
        agent_configs=[],
    )


def apply_work_lite_preset(config: AFSConfig) -> AFSConfig:
    """Configure *config* with fail-closed ``work-lite`` defaults."""
    config.plugins.auto_discover = False
    config.plugins.enabled_plugins = []
    config.extensions.auto_discover = False
    config.extensions.enabled_extensions = []
    config.profiles.active_profile = WORK_LITE_PROFILE_NAME
    config.profiles.auto_apply = False
    config.profiles.profiles[WORK_LITE_PROFILE_NAME] = build_work_lite_profile()
    return config


def resolve_active_profile(
    config: AFSConfig,
    profile_name: str | None = None,
) -> ResolvedProfile:
    """Resolve active profile with inheritance, env overrides, and extensions."""
    profiles = config.profiles.profiles

    requested_profile = (
        profile_name or os.environ.get("AFS_PROFILE") or config.profiles.active_profile
    )
    active = requested_profile
    if active not in profiles and "default" in profiles:
        active = "default"

    resolved_profile = _resolve_profile_graph(active, profiles)

    enabled_extensions = _merge_unique_str(
        resolved_profile.enabled_extensions,
        config.extensions.enabled_extensions,
        _as_env_list("AFS_ENABLED_EXTENSIONS"),
    )

    extension_manifests = load_extensions(
        config=config,
        requested=enabled_extensions,
        # work-lite stays fail-closed even if the config still enables discovery.
        allow_auto_discover=(
            config.extensions.auto_discover
            and WORK_LITE_PROFILE_NAME not in {requested_profile, active}
        ),
    )

    extension_knowledge: list[Path] = []
    extension_skills: list[Path] = []
    extension_registries: list[Path] = []
    extension_policies: list[str] = []
    extension_hooks: dict[str, list[str]] = {}
    extension_cli_modules: list[str] = []
    extension_mcp_tools: list[str] = []
    extension_mcp_server_modules: list[str] = []

    for manifest in extension_manifests.values():
        extension_knowledge.extend(manifest.knowledge_mounts)
        extension_skills.extend(manifest.skill_roots)
        extension_registries.extend(manifest.model_registries)
        extension_policies.extend(manifest.policies)
        extension_cli_modules.extend(manifest.cli_modules)
        if manifest.mcp_tools_module:
            extension_mcp_tools.append(manifest.mcp_tools_module)
        if manifest.mcp_server_module:
            extension_mcp_tools.append(manifest.mcp_server_module)
            extension_mcp_server_modules.append(manifest.mcp_server_module)
        for event, commands in manifest.hooks.items():
            extension_hooks.setdefault(event, [])
            extension_hooks[event].extend(commands)

    return ResolvedProfile(
        name=active,
        memory_mounts=_merge_unique_paths(
            resolved_profile.memory_mounts,
            _as_env_paths("AFS_MEMORY_MOUNTS"),
        ),
        knowledge_mounts=_merge_unique_paths(
            resolved_profile.knowledge_mounts,
            extension_knowledge,
            _as_env_paths("AFS_KNOWLEDGE_MOUNTS"),
        ),
        skill_roots=_merge_unique_paths(
            resolved_profile.skill_roots,
            extension_skills,
            _as_env_skill_roots(),
        ),
        model_registries=_merge_unique_paths(
            resolved_profile.model_registries,
            extension_registries,
            _as_env_paths("AFS_MODEL_REGISTRIES"),
        ),
        enabled_extensions=sorted(extension_manifests.keys()),
        policies=_merge_unique_str(
            resolved_profile.policies,
            extension_policies,
            _as_env_list("AFS_POLICIES"),
        ),
        extension_hooks={
            event: _merge_unique_str(commands)
            for event, commands in extension_hooks.items()
        },
        mcp_tools=_merge_unique_str(
            resolved_profile.mcp_tools,
            extension_mcp_tools,
        ),
        mcp_server_modules=_merge_unique_str(extension_mcp_server_modules),
        cli_modules=_merge_unique_str(
            resolved_profile.cli_modules,
            extension_cli_modules,
        ),
        agent_configs=merge_default_agent_configs(
            resolved_profile.agent_configs,
            config=config,
        ),
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "item"


def list_profile_mount_specs(profile: ResolvedProfile) -> list[ProfileMountSpec]:
    """Return the mount aliases AFS expects for a resolved profile."""
    specs: list[ProfileMountSpec] = []
    spec_groups = (
        (MountType.MEMORY, MEMORY_ALIAS_PREFIX, profile.memory_mounts),
        (MountType.KNOWLEDGE, KNOWLEDGE_ALIAS_PREFIX, profile.knowledge_mounts),
        (MountType.TOOLS, SKILL_ALIAS_PREFIX, profile.skill_roots),
        (MountType.GLOBAL, MODEL_ALIAS_PREFIX, profile.model_registries),
    )
    for mount_type, prefix, paths in spec_groups:
        for idx, source in enumerate(paths):
            if mount_type == MountType.TOOLS:
                source_path = normalize_skill_root(source)
                try:
                    source_exists = source_path.exists()
                except (OSError, RuntimeError):
                    source_exists = False
            else:
                source_path = source.expanduser().resolve()
                source_exists = source_path.exists()
            alias = f"{prefix}{profile.name}-{idx}-{_slug(source_path.name)}"
            specs.append(
                ProfileMountSpec(
                    profile_name=profile.name,
                    mount_type=mount_type,
                    alias=alias,
                    source=source_path,
                    source_exists=source_exists,
                )
            )
    return specs


def _mount_profile_paths(
    manager: AFSManager,
    context_path: Path,
    mount_type: MountType,
    prefix: str,
    specs: list[ProfileMountSpec],
) -> tuple[int, list[str]]:
    mounted = 0
    skipped: list[str] = []

    # Remove previously managed mounts for this mount role.
    context = manager.list_context(context_path=context_path)
    for mount in context.get_mounts(mount_type):
        if mount.name.startswith(prefix):
            manager.unmount(mount.name, mount_type, context_path=context_path)

    mount_dir = manager.resolve_mount_root(context_path.resolve(), mount_type).resolve()

    for spec in specs:
        if not spec.source_exists:
            skipped.append(str(spec.source))
            continue

        # Guard against self-referential mounts (source inside the target mount dir).
        resolved_source = spec.source.resolve()
        if resolved_source == mount_dir or mount_dir in resolved_source.parents:
            skipped.append(str(spec.source))
            continue

        try:
            manager.mount(
                spec.source,
                mount_type,
                alias=spec.alias,
                context_path=context_path,
                managed_by="profile",
                profile_name=spec.profile_name,
            )
            mounted += 1
        except FileExistsError:
            continue

    return mounted, skipped


def apply_profile_mounts(
    manager: AFSManager,
    context_path: Path,
    profile: ResolvedProfile,
) -> ProfileApplyResult:
    """Apply profile-managed mounts into an existing context."""
    context_path = context_path.expanduser().resolve()
    specs = list_profile_mount_specs(profile)
    if detect_layout_version(context_path) == LAYOUT_VERSION and specs:
        raise ValueError(
            "profile filesystem mounts are not supported for layout v2; "
            "use scoped context sources instead"
        )

    knowledge_mounted, missing_knowledge = _mount_profile_paths(
        manager,
        context_path,
        MountType.KNOWLEDGE,
        KNOWLEDGE_ALIAS_PREFIX,
        [spec for spec in specs if spec.mount_type == MountType.KNOWLEDGE],
    )
    memory_mounted, missing_memory = _mount_profile_paths(
        manager,
        context_path,
        MountType.MEMORY,
        MEMORY_ALIAS_PREFIX,
        [spec for spec in specs if spec.mount_type == MountType.MEMORY],
    )
    skills_mounted, missing_skills = _mount_profile_paths(
        manager,
        context_path,
        MountType.TOOLS,
        SKILL_ALIAS_PREFIX,
        [spec for spec in specs if spec.mount_type == MountType.TOOLS],
    )
    registries_mounted, missing_registries = _mount_profile_paths(
        manager,
        context_path,
        MountType.GLOBAL,
        MODEL_ALIAS_PREFIX,
        [spec for spec in specs if spec.mount_type == MountType.GLOBAL],
    )

    return ProfileApplyResult(
        profile_name=profile.name,
        mounted={
            "memory": memory_mounted,
            "knowledge": knowledge_mounted,
            "skills": skills_mounted,
            "model_registries": registries_mounted,
        },
        skipped_missing=[
            *missing_memory,
            *missing_knowledge,
            *missing_skills,
            *missing_registries,
        ],
    )


def merge_extension_hooks(
    config: AFSConfig,
    profile: ResolvedProfile,
    event: str,
) -> list[str]:
    configured = []
    hooks = config.hooks
    if event == "before_context_read":
        configured = hooks.before_context_read
    elif event == "after_context_write":
        configured = hooks.after_context_write
    elif event == "before_agent_dispatch":
        configured = hooks.before_agent_dispatch
    elif event == "session_start":
        configured = hooks.session_start
    elif event == "session_end":
        configured = hooks.session_end
    elif event == "user_prompt_submit":
        configured = hooks.user_prompt_submit
    elif event == "turn_started":
        configured = hooks.turn_started
    elif event == "turn_completed":
        configured = hooks.turn_completed
    elif event == "turn_failed":
        configured = hooks.turn_failed
    elif event == "task_created":
        configured = hooks.task_created
    elif event == "task_progress":
        configured = hooks.task_progress
    elif event == "task_completed":
        configured = hooks.task_completed
    elif event == "task_failed":
        configured = hooks.task_failed
    elif event == "verification_recorded":
        configured = hooks.verification_recorded

    extension_commands = profile.extension_hooks.get(event, [])
    return _merge_unique_str(configured, extension_commands)
