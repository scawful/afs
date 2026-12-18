"""Minimal configuration schema for AFS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .models import MountType
from .runtime_paths import (
    default_config_root,
    default_context_root,
    default_training_dataset,
)
from .skills import normalize_skill_root


def _as_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value).expanduser().resolve()


def default_discovery_ignore() -> list[str]:
    return ["legacy", "archive", "archives"]


class PolicyType(str, Enum):
    READ_ONLY = "read_only"
    WRITABLE = "writable"
    EXECUTABLE = "executable"


@dataclass
class DirectoryConfig:
    name: str
    policy: PolicyType
    description: str = ""
    role: MountType | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DirectoryConfig:
        name = str(data.get("name", "")).strip()
        role_raw = data.get("role")
        role = None
        if isinstance(role_raw, str):
            try:
                role = MountType(role_raw)
            except ValueError:
                role = None
        if not name and role:
            name = role.value
        policy_raw = data.get("policy", PolicyType.READ_ONLY.value)
        try:
            policy = PolicyType(policy_raw)
        except ValueError:
            policy = PolicyType.READ_ONLY
        description = data.get("description") if isinstance(data.get("description"), str) else ""
        return cls(name=name, policy=policy, description=description, role=role)


def default_directory_configs() -> list[DirectoryConfig]:
    return [
        DirectoryConfig(
            name="memory",
            policy=PolicyType.READ_ONLY,
            role=MountType.MEMORY,
        ),
        DirectoryConfig(
            name="knowledge",
            policy=PolicyType.READ_ONLY,
            role=MountType.KNOWLEDGE,
        ),
        DirectoryConfig(
            name="tools",
            policy=PolicyType.EXECUTABLE,
            role=MountType.TOOLS,
        ),
        DirectoryConfig(
            name="scratchpad",
            policy=PolicyType.WRITABLE,
            role=MountType.SCRATCHPAD,
        ),
        DirectoryConfig(
            name="history",
            policy=PolicyType.READ_ONLY,
            role=MountType.HISTORY,
        ),
        DirectoryConfig(
            name="hivemind",
            policy=PolicyType.WRITABLE,
            role=MountType.HIVEMIND,
        ),
        DirectoryConfig(
            name="global",
            policy=PolicyType.WRITABLE,
            role=MountType.GLOBAL,
        ),
        DirectoryConfig(
            name="items",
            policy=PolicyType.WRITABLE,
            role=MountType.ITEMS,
        ),
    ]


@dataclass
class WorkspaceDirectory:
    path: Path
    description: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkspaceDirectory:
        path = _as_path(data.get("path", ""))
        description = data.get("description")
        return cls(path=path, description=description)


@dataclass
class GeneralConfig:
    context_root: Path = field(default_factory=default_context_root)
    python_executable: Path | None = None
    workspace_directories: list[WorkspaceDirectory] = field(default_factory=list)
    mcp_allowed_roots: list[Path] = field(default_factory=list)
    discovery_ignore: list[str] = field(default_factory=default_discovery_ignore)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeneralConfig:
        context_root = data.get("context_root")
        python_executable = data.get("python_executable")
        workspace_directories = []
        for item in data.get("workspace_directories", []):
            if isinstance(item, dict):
                workspace_directories.append(WorkspaceDirectory.from_dict(item))
            elif isinstance(item, str):
                workspace_directories.append(WorkspaceDirectory(path=_as_path(item)))
        mcp_allowed_roots = [
            _as_path(item)
            for item in data.get("mcp_allowed_roots", [])
            if isinstance(item, (str, Path))
        ]
        raw_ignore = data.get("discovery_ignore")
        if isinstance(raw_ignore, list):
            discovery_ignore = [item for item in raw_ignore if isinstance(item, str)]
        else:
            discovery_ignore = default_discovery_ignore()
        return cls(
            context_root=_as_path(context_root) if context_root else cls().context_root,
            python_executable=_as_path(python_executable) if python_executable else None,
            workspace_directories=workspace_directories,
            mcp_allowed_roots=mcp_allowed_roots,
            discovery_ignore=discovery_ignore,
        )


@dataclass
class PluginsConfig:
    enabled_plugins: list[str] = field(default_factory=list)
    plugin_dirs: list[Path] = field(default_factory=list)
    auto_discover: bool = True
    auto_discover_prefixes: list[str] = field(default_factory=lambda: ["afs_plugin"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PluginsConfig:
        enabled_plugins = [
            item for item in data.get("enabled_plugins", []) if isinstance(item, str)
        ]
        plugin_dirs = [
            _as_path(item) for item in data.get("plugin_dirs", []) if isinstance(item, (str, Path))
        ]
        auto_discover = data.get("auto_discover", True)
        prefixes = data.get("auto_discover_prefixes")
        if prefixes and isinstance(prefixes, list):
            auto_discover_prefixes = [p for p in prefixes if isinstance(p, str)]
        else:
            auto_discover_prefixes = cls().auto_discover_prefixes
        return cls(
            enabled_plugins=enabled_plugins,
            plugin_dirs=plugin_dirs,
            auto_discover=bool(auto_discover),
            auto_discover_prefixes=auto_discover_prefixes,
        )


def _as_path_list(items: list[Any] | None) -> list[Path]:
    if not isinstance(items, list):
        return []
    return [_as_path(item) for item in items if isinstance(item, (str, Path))]


def _as_skill_root_list(items: list[Any] | None) -> list[Path]:
    if not isinstance(items, list):
        return []
    return [normalize_skill_root(item) for item in items if isinstance(item, (str, Path))]


def _as_str_list(items: list[Any] | None) -> list[str]:
    if not isinstance(items, list):
        return []
    return [str(item) for item in items if isinstance(item, str)]


@dataclass
class ProfileConfig:
    inherits: list[str] = field(default_factory=list)
    memory_mounts: list[Path] = field(default_factory=list)
    knowledge_mounts: list[Path] = field(default_factory=list)
    skill_roots: list[Path] = field(default_factory=list)
    model_registries: list[Path] = field(default_factory=list)
    enabled_extensions: list[str] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)
    mcp_tools: list[str] = field(default_factory=list)
    cli_modules: list[str] = field(default_factory=list)
    agent_configs: list[AgentConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileConfig:
        agents_raw = data.get("agent_configs", [])
        agent_configs = [
            AgentConfig.from_dict(item) for item in agents_raw if isinstance(item, dict)
        ]
        return cls(
            inherits=_as_str_list(data.get("inherits")),
            memory_mounts=_as_path_list(data.get("memory_mounts")),
            knowledge_mounts=_as_path_list(data.get("knowledge_mounts")),
            skill_roots=_as_skill_root_list(data.get("skill_roots")),
            model_registries=_as_path_list(data.get("model_registries")),
            enabled_extensions=_as_str_list(data.get("enabled_extensions")),
            policies=_as_str_list(data.get("policies")),
            mcp_tools=_as_str_list(data.get("mcp_tools")),
            cli_modules=_as_str_list(data.get("cli_modules")),
            agent_configs=agent_configs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "inherits": list(self.inherits),
            "memory_mounts": [str(path) for path in self.memory_mounts],
            "knowledge_mounts": [str(path) for path in self.knowledge_mounts],
            "skill_roots": [str(path) for path in self.skill_roots],
            "model_registries": [str(path) for path in self.model_registries],
            "enabled_extensions": list(self.enabled_extensions),
            "policies": list(self.policies),
            "mcp_tools": list(self.mcp_tools),
            "cli_modules": list(self.cli_modules),
            "agent_configs": [agent.to_dict() for agent in self.agent_configs],
        }


@dataclass
class ProfilesConfig:
    active_profile: str = "default"
    auto_apply: bool = True
    profiles: dict[str, ProfileConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfilesConfig:
        active_profile = data.get("active_profile", cls().active_profile)
        auto_apply = bool(data.get("auto_apply", cls().auto_apply))

        profile_definitions = data.get("profiles")
        if not isinstance(profile_definitions, dict):
            profile_definitions = {
                key: value
                for key, value in data.items()
                if key not in {"active_profile", "auto_apply"} and isinstance(value, dict)
            }

        parsed_profiles: dict[str, ProfileConfig] = {}
        for name, payload in profile_definitions.items():
            if isinstance(payload, dict):
                parsed_profiles[str(name)] = ProfileConfig.from_dict(payload)

        return cls(
            active_profile=str(active_profile)
            if isinstance(active_profile, str)
            else cls().active_profile,
            auto_apply=auto_apply,
            profiles=parsed_profiles,
        )


@dataclass
class ExtensionsConfig:
    enabled_extensions: list[str] = field(default_factory=list)
    extension_dirs: list[Path] = field(default_factory=list)
    auto_discover: bool = True
    extension_repo_roots: list[Path] = field(default_factory=list)
    extension_repo_prefixes: list[str] = field(default_factory=lambda: ["afs_", "afs-"])
    manifest_filenames: list[str] = field(default_factory=lambda: ["extension.toml"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExtensionsConfig:
        prefixes = _as_str_list(data.get("extension_repo_prefixes"))
        manifest_filenames = _as_str_list(data.get("manifest_filenames"))
        return cls(
            enabled_extensions=_as_str_list(data.get("enabled_extensions")),
            extension_dirs=_as_path_list(data.get("extension_dirs")),
            auto_discover=bool(data.get("auto_discover", True)),
            extension_repo_roots=_as_path_list(data.get("extension_repo_roots")),
            extension_repo_prefixes=prefixes or cls().extension_repo_prefixes,
            manifest_filenames=manifest_filenames or cls().manifest_filenames,
        )


@dataclass
class HooksConfig:
    before_context_read: list[str] = field(default_factory=list)
    after_context_write: list[str] = field(default_factory=list)
    before_agent_dispatch: list[str] = field(default_factory=list)
    session_start: list[str] = field(default_factory=list)
    session_end: list[str] = field(default_factory=list)
    user_prompt_submit: list[str] = field(default_factory=list)
    turn_started: list[str] = field(default_factory=list)
    turn_completed: list[str] = field(default_factory=list)
    turn_failed: list[str] = field(default_factory=list)
    task_created: list[str] = field(default_factory=list)
    task_progress: list[str] = field(default_factory=list)
    task_completed: list[str] = field(default_factory=list)
    task_failed: list[str] = field(default_factory=list)
    verification_recorded: list[str] = field(default_factory=list)
    timeout_seconds: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HooksConfig:
        raw_timeout = data.get("timeout_seconds")
        timeout_seconds: float | None = None
        if (
            isinstance(raw_timeout, (int, float))
            and not isinstance(raw_timeout, bool)
            and raw_timeout > 0
        ):
            timeout_seconds = float(raw_timeout)
        return cls(
            before_context_read=_as_str_list(data.get("before_context_read")),
            after_context_write=_as_str_list(data.get("after_context_write")),
            before_agent_dispatch=_as_str_list(data.get("before_agent_dispatch")),
            session_start=_as_str_list(data.get("session_start")),
            session_end=_as_str_list(data.get("session_end")),
            user_prompt_submit=_as_str_list(data.get("user_prompt_submit")),
            turn_started=_as_str_list(data.get("turn_started")),
            turn_completed=_as_str_list(data.get("turn_completed")),
            turn_failed=_as_str_list(data.get("turn_failed")),
            task_created=_as_str_list(data.get("task_created")),
            task_progress=_as_str_list(data.get("task_progress")),
            task_completed=_as_str_list(data.get("task_completed")),
            task_failed=_as_str_list(data.get("task_failed")),
            verification_recorded=_as_str_list(data.get("verification_recorded")),
            timeout_seconds=timeout_seconds,
        )


MAX_AGENT_RESTARTS = 64


@dataclass
class AgentConfig:
    name: str
    role: str = "general"
    backend: str = "local"
    description: str = ""
    tags: list[str] = field(default_factory=list)
    auto_start: bool = False
    triggers: list[str] = field(default_factory=list)
    schedule: str = ""
    module: str = ""
    watch_paths: list[Path] = field(default_factory=list)
    # Event reactor: fnmatch patterns "<kind>[:<detail>]" against history
    # event type:op or hivemind:<topic>. Action "spawn" starts the module via
    # the normal reconcile path; "job" enqueues an agent-job instead.
    on_event: list[str] = field(default_factory=list)
    on_event_action: str = "spawn"
    event_debounce: str = ""
    allowed_mounts: list[str] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)
    workspace_isolated: bool = False
    restart_on_failure: bool = False
    max_restarts: int = 3
    depends_on: list[str] = field(default_factory=list)
    mutex_group: str = ""
    # Mapping keys AFS does not recognize (extension- or user-defined) are
    # preserved verbatim so a from_dict/to_dict round trip never silently
    # strips custom configuration.
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN_FIELDS = frozenset(
        {
            "name",
            "role",
            "backend",
            "description",
            "tags",
            "auto_start",
            "triggers",
            "schedule",
            "module",
            "watch_paths",
            "on_event",
            "on_event_action",
            "event_debounce",
            "allowed_mounts",
            "allowed_tools",
            "workspace_isolated",
            "restart_on_failure",
            "max_restarts",
            "depends_on",
            "mutex_group",
        }
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentConfig:
        name = str(data.get("name", "")).strip()
        if not name:
            raise ValueError("agent config name is required")
        raw_max_restarts = data.get("max_restarts", 3)
        if isinstance(raw_max_restarts, bool):
            raise ValueError("agent config max_restarts must be an integer from 0 to 64")
        if isinstance(raw_max_restarts, int):
            max_restarts = raw_max_restarts
        elif isinstance(raw_max_restarts, str) and re.fullmatch(
            r"[+-]?\d+", raw_max_restarts.strip()
        ):
            max_restarts = int(raw_max_restarts)
        else:
            raise ValueError("agent config max_restarts must be an integer from 0 to 64")
        if max_restarts < 0 or max_restarts > MAX_AGENT_RESTARTS:
            raise ValueError("agent config max_restarts must be an integer from 0 to 64")
        tags = data.get("tags", [])
        if isinstance(tags, list):
            tags = [tag for tag in tags if isinstance(tag, str)]
        else:
            tags = []
        extra = {key: value for key, value in data.items() if key not in cls._KNOWN_FIELDS}
        return cls(
            name=name,
            role=str(data.get("role", "general")).strip() or "general",
            backend=str(data.get("backend", "local")).strip() or "local",
            description=str(data.get("description", "")).strip(),
            tags=tags,
            auto_start=bool(data.get("auto_start", False)),
            triggers=_as_str_list(data.get("triggers")),
            schedule=str(data.get("schedule", "")).strip(),
            module=str(data.get("module", "")).strip(),
            watch_paths=_as_path_list(data.get("watch_paths")),
            on_event=_as_str_list(data.get("on_event")),
            # Normalized but not coerced: an invalid value survives to the
            # reactor, which fails closed on it (no spawn, no job) and warns.
            on_event_action=str(data.get("on_event_action", "spawn")).strip().lower() or "spawn",
            event_debounce=str(data.get("event_debounce", "")).strip(),
            allowed_mounts=_as_str_list(data.get("allowed_mounts")),
            allowed_tools=_as_str_list(data.get("allowed_tools")),
            workspace_isolated=bool(data.get("workspace_isolated", False)),
            restart_on_failure=bool(data.get("restart_on_failure", False)),
            max_restarts=max_restarts,
            depends_on=_as_str_list(data.get("depends_on")),
            mutex_group=str(data.get("mutex_group", "")).strip(),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.extra,
            "name": self.name,
            "role": self.role,
            "backend": self.backend,
            "description": self.description,
            "tags": list(self.tags),
            "auto_start": self.auto_start,
            "triggers": list(self.triggers),
            "schedule": self.schedule,
            "module": self.module,
            "watch_paths": [str(path) for path in self.watch_paths],
            "on_event": list(self.on_event),
            "on_event_action": self.on_event_action,
            "event_debounce": self.event_debounce,
            "allowed_mounts": list(self.allowed_mounts),
            "allowed_tools": list(self.allowed_tools),
            "workspace_isolated": self.workspace_isolated,
            "restart_on_failure": self.restart_on_failure,
            "max_restarts": self.max_restarts,
            "depends_on": list(self.depends_on),
            "mutex_group": self.mutex_group,
        }


@dataclass
class AgentsConfig:
    """Supervisor-facing agent runtime settings."""

    # When true, an otherwise empty profile gets the shipped default
    # supervised set (see afs.agent_defaults). Existing custom agent lists
    # are never augmented implicitly. AFS_DEFAULT_AGENTS overrides this flag.
    default_set: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentsConfig:
        value = data.get("default_set", True)
        if isinstance(value, bool):
            return cls(default_set=value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "on", "true", "yes"}:
                return cls(default_set=True)
            if normalized in {"0", "off", "false", "no"}:
                return cls(default_set=False)
        raise ValueError("agents.default_set must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {"default_set": self.default_set}


@dataclass
class OrchestratorConfig:
    enabled: bool = False
    max_agents: int = 5
    default_agents: list[AgentConfig] = field(default_factory=list)
    auto_routing: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrchestratorConfig:
        agents_raw = data.get("default_agents", [])
        agents = [AgentConfig.from_dict(item) for item in agents_raw if isinstance(item, dict)]
        max_agents = data.get("max_agents", cls().max_agents)
        return cls(
            enabled=bool(data.get("enabled", False)),
            max_agents=int(max_agents) if isinstance(max_agents, int) else cls().max_agents,
            default_agents=agents,
            auto_routing=bool(data.get("auto_routing", True)),
        )


@dataclass
class ServiceConfig:
    name: str
    enabled: bool = True
    auto_start: bool = False
    command: list[str] = field(default_factory=list)
    context_filters: list[Path] = field(default_factory=list)
    working_directory: Path | None = None
    environment: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServiceConfig:
        command = data.get("command", [])
        if isinstance(command, list):
            command = [str(item) for item in command]
        else:
            command = []
        env = data.get("environment", {})
        if isinstance(env, dict):
            environment = {str(key): str(value) for key, value in env.items()}
        else:
            environment = {}
        context_filters = data.get("context_filters", [])
        if isinstance(context_filters, list):
            parsed_context_filters = _as_path_list(context_filters)
        else:
            parsed_context_filters = []
        working_directory = data.get("working_directory")
        return cls(
            name=str(data.get("name", "")).strip(),
            enabled=bool(data.get("enabled", True)),
            auto_start=bool(data.get("auto_start", False)),
            command=command,
            context_filters=parsed_context_filters,
            working_directory=_as_path(working_directory) if working_directory else None,
            environment=environment,
        )


@dataclass
class ServicesConfig:
    enabled: bool = False
    services: dict[str, ServiceConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServicesConfig:
        enabled = bool(data.get("enabled", False))
        raw_services = data.get("services", {})
        parsed: dict[str, ServiceConfig] = {}
        if isinstance(raw_services, dict):
            for name, payload in raw_services.items():
                if not isinstance(payload, dict):
                    continue
                payload = dict(payload)
                payload.setdefault("name", name)
                parsed[name] = ServiceConfig.from_dict(payload)
        return cls(enabled=enabled, services=parsed)


@dataclass
class HistoryConfig:
    enabled: bool = True
    include_payloads: bool = False
    max_inline_chars: int = 4000
    payload_dir_name: str = "payloads"
    redact_sensitive: bool = True
    # Keep this many days of uncompressed daily event logs; older days gzip.
    retention_days: int = 30
    gzip_older: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistoryConfig:
        retention_days = data.get("retention_days", cls().retention_days)
        if not isinstance(retention_days, int) or retention_days < 1:
            retention_days = cls().retention_days
        return cls(
            enabled=bool(data.get("enabled", True)),
            include_payloads=bool(data.get("include_payloads", False)),
            max_inline_chars=int(data.get("max_inline_chars", cls().max_inline_chars)),
            payload_dir_name=str(data.get("payload_dir_name", cls().payload_dir_name)),
            redact_sensitive=bool(data.get("redact_sensitive", True)),
            retention_days=retention_days,
            gzip_older=bool(data.get("gzip_older", True)),
        )


@dataclass
class ScratchpadConfig:
    """Scratchpad hygiene defaults for operator reap / doctor suggestions."""

    retention_days: int = 14
    # Always retain these top-level names under the scratchpad mount.
    protect: list[str] = field(
        default_factory=lambda: ["state.md", "deferred.md", "handoffs", "common", "plans"]
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScratchpadConfig:
        retention_days = data.get("retention_days", cls().retention_days)
        if not isinstance(retention_days, int) or retention_days < 1:
            retention_days = cls().retention_days
        protect_raw = data.get("protect")
        if isinstance(protect_raw, list):
            protect = [str(item) for item in protect_raw if isinstance(item, str) and item.strip()]
        else:
            protect = list(cls().protect)
        return cls(retention_days=retention_days, protect=protect)


@dataclass
class MemoryExportConfig:
    interval_seconds: int = 0
    dataset_output: Path = field(
        default_factory=lambda: default_training_dataset("memory_export.jsonl")
    )
    report_output: Path | None = None
    allow_raw: bool = False
    allow_raw_tags: list[str] = field(default_factory=lambda: ["allow_raw"])
    default_instruction: str = "Recall the following memory entry."
    limit: int = 0
    require_quality: bool = True
    min_quality_score: float = 0.5
    score_profile: str = "generic"
    enable_asar: bool = False
    auto_start: bool = False
    routes: list[MemoryExportRoute] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryExportConfig:
        interval_seconds = data.get("interval_seconds", cls().interval_seconds)
        dataset_output = data.get("dataset_output", cls().dataset_output)
        report_output = data.get("report_output")
        allow_raw = data.get("allow_raw", cls().allow_raw)
        allow_raw_tags = data.get("allow_raw_tags", cls().allow_raw_tags)
        default_instruction = data.get("default_instruction", cls().default_instruction)
        limit = data.get("limit", cls().limit)
        require_quality = data.get("require_quality", cls().require_quality)
        min_quality_score = data.get("min_quality_score", cls().min_quality_score)
        score_profile = data.get("score_profile", cls().score_profile)
        enable_asar = data.get("enable_asar", cls().enable_asar)
        auto_start = data.get("auto_start", cls().auto_start)
        routes = data.get("routes")
        parsed_routes: list[MemoryExportRoute] = []
        if isinstance(routes, list):
            for route in routes:
                if isinstance(route, dict):
                    parsed_routes.append(MemoryExportRoute.from_dict(route))
        if "routes" not in data:
            parsed_routes = default_memory_export_routes()
        return cls(
            interval_seconds=int(interval_seconds)
            if isinstance(interval_seconds, (int, float))
            else cls().interval_seconds,
            dataset_output=_as_path(dataset_output)
            if isinstance(dataset_output, (str, Path))
            else cls().dataset_output,
            report_output=_as_path(report_output)
            if isinstance(report_output, (str, Path))
            else None,
            allow_raw=bool(allow_raw),
            allow_raw_tags=[str(tag) for tag in allow_raw_tags if isinstance(tag, str)],
            default_instruction=str(default_instruction)
            if isinstance(default_instruction, str)
            else cls().default_instruction,
            limit=int(limit) if isinstance(limit, (int, float)) else cls().limit,
            require_quality=bool(require_quality),
            min_quality_score=float(min_quality_score)
            if isinstance(min_quality_score, (int, float))
            else cls().min_quality_score,
            score_profile=str(score_profile)
            if isinstance(score_profile, str)
            else cls().score_profile,
            enable_asar=bool(enable_asar),
            auto_start=bool(auto_start),
            routes=parsed_routes,
        )


@dataclass
class MemoryConsolidationConfig:
    enabled: bool = True
    auto_start: bool = False
    interval_seconds: int = 0
    report_output: Path | None = None
    entries_filename: str = "entries.jsonl"
    summary_dir_name: str = "history_consolidation"
    checkpoint_filename: str = "history_memory_checkpoint.json"
    max_events_per_run: int = 200
    max_events_per_entry: int = 50
    include_event_types: list[str] = field(
        default_factory=lambda: [
            "agent_progress",
            "context",
            "fs",
            "hook",
            "review",
        ]
    )
    write_markdown: bool = True

    # Auto-consolidation gate chain (cheapest check first, inspired by
    # Claude Code's auto-dream pattern).  When running as a background
    # service, these gates prevent unnecessary or too-frequent runs.
    gate_min_hours: int = 24
    gate_min_events: int = 20
    gate_min_sessions: int = 3

    # LLM-assisted summarization — when enabled, memory entries use
    # natural-language summaries produced by an LLM instead of the
    # mechanical counter-based format.  Falls back gracefully on failure.
    summarize_with_llm: bool = False
    summarizer_provider: str = "local"
    summarizer_model: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryConsolidationConfig:
        interval_seconds = data.get("interval_seconds", cls().interval_seconds)
        report_output = data.get("report_output")
        entries_filename = data.get("entries_filename", cls().entries_filename)
        summary_dir_name = data.get("summary_dir_name", cls().summary_dir_name)
        checkpoint_filename = data.get("checkpoint_filename", cls().checkpoint_filename)
        max_events_per_run = data.get("max_events_per_run", cls().max_events_per_run)
        max_events_per_entry = data.get("max_events_per_entry", cls().max_events_per_entry)
        include_event_types = data.get("include_event_types", cls().include_event_types)
        return cls(
            enabled=bool(data.get("enabled", True)),
            auto_start=bool(data.get("auto_start", cls().auto_start)),
            interval_seconds=int(interval_seconds)
            if isinstance(interval_seconds, (int, float))
            else cls().interval_seconds,
            report_output=_as_path(report_output)
            if isinstance(report_output, (str, Path))
            else None,
            entries_filename=str(entries_filename).strip()
            if isinstance(entries_filename, str) and str(entries_filename).strip()
            else cls().entries_filename,
            summary_dir_name=str(summary_dir_name).strip()
            if isinstance(summary_dir_name, str) and str(summary_dir_name).strip()
            else cls().summary_dir_name,
            checkpoint_filename=str(checkpoint_filename).strip()
            if isinstance(checkpoint_filename, str) and str(checkpoint_filename).strip()
            else cls().checkpoint_filename,
            max_events_per_run=int(max_events_per_run)
            if isinstance(max_events_per_run, (int, float)) and int(max_events_per_run) > 0
            else cls().max_events_per_run,
            max_events_per_entry=int(max_events_per_entry)
            if isinstance(max_events_per_entry, (int, float)) and int(max_events_per_entry) > 0
            else cls().max_events_per_entry,
            include_event_types=[
                str(event_type).strip()
                for event_type in include_event_types
                if isinstance(event_type, str) and str(event_type).strip()
            ]
            if isinstance(include_event_types, list)
            else list(cls().include_event_types),
            write_markdown=bool(data.get("write_markdown", cls().write_markdown)),
            gate_min_hours=int(data.get("gate_min_hours", cls().gate_min_hours))
            if isinstance(data.get("gate_min_hours"), (int, float))
            else cls().gate_min_hours,
            gate_min_events=int(data.get("gate_min_events", cls().gate_min_events))
            if isinstance(data.get("gate_min_events"), (int, float))
            else cls().gate_min_events,
            gate_min_sessions=int(data.get("gate_min_sessions", cls().gate_min_sessions))
            if isinstance(data.get("gate_min_sessions"), (int, float))
            else cls().gate_min_sessions,
            summarize_with_llm=bool(data.get("summarize_with_llm", cls().summarize_with_llm)),
            summarizer_provider=str(
                data.get("summarizer_provider", cls().summarizer_provider)
            ).strip()
            if isinstance(data.get("summarizer_provider"), str)
            else cls().summarizer_provider,
            summarizer_model=str(data.get("summarizer_model", cls().summarizer_model)).strip()
            if isinstance(data.get("summarizer_model"), str)
            else cls().summarizer_model,
        )


@dataclass
class MemoryExportRoute:
    tags: list[str]
    output: Path
    domain: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryExportRoute:
        tags = data.get("tags")
        if isinstance(data.get("tag"), str):
            tags = [data.get("tag")]
        if not isinstance(tags, list):
            tags = []
        parsed_tags = [str(tag) for tag in tags if isinstance(tag, str)]
        output = data.get("output")
        if not output:
            output = default_training_dataset("memory_export.jsonl")
        domain = data.get("domain")
        return cls(
            tags=parsed_tags,
            output=_as_path(output),
            domain=str(domain) if isinstance(domain, str) else None,
        )


def default_memory_export_routes() -> list[MemoryExportRoute]:
    return [
        MemoryExportRoute(
            tags=["scribe", "scribe_voice", "voice"],
            output=default_training_dataset("scribe_voice.jsonl"),
            domain="scribe",
        )
    ]


@dataclass
class CognitiveConfig:
    """Legacy pre-frontier cognitive telemetry toggles.

    Retained with opt-in ``False`` defaults solely for backwards compatibility
    with older ``emotions.json`` / ``metacognition.json`` workflows.
    """

    enabled: bool = False
    record_emotions: bool = False
    record_metacognition: bool = False
    record_goals: bool = False
    record_epistemic: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CognitiveConfig:
        return cls(
            enabled=bool(data.get("enabled", False)),
            record_emotions=bool(data.get("record_emotions", False)),
            record_metacognition=bool(data.get("record_metacognition", False)),
            record_goals=bool(data.get("record_goals", False)),
            record_epistemic=bool(data.get("record_epistemic", False)),
        )


@dataclass
class ContextIndexConfig:
    enabled: bool = True
    db_filename: str = "context_index.sqlite3"
    # Empty indexes still build on the first query. Drifted mounts do not;
    # callers pass refresh=true or run context.index.rebuild.
    auto_index: bool = True
    auto_refresh: bool = False
    include_content: bool = True
    # Mutation sync keeps path/hash rows cheap. Full body indexing stays on rebuild.
    mutation_include_content: bool = False
    max_file_size_bytes: int = 256 * 1024
    max_content_chars: int = 12000
    decay_hours: float = 168.0
    # Swarm/MCP safety: warn/VACUUM above this on-disk size; abort slow queries.
    max_db_bytes: int = 512 * 1024 * 1024
    query_timeout_ms: int = 5000

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextIndexConfig:
        max_file_size_bytes = data.get("max_file_size_bytes", cls().max_file_size_bytes)
        max_content_chars = data.get("max_content_chars", cls().max_content_chars)
        db_filename = data.get("db_filename", cls().db_filename)
        decay_hours = data.get("decay_hours", cls().decay_hours)
        max_db_bytes = data.get("max_db_bytes", cls().max_db_bytes)
        query_timeout_ms = data.get("query_timeout_ms", cls().query_timeout_ms)

        if not isinstance(max_file_size_bytes, int) or max_file_size_bytes < 1024:
            max_file_size_bytes = cls().max_file_size_bytes
        if not isinstance(max_content_chars, int) or max_content_chars < 0:
            max_content_chars = cls().max_content_chars
        if not isinstance(db_filename, str) or not db_filename.strip():
            db_filename = cls().db_filename
        if not isinstance(decay_hours, (int, float)) or decay_hours <= 0:
            decay_hours = cls().decay_hours
        if not isinstance(max_db_bytes, int) or max_db_bytes < 1024:
            max_db_bytes = cls().max_db_bytes
        if not isinstance(query_timeout_ms, int) or query_timeout_ms < 100:
            query_timeout_ms = cls().query_timeout_ms

        return cls(
            enabled=bool(data.get("enabled", True)),
            db_filename=db_filename.strip(),
            auto_index=bool(data.get("auto_index", True)),
            auto_refresh=bool(data.get("auto_refresh", False)),
            include_content=bool(data.get("include_content", True)),
            mutation_include_content=bool(data.get("mutation_include_content", False)),
            max_file_size_bytes=max_file_size_bytes,
            max_content_chars=max_content_chars,
            decay_hours=float(decay_hours),
            max_db_bytes=max_db_bytes,
            query_timeout_ms=query_timeout_ms,
        )


@dataclass
class SensitivityConfig:
    never_index: list[str] = field(default_factory=list)
    never_embed: list[str] = field(default_factory=list)
    never_export: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SensitivityConfig:
        return cls(
            never_index=_as_str_list(data.get("never_index")),
            never_embed=_as_str_list(data.get("never_embed")),
            never_export=_as_str_list(data.get("never_export")),
        )


@dataclass
class HivemindConfig:
    default_ttl_hours: int = 24
    reaper_enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HivemindConfig:
        default_ttl_hours = data.get("default_ttl_hours", cls().default_ttl_hours)
        if not isinstance(default_ttl_hours, int) or default_ttl_hours < 1:
            default_ttl_hours = cls().default_ttl_hours
        return cls(
            default_ttl_hours=default_ttl_hours,
            reaper_enabled=bool(data.get("reaper_enabled", True)),
        )


@dataclass
class SessionPackCacheConfig:
    enabled: bool = True
    ttl_seconds: int = 300
    cache_dir: Path = field(default_factory=lambda: default_config_root() / "cache")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionPackCacheConfig:
        ttl_seconds = data.get("ttl_seconds", cls().ttl_seconds)
        if not isinstance(ttl_seconds, (int, float)) or int(ttl_seconds) < 0:
            ttl_seconds = cls().ttl_seconds
        cache_dir = data.get("cache_dir")
        return cls(
            enabled=bool(data.get("enabled", True)),
            ttl_seconds=int(ttl_seconds),
            cache_dir=_as_path(cache_dir)
            if isinstance(cache_dir, (str, Path))
            else cls().cache_dir,
        )


class VerificationConfigError(ValueError):
    """Raised when executable verification configuration is malformed."""


def _verification_string_list(data: dict[str, Any], key: str, *, label: str) -> list[str]:
    raw = data.get(key, [])
    if not isinstance(raw, list) or any(not isinstance(value, str) for value in raw):
        raise VerificationConfigError(f"{label} {key} must be an array of strings")
    return list(raw)


@dataclass
class VerificationExecutionConfig:
    """Structured process execution used by a verification check."""

    argv: list[str] = field(default_factory=list)
    cwd: str = ""
    timeout_seconds: float = 300.0
    max_output_bytes: int = 1024 * 1024
    inherit_env: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    redact_argv_indices: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationExecutionConfig:
        if not isinstance(data, dict):
            raise VerificationConfigError("verification execution must be a table")
        allowed_fields = {
            "argv",
            "cwd",
            "timeout_seconds",
            "max_output_bytes",
            "inherit_env",
            "env",
            "redact_argv_indices",
        }
        unknown_fields = sorted(set(data) - allowed_fields)
        if unknown_fields:
            raise VerificationConfigError(
                "verification execution contains unknown fields: " + ", ".join(unknown_fields)
            )

        argv = data.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or any(not isinstance(value, str) for value in argv)
        ):
            raise VerificationConfigError(
                "verification execution argv must be a non-empty array of strings"
            )

        cwd = data.get("cwd", "")
        if not isinstance(cwd, str):
            raise VerificationConfigError("verification execution cwd must be a string")

        timeout_seconds = data.get("timeout_seconds", cls().timeout_seconds)
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not 0 < float(timeout_seconds) <= 3600
        ):
            raise VerificationConfigError(
                "verification execution timeout_seconds must be greater than 0 and at most 3600"
            )

        max_output_bytes = data.get("max_output_bytes", cls().max_output_bytes)
        if (
            not isinstance(max_output_bytes, int)
            or isinstance(max_output_bytes, bool)
            or not 0 < max_output_bytes <= 10 * 1024 * 1024
        ):
            raise VerificationConfigError(
                "verification execution max_output_bytes must be greater than 0 "
                "and at most 10485760"
            )

        inherit_env = data.get("inherit_env", [])
        if not isinstance(inherit_env, list) or any(
            not isinstance(value, str) for value in inherit_env
        ):
            raise VerificationConfigError(
                "verification execution inherit_env must be an array of strings"
            )

        raw_env = data.get("env", {})
        if not isinstance(raw_env, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in raw_env.items()
        ):
            raise VerificationConfigError(
                "verification execution env must map string names to string values"
            )

        raw_redactions = data.get("redact_argv_indices", [])
        if (
            not isinstance(raw_redactions, list)
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 1 or value > 255
                for value in raw_redactions
            )
            or len(set(raw_redactions)) != len(raw_redactions)
        ):
            raise VerificationConfigError(
                "verification execution redact_argv_indices must contain unique "
                "integers from 1 through 255"
            )
        return cls(
            argv=list(argv),
            cwd=cwd.strip(),
            timeout_seconds=float(timeout_seconds),
            max_output_bytes=max_output_bytes,
            inherit_env=list(inherit_env),
            env=dict(raw_env),
            redact_argv_indices=list(raw_redactions),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "cwd": self.cwd,
            "timeout_seconds": self.timeout_seconds,
            "max_output_bytes": self.max_output_bytes,
            "inherit_env": list(self.inherit_env),
            "env": dict(self.env),
            "redact_argv_indices": list(self.redact_argv_indices),
        }


@dataclass
class VerificationCheckConfig:
    name: str
    description: str = ""
    paths: list[str] = field(default_factory=list)
    executions: list[VerificationExecutionConfig] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    workflows: list[str] = field(default_factory=list)
    tool_profiles: list[str] = field(default_factory=list)
    required: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationCheckConfig:
        allowed_fields = {
            "name",
            "description",
            "paths",
            "executions",
            "commands",
            "skills",
            "workflows",
            "tool_profiles",
            "required",
        }
        unknown_fields = sorted(set(data) - allowed_fields)
        if unknown_fields:
            raise VerificationConfigError(
                "verification check contains unknown fields: " + ", ".join(unknown_fields)
            )
        name = data.get("name", "")
        description = data.get("description", "")
        if not isinstance(name, str) or not isinstance(description, str):
            raise VerificationConfigError("verification check name and description must be strings")
        name = name.strip()
        if not name:
            raise VerificationConfigError("verification check name must be a non-empty string")
        executions_raw = data.get("executions", [])
        if not isinstance(executions_raw, list) or any(
            not isinstance(item, dict) for item in executions_raw
        ):
            raise VerificationConfigError(
                "verification check executions must be an array of tables"
            )
        commands = _verification_string_list(data, "commands", label="verification check")
        required = data.get("required", True)
        if not isinstance(required, bool):
            raise VerificationConfigError("verification check required must be a boolean")
        executions = [VerificationExecutionConfig.from_dict(item) for item in executions_raw]
        return cls(
            name=name,
            description=description.strip(),
            paths=_verification_string_list(data, "paths", label="verification check"),
            executions=executions,
            commands=commands,
            skills=_verification_string_list(data, "skills", label="verification check"),
            workflows=_verification_string_list(data, "workflows", label="verification check"),
            tool_profiles=_verification_string_list(
                data, "tool_profiles", label="verification check"
            ),
            required=required,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "paths": list(self.paths),
            "executions": [execution.to_dict() for execution in self.executions],
            "commands": list(self.commands),
            "skills": list(self.skills),
            "workflows": list(self.workflows),
            "tool_profiles": list(self.tool_profiles),
            "required": self.required,
        }


@dataclass
class VerificationProfileConfig:
    name: str
    description: str = ""
    include_profiles: list[str] = field(default_factory=list)
    checks: list[VerificationCheckConfig] = field(default_factory=list)

    @classmethod
    def from_dict(
        cls,
        name: str,
        data: dict[str, Any],
    ) -> VerificationProfileConfig:
        allowed_fields = {"description", "include_profiles", "checks"}
        unknown_fields = sorted(set(data) - allowed_fields)
        if unknown_fields:
            raise VerificationConfigError(
                "verification profile contains unknown fields: " + ", ".join(unknown_fields)
            )
        checks_raw = data.get("checks", [])
        if not isinstance(checks_raw, list) or any(
            not isinstance(item, dict) for item in checks_raw
        ):
            raise VerificationConfigError("verification profile checks must be an array of tables")
        description = data.get("description", "")
        if not isinstance(description, str):
            raise VerificationConfigError("verification profile description must be a string")
        checks = [VerificationCheckConfig.from_dict(item) for item in checks_raw]
        return cls(
            name=str(name).strip(),
            description=description.strip(),
            include_profiles=_verification_string_list(
                data, "include_profiles", label="verification profile"
            ),
            checks=checks,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "include_profiles": list(self.include_profiles),
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass
class VerificationConfig:
    enabled: bool = True
    default_profile: str = ""
    fallback_to_builtin: bool = True
    allow_legacy_shell: bool = False
    profiles: dict[str, VerificationProfileConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationConfig:
        if not isinstance(data, dict):
            raise VerificationConfigError("verification configuration must be a table")
        allowed_fields = {
            "enabled",
            "default_profile",
            "fallback_to_builtin",
            "allow_legacy_shell",
            "profiles",
        }
        unknown_fields = sorted(set(data) - allowed_fields)
        if unknown_fields:
            raise VerificationConfigError(
                "verification configuration contains unknown fields: " + ", ".join(unknown_fields)
            )
        allow_legacy_shell = data.get("allow_legacy_shell", False)
        if not isinstance(allow_legacy_shell, bool):
            raise VerificationConfigError("verification allow_legacy_shell must be a boolean")
        raw_profiles = data.get("profiles", {})
        profiles: dict[str, VerificationProfileConfig] = {}
        if not isinstance(raw_profiles, dict) or any(
            not isinstance(payload, dict) for payload in raw_profiles.values()
        ):
            raise VerificationConfigError("verification profiles must be a table")
        for name, payload in raw_profiles.items():
            profiles[str(name)] = VerificationProfileConfig.from_dict(str(name), payload)
        enabled = data.get("enabled", True)
        fallback_to_builtin = data.get("fallback_to_builtin", True)
        if not isinstance(enabled, bool) or not isinstance(fallback_to_builtin, bool):
            raise VerificationConfigError(
                "verification enabled and fallback_to_builtin must be booleans"
            )
        default_profile = data.get("default_profile", "")
        if not isinstance(default_profile, str):
            raise VerificationConfigError("verification default_profile must be a string")
        return cls(
            enabled=enabled,
            default_profile=default_profile.strip(),
            fallback_to_builtin=fallback_to_builtin,
            allow_legacy_shell=allow_legacy_shell,
            profiles=profiles,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "default_profile": self.default_profile,
            "fallback_to_builtin": self.fallback_to_builtin,
            "allow_legacy_shell": self.allow_legacy_shell,
            "profiles": {
                name: profile.to_dict() for name, profile in sorted(self.profiles.items())
            },
        }


@dataclass
class AFSConfig:
    general: GeneralConfig = field(default_factory=GeneralConfig)
    plugins: PluginsConfig = field(default_factory=PluginsConfig)
    extensions: ExtensionsConfig = field(default_factory=ExtensionsConfig)
    profiles: ProfilesConfig = field(default_factory=ProfilesConfig)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    directories: list[DirectoryConfig] = field(default_factory=default_directory_configs)
    cognitive: CognitiveConfig = field(default_factory=CognitiveConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    services: ServicesConfig = field(default_factory=ServicesConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    memory_export: MemoryExportConfig = field(default_factory=MemoryExportConfig)
    memory_consolidation: MemoryConsolidationConfig = field(
        default_factory=MemoryConsolidationConfig
    )
    context_index: ContextIndexConfig = field(default_factory=ContextIndexConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    hivemind: HivemindConfig = field(default_factory=HivemindConfig)
    session_pack_cache: SessionPackCacheConfig = field(default_factory=SessionPackCacheConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    # Keep newly added fields at the end so existing positional constructors
    # retain their pre-0.3 meaning.
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    scratchpad: ScratchpadConfig = field(default_factory=ScratchpadConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AFSConfig:
        data = data or {}
        general = GeneralConfig.from_dict(data.get("general", {}))
        plugins = PluginsConfig.from_dict(data.get("plugins", {}))
        extensions = ExtensionsConfig.from_dict(data.get("extensions", {}))
        profiles_payload = data.get("profiles")
        if not isinstance(profiles_payload, dict):
            profiles_payload = data.get("profile", {})
        profiles = ProfilesConfig.from_dict(profiles_payload)
        hooks = HooksConfig.from_dict(data.get("hooks", {}))
        directories = _parse_directory_config(data)
        cognitive = CognitiveConfig.from_dict(data.get("cognitive", {}))
        agents = AgentsConfig.from_dict(data.get("agents", {}))
        orchestrator = OrchestratorConfig.from_dict(data.get("orchestrator", {}))
        services = ServicesConfig.from_dict(data.get("services", {}))
        history = HistoryConfig.from_dict(data.get("history", {}))
        memory_export = MemoryExportConfig.from_dict(data.get("memory_export", {}))
        memory_consolidation = MemoryConsolidationConfig.from_dict(
            data.get("memory_consolidation", {})
        )
        context_index = ContextIndexConfig.from_dict(data.get("context_index", {}))
        sensitivity = SensitivityConfig.from_dict(data.get("sensitivity", {}))
        hivemind = HivemindConfig.from_dict(data.get("hivemind", {}))
        session_pack_cache = SessionPackCacheConfig.from_dict(data.get("session_pack_cache", {}))
        verification = VerificationConfig.from_dict(data.get("verification", {}))
        scratchpad = ScratchpadConfig.from_dict(data.get("scratchpad", {}))
        return cls(
            general=general,
            plugins=plugins,
            extensions=extensions,
            profiles=profiles,
            hooks=hooks,
            directories=directories,
            cognitive=cognitive,
            agents=agents,
            orchestrator=orchestrator,
            services=services,
            history=history,
            memory_export=memory_export,
            memory_consolidation=memory_consolidation,
            context_index=context_index,
            sensitivity=sensitivity,
            hivemind=hivemind,
            session_pack_cache=session_pack_cache,
            verification=verification,
            scratchpad=scratchpad,
        )


@dataclass
class BundleManifest:
    name: str
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    skills_dir: str = "skills"
    knowledge_dir: str = "knowledge"
    tools_dir: str = "tools"
    agents_dir: str = "agents"
    mcp_tools_dir: str = "mcp_tools"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleManifest:
        profile_raw = data.get("profile", {})
        profile = (
            ProfileConfig.from_dict(profile_raw)
            if isinstance(profile_raw, dict)
            else ProfileConfig()
        )
        return cls(
            name=str(data.get("name", "")).strip(),
            version=str(data.get("version", "0.1.0")).strip(),
            description=str(data.get("description", "")).strip(),
            author=str(data.get("author", "")).strip(),
            profile=profile,
            skills_dir=str(data.get("skills_dir", "skills")).strip(),
            knowledge_dir=str(data.get("knowledge_dir", "knowledge")).strip(),
            tools_dir=str(data.get("tools_dir", "tools")).strip(),
            agents_dir=str(data.get("agents_dir", "agents")).strip(),
            mcp_tools_dir=str(data.get("mcp_tools_dir", "mcp_tools")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "profile": self.profile.to_dict(),
            "skills_dir": self.skills_dir,
            "knowledge_dir": self.knowledge_dir,
            "tools_dir": self.tools_dir,
            "agents_dir": self.agents_dir,
            "mcp_tools_dir": self.mcp_tools_dir,
        }


def _parse_directory_config(data: dict[str, Any]) -> list[DirectoryConfig]:
    raw = data.get("directories")
    if raw is None:
        raw = data.get("afs_directories")
    if raw is None:
        return default_directory_configs()
    if not isinstance(raw, list):
        return default_directory_configs()
    return [DirectoryConfig.from_dict(item) for item in raw if isinstance(item, dict)]
