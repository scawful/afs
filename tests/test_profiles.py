from __future__ import annotations

from pathlib import Path

from afs.agent_defaults import DEFAULT_AGENT_TAG
from afs.manager import AFSManager
from afs.models import MountType
from afs.profiles import apply_profile_mounts, resolve_active_profile
from afs.schema import (
    AFSConfig,
    AgentConfig,
    AgentsConfig,
    DirectoryConfig,
    ExtensionsConfig,
    GeneralConfig,
    ProfileConfig,
    ProfilesConfig,
    default_directory_configs,
)
from afs.skills import discover_skills_with_diagnostics, resolve_skill_roots


def test_resolve_profile_with_extension(tmp_path: Path) -> None:
    ext_root = tmp_path / "extensions"
    extension_dir = ext_root / "workspace_adapter_test"
    extension_dir.mkdir(parents=True)

    work_knowledge = extension_dir / "knowledge"
    work_skills = extension_dir / "skills"
    work_registry = extension_dir / "registry"
    work_knowledge.mkdir()
    work_skills.mkdir()
    work_registry.mkdir()

    (extension_dir / "extension.toml").write_text(
        "name = \"workspace_adapter_test\"\n"
        "knowledge_mounts = [\"knowledge\"]\n"
        "skill_roots = [\"skills\"]\n"
        "model_registries = [\"registry\"]\n"
        "policies = [\"deny_keywords:restricted\"]\n",
        encoding="utf-8",
    )

    context_root = tmp_path / "context"
    general = GeneralConfig(
        context_root=context_root,
    )
    profiles = ProfilesConfig(
        active_profile="work",
        auto_apply=True,
        profiles={
            "work": ProfileConfig(
                enabled_extensions=["workspace_adapter_test"],
            )
        },
    )
    config = AFSConfig(
        general=general,
        profiles=profiles,
        extensions=ExtensionsConfig(
            enabled_extensions=["workspace_adapter_test"],
            extension_dirs=[ext_root],
        ),
    )

    resolved = resolve_active_profile(config)
    assert resolved.name == "work"
    assert "deny_keywords:restricted" in resolved.policies
    assert work_knowledge.resolve() in resolved.knowledge_mounts
    assert work_skills.resolve() in resolved.skill_roots
    assert work_registry.resolve() in resolved.model_registries


def test_bad_environment_skill_root_remains_diagnosable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    healthy_root = tmp_path / "healthy"
    healthy = healthy_root / "healthy" / "SKILL.md"
    healthy.parent.mkdir(parents=True)
    healthy.write_text("---\nname: healthy\n---\n", encoding="utf-8")
    broken_root = Path("~afs-env-user-that-cannot-exist-48ba775")
    afs_root = tmp_path / "empty-afs"
    (afs_root / "skills").mkdir(parents=True)

    monkeypatch.setenv("AFS_SKILL_ROOTS", str(broken_root))
    config = AFSConfig(
        profiles=ProfilesConfig(
            active_profile="default",
            profiles={
                "default": ProfileConfig(skill_roots=[healthy_root]),
            },
        )
    )

    profile = resolve_active_profile(config)
    roots = resolve_skill_roots(
        list(profile.skill_roots),
        afs_root=afs_root,
    )
    result = discover_skills_with_diagnostics(roots, profile=profile.name)

    assert "healthy" in {skill.name for skill in result.skills}
    assert result.diagnostic_count == 1
    assert result.diagnostics[0].code == "root_unreadable"
    assert result.diagnostics[0].root == broken_root


def test_manager_applies_profile_mounts(tmp_path: Path) -> None:
    memory_src = tmp_path / "memory-src"
    knowledge_src = tmp_path / "knowledge-src"
    skill_src = tmp_path / "skills-src"
    registry_src = tmp_path / "registry-src"
    memory_src.mkdir()
    knowledge_src.mkdir()
    skill_src.mkdir()
    registry_src.mkdir()

    context_root = tmp_path / "context"
    general = GeneralConfig(
        context_root=context_root,
    )

    profiles = ProfilesConfig(
        active_profile="work",
        auto_apply=True,
        profiles={
            "work": ProfileConfig(
                memory_mounts=[memory_src],
                knowledge_mounts=[knowledge_src],
                skill_roots=[skill_src],
                model_registries=[registry_src],
            )
        },
    )

    manager = AFSManager(config=AFSConfig(general=general, profiles=profiles))

    project = tmp_path / "project"
    project.mkdir()
    context = manager.ensure(path=project, context_root=context_root, profile="work")

    memory_mounts = context.get_mounts(MountType.MEMORY)
    knowledge_mounts = context.get_mounts(MountType.KNOWLEDGE)
    tool_mounts = context.get_mounts(MountType.TOOLS)
    global_mounts = context.get_mounts(MountType.GLOBAL)

    assert any(m.name.startswith("profile-memory-work") for m in memory_mounts)
    assert any(m.name.startswith("profile-knowledge-work") for m in knowledge_mounts)
    assert any(m.name.startswith("profile-skill-work") for m in tool_mounts)
    assert any(m.name.startswith("profile-registry-work") for m in global_mounts)


def test_resolve_profile_does_not_auto_load_when_auto_discover_disabled(tmp_path: Path) -> None:
    ext_root = tmp_path / "extensions"
    extension_dir = ext_root / "workspace_adapter_test"
    extension_dir.mkdir(parents=True)
    (extension_dir / "knowledge").mkdir()
    (extension_dir / "extension.toml").write_text(
        'name = "workspace_adapter_test"\n'
        'knowledge_mounts = ["knowledge"]\n',
        encoding="utf-8",
    )

    config = AFSConfig(
        general=GeneralConfig(context_root=tmp_path / "context"),
        extensions=ExtensionsConfig(extension_dirs=[ext_root], auto_discover=False),
    )

    resolved = resolve_active_profile(config)

    assert resolved.enabled_extensions == []
    assert resolved.knowledge_mounts == []


def test_resolve_profile_auto_discovers_extensions_and_includes_mcp_server_and_hooks(
    tmp_path: Path,
) -> None:
    from afs.profiles import merge_extension_hooks
    from afs.schema import HooksConfig

    ext_root = tmp_path / "extensions"
    extension_dir = ext_root / "auto_adapter"
    extension_dir.mkdir(parents=True)
    (extension_dir / "knowledge").mkdir()
    (extension_dir / "extension.toml").write_text(
        'name = "auto_adapter"\n'
        'knowledge_mounts = ["knowledge"]\n'
        'cli_modules = ["auto_adapter.cli"]\n'
        'mcp_tools_module = "auto_adapter.tools"\n'
        'mcp_server_module = "auto_adapter.server"\n'
        "[hooks]\n"
        'verification_recorded = ["ext-verify-hook"]\n',
        encoding="utf-8",
    )

    config = AFSConfig(
        general=GeneralConfig(context_root=tmp_path / "context"),
        extensions=ExtensionsConfig(extension_dirs=[ext_root], auto_discover=True),
        hooks=HooksConfig.from_dict({"verification_recorded": ["cfg-verify-hook"]}),
    )

    resolved = resolve_active_profile(config)

    assert resolved.enabled_extensions == ["auto_adapter"]
    assert (extension_dir / "knowledge").resolve() in resolved.knowledge_mounts
    assert "auto_adapter.cli" in resolved.cli_modules
    assert "auto_adapter.tools" in resolved.mcp_tools
    assert "auto_adapter.server" in resolved.mcp_tools
    assert resolved.mcp_server_modules == ["auto_adapter.server"]
    assert merge_extension_hooks(config, resolved, "verification_recorded") == [
        "cfg-verify-hook",
        "ext-verify-hook",
    ]


def test_profile_merges_mcp_tools_through_inheritance() -> None:
    profiles = ProfilesConfig(
        active_profile="child",
        profiles={
            "base": ProfileConfig(
                mcp_tools=["base.tools"],
                cli_modules=["base.cli"],
                agent_configs=[AgentConfig(name="base-agent", module="base.mod")],
            ),
            "child": ProfileConfig(
                inherits=["base"],
                mcp_tools=["child.tools"],
                cli_modules=["child.cli"],
                agent_configs=[AgentConfig(name="child-agent", module="child.mod")],
            ),
        },
    )
    config = AFSConfig(profiles=profiles, agents=AgentsConfig(default_set=False))
    resolved = resolve_active_profile(config)

    assert "base.tools" in resolved.mcp_tools
    assert "child.tools" in resolved.mcp_tools
    assert "base.cli" in resolved.cli_modules
    assert "child.cli" in resolved.cli_modules
    assert len(resolved.agent_configs) == 2
    agent_names = {a.name for a in resolved.agent_configs}
    assert "base-agent" in agent_names
    assert "child-agent" in agent_names


def test_profile_agent_configs_child_wins() -> None:
    profiles = ProfilesConfig(
        active_profile="child",
        profiles={
            "base": ProfileConfig(
                agent_configs=[AgentConfig(name="shared", module="base.mod", role="observer")],
            ),
            "child": ProfileConfig(
                inherits=["base"],
                agent_configs=[AgentConfig(name="shared", module="child.mod", role="worker")],
            ),
        },
    )
    config = AFSConfig(profiles=profiles, agents=AgentsConfig(default_set=False))
    resolved = resolve_active_profile(config)

    assert len(resolved.agent_configs) == 1
    assert resolved.agent_configs[0].module == "child.mod"
    assert resolved.agent_configs[0].role == "worker"


def test_resolved_profile_new_fields_default_empty() -> None:
    config = AFSConfig()
    resolved = resolve_active_profile(config)
    assert resolved.mcp_tools == []
    assert resolved.cli_modules == []
    # Profiles without their own agent_configs receive only the shipped
    # default supervised set, each carrying the default tag.
    assert resolved.agent_configs
    assert all(DEFAULT_AGENT_TAG in agent.tags for agent in resolved.agent_configs)


def test_profile_mount_guard_uses_resolved_mount_directory_names(tmp_path: Path) -> None:
    custom_dirs = [
        DirectoryConfig(
            name="docs" if directory.role == MountType.KNOWLEDGE else directory.name,
            policy=directory.policy,
            description=directory.description,
            role=directory.role,
        )
        for directory in default_directory_configs()
    ]

    source = tmp_path / "context" / "docs" / "nested-source"
    source.mkdir(parents=True)

    config = AFSConfig(
        general=GeneralConfig(context_root=tmp_path / "context"),
        directories=custom_dirs,
        profiles=ProfilesConfig(
            active_profile="work",
            profiles={
                "work": ProfileConfig(knowledge_mounts=[source]),
            },
        ),
    )
    manager = AFSManager(config=config)
    project = tmp_path / "project"
    project.mkdir()
    context_path = manager.ensure(path=project, context_root=tmp_path / "context").path

    profile = resolve_active_profile(config, profile_name="work")
    result = apply_profile_mounts(manager, context_path, profile)

    assert result.mounted["knowledge"] == 0
    assert str(source.resolve()) in result.skipped_missing


def test_work_lite_profile_never_auto_discovers_extensions(tmp_path: Path) -> None:
    from afs.profiles import WORK_LITE_PROFILE_NAME, build_work_lite_profile

    ext_root = tmp_path / "extensions"
    extension_dir = ext_root / "ambient_adapter"
    extension_dir.mkdir(parents=True)
    (extension_dir / "extension.toml").write_text(
        'name = "ambient_adapter"\ncli_modules = ["ambient_adapter.cli"]\n',
        encoding="utf-8",
    )
    config = AFSConfig(
        general=GeneralConfig(context_root=tmp_path / "context"),
        extensions=ExtensionsConfig(extension_dirs=[ext_root], auto_discover=True),
    )
    config.profiles.profiles[WORK_LITE_PROFILE_NAME] = build_work_lite_profile()

    assert resolve_active_profile(config).enabled_extensions == ["ambient_adapter"]
    resolved = resolve_active_profile(config, profile_name=WORK_LITE_PROFILE_NAME)
    assert resolved.name == WORK_LITE_PROFILE_NAME
    assert resolved.enabled_extensions == []
    assert "ambient_adapter.cli" not in resolved.cli_modules
