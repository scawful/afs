from __future__ import annotations

from pathlib import Path

from afs.cli import build_parser


def _command_choices(parser) -> set[str]:
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if choices:
            return set(choices.keys())
    return set()


def test_core_parser_excludes_legacy_model_command_groups(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\n"
        "auto_discover = false\n\n"
        "[plugins]\n"
        "auto_discover = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("AFS_EXTENSION_DIRS", raising=False)
    monkeypatch.delenv("AFS_ENABLED_EXTENSIONS", raising=False)

    parser = build_parser()
    commands = _command_choices(parser)

    assert "context" in commands
    assert "session" in commands
    assert "mcp" in commands
    assert "profile" in commands
    assert "skills" in commands
    assert "health" in commands
    assert "claude" in commands
    assert "events" in commands

    assert "gateway" not in commands
    assert "vastai" not in commands
    assert "benchmark" not in commands
    assert "comparison" not in commands


def test_extension_cli_modules_can_restore_commands(
    monkeypatch,
    tmp_path: Path,
) -> None:
    extension_root = tmp_path / "extensions" / "legacy_scope"
    package_root = extension_root / "legacy_scope"
    package_root.mkdir(parents=True)

    (extension_root / "extension.toml").write_text(
        "name = \"legacy_scope\"\n"
        "cli_modules = [\"legacy_scope.cli\"]\n",
        encoding="utf-8",
    )
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('legacy-demo', help='legacy demo command')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )

    config_path = tmp_path / "afs.toml"
    config_path.write_text("[extensions]\nauto_discover = false\n", encoding="utf-8")

    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AFS_EXTENSION_DIRS", str(tmp_path / "extensions"))
    monkeypatch.setenv("AFS_ENABLED_EXTENSIONS", "legacy_scope")

    parser = build_parser()
    commands = _command_choices(parser)

    assert "legacy-demo" in commands


def test_profile_cli_modules_can_register_commands(
    monkeypatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "profile_cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('profile-demo', help='profile demo command')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\n"
        "auto_discover = false\n\n"
        "[profiles]\n"
        "active_profile = \"work\"\n\n"
        "[profiles.work]\n"
        "cli_modules = [\"profile_cli\"]\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("AFS_EXTENSION_DIRS", raising=False)
    monkeypatch.delenv("AFS_ENABLED_EXTENSIONS", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    parser = build_parser()
    commands = _command_choices(parser)

    assert "profile-demo" in commands


def test_plugin_failure_does_not_block_extension_cli_registration(
    monkeypatch,
    tmp_path: Path,
    caplog,
) -> None:
    import afs.plugins as plugins

    (tmp_path / "profile_cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('isolated-demo')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_cli.py").write_text(
        "def register_parsers(_subparsers):\n"
        "    raise RuntimeError('extension failed')\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\n"
        "auto_discover = false\n\n"
        "[plugins]\n"
        "auto_discover = false\n\n"
        "[profiles]\n"
        'active_profile = "work"\n\n'
        "[profiles.work]\n"
        'cli_modules = ["bad_cli", "profile_cli"]\n',
        encoding="utf-8",
    )

    def fail_plugins(**_kwargs):
        raise RuntimeError("plugin failed")

    monkeypatch.setattr(plugins, "load_enabled_plugins", fail_plugins)
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.syspath_prepend(str(tmp_path))

    parser = build_parser()

    assert "isolated-demo" in _command_choices(parser)
    assert "Plugin CLI registration failed (RuntimeError)" in caplog.text
    assert "Extension CLI module 'bad_cli' failed to register (RuntimeError)" in caplog.text
    assert "Traceback" not in caplog.text


def test_build_parser_uses_explicit_config_argument_for_profile_modules(
    monkeypatch,
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.mkdir()
    (tmp_path / "profile_cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('argv-profile-demo', help='argv profile demo command')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\n"
        "auto_discover = false\n\n"
        "[profiles]\n"
        "active_profile = \"work\"\n\n"
        "[profiles.work]\n"
        "cli_modules = [\"profile_cli\"]\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(external)
    monkeypatch.delenv("AFS_CONFIG_PATH", raising=False)
    monkeypatch.delenv("AFS_EXTENSION_DIRS", raising=False)
    monkeypatch.delenv("AFS_ENABLED_EXTENSIONS", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    parser = build_parser(["profile-demo", "--config", str(config_path)])
    commands = _command_choices(parser)

    assert "argv-profile-demo" in commands


def test_build_parser_uses_nearest_repo_config_for_profile_modules(
    monkeypatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    nested = repo_root / "subdir" / "more"
    nested.mkdir(parents=True)
    (repo_root / "profile_cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('nearest-profile-demo', help='nearest profile demo command')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )
    (repo_root / "afs.toml").write_text(
        "[extensions]\n"
        "auto_discover = false\n\n"
        "[profiles]\n"
        "active_profile = \"work\"\n\n"
        "[profiles.work]\n"
        "cli_modules = [\"profile_cli\"]\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(nested)
    monkeypatch.delenv("AFS_CONFIG_PATH", raising=False)
    monkeypatch.delenv("AFS_EXTENSION_DIRS", raising=False)
    monkeypatch.delenv("AFS_ENABLED_EXTENSIONS", raising=False)
    monkeypatch.syspath_prepend(str(repo_root))

    parser = build_parser()
    commands = _command_choices(parser)

    assert "nearest-profile-demo" in commands


def test_services_subcommands_accept_config_flag(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "afs.toml"
    config_path.write_text("[extensions]\nauto_discover = false\n", encoding="utf-8")
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))

    parser = build_parser()
    args = parser.parse_args(
        [
            "services",
            "render",
            "--config",
            str(config_path),
            "context-warm",
        ]
    )

    assert args.command == "services"
    assert args.services_command == "render"
    assert str(args.config) == str(config_path)


def test_companion_repo_cli_module_uses_src_layout(
    monkeypatch,
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "lab"
    repo = workspace_root / "afs_example"
    package = repo / "src" / "afs_example"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "cli.py").write_text(
        "def register_parsers(subparsers):\n"
        "    parser = subparsers.add_parser('google-demo', help='google demo command')\n"
        "    parser.set_defaults(func=lambda _args: 0)\n",
        encoding="utf-8",
    )
    (repo / "extension.toml").write_text(
        "name = \"afs_example\"\n"
        "cli_modules = [\"afs_example.cli\"]\n",
        encoding="utf-8",
    )

    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        "[extensions]\n"
        "auto_discover = false\n"
        f"extension_repo_roots = [\"{workspace_root}\"]\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AFS_ENABLED_EXTENSIONS", "afs_example")
    monkeypatch.delenv("AFS_EXTENSION_DIRS", raising=False)
    monkeypatch.delenv("AFS_EXTENSION_REPO_ROOTS", raising=False)
    monkeypatch.delenv("AFS_EXTENSION_REPO_PREFIXES", raising=False)
    monkeypatch.delenv("AFS_EXTENSION_MANIFEST_FILENAMES", raising=False)

    parser = build_parser()
    commands = _command_choices(parser)

    assert "google-demo" in commands


def test_extension_cli_module_accepts_register_cli_and_persists_lazy_imports(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    from afs.cli import main as cli_main

    ext_root = tmp_path / "extensions" / "lazy_ext"
    pkg = ext_root / "src" / "lazy_ext"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "lazy_helper.py").write_text("VALUE = 'lazy-ok'\n", encoding="utf-8")
    (pkg / "cli.py").write_text(
        "def _run(_args):\n"
        "    import lazy_ext.lazy_helper as helper\n"
        "    print(helper.VALUE)\n"
        "    return 0\n\n"
        "def register_cli(subparsers):\n"
        "    parser = subparsers.add_parser('lazy-hello', help='lazy hello')\n"
        "    parser.set_defaults(func=_run)\n",
        encoding="utf-8",
    )
    (ext_root / "extension.toml").write_text(
        'name = "lazy_ext"\ncli_modules = ["lazy_ext.cli"]\n',
        encoding="utf-8",
    )

    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        f'[extensions]\nauto_discover = true\nextension_dirs = ["{(tmp_path / "extensions").as_posix()}"]\n'
        '[plugins]\nauto_discover = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AFS_NO_CLI_HISTORY", "1")

    assert cli_main(["lazy-hello"]) == 0
    assert capsys.readouterr().out.strip() == "lazy-ok"


def test_example_hello_world_extension_registers_cli_via_register_cli(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    from afs.cli import main as cli_main

    example_dir = Path(__file__).resolve().parents[1] / "examples" / "extension_hello_world"
    config_path = tmp_path / "afs.toml"
    config_path.write_text(
        f'[extensions]\nauto_discover = true\nextension_dirs = ["{example_dir.as_posix()}"]\n'
        '[plugins]\nauto_discover = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("AFS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AFS_NO_CLI_HISTORY", "1")

    assert cli_main(["hello-extension"]) == 0
    assert "hello" in capsys.readouterr().out.lower()
