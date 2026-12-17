"""Tests for Phase 2D: work-lite init profile and memory drift/hygiene doctor check."""

from __future__ import annotations

from pathlib import Path

from afs.cli import main
from afs.config import load_config_model
from afs.context_layout import LAYOUT_VERSION, detect_layout_version
from afs.diagnostics import (
    check_memory_drift,
    compute_section_sha256,
    run_all_checks,
)


def _write_min_config(config_path: Path, context_root: Path) -> None:
    config_path.write_text(
        f'[general]\ncontext_root = "{context_root}"\n',
        encoding="utf-8",
    )


def test_init_profile_work_lite_creates_v2_and_exports(tmp_path: Path, capsys) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_path = cfg_dir / "afs.toml"
    ctx_root = tmp_path / "work-context"
    ws_root = tmp_path / "workspace"
    ws_root.mkdir()

    code = main(
        [
            "init",
            "--profile",
            "work-lite",
            "--context-root",
            str(ctx_root),
            "--config",
            str(cfg_path),
            "--workspace-path",
            str(ws_root),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert detect_layout_version(ctx_root) == LAYOUT_VERSION
    assert cfg_path.is_file()

    loaded = load_config_model(config_path=cfg_path, merge_user=False)
    assert loaded.profiles.active_profile == "work-lite"
    assert loaded.profiles.auto_apply is False
    assert "work-lite" in loaded.profiles.profiles
    assert loaded.plugins.auto_discover is False
    assert loaded.plugins.enabled_plugins == []
    assert loaded.extensions.auto_discover is False
    assert loaded.extensions.enabled_extensions == []

    assert f"export AFS_CONFIG_HOME={cfg_dir}" in out
    assert f"export AFS_CONTEXT_ROOT={ctx_root}" in out
    assert f"export AFS_WORKSPACE_ROOT={ws_root}" in out
    assert "export AFS_ENABLE_TRAINING=0" in out
    assert "export AFS_ENABLE_EMBEDDINGS=0" in out

    # Unknown init profile fails closed with exit code 2.
    assert main(["init", "--profile", "nope", "--no-config"]) == 2
    assert "unknown init profile" in capsys.readouterr().err


def test_check_memory_drift_citations_state_size_and_broken_symlinks(
    tmp_path: Path,
) -> None:
    ctx = tmp_path / ".context"
    cfg = tmp_path / "afs.toml"
    _write_min_config(cfg, ctx)

    # Missing context stays read-only and returns ok.
    assert check_memory_drift(config_path=cfg).status == "ok"
    assert not ctx.exists()

    (ctx / "knowledge").mkdir(parents=True)
    (ctx / "memory").mkdir(parents=True)
    (ctx / "scratchpad").mkdir(parents=True)
    spec_text = "# Guide\n\n## Auth Rules\nUse scoped tokens.\n\n## Other\nIgnored.\n"
    (ctx / "knowledge" / "spec.md").write_text(spec_text, encoding="utf-8")

    auth_hash = compute_section_sha256(spec_text, heading="Auth Rules")
    assert auth_hash is not None
    full_hash = compute_section_sha256(spec_text)
    assert full_hash is not None

    # Matching inline comment and frontmatter citations pass cleanly.
    (ctx / "memory" / "good.md").write_text(
        f"---\nsource_ref: knowledge/spec.md\nsource_hash: sha256:{full_hash[:12]}\n---\n"
        f"<!-- source-hash: knowledge/spec.md#Auth Rules sha256:{auth_hash[:10]} -->\n"
        "All fresh.\n",
        encoding="utf-8",
    )
    (ctx / "scratchpad" / "state.md").write_text("short state\n", encoding="utf-8")
    clean = check_memory_drift(config_path=cfg)
    assert clean.status == "ok"

    # Introduce drift, missing target, missing heading, oversized state.md, broken symlink.
    (ctx / "memory" / "bad.md").write_text(
        "<!-- source-hash: knowledge/spec.md#auth-rules sha256:0000000000 -->\n"
        "<!-- source-hash: knowledge/spec.md#Missing sha256:abcdef01 -->\n"
        "<!-- source-hash: knowledge/gone.md sha256:abcdef01 -->\n",
        encoding="utf-8",
    )
    (ctx / "scratchpad" / "state.md").write_text("x" * 1500, encoding="utf-8")
    (ctx / "scratchpad" / "dangling.md").symlink_to(tmp_path / "does-not-exist.md")

    warn = check_memory_drift(config_path=cfg)
    assert warn.status == "warn"
    kinds = {item["kind"] for item in warn.details}
    assert kinds == {
        "hash_drift",
        "missing_heading",
        "missing_target",
        "state_md_oversized",
        "broken_symlink",
    }

    # Check is wired into run_all_checks().
    all_names = {r.name for r in run_all_checks(config_path=cfg)}
    assert "memory_drift" in all_names
