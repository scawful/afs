from __future__ import annotations

import sys
from pathlib import Path

import pytest

from afs.grounding_hooks import GroundingHookResult, run_grounding_hooks
from afs.schema import AFSConfig, HooksConfig, ProfileConfig, ProfilesConfig


def _work_config() -> AFSConfig:
    return AFSConfig(
        profiles=ProfilesConfig(
            active_profile="work",
            auto_apply=True,
            profiles={
                "work": ProfileConfig(policies=["deny_keywords:classified,internal-only"]),
            },
        )
    )


def test_deny_keywords_policy_blocks_agent_dispatch() -> None:
    with pytest.raises(PermissionError):
        run_grounding_hooks(
            event="before_agent_dispatch",
            payload={"summary": "Review classified launch issue"},
            config=_work_config(),
        )


def test_deny_keywords_policy_allows_unrelated_dispatch() -> None:
    result = run_grounding_hooks(
        event="before_agent_dispatch",
        payload={"summary": "Review Antigravity/Gemini MCP integration"},
        config=_work_config(),
    )
    assert isinstance(result, GroundingHookResult)
    assert result.additional_context == ()


def test_grounding_hook_parses_structured_json_additional_context(tmp_path: Path) -> None:
    script = tmp_path / "hook.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "print(json.dumps({'additionalContext': f'note for {payload[\"topic\"]}'}))\n",
        encoding="utf-8",
    )
    nested_script = tmp_path / "hook_nested.py"
    nested_script.write_text(
        "import json\n"
        "print(json.dumps({'hookSpecificOutput': {'additionalContext': 'nested ctx'}}))\n",
        encoding="utf-8",
    )
    config = AFSConfig(
        hooks=HooksConfig(
            session_start=[
                f"{sys.executable} {script}",
                f"{sys.executable} {nested_script}",
            ]
        )
    )

    result = run_grounding_hooks(
        event="session_start",
        payload={"topic": "startup"},
        config=config,
    )

    assert result.additional_context == ("note for startup", "nested ctx")
    assert result.combined_additional_context == "note for startup\n\nnested ctx"
    assert len(result.outputs) == 2


def test_grounding_hook_preserves_exit_code_semantics_and_timeout(tmp_path: Path) -> None:
    slow_script = tmp_path / "slow.py"
    slow_script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    fail_script = tmp_path / "fail.py"
    fail_script.write_text(
        "import json, sys\n"
        "print(json.dumps({'reason': 'policy rejected'}))\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )

    # Pre-hook timeout blocks with PermissionError.
    pre_timeout_cfg = AFSConfig(
        hooks=HooksConfig(
            before_agent_dispatch=[f"{sys.executable} {slow_script}"],
            timeout_seconds=0.1,
        )
    )
    with pytest.raises(PermissionError, match="timed out"):
        run_grounding_hooks(
            event="before_agent_dispatch",
            payload={"summary": "slow"},
            config=pre_timeout_cfg,
        )

    # Post-hook timeout logs warning and does not raise.
    post_timeout_cfg = AFSConfig(
        hooks=HooksConfig(verification_recorded=[f"{sys.executable} {slow_script}"])
    )
    post_res = run_grounding_hooks(
        event="verification_recorded",
        payload={"status": "pass"},
        config=post_timeout_cfg,
        timeout=0.1,
    )
    assert post_res.event == "verification_recorded"

    # Nonzero exit on pre-hook blocks and surfaces JSON reason fallback.
    block_cfg = AFSConfig(
        hooks=HooksConfig(before_context_read=[f"{sys.executable} {fail_script}"])
    )
    with pytest.raises(PermissionError, match="policy rejected"):
        run_grounding_hooks(
            event="before_context_read",
            payload={"path": "secret.md"},
            config=block_cfg,
        )

    # Verification recorded post-hook executes cleanly and returns structured context.
    verify_script = tmp_path / "verify_hook.py"
    verify_script.write_text(
        "import json, os\n"
        "print(json.dumps({'additionalContext': os.environ['AFS_HOOK_EVENT']}))\n",
        encoding="utf-8",
    )
    verify_cfg = AFSConfig(
        hooks=HooksConfig(verification_recorded=[f"{sys.executable} {verify_script}"])
    )
    verify_res = run_grounding_hooks(
        event="verification_recorded",
        payload={"check": "pytest"},
        config=verify_cfg,
    )
    assert verify_res.additional_context == ("verification_recorded",)
