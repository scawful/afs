"""The short session brief surfaces what is waiting for the named agent."""

from __future__ import annotations

import json
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import afs.cli.core as cli_core_module
from afs.agent_registry import AGENT_NAME_ENV
from afs.cli.core import session_bootstrap_command
from afs.handoff import HandoffStore
from afs.manager import AFSManager
from afs.messages import MessageBus
from afs.schema import AFSConfig, GeneralConfig
from afs.session_bootstrap import (
    build_session_bootstrap,
    render_session_bootstrap,
    resolve_bootstrap_agent_name,
)
from afs.session_brief import NO_AGENT_HINT, NOTE_CHARS


def _setup(tmp_path: Path) -> tuple[AFSManager, Path]:
    context = tmp_path / "context"
    manager = AFSManager(config=AFSConfig(general=GeneralConfig(context_root=context)))
    manager.ensure(path=tmp_path, context_root=context)
    return manager, context


def test_brief_lists_messages_handoffs_inbox_board_and_lease(tmp_path: Path) -> None:
    manager, context = _setup(tmp_path)
    scratchpad = context / "scratchpad"
    lock = tmp_path / "heavy.lock"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (scratchpad / "inbox.md").write_text(
        "Current goal: Ship 1.0\n"
        "FORMAT: YYYY-MM-DD HH:MMZ from -> to: ask (path)\n"
        f"{today} 01:00Z codex -> cursor: Add the CI flag (handoffs/ci.md)\n"
        f"DONE {today} 01:05Z codex -> cursor: Old ask\n"
        f"2026-01-01 01:00Z codex -> cursor: Ancient ask\n"
        f"{today} 01:10Z codex -> claude: Not for cursor\n",
        encoding="utf-8",
    )
    (scratchpad / "agent_board.md").write_text(
        "# Agent board\n"
        f"Heavy lock: truth is {lock}/owner\n\n"
        "## Codex — 2026-10-20 01:20Z\nResult: x\nRan: y\nNext: z\n"
        "Holds: kydrog_boss.asm, ROM $3AA800-$3AAFFF\nHandoff: h.md\n\n"
        "## Cursor — 2026-10-20 01:00Z\nResult: a\nRan: b\nNext: c\nHolds: none\nHandoff: h2.md\n",
        encoding="utf-8",
    )
    bus = MessageBus(context, scope_id="common", include_legacy=True)
    ask = bus.send("codex", "request", {"text": "please review #300"}, to="cursor")
    bus.send("codex", "request", {"text": "for claude"}, to="claude")
    HandoffStore(context, scope_id="common", config=manager.config).create_revision(
        title="Take over CI", agent_name="codex", next_steps=["run ci"], target_agent="cursor"
    )

    result = build_session_bootstrap(manager, context, short=True, agent_name="cursor")
    pending = result["pending"]

    assert pending["agent"] == "cursor"
    assert [item["id"] for item in pending["messages"]["items"]] == [ask.id]
    assert pending["handoffs"]["items"][0]["title"] == "Take over CI"
    assert pending["inbox"]["goal"] == "Ship 1.0"
    assert pending["inbox"]["open_for_agent"] == 1
    assert "Add the CI flag" in pending["inbox"]["lines"][0]
    assert [hold["owner"] for hold in pending["board"]["holds"]] == ["Codex"]
    assert pending["board"]["own_section"]["owner"] == "Cursor"
    assert pending["leases"] == [f"{lock}: free"]
    assert len(json.dumps(result)) < 8000

    rendered = render_session_bootstrap(result)
    assert "Goal: Ship 1.0" in rendered
    assert "request codex -> cursor: please review #300" in rendered
    assert "Take over CI" in rendered


def test_brief_without_agent_skips_personal_sections(tmp_path: Path) -> None:
    manager, context = _setup(tmp_path)
    MessageBus(context, scope_id="common", include_legacy=True).send(
        "codex", "request", {"text": "hi"}, to="cursor"
    )
    result = build_session_bootstrap(manager, context, short=True)
    assert result["pending"] == {"agent": "", "hint": NO_AGENT_HINT}
    assert "--agent-name" in render_session_bootstrap(result)


def _run_short_bootstrap_cli(
    manager: AFSManager, context: Path, monkeypatch, capsys, agent_name: str | None
) -> dict:
    monkeypatch.setattr(cli_core_module, "load_manager", lambda _config_path=None: manager)
    exit_code = session_bootstrap_command(
        Namespace(
            config=None,
            path=None,
            context_root=context,
            context_dir=None,
            task_limit=5,
            message_limit=5,
            agent_name=agent_name,
            short=True,
            native_skills=True,
            no_write_artifacts=True,
            json=True,
        )
    )
    assert exit_code == 0
    return json.loads(capsys.readouterr().out)


def test_cli_agent_name_defaults_to_env_and_role_sees_session_mail(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    manager, context = _setup(tmp_path)
    bus = MessageBus(context, scope_id="common", include_legacy=True)
    mail = bus.send("codex", "request", {"text": "for the reviewer role"}, to="reviewer-1a2b3c4d")
    bus.send("codex", "request", {"text": "someone else"}, to="cursor")
    monkeypatch.setenv(AGENT_NAME_ENV, "reviewer")

    payload = _run_short_bootstrap_cli(manager, context, monkeypatch, capsys, agent_name=None)

    assert payload["pending"]["agent"] == "reviewer"
    assert [item["id"] for item in payload["pending"]["messages"]["items"]] == [mail.id]
    assert "hint" not in payload["pending"]


def test_cli_agent_name_flag_wins_over_env(tmp_path: Path, monkeypatch, capsys) -> None:
    manager, context = _setup(tmp_path)
    monkeypatch.setenv(AGENT_NAME_ENV, "reviewer")

    payload = _run_short_bootstrap_cli(manager, context, monkeypatch, capsys, agent_name="cursor")

    assert payload["pending"]["agent"] == "cursor"


def test_resolve_bootstrap_agent_name_order(monkeypatch) -> None:
    monkeypatch.delenv(AGENT_NAME_ENV, raising=False)
    assert resolve_bootstrap_agent_name(None) == "cli"
    monkeypatch.setenv(AGENT_NAME_ENV, "  ")
    assert resolve_bootstrap_agent_name("") == "cli"
    monkeypatch.setenv(AGENT_NAME_ENV, "reviewer")
    assert resolve_bootstrap_agent_name(None) == "reviewer"
    assert resolve_bootstrap_agent_name(" cursor ") == "cursor"


def test_brief_marks_truncated_notes_with_remaining_chars(tmp_path: Path) -> None:
    manager, context = _setup(tmp_path)
    scratchpad = context / "scratchpad"
    lines = [f"- item {index}: " + "x" * 60 for index in range(40)]
    deferred = scratchpad / "deferred.md"
    deferred.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (scratchpad / "state.md").write_text("short state\n", encoding="utf-8")

    result = build_session_bootstrap(manager, context, short=True)
    notes = {Path(note["path"]).name: note for note in result["notes"]}

    assert notes["state.md"]["truncated"] is False
    assert notes["state.md"]["text"] == "short state\n"
    note = notes["deferred.md"]
    assert note["truncated"] is True
    shown, marker = note["text"].rsplit("\n", 1)
    assert marker == f"[truncated: {note['more_chars']} more chars, see {deferred}]"
    assert len(shown) <= NOTE_CHARS
    assert shown.endswith("x")  # cut on a line break, not mid-item
    assert len(shown) + note["more_chars"] == len(deferred.read_text(encoding="utf-8"))
    assert marker in render_session_bootstrap(result)
    assert f"modified {note['modified_at']}" in render_session_bootstrap(result)


def test_brief_contributors_are_bounded_ordered_and_fail_open(tmp_path: Path) -> None:
    from afs.session_brief import (
        MAX_CONTRIBUTED_SECTION_LINES,
        BriefContributorContext,
        BriefSection,
        register_brief_contributor,
        registered_brief_contributors,
        unregister_brief_contributor,
    )

    class _StatusContributor:
        name = "work_status"

        def contribute(self, context: BriefContributorContext) -> BriefSection:
            return BriefSection(
                name=self.name,
                title="Work Status",
                lines=(f"Agent {context.agent_name} on {context.scope_id}",),
                data={"open_items": 2},
            )

    def _noisy_contributor(_context: BriefContributorContext) -> dict:
        return {
            "title": "Noisy Feed",
            "lines": [f"line-{idx} " + "a" * 300 for idx in range(MAX_CONTRIBUTED_SECTION_LINES + 5)],
        }

    def _broken_contributor(_context: BriefContributorContext) -> dict:
        raise RuntimeError("backend offline")

    register_brief_contributor("noisy", _noisy_contributor, priority=20)
    register_brief_contributor("work_status", _StatusContributor(), priority=10)
    register_brief_contributor("broken", _broken_contributor, priority=15)
    assert registered_brief_contributors() == ("work_status", "broken", "noisy")

    manager, context = _setup(tmp_path)
    result = build_session_bootstrap(manager, context, short=True, agent_name="reviewer")

    sections = result["contributed_sections"]
    assert [s["name"] for s in sections] == ["work_status", "noisy"]
    assert sections[0]["lines"] == ["Agent reviewer on common"]
    assert sections[0]["data"] == {"open_items": 2}
    assert sections[1]["truncated"] is True
    assert len(sections[1]["lines"]) <= MAX_CONTRIBUTED_SECTION_LINES
    assert result["contributor_errors"] == ["broken: backend offline"]

    rendered = render_session_bootstrap(result)
    assert "Work Status:" in rendered
    assert "Agent reviewer on common" in rendered

    assert unregister_brief_contributor("broken") is True
    assert "broken" not in registered_brief_contributors()


def test_expired_requests_are_counted_without_replaying_their_text(tmp_path: Path) -> None:
    manager, context = _setup(tmp_path)
    bus = MessageBus(context, scope_id="common")
    msg = bus.send("peer", "request", {"text": "obsolete instruction"}, to="codex")
    bus._store().update_fields(msg.id, expires_at="2001-01-01T00:00:00Z")
    brief = build_session_bootstrap(manager, context, short=True, agent_name="codex")
    assert brief["pending"]["messages"]["total"] == 0
    assert brief["pending"]["messages"]["expired_actions"] == 1
    assert "obsolete instruction" not in json.dumps(brief)
    assert "--mailbox expired" in render_session_bootstrap(brief)
