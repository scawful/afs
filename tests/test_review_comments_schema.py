from __future__ import annotations

import json
from pathlib import Path

import pytest

from afs.cli import main as cli_main
from afs.protocols import list_protocol_schema_names
from afs.response_schemas import get_response_schema, validate_structured_response


def test_review_comments_schema_is_packaged_and_showable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "v1/review/comments" in list_protocol_schema_names()
    schema = get_response_schema("v1/review/comments")
    assert schema["$id"] == "afs://schemas/v1/review/comments"

    rc = cli_main(["schema", "show", "v1/review/comments"])
    assert rc == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["$id"] == "afs://schemas/v1/review/comments"


def test_review_comments_schema_validates_line_anchored_payload(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = {
        "schema_version": "1.0",
        "patch_hash": "sha256:9f86d081884c7d659a2feaa0c55ad015",
        "repo": "scawful/afs",
        "base_sha": "bbcbdb3209ee",
        "source": "agent-bridge",
        "summary": "Two focused review comments on work-lite init.",
        "comments": [
            {
                "id": "c-1",
                "anchor": {
                    "file": "src/afs/cli/core.py",
                    "line": 142,
                    "end_line": 146,
                    "side": "new",
                    "offset": 18,
                    "excerpt": "scaffold_v2(context_root)",
                },
                "text": "Keep non-empty non-v2 root fail-closed without mutating disk.",
                "severity": "medium",
                "resolved": False,
                "author": "reviewer",
                "created_at": "2026-12-17T23:55:00Z",
            }
        ],
    }
    assert validate_structured_response("v1/review/comments", payload).valid

    review_file = tmp_path / "review.json"
    review_file.write_text(json.dumps(payload), encoding="utf-8")
    rc = cli_main(
        ["schema", "validate", "--schema", "v1/review/comments", "--file", str(review_file)]
    )
    assert rc == 0
    assert "valid:" in capsys.readouterr().out


def test_review_comments_schema_rejects_malformed_or_unknown_fields() -> None:
    missing_file = {
        "schema_version": "1.0",
        "patch_hash": "rev1",
        "comments": [{"id": "c-1", "anchor": {"line": 10}, "text": "Missing file"}],
    }
    assert not validate_structured_response("v1/review/comments", missing_file).valid

    bad_line = {
        "schema_version": "1.0",
        "patch_hash": "rev1",
        "comments": [
            {
                "id": "c-1",
                "anchor": {"file": "a.py", "line": 0},
                "text": "Line must be >= 1",
            }
        ],
    }
    assert not validate_structured_response("v1/review/comments", bad_line).valid

    unknown_top = {
        "schema_version": "1.0",
        "patch_hash": "rev1",
        "comments": [],
        "extra": True,
    }
    assert not validate_structured_response("v1/review/comments", unknown_top).valid
