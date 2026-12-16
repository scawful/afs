"""Exercise the phrasing a collaborator might use without knowing the API."""

import subprocess
from pathlib import Path

import pytest

from afs.schema import AFSConfig
from afs.search_intent import additional_terms
from afs.source_pack import build_packet


@pytest.mark.parametrize("query", [
    "When two people edit the same note can we lose a change?",
    "If a second writer changed the note since I read it, what happens when I try to save my edit?",
    "Will saving overwrite someone else's changes?",
    "How is a stale write rejected?",
    "Can two agents save a document at the same time?",
])
def test_concurrent_writes_surface_the_comparison_and_the_outcome(
    tmp_path: Path, query: str,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "lib"
    source.mkdir()
    (source / "alerts.py").write_text(
        "def send_note():\n    # read note edits since the second save\n    return 42\n",
        encoding="utf-8",
    )
    (source / "publish.py").write_text(
        "def write(data, if_match):\n    actual = digest(data)\n"
        "    if if_match != actual:\n        raise Conflict()\n    return publish(data)\n",
        encoding="utf-8",
    )
    (source / "vocabulary.py").write_text(
        f"# {query}\nsearch = {additional_terms(query)!r}\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(tmp_path), "add", "lib"], check=True)
    packet = build_packet(tmp_path, query, AFSConfig(), roots=["lib"], budget=730)
    assert packet["routing"]["search_hint"]
    assert packet["entries"][0]["path"] != "lib/vocabulary.py"
    assert packet["routing"]["external_requests"] is False
    assert "if if_match != actual:\n        raise Conflict()" in packet["packet"]
    assert len(packet["packet"]) <= 730
    explicit = build_packet(tmp_path, query, AFSConfig(), roots=["lib/alerts.py"], focus=["send_note"])
    assert "search_hint" not in explicit["routing"]
    assert "publish.py" not in explicit["packet"]


@pytest.mark.parametrize("query", [
    "When did the other writer finish a novel?",
    "Where do I save a project?",
    "How do agents get notified of directed doorbell messages?",
    "How do I read a file from another project?",
    "Can we schedule two calendar events at the same time?",
    "Where does the app save the second attachment?",
])
def test_no_expansion_for_other_intents(query: str) -> None:
    assert additional_terms(query) == ""
