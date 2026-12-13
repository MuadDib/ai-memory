"""ADR-0023: note quality sweep (judge -> report -> apply)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_memory.core.models import Episode, Note
from ai_memory.core.sweep import (
    apply_sweep,
    judge_notes,
    parse_verdicts,
    render_batch,
    write_summary,
)
from ai_memory.llm.interface import CompletionResult


def test_parse_verdicts_drops_bad_entries() -> None:
    text = '```json\n[{"i": 0, "v": "keep"}, {"i": 1, "v": "WORLD"}, {"i": 2, "v": "junk"}, {"i": 9, "v": "keep"}, "x"]\n```'
    assert parse_verdicts(text, 3) == {0: "keep", 1: "world"}
    assert parse_verdicts("not json", 3) == {}
    assert parse_verdicts('{"i": 0}', 3) == {}


def test_sweep_system_names_the_user() -> None:
    from ai_memory.core.sweep import build_sweep_system

    named = build_sweep_system("Ada Lovelace")
    assert "the user (Ada Lovelace; a fact that names Ada is about the user):" in named
    assert "the user: " in build_sweep_system("") and "{name_clause}" not in build_sweep_system("")


def test_render_batch_groups_facts_under_session_titles() -> None:
    batch = [
        {"episode_id": "e1", "title": "Lamp trouble", "text": "A"},
        {"episode_id": "e1", "title": "Lamp trouble", "text": "B"},
        {"episode_id": "e2", "title": "", "text": "C"},
    ]
    assert render_batch(batch) == (
        "## Session: Lamp trouble\n0. A\n1. B\n\n## Session: (untitled)\n2. C"
    )


@pytest.fixture()
def store(tmp_path: Path):
    pytest.importorskip("sqlite_vec")
    from ai_memory.storage.sqlite_store import SqliteStore

    s = SqliteStore(tmp_path / "memory.db", embedding_dim=4)
    s.initialise()
    for ep_id, title in (("e1", "Lamp trouble"), ("e2", "Private")):
        s.insert_episode(Episode(
            id=ep_id, title="llm", summary="", source="cowork",
            started_at="2026-12-01T00:00:00Z", session_title=title,
        ))
    s.exclude_session("e2", "project:priv", "2026-12-01T00:00:00Z")
    notes = [
        ("n1", "Sam uses a NAS with RAID 5.", ["e1"], False),
        ("n2", "The XL-200 desk lamp costs 99 pounds.", ["e1"], False),
        ("n3", "Something from a private session.", ["e2"], False),
        ("n4", "Sam's name is Sam.", ["e1"], True),
    ]
    for nid, text, src, promoted in notes:
        s.insert_note(Note(
            id=nid, text=text, valid_from="2026-12-01T00:00:00Z",
            ingested_at="2026-12-01T00:00:00Z", source_episode_ids=src,
            embedding_model="t", promoted_to_profile=promoted,
        ), [0.0, 0.0, 0.0, 1.0])
    yield s
    s.close()


def _llm(reply: str) -> MagicMock:
    llm = MagicMock()
    llm.complete.return_value = CompletionResult(
        text=reply, input_tokens=100, output_tokens=10, model_id="m",
    )
    return llm


def test_judge_writes_report_and_changes_nothing(store, tmp_path: Path) -> None:
    # Batch is sorted by (episode, id): n1 -> 0, n2 -> 1.
    llm = _llm('[{"i": 0, "v": "keep"}, {"i": 1, "v": "world"}]')
    out = tmp_path / "sweeps" / "r.jsonl"

    report = judge_notes(store=store, llm=llm, out_path=out)

    rows = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert {k: r["verdict"] for k, r in rows.items()} == {"n1": "keep", "n2": "world", "n3": "excluded"}
    assert rows["n1"]["title"] == "Lamp trouble"
    assert report.skipped_profile == 1 and report.judged == 2 and report.llm_calls == 1
    sent = llm.complete.call_args.kwargs["messages"][0]["content"]
    assert "## Session: Lamp trouble" in sent and "Private" not in sent
    assert all(store.get_note(n).valid_to is None for n in ("n1", "n2", "n3"))

    write_summary(report, out.with_suffix(".md"))
    assert "| world | 1 |" in out.with_suffix(".md").read_text(encoding="utf-8")


def test_rejudge_only_reads_the_reported_verdicts(store, tmp_path: Path) -> None:
    from ai_memory.core.sweep import report_ids

    first = tmp_path / "first.jsonl"
    judge_notes(store=store, llm=_llm('[{"i": 0, "v": "keep"}, {"i": 1, "v": "world"}]'), out_path=first)
    assert report_ids(first, {"world"}) == {"n2"}

    llm = _llm('[{"i": 0, "v": "keep"}]')
    second = tmp_path / "second.jsonl"
    report = judge_notes(store=store, llm=llm, out_path=second, only_ids=report_ids(first, {"world"}))

    rows = [json.loads(line) for line in second.read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["verdict"]) for r in rows] == [("n2", "keep")]
    assert report.judged == 1


def test_sweep_rubric_keeps_the_users_own_projects() -> None:
    from ai_memory.core.sweep import build_sweep_system

    system = build_sweep_system("")
    assert "NOT world: anything about the user's own projects" in system
    assert "employer, role and location are never world" in system
    assert "{projects_clause}" not in system and "builds these projects" not in system
    named = build_sweep_system("", ("ai-memory", "home-lab"))
    assert "The user builds these projects themselves: ai-memory, home-lab." in named


def test_failed_batch_is_marked_unjudged(store, tmp_path: Path) -> None:
    llm = MagicMock()
    llm.complete.side_effect = RuntimeError("boom")
    report = judge_notes(store=store, llm=llm, out_path=tmp_path / "r.jsonl")
    assert report.counts["unjudged"] == 2 and report.llm_calls == 0


def test_apply_retires_only_chosen_verdicts(store, tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    judge_notes(store=store, llm=_llm('[{"i": 0, "v": "keep"}, {"i": 1, "v": "world"}]'), out_path=out)

    n = apply_sweep(store=store, report_path=out, retire={"world"}, when="2026-12-13T00:00:00Z")

    assert n == 1
    assert store.get_note("n2").valid_to == "2026-12-13T00:00:00Z"
    assert store.get_note("n1").valid_to is None and store.get_note("n3").valid_to is None
    # Applying again is a no-op.
    assert apply_sweep(store=store, report_path=out, retire={"world"}, when="x") == 0
