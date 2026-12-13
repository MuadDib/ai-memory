"""ADR-0022: import exclusions, profile allowlist, usage ledgers, quota alert."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_memory.config import Config, DreamConfig, ImportConfig, ProfileConfig, load_config
from ai_memory.core import dreaming
from ai_memory.core.dreaming import DreamRequest, _phase5_promote, _promotion_verdict_version, _promotion_system
from ai_memory.core.ingest import remember
from ai_memory.core.models import Note, Profile
from ai_memory.core.service import (
    MemoryService,
    UsageRecordingLlm,
    render_profile_markdown,
    split_profile,
)
from ai_memory.cowork_importer import import_cowork_sessions, project_matches
from ai_memory.ids import new_id
from ai_memory.llm.interface import CompletionResult
from ai_memory.storage.raw_files import RawTranscriptStore
from ai_memory.storage.sqlite_store import SqliteStore
from ai_memory.timestamps import now_iso

pytest.importorskip("sqlite_vec")


class _Embedder:
    model_id = "fake:embed"
    dimensions = 4

    def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _Llm:
    def __init__(self, response: str = "A summary.") -> None:
        self.model_id = "fake:llm"
        self.response = response
        self.calls = 0
        self.systems: list[str] = []

    def complete(self, system, messages, max_tokens=4096):
        self.calls += 1
        self.systems.append(system)
        return CompletionResult(text=self.response, input_tokens=7, output_tokens=3, model_id="fake:llm")


@pytest.fixture()
def store(tmp_path: Path):
    s = SqliteStore(tmp_path / "memory.db", embedding_dim=4)
    s.initialise()
    yield s
    s.close()


@pytest.fixture()
def raw(tmp_path: Path):
    return RawTranscriptStore(tmp_path / "raw")


# --- config -----------------------------------------------------------------


def test_yaml_lists_become_tuples(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "import:\n  exclude_projects: [D--private, 'C--secret*']\n  opt_out_marker: '#off'\n"
        "profile:\n  keys: [name, location]\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path)
    assert cfg.importer == ImportConfig(exclude_projects=("D--private", "C--secret*"), opt_out_marker="#off")
    assert cfg.profile.keys == ("name", "location")


def test_defaults() -> None:
    cfg = Config()
    assert cfg.importer.exclude_projects == ()
    assert cfg.importer.opt_out_marker == "#nomem"
    assert "name" in cfg.profile.keys and "spiritual_views" not in cfg.profile.keys


# --- importer -----------------------------------------------------------------


def _line(uid: str, role: str, text: str) -> dict:
    return {
        "type": role, "uuid": uid, "timestamp": "2026-12-04T10:00:00Z",
        "message": {"role": role, "content": [{"type": "text", "text": text}]},
    }


def _write(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x) + "\n")


def _svc(store, raw, **importer):
    return SimpleNamespace(store=store, raw=raw, config=SimpleNamespace(importer=ImportConfig(**importer)))


def test_project_matches_is_case_insensitive_glob() -> None:
    assert project_matches("D--Private", ["d--private"])
    assert project_matches("C--scratch-2026-11-28", ["c--scratch-*"])
    assert not project_matches("D--private-old", ["d--private"])


def test_excluded_project_is_not_imported(store, raw, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "D--private" / "s1.jsonl", [_line("u1", "user", "a private chat")])
    _write(root / "C--work" / "s2.jsonl", [_line("u1", "user", "a work chat")])

    result = import_cowork_sessions(service=_svc(store, raw, exclude_projects=("d--private",)), root=root)

    assert result.sessions_skipped_excluded == 1 and result.sessions_imported_new == 1
    assert store.get_episode("s1") is None and store.get_episode("s2") is not None
    assert store.get_session_exclusion("s1") == "project:D--private"


def test_project_taken_off_the_list_is_imported_again(store, raw, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "D--private" / "s1.jsonl", [_line("u1", "user", "hello")])
    import_cowork_sessions(service=_svc(store, raw, exclude_projects=("d--private",)), root=root)

    result = import_cowork_sessions(service=_svc(store, raw), root=root)

    assert result.sessions_imported_new == 1
    assert store.get_session_exclusion("s1") is None


def test_marker_excludes_session_permanently(store, raw, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    path = root / "C--chat" / "s1.jsonl"
    _write(path, [_line("u1", "user", "first message")])
    import_cowork_sessions(service=_svc(store, raw), root=root)
    _write(path, [_line("a1", "assistant", "reply"), _line("u2", "user", "this is personal #NoMem please")])

    result = import_cowork_sessions(service=_svc(store, raw), root=root)

    assert result.sessions_skipped_excluded == 1 and result.turns_inserted == 0
    assert store.get_session_exclusion("s1") == "marker"
    assert len(list(store.get_turns_for_episode("s1"))) == 1  # the new batch was not imported
    _write(path, [_line("u3", "user", "more")])
    assert import_cowork_sessions(service=_svc(store, raw), root=root).turns_inserted == 0


def test_marker_from_assistant_does_not_exclude(store, raw, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "C--chat" / "s1.jsonl", [
        _line("u1", "user", "how do I keep a chat out of memory?"),
        _line("a1", "assistant", "type #nomem in the chat"),
    ])
    result = import_cowork_sessions(service=_svc(store, raw), root=root)
    assert result.turns_inserted == 2 and store.get_session_exclusion("s1") is None


def test_marker_wins_over_project_reason(store) -> None:
    store.exclude_session("s", "project:X", now_iso())
    store.exclude_session("s", "marker", now_iso())
    store.exclude_session("s", "project:Y", now_iso())
    assert store.get_session_exclusion("s") == "marker"


def test_empty_marker_disables_opt_out(store, raw, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "C--chat" / "s1.jsonl", [_line("u1", "user", "#nomem")])
    result = import_cowork_sessions(service=_svc(store, raw, opt_out_marker=""), root=root)
    assert result.turns_inserted == 1


# --- dream ----------------------------------------------------------------------


def test_dream_closes_excluded_episode_without_llm(store, raw) -> None:
    result = remember(store=store, raw=raw, text="something private", source="x")
    store.exclude_session(result.episode_id, "project:D--private", now_iso())
    llm = _Llm()

    report = dreaming.dream(
        store=store, raw=raw, embedder=_Embedder(), llm=llm, quality_llm=None,
        config=DreamConfig(max_request_tokens=100000, long_episode_turns=0),
        request=DreamRequest(trigger="manual"),
    )

    assert llm.calls == 0 and report.notes_added == 0
    assert store.get_episode(result.episode_id).consolidated_at is not None
    assert "excluded (project:D--private)" in report.journal


# --- profile allowlist ----------------------------------------------------------


def _cluster(store, texts):
    now = now_iso()
    for text, ep in zip(texts, ["epA", "epB", "epA"]):
        store.insert_note(
            Note(id=new_id(), text=text, tags=["preference"], entities=[], source_episode_ids=[ep],
                 valid_from=now, ingested_at=now, embedding_model="fake:embed"),
            [0.1, 0.2, 0.3, 0.4],
        )


def test_phase5_declines_key_outside_allowlist(store) -> None:
    _cluster(store, ["Sam is stoic", "Sam has a stoic outlook", "Sam follows stoicism"])
    llm = _Llm('{"key": "spiritual_views", "value": "stoic", "rationale": "x"}')
    journal: list[str] = []

    promoted, _ = _phase5_promote(
        store=store, llm=llm, config=DreamConfig(), now=now_iso(), journal=journal,
        profile_keys=("name", "location"),
    )

    assert promoted == 0 and store.list_profile() == []
    assert "ALLOWED KEYS" in llm.systems[0] and "name, location" in llm.systems[0]
    assert any("not in the profile allowlist" in line for line in journal)
    assert not any(n.promoted_to_profile for n in store.list_valid_notes())


def test_phase5_promotes_allowlisted_key(store) -> None:
    _cluster(store, ["Sam lives in Lisbon", "Sam's home is Lisbon", "Sam is based in Lisbon"])
    llm = _Llm('{"key": "Location", "value": "Lisbon", "rationale": "x"}')

    promoted, _ = _phase5_promote(
        store=store, llm=llm, config=DreamConfig(), now=now_iso(), journal=[],
        profile_keys=("name", "location"),
    )

    assert promoted == 1
    assert {p.key: p.value for p in store.list_profile()} == {"location": "Lisbon"}


def test_allowlist_changes_the_verdict_version() -> None:
    assert _promotion_system(()) != _promotion_system(("name",))
    assert _promotion_verdict_version("m") != _promotion_verdict_version("m", _promotion_system(("name",)))


def _p(key: str, value: str) -> Profile:
    return Profile(key=key, value=value, updated_at="2026-12-04T00:00:00Z", source="test")


def test_split_profile() -> None:
    rows = [_p("name", "Sam"), _p("spiritual_views", "stoic")]
    shown, held = split_profile(rows, ("name",))
    assert [r.key for r in shown] == ["name"] and [r.key for r in held] == ["spiritual_views"]
    assert split_profile(rows, ()) == (rows, [])


def test_profile_md_lists_held_back_rows_separately() -> None:
    md = render_profile_markdown([_p("name", "Sam")], held_back=[_p("lifestyle", "x")])
    head, tail = md.split("## Held back")
    assert "**name**" in head and "lifestyle" not in head and "**lifestyle**" in tail


# --- usage ledgers --------------------------------------------------------------


def test_usage_recording_llm_records_and_passes_through(store) -> None:
    inner = _Llm("ok")
    wrapped = UsageRecordingLlm(inner, store, "dream:test")
    assert wrapped.complete("sys", [{"role": "user", "content": "hi"}]).text == "ok"
    assert wrapped.model_id == "fake:llm" and wrapped.response == "ok"  # attribute pass-through
    row = store.conn.execute("SELECT source, model, input_tokens, output_tokens FROM llm_usage").fetchone()
    assert tuple(row) == ("dream:test", "fake:llm", 7, 3)


def test_usage_recording_survives_a_failed_write() -> None:
    broken = SimpleNamespace(record_llm_usage=lambda *a: (_ for _ in ()).throw(RuntimeError("db gone")))
    assert UsageRecordingLlm(_Llm("ok"), broken, "s").complete("sys", []).text == "ok"


def _service(tmp_path: Path, store, raw, rows=()) -> MemoryService:
    for r in rows:
        store.upsert_profile(r)
    return MemoryService(
        config=Config(home=tmp_path, profile=ProfileConfig(keys=("name",))),
        store=store, raw=raw, embedder=_Embedder(), llm=_Llm(),
    )


def test_service_dream_records_llm_usage(tmp_path: Path, store, raw) -> None:
    svc = _service(tmp_path, store, raw)
    remember(store=store, raw=raw, text="Sam lives in Leeds", source="x")
    svc.dream(trigger="manual")
    (n,) = store.conn.execute("SELECT COUNT(*) FROM llm_usage WHERE source = 'dream:manual'").fetchone()
    assert n >= 1


async def test_mcp_calls_are_recorded_and_profile_is_filtered(tmp_path: Path, store, raw) -> None:
    from fastmcp import Client

    from ai_memory.transport.mcp_server import build_app

    svc = _service(tmp_path, store, raw, rows=[_p("name", "Sam"), _p("lifestyle", "private")])
    app = build_app(svc)
    assert "**name**" in app.instructions and "lifestyle" not in app.instructions

    async with Client(app) as client:
        tools = {t.name: t for t in await client.list_tools()}
        assert "ctx" not in tools["memory_recall"].inputSchema.get("properties", {})
        await client.call_tool("memory_recall", {"query": "where does Sam live"})
        await client.call_tool("memory_remember", {"text": "hello", "source": "test"})
        resource = await client.read_resource("memory://profile")
        assert "lifestyle" not in resource[0].text

    rows = store.conn.execute("SELECT tool, ok, hits, client FROM tool_calls ORDER BY rowid").fetchall()
    assert [(r["tool"], r["ok"]) for r in rows] == [("memory_recall", 1), ("memory_remember", 1)]
    assert rows[0]["hits"] == 0 and rows[1]["hits"] is None
    assert rows[0]["client"]  # the in-memory client reports a name


def test_usage_command(tmp_path: Path, store) -> None:
    from click.testing import CliRunner

    from ai_memory.cli import main

    store.record_tool_call(now_iso(), "memory_recall", True, 120, 5, "claude-code")
    store.record_tool_call(now_iso(), "memory_recall", False, 30, None, None)
    store.record_llm_usage(now_iso(), "dream:idle", "gpt-4o-mini", 1000, 200)
    store.exclude_session("s1", "marker", now_iso())

    out = CliRunner().invoke(main, ["--home", str(tmp_path), "usage"]).output

    assert "MCP tool calls per week" in out
    week_line = next(line for line in out.splitlines() if "-W" in line)
    assert week_line.split()[1:4] == ["2", "1", "0"]
    assert "1000" in out and "gpt-4o-mini" in out and "marker" in out


# --- quota alert ----------------------------------------------------------------


def test_quota_toast_throttle() -> None:
    from ai_memory.daemon import DaemonRunState, _quota_toast_due

    state = DaemonRunState()
    assert _quota_toast_due(state, 1_000_000)
    state.last_quota_toast_at = 1_000_000
    assert not _quota_toast_due(state, 1_000_000 + 6 * 3600)
    assert _quota_toast_due(state, 1_000_000 + 12 * 3600)


def test_quota_error_toasts_once(tmp_path: Path, monkeypatch) -> None:
    from ai_memory import daemon, notify
    from ai_memory.llm.interface import LlmQuotaError

    shown: list[str] = []
    monkeypatch.setattr(notify, "toast", lambda title, body: shown.append(title) or True)
    svc = SimpleNamespace(dream=lambda trigger: (_ for _ in ()).throw(LlmQuotaError("out of credit")))
    state = daemon.DaemonRunState()
    log = tmp_path / "daemon.jsonl"

    daemon._run_pass(svc, state, "idle", log)
    daemon._run_pass(svc, state, "idle", log)

    assert len(shown) == 1
    events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
    assert events.count("quota_exhausted") == 2 and events.count("quota_toast") == 1


def test_toast_is_a_noop_off_windows(monkeypatch) -> None:
    import importlib

    from ai_memory import notify

    real = importlib.reload(notify).toast  # conftest stubs it out; get the real one
    monkeypatch.setattr(notify.sys, "platform", "linux")
    assert real("t", "b") is False
