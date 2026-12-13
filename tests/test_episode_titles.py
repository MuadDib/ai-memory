"""ADR-0023: app session titles and the episode keyword index."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ai_memory.config import RecallConfig
from ai_memory.core.models import Episode
from ai_memory.core.recall import RecallRequest, recall
from ai_memory.cowork_importer import (
    import_cowork_sessions,
    latest_session_title,
    session_title_from_line,
)


def _turn(uuid: str, kind: str, text: str) -> dict:
    return {
        "type": kind, "uuid": uuid, "timestamp": "2026-12-01T10:00:00Z",
        "message": {"content": [{"type": "text", "text": text}]},
    }


def _title(text: str, session: str = "s1") -> dict:
    return {"type": "custom-title", "customTitle": text, "sessionId": session}


def _write(path: Path, lines: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return path


def _append(path: Path, lines: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x) + "\n")


@pytest.fixture()
def service(tmp_path: Path):
    pytest.importorskip("sqlite_vec")
    from ai_memory.storage.raw_files import RawTranscriptStore
    from ai_memory.storage.sqlite_store import SqliteStore

    store = SqliteStore(tmp_path / "memory.db", embedding_dim=4)
    store.initialise()
    yield SimpleNamespace(store=store, raw=RawTranscriptStore(tmp_path / "raw"))
    store.close()


# --- Pure helpers -------------------------------------------------------------


def test_title_line_parsing() -> None:
    assert session_title_from_line(_title("  Desk lamp setup ")) == "Desk lamp setup"
    assert session_title_from_line(_title("   ")) is None
    assert session_title_from_line({"type": "ai-title", "aiTitle": "x"}) is None
    assert session_title_from_line(_turn("u1", "user", "hi")) is None


def test_latest_session_title_takes_the_last_rename(tmp_path: Path) -> None:
    path = _write(tmp_path / "p" / "s1.jsonl", [
        _title("First name"), _turn("u1", "user", "hi"), _title("Renamed"),
    ])
    assert latest_session_title(path) == "Renamed"
    assert latest_session_title(_write(tmp_path / "p" / "s2.jsonl", [_turn("u1", "user", "hi")])) is None


# --- Importer -----------------------------------------------------------------


def test_import_stores_the_app_title(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [
        _turn("u1", "user", "can you check my zigbee bridge"),
        _title("Auto name"),
        _turn("a1", "assistant", "sure"),
        _title("Home automation protocol options"),
    ])

    import_cowork_sessions(service=service, root=root)

    ep = service.store.get_episode("s1")
    assert ep.session_title == "Home automation protocol options"
    assert ep.title == "can you check my zigbee bridge"  # derived title untouched


def test_rename_without_new_turns_updates_the_title(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    path = _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "hello"), _title("Old")])
    import_cowork_sessions(service=service, root=root)

    _append(path, [_title("New name")])
    result = import_cowork_sessions(service=service, root=root)

    assert result.turns_inserted == 0
    assert service.store.get_episode("s1").session_title == "New name"


def test_rename_between_new_turns_is_picked_up(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    path = _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "hello")])
    import_cowork_sessions(service=service, root=root)

    _append(path, [_title("Mid-session rename"), _turn("u2", "user", "more")])
    import_cowork_sessions(service=service, root=root)

    assert service.store.get_episode("s1").session_title == "Mid-session rename"


def test_dream_update_does_not_clobber_the_app_title(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "hello"), _title("Mine")])
    import_cowork_sessions(service=service, root=root)

    ep = service.store.get_episode("s1")
    ep.title, ep.session_title = "LLM Generated Title", "stale in-memory copy"
    service.store.update_episode(ep)

    stored = service.store.get_episode("s1")
    assert stored.title == "LLM Generated Title" and stored.session_title == "Mine"


def _chatgpt_zip(path: Path, title: str) -> Path:
    import zipfile

    def msg(mid: str, role: str, text: str) -> dict:
        return {"id": mid, "author": {"role": role}, "create_time": 1764000000,
                "content": {"content_type": "text", "parts": [text]}}

    convo = {
        "id": "c1", "title": title, "current_node": "n2",
        "mapping": {
            "n1": {"message": msg("m1", "user", "best route to oslo"), "parent": None},
            "n2": {"message": msg("m2", "assistant", "take the regional train"), "parent": "n1"},
        },
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("conversations-000.json", json.dumps([convo]))
    return path


def test_chatgpt_import_sets_title_and_reimport_backfills_it(service, tmp_path: Path) -> None:
    from ai_memory.chatgpt_importer import import_chatgpt_zip

    import_chatgpt_zip(service=service, zip_path=_chatgpt_zip(tmp_path / "a.zip", "Train to Oslo"))
    assert service.store.get_episode("c1").session_title == "Train to Oslo"
    assert [e.id for e, _ in service.store.search_episodes_bm25("oslo", 5)] == ["c1"]

    # Episode imported before ADR-0023 (title lost to the dream's own title):
    service.store.conn.execute("UPDATE episodes SET session_title = NULL, consolidated_at = 'x'")
    service.store.conn.commit()
    result = import_chatgpt_zip(service=service, zip_path=_chatgpt_zip(tmp_path / "b.zip", "Renamed trip"))

    ep = service.store.get_episode("c1")
    assert result.conversations_skipped_unchanged == 1
    assert ep.session_title == "Renamed trip" and ep.consolidated_at == "x"  # no re-dream


# --- Keyword index ------------------------------------------------------------


def test_only_user_turns_and_titles_are_searchable(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [
        _turn("u1", "user", "my desk lamp keeps dropping off"),
        _turn("a1", "assistant", "try re-pairing it through the zigbee coordinator"),
        _title("Lamp trouble"),
    ])
    import_cowork_sessions(service=service, root=root)

    def ids(query: str) -> list[str]:
        return [ep.id for ep, _ in service.store.search_episodes_bm25(query, 5)]

    assert ids("desk lamp") == ["s1"]
    assert ids("lamp") == ["s1"]                # title
    assert ids("coordinator") == []             # assistant-only word
    assert ids("the and of") == []              # stopwords only


def test_excluded_sessions_never_match(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "private dinner plans")])
    import_cowork_sessions(service=service, root=root)
    service.store.exclude_session("s1", "marker", "2026-12-01T10:00:00Z")

    assert service.store.search_episodes_bm25("dinner", 5) == []


def test_title_row_follows_dream_retitles(service, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "hello")])
    import_cowork_sessions(service=service, root=root)

    ep = service.store.get_episode("s1")
    ep.title = "Sourdough Starter Basics"
    service.store.update_episode(ep)

    assert [e.id for e, _ in service.store.search_episodes_bm25("sourdough", 5)] == ["s1"]


# --- Backfill -----------------------------------------------------------------


def test_reindex_backfills_titles_and_index(service, tmp_path: Path) -> None:
    from ai_memory.episode_index import reindex_episodes

    root = tmp_path / "projects"
    _write(root / "proj" / "s1.jsonl", [_turn("u1", "user", "launcher window flicker"), _title("T1")])
    _write(root / "proj" / "s2.jsonl", [_turn("u1", "user", "secret plans")])
    import_cowork_sessions(service=service, root=root)
    # Simulate a DB imported before ADR-0023: no app titles, empty index.
    conn = service.store.conn
    conn.execute("UPDATE episodes SET session_title = NULL")
    conn.execute("DELETE FROM episode_text_fts")
    conn.commit()
    service.store.exclude_session("s2", "marker", "2026-12-01T10:00:00Z")

    result = reindex_episodes(service=service, sessions_root=root)

    assert (result.episodes_indexed, result.episodes_excluded) == (1, 1)
    assert result.titles_changed == 1 and result.user_turns_indexed == 1
    assert service.store.get_episode("s1").session_title == "T1"
    assert [e.id for e, _ in service.store.search_episodes_bm25("flicker", 5)] == ["s1"]
    rows = conn.execute("SELECT COUNT(*) FROM episode_text_fts WHERE episode_id = 's2'").fetchone()
    assert rows[0] == 0
    # Re-running is idempotent.
    reindex_episodes(service=service, sessions_root=root)
    assert conn.execute("SELECT COUNT(*) FROM episode_text_fts").fetchone()[0] == 2


# --- find_sessions ------------------------------------------------------------


def _ep(id_: str, started_at: str, title: str = "") -> Episode:
    return Episode(
        id=id_, title="llm " + id_, summary=f"summary {id_}", source="cowork",
        started_at=started_at, session_title=title,
    )


def test_find_sessions_has_no_recency_decay_and_fuses_both_rankers() -> None:
    from ai_memory.core.recall import find_sessions

    old, new = _ep("old", "2025-01-01T00:00:00Z", "Lamp trouble"), _ep("new", "2026-12-12T00:00:00Z")
    store = MagicMock()
    store.search_episodes_bm25.return_value = [(old, -5.0), (new, -1.0)]
    store.search_episodes_vector.return_value = [(old, 0.6), (new, 0.7), (_ep("far", "2026-12-12T00:00:00Z"), 1.5)]
    embedder = MagicMock()
    embedder.embed.return_value = [[0.0]]

    hits = find_sessions(store=store, embedder=embedder, query="lamp", k=8)

    assert [h.id for h in hits] == ["old", "new"]       # 2-year-old first; 'far' past the floor
    assert hits[0].provenance["title"] == "Lamp trouble"
    assert hits[1].provenance["title"] == "llm new"     # falls back to the dream title
    assert all(h.item_type == "episode" for h in hits)


# --- Recall fusion ------------------------------------------------------------


def test_recall_fuses_keyword_only_episode_with_its_title() -> None:
    ep = Episode(
        id="ep1", title="LLM title", summary="Discussed lamp pairing.", source="cowork",
        started_at="2026-12-01T00:00:00Z", session_title="Lamp trouble",
    )
    store = MagicMock()
    store.search_notes_vector.return_value = []
    store.search_notes_bm25.return_value = []
    store.search_episodes_vector.return_value = []
    store.search_episodes_bm25.return_value = [(ep, -3.0)]
    embedder = MagicMock()
    embedder.embed.return_value = [[0.0]]

    hits = recall(
        store=store, raw=MagicMock(), embedder=embedder, config=RecallConfig(),
        request=RecallRequest(query="desk lamp", k=8), now="2026-12-13T00:00:00Z",
    )

    assert [h.id for h in hits] == ["ep1"]
    assert hits[0].provenance["title"] == "Lamp trouble"
    off = recall(
        store=store, raw=MagicMock(), embedder=embedder,
        config=RecallConfig(episode_bm25_candidates=0),
        request=RecallRequest(query="desk lamp", k=8), now="2026-12-13T00:00:00Z",
    )
    assert off == []
