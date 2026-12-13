"""
Episode titles and keyword index backfill (ADR-0023).

The importers keep both current from now on: each run picks up the app's
session title and indexes new user turns. This one-off pass covers what was
imported before that, and doubles as a rebuild of the (derived) index.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ai_memory.cowork_importer import _iter_session_files, latest_session_title

logger = logging.getLogger(__name__)


@dataclass
class ReindexResult:
    episodes_indexed: int
    episodes_excluded: int
    user_turns_indexed: int
    titles_found: int
    titles_changed: int


def reindex_episodes(*, service, sessions_root: Path | None) -> ReindexResult:
    """Set app titles from the Claude Code transcripts under `sessions_root`
    (if given), then rebuild every episode's keyword index from the raw store.

    Excluded sessions (ADR-0022) are dropped from the index, not rebuilt.
    """
    titles: dict[str, str] = {}
    if sessions_root is not None and sessions_root.exists():
        for path in _iter_session_files(sessions_root):
            title = latest_session_title(path)
            if title:
                titles[path.stem] = title

    store = service.store
    excluded = store.list_excluded_session_ids()
    indexed = skipped = turns_indexed = changed = 0
    for ep in store.episodes_since(""):
        if ep.id in excluded:
            store.reset_episode_text_index(ep.id, keep_title=False)
            skipped += 1
            continue
        if ep.id in titles and store.set_episode_session_title(ep.id, titles[ep.id]):
            changed += 1
        store.reset_episode_text_index(ep.id)
        for turn in store.get_turns_for_episode(ep.id):
            if turn.role != "user":
                continue
            try:
                payload = service.raw.read_turn(turn.raw_file, turn.byte_offset, turn.byte_length)
            except (OSError, ValueError) as exc:
                logger.warning("Episode %s turn %s unreadable: %s", ep.id, turn.id, exc)
                continue
            store.index_turn_text(turn.id, payload.get("text", ""))
            turns_indexed += 1
        indexed += 1

    return ReindexResult(
        episodes_indexed=indexed,
        episodes_excluded=skipped,
        user_turns_indexed=turns_indexed,
        titles_found=len(titles),
        titles_changed=changed,
    )
