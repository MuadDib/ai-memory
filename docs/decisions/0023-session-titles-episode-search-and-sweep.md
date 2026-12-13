# ADR-0023: Session Titles, Episode Keyword Search and a Note Quality Sweep

**Status:** Accepted
**Date:** 2026-12-13
**Related:** ADR-0016 (recall ranking), ADR-0018 (pruning off; junk sweep follow-up),
ADR-0022 (exclusions)
**Implementation:** `Episode.session_title`, `episode_text_fts` (schema v8),
`cowork_importer` / `chatgpt_importer`, `ai_memory/episode_index.py`
(`ai-memory reindex-episodes`), `recall.find_sessions` (`memory_find_sessions`,
`ai-memory sessions`), `RecallConfig.episode_bm25_candidates`,
`ai_memory/core/sweep.py` (`ai-memory sweep`). Tests: `tests/test_episode_titles.py`,
`tests/test_sweep.py`.

## Context

Measured on a copy of the live corpus on 2026-12-13:

1. **The user's session titles were thrown away.** Claude Code writes a
   `custom-title` line each time a session is auto-named or renamed. The importer
   ignored those lines and titled the episode from the first user message, and
   every dream pass then replaced that with an LLM title made from the summary.
   ChatGPT conversation titles were overwritten the same way.
2. **Sessions couldn't be found.** Episodes are searchable only by their summary
   embedding, and in fused recall the notes take the top k. Queried with its own
   title, recall found 0 of 30 sessions. Queried with five distinctive words from
   the user's first message, it found 6 of 40.
3. **Most notes are junk.** A hand-judged sample put about a quarter of the notes
   from non-excluded sessions as worth keeping. The largest junk class is general
   knowledge (game trivia, prices, how things work), which no regex catches. Pruning
   by age is off (ADR-0018), so nothing removes it.

## Decision

1. **Store the app's title separately: `episodes.session_title`.** Only the
   importers write it; the dream keeps writing its own `title`. Claude Code: the
   last `custom-title` line wins. The import cursor stops at the last turn, so a
   rename appended after it is re-read on every run. ChatGPT: the conversation
   title, also refreshed when an unchanged export is re-imported (no re-dream).
2. **Keyword index over titles and the user's own turns (`episode_text_fts`).**
   Assistant turns are not indexed: they're where most of the junk comes from, and
   the user searches with their own words. The index is derived and rebuildable
   (`ai-memory reindex-episodes`). Excluded sessions are never indexed or matched.
3. **A session search separate from recall: `memory_find_sessions`.** It ranks
   episodes only, fusing the keyword index with the summary embedding, with no
   recency decay. Same probes as above:

   | Probe | Recall (top 8) | `find_sessions` (top 8) | Rank 1 |
   |---|---|---|---|
   | 30 sessions, query = own title | 0 (4 with the keyword ranker) | 30 | 28 |
   | 40 sessions, query = 5 words from the first user message | 6 | 37 | 34 |

   Both probes favour the keyword index by construction: they measure "I remember
   what I called it / what I said", which is the use case.
4. **The keyword index is also a fourth ranker in recall**
   (`episode_bm25_candidates = 20`). On the fact eval it changes nothing that
   matters: still 24/27, MRR@20 0.678 → 0.675, and no episode displaces a note in
   the top k.
5. **`ai-memory sweep`: judge, report, then apply.** One rubric (ordered checks:
   narration, world, transient, attribution, third_party, otherwise keep) judges
   every valid note. Notes whose every source session is excluded get `excluded`
   without an LLM call. The run writes a JSONL report and a markdown digest under
   `<home>/sweeps/` and changes nothing. `--apply <report>` retires (`valid_to`)
   the notes in the chosen verdicts (default: world, transient, narration). The
   report is the undo record. The user's name comes from the profile; without it
   the judge filed "Igor prefers X" under `third_party`.

   Calibration on 200 notes:

   | Judge | keep | world | narration | transient | third_party / attribution | unjudged |
   |---|---|---|---|---|---|---|
   | gpt-4o-mini, first rubric | 110 | 61 | 0 | 5 | 10 | 14 |
   | gpt-4o-mini, final rubric | 90 | 86 | 0 | 13 | 4 | 7 |
   | **gpt-4o, final rubric** | **55** | **113** | **19** | **10** | **3** | **0** |

   The sweep defaults to `llm.quality_model`. gpt-4o-mini never uses `narration`
   and keeps narration and trivia. A full run over ~7,900 notes costs about $2.

   **Gate before applying: re-run the fact eval on a copy with the retirements
   applied.** The first full run looked right on spot checks, but applying it
   dropped the eval from 24/27 to 18/27. The judge had filed the user's own
   project facts ("the tool fuses results with RRF k=60", "Company: X") under
   `world`, because they are worded like general knowledge. Spot checks missed
   it because they sampled notes that mention the user. The rubric now says that
   facts about the user's own projects, systems, employer, role and location are
   never `world`. That rule alone still lost 3 cases: a title like "Dream cycle
   and recall" doesn't say whose tool it is. `profile.own_projects` in
   config.yaml now names the things the user builds, and the judge is told about
   them. `--rejudge <report>` sends just the notes an earlier report would retire
   through the judge again, so a rubric fix costs a fraction of a full run.

   Applied to the live corpus on 2026-12-13, after a rehearsal on a copy passed
   the eval gate. 6,452 excluded-session notes and 4,841 re-judged junk notes
   were retired, leaving about 4,000 valid notes out of 15,200. The fact eval
   went from 24/27 to 25/27. Retiring only the excluded-session notes moved the eval from 24/27
   to 25/27.

## Alternatives rejected

- **LLM keyword extraction onto notes.** The median note is 93 characters, so it
  is its own keyword list, and BM25 already indexes it. It would add LLM cost and a
  field to keep in sync, for no measurable gain.
- **Weighting episodes up inside recall.** Recall is tuned for fact questions
  (ADR-0016). Making sessions win there would push facts out; a separate tool
  doesn't.
- **Indexing assistant turns.** They would make sessions match on the assistant's
  vocabulary and on pasted research, not on what the user remembers saying.
- **Regex-only junk filters.** They catch about 7% of notes (narration and
  references). The bulk is general knowledge, which needs judgement.

## Consequences

- The user's turn text is copied into `memory.db` (the index), so DB backups now
  contain it too. Raw transcripts on the same disk already did.
- The 912 ChatGPT episodes have no `session_title` until the export is re-imported.
- MCP clients see `memory_find_sessions` after their server restarts. The server
  instructions point to it for "that earlier conversation" questions.
- The sweep's verdicts are only as good as the rubric. A retired note is restored
  by clearing its `valid_to`, using the report's ids.
- Follow-up: the same rubric should move into extraction, so the junk stops
  arriving.
