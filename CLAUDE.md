# ai-memory — orientation for Claude Code

This file is the entry point when Claude Code starts work in this repo. Read it first; everything else is in the docs it points to.

## What this is

A local-first shared AI memory backend with an MCP server interface. One persistent SQLite-backed memory that any MCP-aware AI client (Claude Desktop, Cursor, Cline, Continue, Zed, Claude Code itself) can read and write. Four-tier model — profile / atomic notes / episode summaries / verbatim turns — with a sleep-style "dream" consolidation cycle that turns raw conversation turns into structured memory overnight.

Stack: Python 3.12 with portability discipline so a future C# port is translation, not redesign. SQLite + sqlite-vec for vector search, FTS5 for BM25, fused via Reciprocal Rank Fusion (k=60). Bounded recency boost at merge time (ADR-0016). OpenAI for embeddings (`text-embedding-3-small`, 1536 dim) and LLM (`gpt-4o-mini` for cheap dream cycles).

## Where things live

`C:\ai-mem\ai-memory\` is the source of truth and the working git repo. The path is short because deep paths break Python venvs on Windows MAX_PATH. Edit files directly here — no sync step needed. The old Cowork outputs folder (`%APPDATA%\Claude\local-agent-mode-sessions\.../outputs\ai-memory\`) and `sync.ps1` workflow are retired; ignore them.

Repo layout under `ai-memory/`:

- `ai_memory/cli.py` — Click subcommands. Top of file has a *deliberate* `authlib.jose` pre-import inside `redirect_stderr(StringIO())` to silence fastmcp's deprecation warning; comment explains why normal filters don't work.
- `ai_memory/config.py` — Layered config (env vars > `<home>/config.yaml` > defaults). `RecallConfig.vector_distance_floor = 1.1` is empirically tuned for `text-embedding-3-small` on this corpus.
- `ai_memory/core/recall.py` — Hybrid search pipeline (BM25 + vector → RRF → recency boost). Logs distance distributions on every call so future tuning is data-driven.
- `ai_memory/core/dreaming.py` — The seven-phase consolidation pipeline. Phase 3 (consolidate) chunks the extract step into 50-turn windows with 5-turn overlap; the summary stays single-shot. Three system prompts (`SUMMARY_SYSTEM`, `EXTRACT_SYSTEM`, `INTEGRATE_VERDICT_SYSTEM`, `PROMOTION_SYSTEM`) are first-class and quoted into dream-log entries.
- `ai_memory/core/service.py` — `MemoryService.build(config)` is the assembly seam. The MCP server and CLI both go through it; tests can also exercise it directly.
- `ai_memory/llm/` — Provider interface + OpenAI and Anthropic adapters. `CompletionResult` carries `text`, `input_tokens`, `output_tokens`, `model_id`, `finish_reason`, `refusal` — surface those when adding a new provider so dream-log diagnostics keep working.
- `ai_memory/storage/` — SQLite schema + sqlite-vec / FTS5 wiring + raw JSONL store for verbatim turns.
- `ai_memory/transport/mcp_server.py` — FastMCP wrapper. Zero business logic; every tool is a one-liner against `MemoryService`. Same service is callable from the CLI for tests.
- `ai_memory/cowork_importer.py` — Walks `.claude/projects/*/*.jsonl`. Incremental via the `cowork_import_state` table (`last_turn_id` + `last_byte_offset` per session). Re-runnable; extends episodes that grew and re-marks `consolidated_at = NULL` so dream picks up the delta.
- `tests/` — `test_recall.py`, `test_dreaming.py`, `test_storage_sqlite.py`, `test_privacy.py`, `test_cowork_importer.py`. Pure-function tests where possible; SQLite tests use temp DBs.

Runtime data lives at `C:\ai-mem\data\` (`memory.db`, `profile.md`, `raw/YYYY/MM/<episode>.jsonl`, `exports/`, `logs/`, `config.yaml`), set via `AI_MEMORY_HOME` in the hooks and MCP config. It is outside AppData because the Claude desktop app is MSIX-packaged and redirects new AppData folders. The code default is still `%LOCALAPPDATA%\ai-memory\` (legacy). Back up with `scripts/backup_db.ps1`, which is WAL-safe; a plain file copy of `memory.db` misses the WAL.

## Read these before changing anything significant

- **`../shared-ai-memory-proposal.md`** — the canonical design doc. Versioned via changelog blocks at the top. v4 (2026-04-27 afternoon) covers the recall-quality debug arc and the open follow-ups; v3 covers the build session; v2 covers the pre-build design with research synthesis from six existing-memory-MCP deep-dives.
- **`README.md`** — install/wiring instructions and the current command surface.
- **`docs/porting-to-csharp.md`** — the portability discipline that shapes module boundaries. Honour it when adding new code; if you cross it, justify it in the PR or in the proposal doc.
- **`docs/decisions/`** — ADRs (one decision per file). Latest: **[ADR-0016 — Bounded Recency Boost and BM25 Stopwords](docs/decisions/0016-bounded-recency-and-bm25-stopwords.md)**, **[ADR-0017 — Exclude Scheduled-Task Runs](docs/decisions/0017-exclude-scheduled-task-runs.md)**, **[ADR-0018 — Disable Age-Based Pruning](docs/decisions/0018-disable-age-based-pruning.md)**, **[ADR-0019 — Incremental Extraction for Growing Episodes](docs/decisions/0019-incremental-extraction.md)**, **[ADR-0020 — Vectorised Phase 5 Clustering and Dream Progress Logging](docs/decisions/0020-vectorised-promotion-clustering.md)**, **[ADR-0021 — Cache Declined Phase 5 Promotion Verdicts](docs/decisions/0021-promotion-verdict-cache.md)**, **[ADR-0022 — Import Exclusions, Profile Allowlist, Usage Ledgers and Quota Alerts](docs/decisions/0022-exclusions-profile-allowlist-usage-ledgers.md)** and **[ADR-0023 — Session Titles, Episode Keyword Search and a Note Quality Sweep](docs/decisions/0023-session-titles-episode-search-and-sweep.md)**.
- **`docs/reviews/`** — point-in-time health audits of the live corpus. Latest committed: **[2026-06-07 Memory Health Review](docs/reviews/2026-06-07-memory-health-review.md)**. Weekly audits quote personal corpus content, so they live in `docs/reviews/private/`, which is gitignored and local-only (this repo is public). Latest: `docs/reviews/private/2026-10-28-weekly-health.md`.
- **`docs/plans/`** — actionable remediation/work plans. Active: **[Dream-Cycle Deadlock Remediation](docs/plans/2026-06-07-dream-deadlock-remediation.md)**.

## Stable contracts (don't change without eval data)

These are listed in proposal v3 + v4:

- **MCP tool surface** — `memory_recall`, `memory_find_sessions`, `memory_remember`, `memory_dream`, `memory_dream_log`, `memory_recent_episodes`, plus the `memory://profile` resource. Adding tools is fine; renaming breaks downstream client configs.
- **On-disk layout** at `%LOCALAPPDATA%\ai-memory\`. Schema version lives in the `schema_version` table; write migrations into `SCHEMA_SQL`.
- **Embeddings model = `text-embedding-3-small` at 1536 dim.** Switching the model invalidates every existing vector. Notes/episodes carry `embedding_model` per row to enable lazy or batch re-embed if we ever change.
- **Transcript rendering shape** (`<conversation_transcript><turn n=N role=R>...</turn>...</conversation_transcript>`) — the prompts depend on it. Changing it regresses dream quality. Verified by the recall-quality debug arc.
- **Three-category extract prompt structure** (user / system / problems-and-fixes). Re-organising the categories silently re-biases extraction.

## Open follow-ups (priority order)

> ⚠️ **INCIDENT 2026-06-07 — dream cycle was frozen since 2026-05-05 (code fixed; backfill in progress).**
> A single oversized episode poison-pilled every pass (gpt-4o 30k-TPM 429); no per-episode
> isolation; daemon retried the same doomed pass every 63 s → 841/985 episodes pending and 50k+
> orphan `dream_log` rows. **Code fix landed** (per-episode isolation, map-reduced summary,
> `max_request_tokens`, 429 backoff, daemon circuit breaker, journal-on-complete; + **single-flight
> lock** on the dream pass so the PreCompact-hook/CLI path can't pile up concurrent dreams — the
> daemon's pid-lock never covered it; 124 tests).
> **Ops status:** ✅ `AiMemoryDream` service stopped · ✅ orphans cleaned (`dream_log` 50,367 → 54)
> · 🔄 backlog draining via batched `scripts`/`drain.ps1` (`dream --max-episodes 25` loop; ~841 → ~600).
> **Remaining:** finish the backfill to 0 pending, then `Start-Service AiMemoryDream`.
> See [ADR-0013](docs/decisions/0013-dream-cycle-resilience-and-rate-limit-safety.md),
> the [health review](docs/reviews/2026-06-07-memory-health-review.md), and the
> [remediation plan](docs/plans/2026-06-07-dream-deadlock-remediation.md).

0. **Move the sweep rubric into extraction.** `ai-memory sweep` ([ADR-0023](docs/decisions/0023-session-titles-episode-search-and-sweep.md)) judges existing notes; the same checks (narration, world knowledge, transient state, misattributed or third-party personal facts) should stop Phase 3 producing them, so the junk stops arriving.
1. **Pre-render redaction** — privacy filter runs before persistence, but the assembled transcript still has raw creds when sent to OpenAI for dream cycles.
2. **Phase 4 contradiction detection** — `invalidated` count is low; the mid-band LLM verdict prompt needs more signal for genuine contradictions. Needs eval cases.
3. **`ai-memory redream --all` with confirmation gate** — current `--all-pending` re-dreams unconsolidated episodes; a separate `--all` that resets ALL episodes is missing.
4. **Cross-encoder rerank** — currently pure RRF; adding a lightweight cross-encoder as a final rerank step would improve top-k precision.
5. **Grounding check (Phase 3)** — after extraction, embed each fact and check cosine distance against the source chunk's anchor embedding. Facts that are very far from their chunk are potential hallucinations; flag in journal and optionally skip. (Horcrux lesson: multi-layer hallucination enforcement.)
6. **Conviction-aware promotion (Phase 5)** — weight promotion decisions by source quality: turn count of source episode + cross-window corroboration count. Higher-conviction facts should have a lower promotion barrier. (Horcrux lesson: conviction bounding.)

Done: eval harness (27/27 passing); Phase 5 promotion prompt fix (external-entity guard + bad profile cleanup); bootstrap cross-file dedup (two-tier: 0.30 vector + mid-band LLM check up to 0.40 + mid-band LLM dedup); `backfill-entities` CLI subcommand (bootstrap entity backfill done: 41/89 notes now have entities); `redream` CLI subcommand (--episode, --latest, --all-pending, --keep-notes); auto-upgrade to gpt-4o for long episodes (>= 100 turns, Phase 3 only); eval suite expanded 17→27 cases (dedup regression + promotion quality + personal/technical breadth); Phase 4 dedup threshold 0.10→0.20 + DUPLICATE-biased verdict prompt; Pydantic output validation + retry; tag taxonomy redesign; bootstrap nesting fix; corpus reset + redream; ADR pattern enforced (12 ADRs in docs/decisions/); Horcrux lessons applied: recall merge-sort fix (episode hits now properly interleaved with note hits by score), structured Phase 3 failure log (EXTRACT_FAILURE lines in dream-log journal).

Still pending from earlier: `remember --from-stdin`, cross-encoder rerank, local sentence-transformers embedder, Linux daemon mode.

## Conventions

- Direct, no sugar-coating; pushback on weak ideas welcome (the user's stated style).
- Prefer surgical edits over rewrites. The codebase is intentionally small; keep it that way.
- Files for raw, DB for indexes — never make opaque storage the source of truth.
- Heavy LLM work happens in dream cycles, never on the recall hot path.
- Storage / embeddings / LLM all behind interfaces — swap implementations without touching call sites.
- No LangChain / LlamaIndex in core.
- Add a unit test for any new pure function; SQLite-touching code uses temp DB fixtures.

## Quick recovery recipes

These come up often enough they're worth pinning:

**Reset and re-dream a specific episode** (e.g. for prompt-iteration testing):

```python
import os, sqlite3
db = os.path.join(os.environ['LOCALAPPDATA'], 'ai-memory', 'memory.db')
con = sqlite3.connect(db)
ep_id = "<episode-id>"
con.execute("UPDATE episodes SET consolidated_at = NULL WHERE id = ?", (ep_id,))
con.execute("DELETE FROM notes WHERE source_episode_ids LIKE ?", (f'%{ep_id}%',))
con.commit()
```

Then `ai-memory dream`. (Pending: bake this into `ai-memory redream`.)

**Find a past session:** `ai-memory sessions "<words you used or its title>"` (ADR-0023). `ai-memory reindex-episodes` rebuilds the title/keyword index.

**Inspect a corpus quickly:** `ai-memory stats` for counts, `ai-memory usage` for recall calls per week and LLM tokens per day (ADR-0022), `ai-memory recent-episodes 20` for episode list, `ai-memory dream-log 10` for recent passes.

**Backups:** `scripts/register_backup_task.ps1` installs the weekly `AiMemoryBackup` task (Sundays 02:45, keeps the newest 8 in `<home>\backups`, logs to `logs\backup.log`). `scripts/backup_db.ps1` takes a one-off backup next to `memory.db`.

**Tune the relevance floor:** every `recall` call logs distance min/median/max for both note-vector and episode-vector searches. Run `ai-memory recall <query>` with the log level at INFO and read the numbers; adjust `recall.vector_distance_floor` in `config.yaml`.
