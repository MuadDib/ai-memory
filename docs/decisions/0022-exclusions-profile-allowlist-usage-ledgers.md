# ADR-0022: Import Exclusions, Profile Allowlist, Usage Ledgers and Quota Alerts

**Status:** Accepted
**Date:** 2026-12-04
**Related:** ADR-0013 (journal-on-complete dream_log), ADR-0017 (scheduled-run exclusion),
ADR-0021 (promotion verdict cache)
**Implementation:** `ImportConfig` / `ProfileConfig` in `config.py`; `excluded_sessions`,
`llm_usage` and `tool_calls` tables (schema v7); `cowork_importer._is_excluded` and the
opt-out marker check; Phase 3 close-out of excluded episodes; `_promotion_system` and the
allowlist check in `_phase5_promote`; `MemoryService.broadcast_profile`,
`UsageRecordingLlm`; `_recorder` in `mcp_server.build_app`; `notify.toast` and
`daemon._quota_toast_due`; `ai-memory usage`; `scripts/backup_db.py --dir/--keep/--log`
and `scripts/register_backup_task.ps1`.
Tests: `tests/test_adr0022.py`, `tests/test_backup_db.py`.

## Context

The weekly health reviews kept carrying the same open items:

- **Everything is imported.** Every Claude Code project is captured, dreamed through
  the LLM provider and made recallable by every connected client. One personal project
  held conversations about other people and health topics, which had no business in a
  memory shared with work tools. About 45% of valid notes came from it.
- **The profile is broadcast and unvetted.** Phase 5 invents keys freely, and every row
  goes into the server instructions of every MCP client. About 9 of 21 rows were wrong
  or duplicated, and 6 were private. A block-list can't keep up, because the next odd key is never predictable.
- **Nobody could see usage.** `access_count` only moves on dedup hits, so the system
  couldn't say whether anyone reads the memory. Per-process logs showed 61 recall calls
  in eight months, against roughly 24,000 server starts.
- **Spend was invisible when passes died.** `dream_log` is written only when a pass
  completes (ADR-0013). A pass killed by a restart inserted 1,113 notes and left no
  record of its tokens.
- **Outages were silent.** Three out-of-credit outages lasted 3 to 11 days each. The
  daemon paused correctly but only wrote to its logs.
- **Backups were manual.** The newest was 37 days old.

## Decision

1. **Import exclusions.** `import.exclude_projects` (fnmatch patterns, case-insensitive,
   matched against the project folder name) and `import.opt_out_marker` (default
   `#nomem`, matched in user turns only). An excluded session is never read. Its id goes
   into `excluded_sessions`, and Phase 3 closes out any of its episodes that are still
   pending, with no LLM call (the same pattern as ADR-0017). Project exclusions follow
   the config: taking a project off the list lets its sessions back in. A marker
   exclusion is permanent. **Existing notes are not touched.** Retiring them is a
   separate, explicit decision.
2. **Profile allowlist.** `profile.keys` (default: name, location, company, dev_os,
   preferred_shell, languages_spoken). The promotion prompt lists the keys, and any
   other key the model returns is declined. Only allowlisted rows reach the server
   instructions and `memory://profile`. Other rows stay in the table and are listed
   under "Held back" in `profile.md`. Nothing is deleted. Career keys such as `role` are
   left out on purpose, because every client would receive them.
3. **Usage ledgers.** `tool_calls` gets one row per MCP tool call, with the client's
   self-reported name, the duration and (for recall) the hit count. `llm_usage` gets one
   row per dream LLM call, written as it happens, through a wrapper the service puts
   around each LLM. Writes are best effort and never fail a tool call or a pass.
   `ai-memory usage` summarises both, plus the exclusions.
4. **Quota alert.** On `quota_exhausted` the daemon shows a Windows toast at most every
   12 hours, using the PowerShell WinRT bridge with no new dependencies. Title and body
   reach PowerShell through environment variables and are XML-escaped there. On other
   platforms, and on any failure, it does nothing. Tests stub it out in
   `tests/conftest.py`.
5. **Scheduled backups.** `backup_db.py --dir --keep --log` writes into its own folder
   and prunes only that folder. `register_backup_task.ps1` installs a weekly task.

## Consequences

- The weekly health review can measure usage directly and is set to decide by
  2027-01-31 whether dreaming is worth its cost if recall stays rare.
- `llm_usage` totals can exceed `dream_log` totals. The gap is the spend of passes that
  never completed.
- `llm_cost_usd` is still 0: prices aren't recorded yet. Tokens and model ids are now
  enough to compute cost afterwards.
- Embedding tokens aren't recorded in `llm_usage`.
- A pending episode from an excluded session is closed without extraction. If the
  exclusion is removed later, `redream --episode` brings it back.
