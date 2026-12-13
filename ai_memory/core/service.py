"""
MemoryService — orchestration layer.

Wires storage + embeddings + LLM + raw files into a single facade that
the MCP transport (and CLI, and tests) talks to. Pure business logic.

Construction:
    service = MemoryService.build(config)
    service.start()
    ...
    service.stop()

The `build` factory wires a sensible default stack from a Config object;
tests pass alternative components directly to `__init__` for substitution.
"""
from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass

from ai_memory.ids import new_id

from ai_memory.config import Config, ensure_home_layout
from ai_memory.core import dreaming as _dreaming
from ai_memory.core import ingest as _ingest
from ai_memory.core import recall as _recall
from ai_memory.core.models import Note, Profile, RecallHit
from ai_memory.embeddings.interface import Embedder
from ai_memory.embeddings.openai_embedder import OpenAIEmbedder
from ai_memory.llm.anthropic_llm import AnthropicLlm
from ai_memory.llm.interface import Llm
from ai_memory.process_lock import PidLock
from ai_memory.storage.interface import MemoryStore
from ai_memory.storage.raw_files import RawTranscriptStore
from ai_memory.storage.sqlite_store import SqliteStore
from ai_memory.timestamps import now_iso

logger = logging.getLogger(__name__)


@dataclass
class MemoryService:
    """Top-level orchestrator. Pure functions delegated to ``core/`` modules."""

    config: Config
    store: MemoryStore
    raw: RawTranscriptStore
    embedder: Embedder
    llm: Llm
    quality_llm: "Llm | None" = None
    confirm_llm: "Llm | None" = None

    # --- Lifecycle -------------------------------------------------------

    @classmethod
    def build(cls, config: Config) -> "MemoryService":
        """Wire a default stack from config: SQLite + OpenAI embeddings + Anthropic LLM."""
        ensure_home_layout(config)

        embedder: Embedder
        if config.embeddings.provider == "openai":
            embedder = OpenAIEmbedder(
                model=config.embeddings.model, dimensions=config.embeddings.dimensions
            )
        else:
            raise NotImplementedError(
                f"Embedding provider '{config.embeddings.provider}' not yet supported in v0.1"
            )

        # Rate-limit retry/backoff knobs shared by both providers.
        retry_kwargs = {
            "max_retries": config.dream.rate_limit_max_retries,
            "backoff_seconds": config.dream.rate_limit_backoff_seconds,
        }

        llm: Llm
        if config.llm.provider == "anthropic":
            llm = AnthropicLlm(model=config.llm.model, **retry_kwargs)
        elif config.llm.provider == "openai":
            from ai_memory.llm.openai_llm import OpenAILlm
            llm = OpenAILlm(model=config.llm.model, **retry_kwargs)
        else:
            raise NotImplementedError(
                f"LLM provider '{config.llm.provider}' not yet supported in v0.1"
            )

        # Optional quality-model LLM for long episodes (Phase 3 extract/summary).
        quality_llm: Llm | None = None
        if config.llm.quality_model:
            if config.llm.provider == "anthropic":
                quality_llm = AnthropicLlm(model=config.llm.quality_model, **retry_kwargs)
            elif config.llm.provider == "openai":
                from ai_memory.llm.openai_llm import OpenAILlm
                quality_llm = OpenAILlm(model=config.llm.quality_model, **retry_kwargs)

        # Optional cross-model contradiction confirmer (ADR-0014 §2). Built only
        # when configured AND its provider key is available — a missing key must
        # NOT crash the service; it degrades to "quarantine all contradictions"
        # (the safe default, since confirm_llm=None means no destructive supersede).
        confirm_llm: Llm | None = None
        if config.llm.contradiction_confirm_model:
            try:
                if config.llm.confirm_provider == "anthropic":
                    confirm_llm = AnthropicLlm(
                        model=config.llm.contradiction_confirm_model, **retry_kwargs
                    )
                elif config.llm.confirm_provider == "openai":
                    from ai_memory.llm.openai_llm import OpenAILlm
                    confirm_llm = OpenAILlm(
                        model=config.llm.contradiction_confirm_model, **retry_kwargs
                    )
            except Exception as exc:  # missing key / bad config — degrade safely
                logger.warning(
                    "Cross-model contradiction confirmer disabled (%s); "
                    "contradictions will be quarantined, not superseded.", exc
                )
                confirm_llm = None

        store = SqliteStore(config.database_path, embedding_dim=embedder.dimensions)
        raw = RawTranscriptStore(config.raw_dir)
        return cls(
            config=config, store=store, raw=raw, embedder=embedder,
            llm=llm, quality_llm=quality_llm, confirm_llm=confirm_llm,
        )

    def start(self) -> None:
        self.store.initialise()
        logger.info(
            "ai-memory started: home=%s env=%s embedder=%s llm=%s",
            self.config.home,
            self.config.environment,
            self.embedder.model_id,
            self.llm.model_id,
        )

    def stop(self) -> None:
        self.store.close()

    # --- Public API ------------------------------------------------------

    def remember(
        self, *, text: str, source: str, role: str = "user", episode_id: str | None = None
    ) -> _ingest.RememberResult:
        """Persist a turn. Triggered by `memory_remember` MCP tool."""
        return _ingest.remember(
            store=self.store,
            raw=self.raw,
            text=text,
            source=source,
            role=role,
            episode_id=episode_id,
        )

    def recall(self, query: str, depth: str = "fast", k: int = 8) -> list[RecallHit]:
        """Hybrid search across the active memory tiers."""
        request = _recall.RecallRequest(query=query, depth=depth, k=k)
        return _recall.recall(
            store=self.store,
            raw=self.raw,
            embedder=self.embedder,
            config=self.config.recall,
            request=request,
            llm=self.llm,
        )

    def find_sessions(self, query: str, k: int = 8) -> list[RecallHit]:
        """Past sessions matching a topic or the user's own words (ADR-0023)."""
        return _recall.find_sessions(
            store=self.store,
            embedder=self.embedder,
            query=query,
            k=k,
            vector_distance_floor=self.config.recall.vector_distance_floor,
            rrf_k=self.config.recall.rrf_k,
        )

    def dream(
        self, *, trigger: str = "manual", since: str | None = None,
        max_episodes: int | None = None,
    ) -> _dreaming.DreamReport:
        """Run a consolidation pass.

        Single-flight: every caller (daemon, CLI, MCP, PreCompact hook) goes
        through here, so a process-wide pidfile lock guarantees at most one pass
        at a time. `dream()` selects all pending episodes up front with no
        per-row claim, so two concurrent passes would double-process the same
        episodes — wasted LLM spend (painful on a throttled account) and
        near-duplicate notes. If a pass is already running we skip cleanly
        rather than pile on. See ADR-0013 / process_lock.py.
        """
        lock_path = self.config.home / "dream.pid"
        # No exe-name check: the real holder is base python (spawned by the
        # ai-memory.exe / venv launcher), whose path lacks "ai-memory", so a
        # name check would defeat the lock. See process_lock.py.
        lock = PidLock(lock_path, expected_name=None)
        if not lock.acquire():
            holder = ""
            with contextlib.suppress(OSError):
                holder = lock_path.read_text(encoding="utf-8").strip()
            msg = (
                "Dream pass skipped: another consolidation pass is already "
                f"running{f' (pid {holder})' if holder else ''}. "
                "Single-flight lock prevents concurrent passes from "
                "double-processing the same episodes."
            )
            logger.info(msg)
            return _dreaming.DreamReport(
                log_id="skipped",
                episodes_processed=0,
                notes_added=0,
                notes_invalidated=0,
                notes_promoted_to_profile=0,
                notes_pruned=0,
                journal=msg,
                episodes_failed=0,
            )
        try:
            # ADR-0022: every LLM call lands in llm_usage as it happens, so a
            # pass killed mid-way (dream_log is written only at the end) still
            # has its spend on record.
            source = f"dream:{trigger}"
            report = _dreaming.dream(
                store=self.store,
                raw=self.raw,
                embedder=self.embedder,
                llm=UsageRecordingLlm(self.llm, self.store, source),
                quality_llm=(
                    UsageRecordingLlm(self.quality_llm, self.store, source)
                    if self.quality_llm is not None else None
                ),
                confirm_llm=(
                    UsageRecordingLlm(self.confirm_llm, self.store, source)
                    if self.confirm_llm is not None else None
                ),
                config=self.config.dream,
                request=_dreaming.DreamRequest(
                    trigger=trigger, since=since, max_episodes=max_episodes
                ),
                profile_keys=self.config.profile.keys,
            )
        finally:
            lock.release()
        # Phase 5 promotes via the store directly, bypassing upsert_profile —
        # refresh the profile.md mirror here or it silently goes stale.
        if report.notes_promoted_to_profile:
            self._regenerate_profile_md()
        return report

    def upsert_profile(self, key: str, value: str, source: str | None = None) -> None:
        """Insert / update a profile fact and re-mirror to profile.md."""
        self.store.upsert_profile(
            Profile(key=key, value=value, updated_at=now_iso(), source=source)
        )
        self._regenerate_profile_md()

    def refresh_profile_md(self) -> None:
        """Re-mirror profile.md now (e.g. after changing profile.keys)."""
        self._regenerate_profile_md()

    def list_profile(self) -> list[Profile]:
        return self.store.list_profile()

    def broadcast_profile(self) -> list[Profile]:
        """The profile rows clients may see: only allowlisted keys (ADR-0022)."""
        return split_profile(self.store.list_profile(), self.config.profile.keys)[0]

    def list_recent_dream_logs(self, limit: int = 10):
        return self.store.list_recent_dream_logs(limit)

    def list_recent_episodes(self, limit: int = 10):
        return self.store.list_recent_episodes(limit)

    def add_note(self, *, text: str, tags: list[str] | None = None) -> str:
        """Insert a note directly (used by bootstrap; dreaming uses this too)."""
        now = now_iso()
        [embedding] = self.embedder.embed([text])
        note = Note(
            id=new_id(),
            text=text,
            tags=tags or [],
            valid_from=now,
            ingested_at=now,
            embedding_model=self.embedder.model_id,
        )
        self.store.insert_note(note, embedding)
        return note.id

    # --- Helpers ---------------------------------------------------------

    def _regenerate_profile_md(self) -> None:
        """Rewrite profile.md as a human-readable mirror of the profile table.

        Rows outside the allowlist are listed separately as held back, so the
        local mirror stays complete while showing what clients don't get.
        """
        shown, held = split_profile(self.store.list_profile(), self.config.profile.keys)
        self.config.profile_md_path.write_text(
            render_profile_markdown(shown, held_back=held), encoding="utf-8"
        )


class UsageRecordingLlm:
    """Wraps an Llm and records each call's tokens to the store (ADR-0022).

    Recording is best-effort: a failed ledger write is logged, never raised,
    so accounting can't break a dream pass.
    """

    def __init__(self, inner: Llm, store: MemoryStore, source: str) -> None:
        self._inner = inner
        self._store = store
        self._source = source

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    def complete(self, *args, **kwargs):
        result = self._inner.complete(*args, **kwargs)
        try:
            self._store.record_llm_usage(
                now_iso(), self._source, result.model_id or self._inner.model_id,
                result.input_tokens, result.output_tokens,
            )
        except Exception as exc:  # noqa: BLE001 — accounting must not break the pass
            logger.warning("llm_usage write failed: %s", exc)
        return result

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def split_profile(
    rows: list[Profile], allowed_keys: tuple[str, ...]
) -> tuple[list[Profile], list[Profile]]:
    """(broadcast, held_back). An empty allowlist broadcasts everything."""
    if not allowed_keys:
        return list(rows), []
    allowed = set(allowed_keys)
    return [r for r in rows if r.key in allowed], [r for r in rows if r.key not in allowed]


def render_profile_markdown(rows: list[Profile], held_back: list[Profile] | None = None) -> str:
    """The profile as a markdown bullet list — shared by profile.md, the
    `memory://profile` resource and the MCP server instructions.

    `held_back` is only passed for the local profile.md mirror."""
    if not rows:
        text = "# Profile\n\n_(empty)_\n"
    else:
        lines = ["# Profile (auto-generated)\n"]
        for row in sorted(rows, key=lambda p: p.key):
            lines.append(f"- **{row.key}**: {row.value}")
        text = "\n".join(lines) + "\n"
    if held_back:
        lines = [
            "\n## Held back (not sent to clients; key not in profile.keys)\n",
        ]
        for row in sorted(held_back, key=lambda p: p.key):
            lines.append(f"- **{row.key}**: {row.value}")
        text += "\n".join(lines) + "\n"
    return text
