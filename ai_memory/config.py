"""
Configuration loading and validation.

Layered resolution (highest precedence first):
    1. Environment variables (AI_MEMORY_*)
    2. config.yaml in the home directory
    3. Built-in defaults

The home directory is `%LOCALAPPDATA%\\ai-memory\\` on Windows by default
(via platformdirs). Override with the `AI_MEMORY_HOME` environment variable.

`environment` is a mandatory parameter — every flow gets `dev | local | prod`
in its config explicitly. Defaulting to "local" rather than guessing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from platformdirs import user_data_path

Environment = Literal["dev", "local", "prod"]


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the embedding provider."""

    provider: Literal["openai", "voyage", "local"] = "openai"
    model: str = "text-embedding-3-small"
    dimensions: int = 1536  # text-embedding-3-small native; can truncate via Matryoshka


@dataclass(frozen=True)
class LlmConfig:
    """Configuration for the LLM used by consolidation / dreaming."""

    provider: Literal["anthropic", "openai"] = "anthropic"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    # Optional upgrade model for long/dense episodes.  When set, episodes with
    # >= dream.long_episode_turns turns use this model for Phase 3 (extract +
    # summary), where extraction quality matters most.  Leave empty to always
    # use `model`.  Example: "gpt-4o" when base is "gpt-4o-mini".
    quality_model: str = ""

    # Cross-model confirmation for destructive contradictions (ADR-0014 §2).
    # When set, a Phase 4 CONTRADICTS verdict only SUPERSEDES the existing note
    # if this second, ideally different-family model ALSO returns CONTRADICTS;
    # otherwise the pair is quarantined (both kept, linked). Leave empty to
    # quarantine ALL contradictions (the safe default — no unattended destroy).
    # `confirm_provider` lets the confirmer come from a different family than
    # `provider` (model diversity is what catches a systematic single-model bias).
    # Example: provider=openai/model=gpt-4o-mini with confirm_provider=anthropic/
    # contradiction_confirm_model=claude-sonnet-4-6.
    contradiction_confirm_model: str = ""
    confirm_provider: Literal["anthropic", "openai"] = "anthropic"


@dataclass(frozen=True)
class DreamConfig:
    """Configuration for the dream-cycle consolidation worker."""

    schedule_cron: str = "0 3 * * *"  # daily at 03:00 local
    idle_trigger_minutes: int = 20
    pressure_trigger_turns: int = 200
    promotion_min_endorsing_notes: int = 3
    promotion_min_episodes: int = 2
    decay_half_life_days: int = 90
    prune_threshold: float = 0.05
    # Phase 6 age-based pruning, off by default (ADR-0018). Age isn't evidence
    # that a fact is stale: with recall never bumping access_count, the rule
    # would have soft-deleted nearly every note 9-12 months after it was learned.
    prune_enabled: bool = False
    # Turn count at or above which the quality_model is used for Phase 3
    # extraction on that episode.  0 = never upgrade.
    long_episode_turns: int = 100
    # ADR-0019: when an already-dreamed episode grows, extract only the turns
    # added since its last dream (plus a small overlap) and fold a summary of
    # them into the existing one, instead of re-reading the whole transcript.
    # The long_episode_turns upgrade then applies to the new turns only.
    # False restores the old full re-extract on every growth.
    incremental_extraction: bool = True
    # Phase 5 remembers clusters the promotion verdict already declined
    # (keyed by exact note membership + prompt/model) and skips them until
    # their membership changes or the verdict is this many days old
    # (ADR-0021). 0 disables the cache and re-judges every cluster each pass.
    promotion_verdict_ttl_days: int = 30
    # Hard ceiling on the input size (in tokens, ~4 chars each) of any single
    # Phase 3 LLM request.  Transcripts larger than this are summarised
    # map-reduce (chunk -> merge) instead of single-shot, so one long episode
    # can never emit a request bigger than the provider's per-minute token
    # limit (a 142k-token request to a 30k-TPM model is a permanent 429).
    # Keep this comfortably under the selected model's TPM ceiling.
    max_request_tokens: int = 25000
    # Transient-429 backoff: how many times a single LLM call retries on a
    # rate-limit before giving up, and the base seconds for exponential backoff.
    rate_limit_max_retries: int = 5
    rate_limit_backoff_seconds: float = 2.0

    # ADR-0014 §5 conviction-gated resolution of quarantined contradictions.
    # When enabled, a periodic pass re-confirms each quarantined contradiction is
    # genuine, then supersedes the lower-conviction side IF the conviction gap
    # exceeds `contradiction_resolution_min_gap` AND the winner fully covers the
    # loser (§3). Off by default — quarantined pairs simply persist (both kept,
    # linked) until enabled. Conviction = distinct source episodes + access_count
    # + a promoted bonus + a recency term.
    resolve_contradictions: bool = False
    contradiction_resolution_min_gap: float = 3.0


@dataclass(frozen=True)
class RecallConfig:
    """Configuration for the recall pipeline."""

    rrf_k: int = 60
    default_k: int = 8
    deep_k: int = 20
    vector_candidates: int = 50
    bm25_candidates: int = 50
    # Episode keyword ranker (ADR-0023): BM25 over session titles + the user's
    # own turns, fused as a fourth RRF ranker. 0 disables it.
    episode_bm25_candidates: int = 20

    # Recency multiplier at merge time (ADR-0016):
    #   boost = floor + (1 - floor) * 0.5 ** (age_days / recency_half_life_days)
    # A true half-life, bounded below by a per-tier floor. RRF scores only span
    # ~3.6x across the candidate pool, so an unbounded decay (the old
    # exp(-age/90)) swamped relevance once the core facts were a few months old
    # and the eval fell to 4/27. Notes get a high floor — recency is a
    # tie-breaker between comparably relevant facts, not a ranking signal (a
    # changed fact is the job of supersession). Episodes are time-bound events,
    # so they keep the full decay.
    recency_half_life_days: int = 90
    note_recency_floor: float = 0.95
    episode_recency_floor: float = 0.0

    # Relevance floor for vector neighbours. With text-embedding-3-small,
    # observed L2 distances on this corpus run roughly:
    #   ~0.6  = strong match (same topic, same phrasing)
    #   ~0.9  = related (same topic, different angle)
    #   ~1.1  = borderline (drifting off-topic)
    #   >1.2  = effectively unrelated noise
    # We drop hits above this threshold *before* RRF so the agent doesn't
    # see confidently-ranked nonsense. BM25 hits are not filtered — token
    # matches are a deterministic relevance signal.
    # Tune via `recall.vector_distance_floor` in config.yaml. The recall
    # pipeline logs candidate distance stats so you can see the live
    # distribution before tightening.
    vector_distance_floor: float = 1.1
    final_score_floor: float = 0.0  # post-RRF/recency cutoff (0 = keep everything fused)

    # Recall-quality follow-up #1 — optional LLM cross-encoder rerank. The fused
    # RRF ranking retrieves the right note but often lands it just below k (a
    # natural-language question embeds far from the terse fact that answers it).
    # When enabled, the top `rerank_candidates` fused hits are re-scored by an LLM
    # jointly reading (query, candidate) and re-sorted before the top-k cut.
    # OFF by default: keeps the recall hot path LLM-free per the architecture
    # ("heavy LLM work happens in dream cycles, never on the recall hot path").
    # Turn on when top-k precision matters more than the added latency/cost.
    rerank_enabled: bool = False
    rerank_candidates: int = 20

    # Recall-quality follow-up #2 — optional HyDE (Hypothetical Document
    # Embeddings). An interrogative query ("what company does Igor work for")
    # embeds far from the terse declarative fact that answers it ("Role: ... at
    # Citywire"). When enabled, the LLM writes a short hypothetical ANSWER and we
    # vector-search on THAT embedding instead of the question's. BM25 still uses
    # the raw query text. OFF by default (same hot-path reasoning as rerank);
    # fail-safe to the plain query embedding on any error.
    hyde_enabled: bool = False

    # Recall-quality follow-up #3 — conviction-aware ranking. Beyond recency, give
    # a gentle multiplicative boost to notes corroborated by multiple source
    # episodes and reinforced by past recall (access_count), so a well-established
    # canonical fact outranks a one-off near-duplicate. Always on; set to 0 to
    # disable. Applied to notes only (episodes have no such signal).
    conviction_weight: float = 0.2


@dataclass(frozen=True)
class ImportConfig:
    """What the session importers leave out (ADR-0022). yaml key: `import`."""

    # Claude Code project directory names (the folder under ~/.claude/projects,
    # e.g. "D--private") whose sessions are never imported. fnmatch patterns,
    # case-insensitive. Already-imported episodes from these projects are closed
    # out by the next dream pass without extraction; their existing notes stay.
    exclude_projects: tuple[str, ...] = ()
    # A user turn containing this text (case-insensitive) excludes its whole
    # session from import and dreaming, from then on. Empty string disables.
    opt_out_marker: str = "#nomem"


@dataclass(frozen=True)
class ProfileConfig:
    """Which profile keys exist and reach clients (ADR-0022). yaml key: `profile`."""

    # Allowlist. Phase 5 may only promote into these keys, and only these rows
    # go into the MCP server instructions and the memory://profile resource,
    # which every connected client (work tools included) receives. Rows with
    # other keys stay in the table and in profile.md, marked as held back.
    # Empty tuple = no restriction (the pre-ADR-0022 behaviour).
    keys: tuple[str, ...] = (
        "name", "location", "company", "dev_os", "preferred_shell", "languages_spoken",
    )
    # Names of things the user builds (repos, products). The note sweep tells its
    # judge that facts about these are the user's own, not general knowledge: a
    # title alone doesn't say whose project it is (ADR-0023).
    own_projects: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    """Top-level service configuration."""

    environment: Environment = "local"
    home: Path = field(default_factory=lambda: _default_home())
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    dream: DreamConfig = field(default_factory=DreamConfig)
    recall: RecallConfig = field(default_factory=RecallConfig)
    importer: ImportConfig = field(default_factory=ImportConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    log_level: str = "INFO"

    @property
    def database_path(self) -> Path:
        """Absolute path to the SQLite database file."""
        return self.home / "memory.db"

    @property
    def profile_md_path(self) -> Path:
        """Absolute path to the human-readable profile mirror."""
        return self.home / "profile.md"

    @property
    def raw_dir(self) -> Path:
        """Root directory for raw transcript JSONL files."""
        return self.home / "raw"

    @property
    def exports_dir(self) -> Path:
        """Directory holding bootstrap memory dumps."""
        return self.home / "exports"

    @property
    def logs_dir(self) -> Path:
        """Operational log directory."""
        return self.home / "logs"

    @property
    def config_yaml_path(self) -> Path:
        """Optional yaml-on-disk override file."""
        return self.home / "config.yaml"


def _default_home() -> Path:
    """Resolve the default ai-memory home directory.

    On Windows: %LOCALAPPDATA%\\ai-memory\\
    On macOS:   ~/Library/Application Support/ai-memory/
    On Linux:   $XDG_DATA_HOME/ai-memory/  (fallback ~/.local/share/ai-memory/)
    """
    return user_data_path("ai-memory", appauthor=False, ensure_exists=False, roaming=False)


def load_config(home_override: Path | str | None = None) -> Config:
    """Load configuration from yaml + environment variables.

    The home directory is resolved as:
        1. `home_override` argument if provided
        2. `AI_MEMORY_HOME` env var if set
        3. The platform-default app data directory

    All other settings come from `<home>/config.yaml` if present, with
    `AI_MEMORY_*` environment variables overriding individual keys.
    """
    # Resolve home
    if home_override is not None:
        home = Path(home_override).expanduser().resolve()
    elif env_home := os.environ.get("AI_MEMORY_HOME"):
        home = Path(env_home).expanduser().resolve()
    else:
        home = _default_home()

    # Read yaml if present
    yaml_data: dict = {}
    yaml_path = home / "config.yaml"
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as fh:
            yaml_data = yaml.safe_load(fh) or {}

    # Environment overrides (only the ones we care about for now)
    environment: Environment = (
        os.environ.get("AI_MEMORY_ENV") or yaml_data.get("environment") or "local"
    )  # type: ignore[assignment]
    log_level = os.environ.get("AI_MEMORY_LOG_LEVEL") or yaml_data.get("log_level") or "INFO"

    embeddings = EmbeddingConfig(**(yaml_data.get("embeddings") or {}))
    llm = LlmConfig(**(yaml_data.get("llm") or {}))
    dream = DreamConfig(**(yaml_data.get("dream") or {}))
    recall = RecallConfig(**(yaml_data.get("recall") or {}))
    importer = ImportConfig(**_tuples(yaml_data.get("import") or {}))
    profile = ProfileConfig(**_tuples(yaml_data.get("profile") or {}))

    return Config(
        environment=environment,
        home=home,
        embeddings=embeddings,
        llm=llm,
        dream=dream,
        recall=recall,
        importer=importer,
        profile=profile,
        log_level=log_level,
    )


def _tuples(section: dict) -> dict:
    """yaml gives lists; the frozen config wants tuples (hashable, immutable)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in section.items()}


def ensure_home_layout(config: Config) -> None:
    """Create all required subdirectories under the home dir."""
    for directory in (config.home, config.raw_dir, config.exports_dir, config.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
