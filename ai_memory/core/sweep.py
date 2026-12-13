"""
Note quality sweep (ADR-0023; the junk sweep ADR-0018 left as a follow-up).

`judge_notes` puts every valid note through one rubric and writes a report. It
changes nothing in the store. `apply_sweep` then retires (sets `valid_to` on)
the notes the report puts in the chosen verdicts, so what is applied is exactly
what was reviewed. The report is also the undo record: a retired note is
restored by clearing its `valid_to`.

Notes whose every source episode is an excluded session (ADR-0022) get the
verdict `excluded` without an LLM call. Profile-promoted notes are left out.
"""
from __future__ import annotations

import json
import logging
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ai_memory.core.dreaming import _safe_parse_json
from ai_memory.llm.interface import Message

logger = logging.getLogger(__name__)

VERDICTS = ("keep", "world", "transient", "narration", "attribution", "third_party")
DEFAULT_RETIRE = frozenset({"world", "transient", "narration"})

SWEEP_SYSTEM = (
    "You audit facts stored in a personal AI memory. The memory exists to help "
    "future conversations with ONE person, the user{name_clause}: "
    "who they are, what they prefer, what they own and use, the people close to "
    "them, their projects and the decisions made in them, and lessons learned "
    "from problems they hit. Most stored facts do NOT meet that bar; judge "
    "strictly.{projects_clause}\n\n"
    "Go through these checks in order and give the first verdict that applies:\n"
    "1. narration - the fact is about the conversation itself: who asked, "
    "requested, suggested, recommended, explained or discussed what ('The "
    "assistant recommended...', 'The user asked for...', 'The conversation "
    "involves...'). Exception: if it reports the user's own preference, "
    "decision, possession or situation, or how their own project works ('The "
    "user said they prefer X', 'The user asked to add Y to their tool'), skip "
    "this check and judge that content instead.\n"
    "2. world - general knowledge, true no matter who asked: products and their "
    "prices, specs or reviews; games and their mechanics, quests or items; news, "
    "politics, history, public figures; how a tool, protocol or concept works; "
    "places, routes and transport; medical or scientific facts. Still 'world' "
    "when the user was interested in it. NOT world: anything about the user's "
    "own projects, code, systems, devices or home (how THEIR tool is built, "
    "which libraries, models or settings it uses, what was decided), even when "
    "worded impersonally ('The X tool uses Y', 'Company: Z'); a session about "
    "building or fixing something makes that thing the user's. Their employer, "
    "role and location are never world.\n"
    "3. transient - true only at that moment: what was open, running, installed "
    "or being tried in that session, a temporary error or symptom, a one-off "
    "code, booking reference or appointment, a price or sale that day, plans "
    "for a single day or trip that has passed.\n"
    "4. attribution - claims something personal about the user (health, "
    "medication, family, relationships, history) that, given the session title "
    "and wording, more likely belongs to someone else (a parent, a friend, a "
    "quoted or pasted message).\n"
    "5. third_party - personal details about another person who is not the "
    "user (a match or date, a friend's situation, someone in a pasted message). "
    "Facts that tie such a person to the user ('the user's cousin lives in Rome') "
    "are keep, not third_party.\n"
    "6. keep - durable and about the user or their own setup, projects, "
    "decisions and recurring problems: identity, preferences, hardware and "
    "software they use, configuration of their systems, people close to them, "
    "a problem they hit with its cause or fix.\n\n"
    "Facts are grouped under the title of the session they came from. Output ONLY "
    'a JSON array with one object per fact: [{"i": 0, "v": "keep"}, ...], '
    "covering EVERY fact number given. No prose, no markdown fences."
)


def build_sweep_system(user_name: str = "", own_projects: tuple[str, ...] = ()) -> str:
    """SWEEP_SYSTEM with the user's name and own projects filled in. Without the
    name the judge reads 'Igor prefers X' as a fact about some other person;
    without the projects it files 'the X tool uses Y' under world knowledge."""
    first = user_name.split()[0] if user_name.strip() else ""
    clause = (
        f" ({user_name}; a fact that names {first} is about the user)" if first else ""
    )
    projects = (
        " The user builds these projects themselves: " + ", ".join(own_projects)
        + ". Facts about how they are built, configured or run are the user's own."
        if own_projects else ""
    )
    return SWEEP_SYSTEM.replace("{name_clause}", clause).replace("{projects_clause}", projects)


@dataclass
class SweepReport:
    path: Path
    counts: Counter = field(default_factory=Counter)
    judged: int = 0
    skipped_profile: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def judge_notes(
    *,
    store,
    llm,
    out_path: Path,
    batch_size: int = 50,
    limit: int = 0,
    seed: int = 0,
    user_name: str = "",
    own_projects: tuple[str, ...] = (),
    only_ids: set[str] | None = None,
) -> SweepReport:
    """Judge valid notes and write one JSON line per note to `out_path`.

    `limit` > 0 judges a random sample of that many notes (for calibrating the
    rubric before a full run). `only_ids` restricts the run to those notes (a
    second opinion on what an earlier report would retire). `user_name` comes
    from the profile.
    """
    system = build_sweep_system(user_name, own_projects)
    excluded = set(store.list_excluded_session_ids())
    report = SweepReport(path=out_path)
    titles: dict[str, str] = {}

    def title_of(episode_id: str) -> str:
        if episode_id not in titles:
            ep = store.get_episode(episode_id)
            titles[episode_id] = (ep.session_title or ep.title) if ep else ""
        return titles[episode_id]

    to_judge = []
    rows: list[dict] = []
    for note in store.list_valid_notes():
        if only_ids is not None and note.id not in only_ids:
            continue
        if note.promoted_to_profile:
            report.skipped_profile += 1
            continue
        sources = note.source_episode_ids or []
        first = sources[0] if sources else ""
        row = {"id": note.id, "text": note.text, "episode_id": first, "title": title_of(first) if first else ""}
        if sources and all(s in excluded for s in sources):
            row["verdict"] = "excluded"
            rows.append(row)
        else:
            to_judge.append(row)

    if limit and limit < len(to_judge):
        to_judge = random.Random(seed).sample(to_judge, limit)
        rows = []  # a calibration sample reports only what it judged
    # Group by session so each title is sent once per batch.
    to_judge.sort(key=lambda r: (r["episode_id"], r["id"]))

    for start in range(0, len(to_judge), batch_size):
        batch = to_judge[start:start + batch_size]
        verdicts = _judge_batch(llm, system, batch, report)
        missing = [row for i, row in enumerate(batch) if i not in verdicts]
        # The judge sometimes skips a few numbers; ask once more for just those.
        retried = _judge_batch(llm, system, missing, report) if missing else {}
        for i, row in enumerate(batch):
            row["verdict"] = verdicts.get(i, "unjudged")
        for i, row in enumerate(missing):
            row["verdict"] = retried.get(i, "unjudged")
        rows.extend(batch)
        logger.info("sweep: judged %d/%d", min(start + batch_size, len(to_judge)), len(to_judge))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.counts[row["verdict"]] += 1
    report.judged = len(to_judge)
    return report


def render_batch(batch: list[dict]) -> str:
    """The user message for one batch: facts numbered, grouped under titles."""
    lines: list[str] = []
    current = None
    for i, row in enumerate(batch):
        if row["episode_id"] != current:
            current = row["episode_id"]
            lines.append(f"\n## Session: {row['title'] or '(untitled)'}")
        lines.append(f"{i}. {row['text']}")
    return "\n".join(lines).strip()


def parse_verdicts(text: str, n: int) -> dict[int, str]:
    """Map fact number -> verdict from the judge's reply; unknown or
    out-of-range entries are dropped."""
    parsed = _safe_parse_json(text, default=[])
    out: dict[int, str] = {}
    if not isinstance(parsed, list):
        return out
    for item in parsed:
        if not isinstance(item, dict):
            continue
        i, v = item.get("i"), str(item.get("v", "")).strip().lower()
        if isinstance(i, int) and 0 <= i < n and v in VERDICTS:
            out[i] = v
    return out


def _judge_batch(llm, system: str, batch: list[dict], report: SweepReport) -> dict[int, str]:
    try:
        result = llm.complete(
            system=system,
            messages=[Message(role="user", content=render_batch(batch))],
            max_tokens=max(400, 24 * len(batch)),
        )
    except Exception as exc:  # noqa: BLE001 — one bad batch must not end the sweep
        logger.warning("sweep: batch failed: %s", exc)
        return {}
    report.llm_calls += 1
    report.input_tokens += result.input_tokens
    report.output_tokens += result.output_tokens
    return parse_verdicts(result.text, len(batch))


def write_summary(report: SweepReport, md_path: Path, *, samples: int = 10, seed: int = 0) -> None:
    """A short markdown digest of the report: counts, then a random sample of
    notes per verdict, for reviewing before anything is applied."""
    by_verdict: dict[str, list[dict]] = {}
    with report.path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            by_verdict.setdefault(row["verdict"], []).append(row)
    total = sum(report.counts.values()) or 1
    out = [
        f"# Sweep report: {report.path.name}",
        "",
        f"Judged {report.judged} notes in {report.llm_calls} LLM calls "
        f"({report.input_tokens:,} in / {report.output_tokens:,} out tokens). "
        f"Profile-promoted notes left out: {report.skipped_profile}.",
        "",
        "| Verdict | Notes | Share |",
        "|---|---|---|",
    ]
    for verdict, n in report.counts.most_common():
        out.append(f"| {verdict} | {n:,} | {n / total:.1%} |")
    rng = random.Random(seed)
    for verdict, rows in sorted(by_verdict.items()):
        out += ["", f"## {verdict} (sample of {min(samples, len(rows))})", ""]
        for row in rng.sample(rows, min(samples, len(rows))):
            out.append(f"- `{row['id'][:10]}` [{row['title'][:40]}] {row['text']}")
    md_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def report_ids(report_path: Path, verdicts: set[str]) -> set[str]:
    """Ids of the notes a report puts in `verdicts`."""
    with report_path.open(encoding="utf-8") as fh:
        rows = (json.loads(line) for line in fh)
        return {row["id"] for row in rows if row.get("verdict") in verdicts}


def apply_sweep(*, store, report_path: Path, retire: set[str], when: str) -> int:
    """Retire every still-valid note the report puts in `retire`. Returns the
    count retired."""
    retired = 0
    with report_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("verdict") not in retire:
                continue
            note = store.get_note(row["id"])
            if note is None or note.valid_to is not None:
                continue
            store.invalidate_note(row["id"], when, None)
            retired += 1
    return retired
