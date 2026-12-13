"""WAL-safe online backup of memory.db.

Copying memory.db as a file misses whatever still sits in memory.db-wal (often
hours of writes), and can tear if a checkpoint runs mid-copy. SQLite's backup
API reads a consistent snapshot through the WAL, so it's safe while the daemon
and MCP servers are running.

Usage:
    python scripts/backup_db.py [home]
        One-off backup next to memory.db (home defaults to AI_MEMORY_HOME or
        C:\\ai-mem\\data). Nothing is ever deleted in this mode.

    python scripts/backup_db.py [home] --dir <folder> --keep N [--log <file>]
        Scheduled mode: write into <folder> and keep only the newest N
        backups *in that folder*. Backups elsewhere (manual ones next to
        memory.db) are never touched. --log appends a one-line result.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PREFIX = "memory.db.bak-"


def backup(src: Path, dst: Path) -> tuple[str, int]:
    """Snapshot src into dst via the SQLite backup API; return (quick_check, notes)."""
    source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
        check = target.execute("PRAGMA quick_check").fetchone()[0]
        notes = target.execute("SELECT count(*) FROM notes").fetchone()[0]
    finally:
        target.close()
        source.close()
    return check, notes


def prune(folder: Path, keep: int) -> list[Path]:
    """Delete all but the newest `keep` backups in `folder`. Returns what was deleted.

    Only files named memory.db.bak-<timestamp> directly inside `folder` count;
    names sort chronologically because the timestamp is zero-padded.
    """
    if keep < 1:
        raise ValueError("keep must be >= 1")
    backups = sorted(p for p in folder.glob(f"{PREFIX}*") if p.is_file())
    doomed = backups[:-keep] if len(backups) > keep else []
    for p in doomed:
        p.unlink()
    return doomed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("home", nargs="?", default=os.environ.get("AI_MEMORY_HOME", r"C:\ai-mem\data"))
    ap.add_argument("--dir", type=Path, help="write backups here instead of next to memory.db")
    ap.add_argument("--keep", type=int, help="with --dir: keep only the newest N backups in that folder")
    ap.add_argument("--log", type=Path, help="append a one-line result to this file")
    args = ap.parse_args(argv)
    if args.keep is not None and args.dir is None:
        ap.error("--keep needs --dir (manual backups next to memory.db are never pruned)")

    home = Path(args.home)
    folder = args.dir or home
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}"

    try:
        check, notes = backup(home / "memory.db", dst)
        deleted = prune(folder, args.keep) if args.keep is not None and check == "ok" else []
        line = (
            f"{datetime.now():%Y-%m-%d %H:%M:%S} {dst}  ({dst.stat().st_size / 1048576:.1f} MB, "
            f"quick_check={check}, notes={notes}, pruned={len(deleted)})"
        )
        code = 0 if check == "ok" else 1
    except Exception as exc:  # noqa: BLE001 - scheduled runs have no console; record why
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} BACKUP FAILED: {exc!r}"
        code = 2

    print(line)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
