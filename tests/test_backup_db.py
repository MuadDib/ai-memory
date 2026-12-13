import pathlib
import sqlite3
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from backup_db import main, prune


def _touch(folder: pathlib.Path, name: str) -> pathlib.Path:
    p = folder / name
    p.write_bytes(b"x")
    return p


def test_prune_keeps_newest_n(tmp_path):
    names = [f"memory.db.bak-2026120{d}-030000" for d in range(1, 6)]
    for n in names:
        _touch(tmp_path, n)
    deleted = prune(tmp_path, 2)
    assert [p.name for p in deleted] == names[:3]
    assert sorted(p.name for p in tmp_path.iterdir()) == names[3:]


def test_prune_ignores_other_files(tmp_path):
    _touch(tmp_path, "memory.db")
    _touch(tmp_path, "notes.txt")
    _touch(tmp_path, "memory.db.bak-20261201-030000")
    _touch(tmp_path, "memory.db.bak-20261208-030000")
    prune(tmp_path, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "memory.db", "memory.db.bak-20261208-030000", "notes.txt",
    ]


def test_prune_rejects_zero(tmp_path):
    with pytest.raises(ValueError):
        prune(tmp_path, 0)


def test_keep_without_dir_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--keep", "3"])


def test_scheduled_mode_backs_up_prunes_and_logs(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    con = sqlite3.connect(home / "memory.db")
    con.execute("CREATE TABLE notes (id TEXT)")
    con.execute("INSERT INTO notes VALUES ('a')")
    con.commit()
    con.close()
    folder = tmp_path / "backups"
    folder.mkdir()
    old = _touch(folder, "memory.db.bak-20200101-000000")
    manual = _touch(home, "memory.db.bak-20200101-000000")
    log = tmp_path / "logs" / "backup.log"

    assert main([str(home), "--dir", str(folder), "--keep", "1", "--log", str(log)]) == 0

    left = list(folder.iterdir())
    assert len(left) == 1 and left[0] != old
    assert manual.exists()  # never prunes outside --dir
    assert "quick_check=ok, notes=1, pruned=1" in log.read_text()
