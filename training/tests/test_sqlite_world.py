import sqlite3

import pytest

from tinker_multimodal.transform_cli import final_world_digest, VerificationError


def make_db(world, page_size):
    world.mkdir()
    with sqlite3.connect(world / "out.db") as db:
        db.execute(f"PRAGMA page_size={page_size}")
        db.executescript("CREATE TABLE item(v); INSERT INTO item VALUES(1),(1.0),(x'0102'),(NULL);"
                         "CREATE TABLE composite(a,b,PRIMARY KEY(b,a)) WITHOUT ROWID;"
                         "INSERT INTO composite VALUES('x',2); CREATE INDEX item_v ON item(v)")
    (world / "manifest").write_text("companion")


def test_sqlite_world_observes_logical_state_and_companion_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    case = {"sqlite_databases": ["out.db"]}
    make_db(a, 1024)
    make_db(b, 8192)
    assert (a / "out.db").read_bytes() != (b / "out.db").read_bytes()
    expected = final_world_digest(a, case)
    assert final_world_digest(b, case) == expected
    for sql in ("UPDATE item SET v=1 WHERE rowid=2", "UPDATE item SET rowid=7 WHERE rowid=1",
                "DROP INDEX item_v", "PRAGMA user_version=1"):
        (b / "out.db").write_bytes((a / "out.db").read_bytes())
        with sqlite3.connect(b / "out.db") as db:
            db.execute(sql)
        assert final_world_digest(b, case) != expected
    (b / "out.db").write_bytes((a / "out.db").read_bytes())
    (b / "manifest").write_text("different")
    assert final_world_digest(b, case) != expected
    (b / "out.db").unlink()
    (b / "out.db").symlink_to(a / "out.db")
    with pytest.raises(VerificationError):
        final_world_digest(b, case)


def test_wal_replay_reads_committed_rows_and_preserves_input(tmp_path):
    from tinker_multimodal.sqlite_world import database_digest

    path = tmp_path / "output.sqlite"
    writer = sqlite3.connect(path)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("CREATE TABLE t(id INTEGER PRIMARY KEY)")
        writer.commit()
        first = database_digest(path)
        writer.execute("INSERT INTO t VALUES(41)")
        writer.commit()
        before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
        assert database_digest(path) != first
        assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before
    finally:
        writer.close()
    assert database_digest(path) != first
