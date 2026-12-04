"""Hash observable SQLite state from a second, read-only connection in the verifier sandbox."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import sys


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def scalar(value):
    if isinstance(value, bytes):
        return {"blob": value.hex()}
    if isinstance(value, float):
        return {"real": value.hex()}
    return value


def database_digest(path):
    digest = hashlib.sha256()

    def record(values):
        digest.update(json.dumps([scalar(v) for v in values], separators=(",", ":"), ensure_ascii=True).encode())
        digest.update(b"\n")

    with tempfile.TemporaryDirectory() as work:
        source = Path(path)
        # SQLite may need to create shared memory or recover a journal even for a reader.
        # Let it do that on a private copy without mutating the measured final world.
        reader = Path(work) / "database"
        shutil.copyfile(source, reader)
        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = Path(str(source) + suffix)
            if sidecar.exists():
                if sidecar.is_symlink() or not sidecar.is_file():
                    raise ValueError("invalid SQLite sidecar")
                shutil.copyfile(sidecar, Path(str(reader) + suffix))
        db = sqlite3.connect(reader)
        db.text_factory = lambda raw: raw.decode("utf-8", "surrogateescape")
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("PRAGMA query_only = ON")
        for pragma in ("encoding", "application_id", "user_version"):
            record([pragma, db.execute("PRAGMA " + pragma).fetchone()[0]])
        schema = db.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name").fetchall()
        for item in schema:
            record(["schema", *item])
        for _, name, kind, _, without_rowid, _ in sorted(db.execute("PRAGMA main.table_list")):
            if name in {"sqlite_schema", "sqlite_temp_schema"} or kind == "view":
                continue
            if kind != "table":
                raise ValueError(f"unsupported table kind {kind}")
            table = quote(name)
            cols = db.execute("SELECT name,pk FROM pragma_table_xinfo(?) ORDER BY cid", [name]).fetchall()
            by_name = {c.casefold() for c, _ in cols}
            alias = next((a for a in ("rowid", "_rowid_", "oid") if a not in by_name), None)
            record(["table", name])
            if without_rowid:
                order_by = ",".join(quote(c) for c, position in sorted(cols, key=lambda x: x[1]) if position)
                rows = db.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
            elif alias:
                rows = db.execute(f"SELECT {alias},* FROM {table} ORDER BY {alias}")
            else:
                raise ValueError("all implicit rowid aliases shadowed")
            for row in rows:
                record(row)
        db.close()
    return digest.hexdigest()


if __name__ == "__main__":
    print(json.dumps({name: database_digest(name) for name in sys.argv[1:]}))
