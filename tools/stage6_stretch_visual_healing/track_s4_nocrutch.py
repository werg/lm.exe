"""Track S4-B: Multi-Subsystem Crash & Corrupt-State Self-Healing Without Crutches (`NoCrutchTransformEnv`).

Harvests 12 REAL multi-file permissive OSS repositories (`>= 20` files each across Python, Go,
JavaScript, Ruby, and PHP) routed through `NoCrutchTransformEnv` (`kind="no_crutch_transform_cli"`,
`public_cases=[]`), where every hidden `private_case` places realistic corrupted/truncated/crashed
runtime artifacts on disk (SQLite WAL/schema/leases, torn CRC32 WAL/Bitcask segments, truncated
TAR/ZIP archives, torn INI/dotenv configs, expired/corrupt lockfiles, cross-subsystem SQLite+ZIP
bundles) and verifies BOTH semantic JSON recovery reports AND exact repaired disk/SQLite world state
(`world_sha256`) LIVE inside Bubblewrap!

Strict guarantees:
  - Strictly sequential (`--workers 1`), `OMP_NUM_THREADS=1`, `MAKEFLAGS=-j1`, `GOMAXPROCS=1`.
  - Ephemeral shallow clone (`--depth 1`) into `_work/` with IMMEDIATE `shutil.rmtree` after packing.
  - Zero synthetic toy repos: full real multi-file permissive OSS repo (`>= 20` files) in `src://`.
  - Zero `// BUG:` / `# BUG:` / `/* BUG` comments.
  - Zero crutches (`public_cases=[]`): teacher authors `scratch://self_test.py` and runs `repo.run_self_test`.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import tarfile
import tempfile
import time
from typing import Any, Callable
import zipfile
import zlib

from .common import (
    LINEAGE,
    OUT_DIR,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    count_tree_scale,
    dir_has_bug_comment,
    load_excluded_repos,
    load_jsonl_checkpoint,
    normalize_repo_canon,
    observe_cli_case_local,
    pack_dir_to_workspace_tar_gz,
)

TRACK = "stage6_stretch_crash_self_healing"
SUBTRACK = "multifile_corrupt_state_no_crutch"

# Reserved S4-B slugs so S4-A git bugfix miner stays 100% repo-disjoint from S4-B
S4_NOCRUTCH_RESERVED_SLUGS: frozenset[str] = frozenset({
    "grantjenks/python-diskcache",
    "coleifer/huey",
    "pressly/goose",
    "nutsdb/nutsdb",
    "rosedblabs/rosedb",
    "DiffSK/configobj",
    "cthackers/adm-zip",
    "thephpleague/flysystem",
    "symfony/lock",
    "symfony/dotenv",
    "agronholm/cbor2",
    "thephpleague/csv",
})


def _make_sqlite_bytes(sql_statements: list[str]) -> bytes:
    with tempfile.TemporaryDirectory(prefix="s4nc_sq_") as td:
        p = Path(td) / "db.sqlite"
        conn = sqlite3.connect(str(p))
        try:
            for stmt in sql_statements:
                conn.execute(stmt)
            conn.commit()
        finally:
            conn.close()
        return p.read_bytes()


def _make_zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, raw in entries:
            zi = zipfile.ZipInfo(name, date_time=(2025, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)
    return buf.getvalue()


def _make_tar_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, raw in entries:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            ti.mode = 0o644
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(raw))
    return buf.getvalue()


def _crc_frame(key: bytes, val: bytes, flag: int = 0, *, corrupt_crc: bool = False) -> bytes:
    body = struct.pack(">IIB", len(key), len(val), flag) + key + val
    crc = zlib.crc32(body) & 0xFFFFFFFF
    if corrupt_crc:
        crc ^= 0xDEADBEEF
    return struct.pack(">I", crc) + body


# ============================================================================
# 1. grantjenks/python-diskcache — SQLite Cache Index + Shard + Stale Lock
# ============================================================================
def _spec_diskcache() -> dict[str, Any]:
    db1 = _make_sqlite_bytes([
        "CREATE TABLE Cache (key TEXT PRIMARY KEY, filename TEXT, size INTEGER, sha256 TEXT)",
        f"INSERT INTO Cache VALUES ('k1', 'shards/a.bin', 5, '{hashlib.sha256(b'hello').hexdigest()}')",
        f"INSERT INTO Cache VALUES ('k2', 'shards/missing.bin', 9, '{hashlib.sha256(b'missing!!').hexdigest()}')",
        f"INSERT INTO Cache VALUES ('k3', 'shards/corrupt.bin', 5, '{hashlib.sha256(b'valid').hexdigest()}')",
    ])
    db2 = _make_sqlite_bytes([
        "CREATE TABLE Cache (key TEXT PRIMARY KEY, filename TEXT, size INTEGER, sha256 TEXT)",
        f"INSERT INTO Cache VALUES ('alpha', 'shards/x.bin', 3, '{hashlib.sha256(b'xyz').hexdigest()}')",
    ])
    cases = [
        {
            "files": {
                "cache.db": db1,
                "shards/a.bin": b"hello",
                "shards/corrupt.bin": b"XXXXX",
                "shards/orphan.bin": b"stale-data",
                "shards/partial.tmp": b"half-written",
                "cache.lock": b"pid=99999\n",
            },
            "sqlite_databases": ["cache.db"],
        },
        {
            "files": {
                "cache.db": db2,
                "shards/x.bin": b"xyz",
                "shards/dangling.tmp": b"temp",
            },
            "sqlite_databases": ["cache.db"],
        },
        {
            "files": {
                "cache.db": db2,
                "shards/x.bin": b"xyz",
            },
            "sqlite_databases": ["cache.db"],
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import hashlib, json, os, sqlite3
from pathlib import Path

def main() -> None:
    root = Path(".")
    lock_removed = False
    lock_p = root / "cache.lock"
    if lock_p.exists():
        lock_p.unlink()
        lock_removed = True

    conn = sqlite3.connect("cache.db")
    cur = conn.cursor()
    rows = cur.execute("SELECT key, filename, size, sha256 FROM Cache ORDER BY key").fetchall()
    kept_keys, purged_keys = [], []
    referenced = set()
    for key, fname, size, expected_sha in rows:
        fp = root / fname
        if fp.is_file():
            raw = fp.read_bytes()
            if len(raw) == size and hashlib.sha256(raw).hexdigest() == expected_sha:
                kept_keys.append(key)
                referenced.add(fp.resolve())
                continue
            fp.unlink()
        cur.execute("DELETE FROM Cache WHERE key = ?", (key,))
        purged_keys.append(key)
    conn.commit()
    conn.close()

    removed_orphans = []
    shards = root / "shards"
    if shards.is_dir():
        for p in sorted(shards.rglob("*")):
            if p.is_file() and p.resolve() not in referenced:
                removed_orphans.append(p.relative_to(root).as_posix())
                p.unlink()

    print(json.dumps({
        "lock_removed": lock_removed,
        "kept_keys": sorted(kept_keys),
        "purged_keys": sorted(purged_keys),
        "removed_orphans": sorted(removed_orphans),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import hashlib, json, os, sqlite3, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / "shards").mkdir()
    (w / "shards/ok.bin").write_bytes(b"abc")
    (w / "shards/bad.bin").write_bytes(b"zzz")
    (w / "shards/orphan.tmp").write_bytes(b"tmp")
    (w / "cache.lock").write_text("stale")
    conn = sqlite3.connect(w / "cache.db")
    conn.execute("CREATE TABLE Cache (key TEXT PRIMARY KEY, filename TEXT, size INTEGER, sha256 TEXT)")
    conn.execute("INSERT INTO Cache VALUES ('ok', 'shards/ok.bin', 3, ?)", (hashlib.sha256(b"abc").hexdigest(),))
    conn.execute("INSERT INTO Cache VALUES ('bad', 'shards/bad.bin', 3, ?)", (hashlib.sha256(b"abc").hexdigest(),))
    conn.commit(); conn.close()
    res = subprocess.run(cli, cwd=td, text=True, capture_output=True, check=True)
    out = json.loads(res.stdout)
    assert out["kept_keys"] == ["ok"] and out["purged_keys"] == ["bad"]
    assert out["lock_removed"] is True and not (w / "cache.lock").exists()
    assert not (w / "shards/orphan.tmp").exists() and not (w / "shards/bad.bin").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "grantjenks/python-diskcache",
        "language": "python",
        "task_id": "s6vh-s4b-nc-python-diskcache-heal",
        "read_files": ["diskcache/core.py", "diskcache/fanout.py", "README.rst"],
        "prompt": (
            "You are inspecting the real multi-file `grantjenks/python-diskcache` repository under `src://`.\n"
            "Build a multi-subsystem crash-recovery CLI `dst://cli.py` (no public test cases are provided; "
            "write your own `scratch://self_test.py` and run `repo.run_self_test`) that heals a crashed diskcache "
            "working directory (`.`):\n"
            "1. Remove stale `cache.lock` if present.\n"
            "2. Open SQLite `cache.db` (table `Cache(key, filename, size, sha256)`). For every row, verify "
            "`filename` exists, matches `size`, and matches `sha256`. Delete invalid/missing rows from `Cache` "
            "and unlink corrupted shard files.\n"
            "3. Remove all unreferenced/orphaned files and `.tmp` partial files under `shards/`.\n"
            "4. Emit JSON on stdout: `{\"lock_removed\": bool, \"kept_keys\": [...], \"purged_keys\": [...], \"removed_orphans\": [...]}` (all lists sorted)."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 2. coleifer/huey — SQLite Task Queue Lease Expiry + Corrupt Payload Quarantine
# ============================================================================
def _spec_huey() -> dict[str, Any]:
    db1 = _make_sqlite_bytes([
        "CREATE TABLE tasks (id INTEGER PRIMARY KEY, status TEXT, lease_until INTEGER, payload TEXT)",
        "INSERT INTO tasks VALUES (1, 'running', 1000, '{\"fn\":\"send_email\",\"args\":[1]}')",
        "INSERT INTO tasks VALUES (2, 'running', 9999999999, '{\"fn\":\"active_job\"}')",
        "INSERT INTO tasks VALUES (3, 'queued', 0, '{truncated-json')",
        "INSERT INTO tasks VALUES (4, 'queued', 0, '{\"fn\":\"report\"}')",
        "INSERT INTO tasks VALUES (5, 'running', 500, 'NOT_JSON_AT_ALL')",
    ])
    db2 = _make_sqlite_bytes([
        "CREATE TABLE tasks (id INTEGER PRIMARY KEY, status TEXT, lease_until INTEGER, payload TEXT)",
        "INSERT INTO tasks VALUES (10, 'queued', 0, '{\"fn\":\"ok\"}')",
        "INSERT INTO tasks VALUES (11, 'done', 0, '{\"fn\":\"finished\"}')",
    ])
    cases = [
        {
            "argv": ["--now", "2000"],
            "files": {"huey.db": db1, "worker.pid": b"4321\n"},
            "sqlite_databases": ["huey.db"],
        },
        {
            "argv": ["--now", "2000"],
            "files": {"huey.db": db2},
            "sqlite_databases": ["huey.db"],
        },
        {
            "argv": ["--now", "100"],
            "files": {"huey.db": db1, "worker.pid": b"dead\n"},
            "sqlite_databases": ["huey.db"],
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import argparse, json, sqlite3
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", type=int, required=True)
    args = ap.parse_args()

    pid_cleaned = False
    pidf = Path("worker.pid")
    if pidf.exists():
        pidf.unlink()
        pid_cleaned = True

    conn = sqlite3.connect("huey.db")
    cur = conn.cursor()
    rows = cur.execute("SELECT id, status, lease_until, payload FROM tasks ORDER BY id").fetchall()
    requeued, quarantined, active_running = [], [], []
    q_lines = []
    for tid, status, lease_until, payload in rows:
        valid_json = False
        try:
            obj = json.loads(payload)
            valid_json = isinstance(obj, dict) and "fn" in obj
        except Exception:
            valid_json = False

        if not valid_json and status in ("queued", "running"):
            cur.execute("DELETE FROM tasks WHERE id = ?", (tid,))
            quarantined.append(tid)
            q_lines.append(json.dumps({"id": tid, "status": status, "raw": payload}, sort_keys=True))
        elif status == "running":
            if lease_until <= args.now:
                cur.execute("UPDATE tasks SET status = 'queued', lease_until = 0 WHERE id = ?", (tid,))
                requeued.append(tid)
            else:
                active_running.append(tid)
    conn.commit()
    conn.close()

    if q_lines:
        Path("quarantine.jsonl").write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "pid_cleaned": pid_cleaned,
        "requeued_ids": requeued,
        "quarantined_ids": quarantined,
        "active_running_ids": active_running,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, sqlite3, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / "worker.pid").write_text("123")
    conn = sqlite3.connect(w / "huey.db")
    conn.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY, status TEXT, lease_until INTEGER, payload TEXT)")
    conn.execute("INSERT INTO tasks VALUES (1, 'running', 50, '{\"fn\":\"a\"}')")
    conn.execute("INSERT INTO tasks VALUES (2, 'queued', 0, '{bad')")
    conn.commit(); conn.close()
    out = json.loads(subprocess.check_output([*cli, "--now", "100"], cwd=td, text=True))
    assert out["requeued_ids"] == [1] and out["quarantined_ids"] == [2]
    assert (w / "quarantine.jsonl").is_file() and not (w / "worker.pid").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "coleifer/huey",
        "language": "python",
        "task_id": "s6vh-s4b-nc-python-huey-queue-heal",
        "read_files": ["huey/storage.py", "huey/api.py", "huey/consumer.py"],
        "prompt": (
            "You are inspecting the real multi-file `coleifer/huey` task queue repository under `src://`.\n"
            "Implement `dst://cli.py` accepting `--now <int>` (no public test cases; author `scratch://self_test.py`) "
            "to recover a crashed SQLite task queue in `.`:\n"
            "1. Remove stale `worker.pid` if present.\n"
            "2. Open `huey.db` (`tasks(id, status, lease_until, payload)`). For `queued`/`running` rows whose "
            "`payload` is not a valid JSON object containing key `\"fn\"`, delete them from `tasks` and write sorted-by-id "
            "JSONL records `{\"id\": id, \"raw\": payload, \"status\": status}` to `quarantine.jsonl` (only create file if non-empty).\n"
            "3. For remaining `running` rows with `lease_until <= now`, reset `status='queued', lease_until=0` and record in `requeued_ids`; "
            "keep unexpired `running` rows in `active_running_ids`.\n"
            "4. Emit JSON: `{\"active_running_ids\": [...], \"pid_cleaned\": bool, \"quarantined_ids\": [...], \"requeued_ids\": [...]}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 3. pressly/goose — Interrupted SQLite Migration Dirty-Version & Forward Replay
# ============================================================================
def _spec_goose() -> dict[str, Any]:
    db_dirty = _make_sqlite_bytes([
        "CREATE TABLE goose_db_version (id INTEGER PRIMARY KEY AUTOINCREMENT, version_id INTEGER NOT NULL, is_applied INTEGER NOT NULL)",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL)",
        "INSERT INTO goose_db_version (version_id, is_applied) VALUES (1, 1)",
        "INSERT INTO goose_db_version (version_id, is_applied) VALUES (2, 0)",
    ])
    db_clean = _make_sqlite_bytes([
        "CREATE TABLE goose_db_version (id INTEGER PRIMARY KEY AUTOINCREMENT, version_id INTEGER NOT NULL, is_applied INTEGER NOT NULL)",
        "INSERT INTO goose_db_version (version_id, is_applied) VALUES (1, 1)",
    ])
    mig1 = b"-- +goose Up\nCREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);\n-- +goose Down\nDROP TABLE users;\n"
    mig2 = b"-- +goose Up\nCREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY, user_id INTEGER);\n-- +goose Down\nDROP TABLE sessions;\n"
    mig3 = b"-- +goose Up\nCREATE TABLE IF NOT EXISTS audit_log (id INTEGER PRIMARY KEY, event TEXT);\n-- +goose Down\nDROP TABLE audit_log;\n"
    cases = [
        {
            "files": {
                "app.db": db_dirty,
                "migrate.lock": b"crashed\n",
                "migrations/00001_users.sql": mig1,
                "migrations/00002_sessions.sql": mig2,
                "migrations/00003_audit.sql": mig3,
            },
            "sqlite_databases": ["app.db"],
        },
        {
            "files": {
                "app.db": db_clean,
                "migrations/00001_users.sql": mig1,
                "migrations/00002_sessions.sql": mig2,
            },
            "sqlite_databases": ["app.db"],
        },
        {
            "files": {
                "app.db": db_dirty,
                "migrations/00001_users.sql": mig1,
                "migrations/00002_sessions.sql": mig2,
            },
            "sqlite_databases": ["app.db"],
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import json, re, sqlite3
from pathlib import Path

def parse_up_sql(text: str) -> str:
    lines = text.splitlines()
    in_up = False
    out = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("-- +goose Up"):
            in_up = True
            continue
        if s.startswith("-- +goose Down"):
            in_up = False
            continue
        if in_up:
            out.append(ln)
    return "\n".join(out).strip()

def main() -> None:
    lock_removed = False
    lp = Path("migrate.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    dirty = [r[0] for r in cur.execute("SELECT version_id FROM goose_db_version WHERE is_applied = 0 ORDER BY version_id").fetchall()]
    if dirty:
        cur.execute("DELETE FROM goose_db_version WHERE is_applied = 0")
        conn.commit()
    applied_set = {r[0] for r in cur.execute("SELECT version_id FROM goose_db_version WHERE is_applied = 1").fetchall()}

    migs = []
    for p in sorted(Path("migrations").glob("*.sql")):
        m = re.match(r"^(\d+)_", p.name)
        if m:
            migs.append((int(m.group(1)), p))
    migs.sort(key=lambda x: x[0])

    newly_applied = []
    for ver, p in migs:
        if ver in applied_set:
            continue
        sql = parse_up_sql(p.read_text(encoding="utf-8"))
        if sql:
            cur.executescript(sql)
        cur.execute("INSERT INTO goose_db_version (version_id, is_applied) VALUES (?, 1)", (ver,))
        conn.commit()
        newly_applied.append(ver)
        applied_set.add(ver)

    final_version = max(applied_set) if applied_set else 0
    conn.close()
    print(json.dumps({
        "lock_removed": lock_removed,
        "cleared_dirty_versions": dirty,
        "newly_applied_versions": newly_applied,
        "final_version": final_version,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, sqlite3, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / "migrations").mkdir()
    (w / "migrations/00001_init.sql").write_text("-- +goose Up\nCREATE TABLE IF NOT EXISTS t1 (id INT);\n-- +goose Down\nDROP TABLE t1;\n")
    (w / "migrations/00002_next.sql").write_text("-- +goose Up\nCREATE TABLE IF NOT EXISTS t2 (id INT);\n-- +goose Down\nDROP TABLE t2;\n")
    (w / "migrate.lock").write_text("stale")
    conn = sqlite3.connect(w / "app.db")
    conn.execute("CREATE TABLE goose_db_version (id INTEGER PRIMARY KEY AUTOINCREMENT, version_id INTEGER NOT NULL, is_applied INTEGER NOT NULL)")
    conn.execute("INSERT INTO goose_db_version (version_id, is_applied) VALUES (1, 1), (2, 0)")
    conn.commit(); conn.close()
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out == {"cleared_dirty_versions": [2], "final_version": 2, "lock_removed": True, "newly_applied_versions": [2]}
print("SELF_TEST_OK")
'''
    return {
        "slug": "pressly/goose",
        "language": "go",
        "task_id": "s6vh-s4b-nc-go-goose-migration-heal",
        "read_files": ["migration_sql.go", "up.go", "goose.go"],
        "prompt": (
            "You are inspecting the real multi-file Go `pressly/goose` SQL migration repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to heal an interrupted "
            "SQLite migration directory in `.`:\n"
            "1. Remove stale `migrate.lock` if present.\n"
            "2. In SQLite `app.db`, find and remove all dirty rows (`is_applied = 0`) in `goose_db_version`.\n"
            "3. Parse `-- +goose Up` sections from `migrations/<NNNNN>_*.sql` in ascending numeric version order; "
            "for every version not yet recorded with `is_applied = 1`, execute its Up SQL and insert `(version_id, 1)`.\n"
            "4. Emit JSON: `{\"cleared_dirty_versions\": [...], \"final_version\": int, \"lock_removed\": bool, \"newly_applied_versions\": [...]}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 4. nutsdb/nutsdb — Bitcask Append-Only Datafile CRC32 Torn-Tail Compaction
# ============================================================================
def _spec_nutsdb() -> dict[str, Any]:
    seg0 = _crc_frame(b"user:1", b"alice") + _crc_frame(b"user:2", b"bob") + _crc_frame(b"user:1", b"alice-v2")
    seg1_torn = (
        _crc_frame(b"user:2", b"", flag=1)  # tombstone delete
        + _crc_frame(b"user:3", b"carol")
        + _crc_frame(b"bad", b"corrupt", corrupt_crc=True)
        + _crc_frame(b"user:4", b"dave")[:9]  # torn tail
    )
    seg_clean = _crc_frame(b"k1", b"v1") + _crc_frame(b"k2", b"v2")
    cases = [
        {"files": {"data/0.dat": seg0, "data/1.dat": seg1_torn, "nutsdb.lock": b"locked\n"}},
        {"files": {"data/0.dat": seg_clean}},
        {"files": {"data/0.dat": _crc_frame(b"x", b"1") + b"\x00\x01\x02"}},
    ]
    gold_cli = r'''#!/usr/bin/env python3
import json, struct, zlib
from pathlib import Path

def main() -> None:
    lock_removed = False
    lp = Path("nutsdb.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    data_dir = Path("data")
    live = {}
    valid_records = 0
    corrupt_records = 0
    truncated_bytes = 0

    for seg in sorted(data_dir.glob("*.dat"), key=lambda p: int(p.stem)):
        raw = seg.read_bytes()
        pos = 0
        n = len(raw)
        while pos < n:
            if pos + 13 > n:
                truncated_bytes += n - pos
                break
            crc, klen, vlen, flag = struct.unpack(">IIIB", raw[pos:pos + 13])
            rec_len = 13 + klen + vlen
            if pos + rec_len > n:
                truncated_bytes += n - pos
                break
            body = raw[pos + 4:pos + rec_len]
            if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                corrupt_records += 1
                pos += rec_len
                continue
            key = raw[pos + 13:pos + 13 + klen].decode("utf-8")
            val = raw[pos + 13 + klen:pos + rec_len].decode("utf-8")
            valid_records += 1
            if flag == 1:
                live.pop(key, None)
            else:
                live[key] = val
            pos += rec_len
        seg.unlink()

    out_buf = bytearray()
    for k in sorted(live):
        kb, vb = k.encode("utf-8"), live[k].encode("utf-8")
        body = struct.pack(">IIB", len(kb), len(vb), 0) + kb + vb
        out_buf.extend(struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF) + body)
    (data_dir / "compacted.dat").write_bytes(bytes(out_buf))
    Path("manifest.json").write_text(json.dumps({"live_keys": sorted(live), "count": len(live)}, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({
        "lock_removed": lock_removed,
        "valid_records": valid_records,
        "corrupt_records": corrupt_records,
        "truncated_bytes": truncated_bytes,
        "live": live,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, struct, subprocess, sys, tempfile, zlib
from pathlib import Path
def frame(k, v, f=0, bad=False):
    b = struct.pack(">IIB", len(k), len(v), f) + k + v
    c = (zlib.crc32(b) & 0xFFFFFFFF) ^ (0x1234 if bad else 0)
    return struct.pack(">I", c) + b
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td); (w / "data").mkdir()
    (w / "nutsdb.lock").write_text("x")
    (w / "data/0.dat").write_bytes(frame(b"a", b"1") + frame(b"b", b"2", bad=True) + b"\x00\x01")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["live"] == {"a": "1"} and out["corrupt_records"] == 1 and out["truncated_bytes"] == 2
    assert (w / "data/compacted.dat").is_file() and not (w / "nutsdb.lock").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "nutsdb/nutsdb",
        "language": "go",
        "task_id": "s6vh-s4b-nc-go-nutsdb-wal-compact",
        "read_files": ["datafile.go", "entry.go", "db.go"],
        "prompt": (
            "You are inspecting the real multi-file Go `nutsdb/nutsdb` Bitcask KV store repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to recover and compact "
            "append-only datafiles under `data/*.dat` (ordered by integer stem):\n"
            "- Binary record format: big-endian `[crc32:u32][klen:u32][vlen:u32][flag:u8][key:klen][val:vlen]`, "
            "where `crc32 = zlib.crc32(bytes[4:]) & 0xFFFFFFFF`, `flag=0` is PUT, `flag=1` is DELETE tombstone.\n"
            "- Remove stale `nutsdb.lock` if present.\n"
            "- Scan each segment sequentially: stop segment on truncated header/payload (tally `truncated_bytes`), "
            "skip CRC-mismatched records (tally `corrupt_records`), replay valid PUT/DELETE records.\n"
            "- Delete old `data/*.dat`, write sorted live PUT records to `data/compacted.dat`, write "
            "`manifest.json` (`{\"count\": N, \"live_keys\": [...]}`), and print JSON summary: "
            "`{\"corrupt_records\": int, \"live\": {...}, \"lock_removed\": bool, \"truncated_bytes\": int, \"valid_records\": int}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 5. rosedblabs/rosedb — Multi-Segment WAL Chunk Replay + Hint Index Rebuild
# ============================================================================
def _spec_rosedb() -> dict[str, Any]:
    def wal_chunk(payload: bytes, *, bad: bool = False) -> bytes:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        if bad:
            crc ^= 0x55555555
        return struct.pack("<II", len(payload), crc) + payload

    w1 = wal_chunk(b'{"seq":1,"op":"put","k":"cfg","v":"v1"}') + wal_chunk(b'{"seq":2,"op":"put","k":"mode","v":"fast"}')
    w2 = wal_chunk(b'{"seq":3,"op":"put","k":"cfg","v":"v2"}') + wal_chunk(b'{"seq":4,"op":"put","k":"x","v":"y"}')[:12]
    w3 = wal_chunk(b'{"seq":1,"op":"put","k":"a","v":"1"}') + wal_chunk(b'{"seq":2,"op":"del","k":"a"}')
    cases = [
        {"files": {"wal/00001.wal": w1, "wal/00002.wal": w2, "wal/00003.wal.tmp": b"partial", "hint.idx": b"stale\n"}},
        {"files": {"wal/00001.wal": w3, "hint.idx": b""}},
        {"files": {"wal/00001.wal": wal_chunk(b'{"seq":1,"op":"put","k":"ok","v":"yes"}') + wal_chunk(b'{"seq":2,"op":"put","k":"bad","v":"no"}', bad=True)}},
    ]
    gold_cli = r'''#!/usr/bin/env python3
import json, struct, zlib
from pathlib import Path

def main() -> None:
    wal_dir = Path("wal")
    removed_tmps = []
    for tp in sorted(wal_dir.glob("*.tmp")):
        removed_tmps.append(tp.name)
        tp.unlink()

    state = {}
    hints = []
    dropped_chunks = 0
    for wp in sorted(wal_dir.glob("*.wal")):
        raw = wp.read_bytes()
        pos = 0
        valid_end = 0
        n = len(raw)
        while pos + 8 <= n:
            ln, crc = struct.unpack("<II", raw[pos:pos + 8])
            if pos + 8 + ln > n:
                dropped_chunks += 1
                break
            payload = raw[pos + 8:pos + 8 + ln]
            if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
                dropped_chunks += 1
                break
            rec = json.loads(payload.decode("utf-8"))
            if rec["op"] == "put":
                state[rec["k"]] = rec["v"]
                hints.append({"file": wp.name, "offset": pos, "key": rec["k"], "seq": rec["seq"]})
            elif rec["op"] == "del":
                state.pop(rec["k"], None)
            pos += 8 + ln
            valid_end = pos
        if pos < n and pos + 8 > n:
            dropped_chunks += 1
        if valid_end < n:
            wp.write_bytes(raw[:valid_end])

    live_hints = [h for h in hints if h["key"] in state]
    Path("hint.idx").write_text(
        "".join(json.dumps(h, sort_keys=True) + "\n" for h in live_hints),
        encoding="utf-8",
    )
    print(json.dumps({
        "removed_tmps": removed_tmps,
        "dropped_chunks": dropped_chunks,
        "state": state,
        "hint_count": len(live_hints),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, struct, subprocess, sys, tempfile, zlib
from pathlib import Path
def chunk(b): return struct.pack("<II", len(b), zlib.crc32(b) & 0xFFFFFFFF) + b
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td); (w / "wal").mkdir()
    (w / "wal/00001.wal").write_bytes(chunk(b'{"seq":1,"op":"put","k":"a","v":"1"}') + b"\x10\x00\x00\x00")
    (w / "wal/00002.wal.tmp").write_bytes(b"junk")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["state"] == {"a": "1"} and out["dropped_chunks"] == 1 and out["removed_tmps"] == ["00002.wal.tmp"]
    assert not (w / "wal/00002.wal.tmp").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "rosedblabs/rosedb",
        "language": "go",
        "task_id": "s6vh-s4b-nc-go-rosedb-wal-hint-heal",
        "read_files": ["db.go", "batch.go", "merge.go"],
        "prompt": (
            "You are inspecting the real multi-file Go `rosedblabs/rosedb` WAL storage engine under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to heal multi-segment "
            "WAL files under `wal/*.wal`:\n"
            "- Delete any abandoned `wal/*.tmp` files and list their basenames in `removed_tmps`.\n"
            "- Each `.wal` file contains little-endian `[len:u32][crc32:u32][utf8_json_payload]` chunks. "
            "Stop reading a segment at the first truncated or CRC-mismatched chunk (increment `dropped_chunks`) and "
            "truncate that `.wal` file on disk to the last valid byte offset.\n"
            "- Replay `put`/`del` ops into `state`, rebuild `hint.idx` with JSONL lines "
            "`{\"file\": name, \"key\": k, \"offset\": pos, \"seq\": seq}` for puts whose key remains live in `state`.\n"
            "- Emit JSON: `{\"dropped_chunks\": int, \"hint_count\": int, \"removed_tmps\": [...], \"state\": {...}}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 6. DiffSK/configobj — Torn INI Config + Checksummed Backup & Lock Recovery
# ============================================================================
def _spec_configobj() -> dict[str, Any]:
    good_ini = b"[server]\nhost = 127.0.0.1\nport = 8080\n\n[db]\nwal = true\n"
    good_sha = hashlib.sha256(good_ini).hexdigest().encode("utf-8") + b"\n"
    torn_ini = b"[server]\nhost = 127.0.0.1\nport = "
    cases = [
        {
            "files": {
                "service.ini": torn_ini,
                "service.ini.bak": good_ini,
                "service.ini.sha256": good_sha,
                "service.ini.tmp": b"[server]\nhost = half",
                "service.ini.lock": b"pid=77\n",
            }
        },
        {
            "files": {
                "service.ini": good_ini,
                "service.ini.bak": b"[server]\nhost = old\n",
                "service.ini.sha256": good_sha,
            }
        },
        {
            "files": {
                "service.ini": b"[app]\nname = demo\n# comment\nbroken_line_without_eq\nretries = 3\n",
                "service.ini.lock": b"stale\n",
            }
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import configparser, hashlib, json
from pathlib import Path

def parse_strict_ini(text: str) -> dict[str, dict[str, str]] | None:
    cp = configparser.ConfigParser()
    try:
        cp.read_string(text)
    except Exception:
        return None
    out = {}
    for sec in sorted(cp.sections()):
        out[sec] = {}
        for k, v in sorted(cp.items(sec)):
            if v == "":
                return None
            out[sec][k] = v
    return out if out else None

def format_ini(data: dict[str, dict[str, str]]) -> str:
    blocks = []
    for sec in sorted(data):
        lines = [f"[{sec}]"]
        for k in sorted(data[sec]):
            lines.append(f"{k} = {data[sec][k]}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"

def salvage_ini(text: str) -> tuple[dict[str, dict[str, str]], int]:
    cur_sec = "default"
    out: dict[str, dict[str, str]] = {}
    dropped = 0
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("#", ";")):
            continue
        if s.startswith("[") and s.endswith("]") and len(s) > 2:
            cur_sec = s[1:-1].strip()
            out.setdefault(cur_sec, {})
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                out.setdefault(cur_sec, {})[k] = v
                continue
        dropped += 1
    return out, dropped

def main() -> None:
    cleaned = []
    for name in ("service.ini.lock", "service.ini.tmp"):
        p = Path(name)
        if p.exists():
            p.unlink()
            cleaned.append(name)

    ini_p = Path("service.ini")
    bak_p = Path("service.ini.bak")
    sha_p = Path("service.ini.sha256")
    expected_sha = sha_p.read_text(encoding="utf-8").strip() if sha_p.is_file() else None

    primary_raw = ini_p.read_bytes()
    source = "primary"
    dropped_lines = 0
    if expected_sha and hashlib.sha256(primary_raw).hexdigest() == expected_sha:
        parsed = parse_strict_ini(primary_raw.decode("utf-8"))
        assert parsed is not None
        data = parsed
    elif expected_sha and bak_p.is_file() and hashlib.sha256(bak_p.read_bytes()).hexdigest() == expected_sha:
        parsed = parse_strict_ini(bak_p.read_text(encoding="utf-8"))
        assert parsed is not None
        data = parsed
        source = "backup"
    else:
        data, dropped_lines = salvage_ini(primary_raw.decode("utf-8", errors="replace"))
        source = "salvaged"

    canon = format_ini(data)
    ini_p.write_text(canon, encoding="utf-8")
    if sha_p.exists() or source == "salvaged":
        sha_p.write_text(hashlib.sha256(canon.encode("utf-8")).hexdigest() + "\n", encoding="utf-8")

    print(json.dumps({
        "cleaned_artifacts": sorted(cleaned),
        "dropped_lines": dropped_lines,
        "sections": data,
        "source": source,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    bak = b"[server]\nhost = 127.0.0.1\nport = 8080\n"
    (w / "service.ini").write_bytes(b"[server]\nport = ")
    (w / "service.ini.bak").write_bytes(bak)
    (w / "service.ini.sha256").write_text(hashlib.sha256(bak).hexdigest() + "\n")
    (w / "service.ini.lock").write_text("stale")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["source"] == "backup" and out["sections"]["server"]["port"] == "8080"
    assert not (w / "service.ini.lock").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "DiffSK/configobj",
        "language": "python",
        "task_id": "s6vh-s4b-nc-python-configobj-heal",
        "read_files": ["src/configobj/__init__.py", "src/configobj/validate.py", "README.md"],
        "prompt": (
            "You are inspecting the real multi-file Python `DiffSK/configobj` INI configuration repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to recover a torn INI config in `.`:\n"
            "1. Remove stale `service.ini.lock` and `service.ini.tmp` if present (record names in `cleaned_artifacts`).\n"
            "2. If `service.ini.sha256` exists: prefer `service.ini` if its SHA-256 matches (`source=\"primary\"`), "
            "else restore from `service.ini.bak` if its SHA-256 matches (`source=\"backup\"`).\n"
            "3. Otherwise salvage valid `[section]` and non-empty `key = value` lines from `service.ini` (`source=\"salvaged\"`, counting invalid lines in `dropped_lines`).\n"
            "4. Write canonical sorted INI to `service.ini`, update `service.ini.sha256` with the new SHA-256 + newline, "
            "and emit JSON: `{\"cleaned_artifacts\": [...], \"dropped_lines\": int, \"sections\": {...}, \"source\": str}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 7. cthackers/adm-zip — Corrupt ZIP Entry + Path Traversal + Lock Salvage
# ============================================================================
def _spec_admzip() -> dict[str, Any]:
    z_base = bytearray(_make_zip_bytes([
        ("docs/readme.txt", b"hello world\n"),
        ("data/bad.txt", b"PAYLOAD_TO_CORRUPT_1234567890"),
        ("../evil.txt", b"escape"),
    ]))
    # Corrupt stored CRC of data/bad.txt inside both local header and central directory
    # by flipping a byte inside the compressed payload!
    idx_bad = z_base.find(b"data/bad.txt")
    if idx_bad > 0:
        # Flip byte right after filename in local file entry
        off = idx_bad + len(b"data/bad.txt") + 2
        if off < len(z_base):
            z_base[off] ^= 0xFF
    z_clean = _make_zip_bytes([("a.txt", b"alpha"), ("b.txt", b"beta")])
    cases = [
        {"files": {"input.zip": bytes(z_base), ".extract.lock": b"1\n"}},
        {"files": {"input.zip": z_clean}},
        {"files": {"input.zip": _make_zip_bytes([("/abs/path.txt", b"no"), ("safe/ok.json", b'{"ok":true}')])}},
    ]
    gold_cli = r'''#!/usr/bin/env python3
import io, json, posixpath, zipfile
from pathlib import Path

def is_safe_member(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name:
        return False
    norm = posixpath.normpath(name)
    return norm != "." and not norm.startswith("../") and norm != ".."

def main() -> None:
    lock_removed = False
    lp = Path(".extract.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    salvaged = {}
    dropped = []
    with zipfile.ZipFile("input.zip", "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not is_safe_member(info.filename):
                dropped.append({"name": info.filename, "reason": "unsafe_path"})
                continue
            try:
                raw = zf.read(info.filename)
                salvaged[posixpath.normpath(info.filename)] = raw
            except Exception:
                dropped.append({"name": info.filename, "reason": "corrupt_entry"})

    with zipfile.ZipFile("recovered.zip", "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
        for name in sorted(salvaged):
            zi = zipfile.ZipInfo(name, date_time=(2025, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            out_zf.writestr(zi, salvaged[name])

    dropped.sort(key=lambda x: x["name"])
    Path("quarantine.json").write_text(json.dumps(dropped, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "lock_removed": lock_removed,
        "salvaged_files": sorted(salvaged),
        "dropped": dropped,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / ".extract.lock").write_text("x")
    with zipfile.ZipFile(w / "input.zip", "w") as zf:
        zf.writestr("ok.txt", b"hi")
        zf.writestr("../bad.txt", b"nope")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["salvaged_files"] == ["ok.txt"] and out["dropped"] == [{"name": "../bad.txt", "reason": "unsafe_path"}]
    assert (w / "recovered.zip").is_file() and not (w / ".extract.lock").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "cthackers/adm-zip",
        "language": "javascript",
        "task_id": "s6vh-s4b-nc-js-admzip-salvage",
        "read_files": ["adm-zip.js", "zipEntry.js", "zipFile.js"],
        "prompt": (
            "You are inspecting the real multi-file JavaScript `cthackers/adm-zip` ZIP archive repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to salvage `input.zip` in `.`:\n"
            "1. Remove stale `.extract.lock` if present.\n"
            "2. Inspect all file entries in `input.zip`: reject unsafe paths (absolute, backslash, or `..` traversal) with "
            "`reason=\"unsafe_path\"` and CRC/decompression failures with `reason=\"corrupt_entry\"`.\n"
            "3. Repack all valid entries sorted by normalized path into deterministic `recovered.zip` "
            "(ZIP_DEFLATED, `date_time=(2025, 1, 1, 0, 0, 0)`).\n"
            "4. Write sorted-by-name dropped list to `quarantine.json` and emit JSON: "
            "`{\"dropped\": [...], \"lock_removed\": bool, \"salvaged_files\": [...]}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 8. halostatue/minitar — Truncated POSIX TAR + Path-Traversal Salvage
# ============================================================================
def _spec_minitar() -> dict[str, Any]:
    t_full = _make_tar_bytes([
        ("cfg/app.toml", b"port = 8000\n"),
        ("../etc/passwd", b"blocked"),
        ("logs/run.txt", b"A" * 1200),
    ])
    # Truncate in the middle of the 3rd member!
    t_trunc = t_full[:512 * 5 + 100]
    t_clean = _make_tar_bytes([("hello.txt", b"world\n")])
    cases = [
        {"files": {"archive.tar": t_trunc, "archive.tar.part": b"partial"}},
        {"files": {"archive.tar": t_clean}},
        {"files": {"archive.tar": _make_tar_bytes([("/root/x", b"no"), ("ok/a.txt", b"1"), ("ok/b.txt", b"2")])}},
    ]
    gold_cli = r'''#!/usr/bin/env python3
import io, json, posixpath, tarfile
from pathlib import Path

def is_safe(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name:
        return False
    norm = posixpath.normpath(name)
    return norm != "." and norm != ".." and not norm.startswith("../")

def main() -> None:
    part_removed = False
    pp = Path("archive.tar.part")
    if pp.exists():
        pp.unlink()
        part_removed = True

    raw = Path("archive.tar").read_bytes()
    salvaged = {}
    rejected = []
    truncated = False
    pos = 0
    n = len(raw)
    while pos + 512 <= n:
        hdr = raw[pos:pos + 512]
        if hdr == b"\x00" * 512:
            break
        try:
            ti = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        except Exception:
            truncated = True
            break
        pos += 512
        data_end = pos + ti.size
        if data_end > n:
            rejected.append({"name": ti.name, "reason": "truncated"})
            truncated = True
            break
        payload = raw[pos:data_end]
        pos += ((ti.size + 511) // 512) * 512
        if ti.isfile():
            if not is_safe(ti.name):
                rejected.append({"name": ti.name, "reason": "unsafe_path"})
            else:
                salvaged[posixpath.normpath(ti.name)] = payload

    with tarfile.open("clean.tar", "w") as out_tf:
        for name in sorted(salvaged):
            b = salvaged[name]
            ti = tarfile.TarInfo(name=name)
            ti.size = len(b)
            ti.mode = 0o644
            ti.mtime = 0
            out_tf.addfile(ti, io.BytesIO(b))

    rejected.sort(key=lambda x: x["name"])
    Path("rejected.json").write_text(json.dumps(rejected, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "part_removed": part_removed,
        "truncated": truncated,
        "salvaged_files": sorted(salvaged),
        "rejected": rejected,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import io, json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for nm, b in [("ok.txt", b"hi"), ("../bad", b"no"), ("big.bin", b"X" * 900)]:
            ti = tarfile.TarInfo(nm); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
    (w / "archive.tar").write_bytes(buf.getvalue()[:512 * 5 + 50])
    (w / "archive.tar.part").write_bytes(b"p")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["salvaged_files"] == ["ok.txt"] and out["truncated"] is True and out["part_removed"] is True
    assert (w / "clean.tar").is_file() and not (w / "archive.tar.part").exists()
print("SELF_TEST_OK")
'''
    return {
        "slug": "thephpleague/flysystem",
        "language": "php",
        "task_id": "s6vh-s4b-nc-php-flysystem-tar-salvage",
        "read_files": ["src/Filesystem.php", "src/PathNormalizer.php", "src/WhitespacePathNormalizer.php"],
        "prompt": (
            "You are inspecting the real multi-file PHP `thephpleague/flysystem` virtual filesystem repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to salvage a potentially "
            "truncated `archive.tar` in `.`:\n"
            "1. Remove stale `archive.tar.part` if present.\n"
            "2. Walk 512-byte TAR headers sequentially: stop on zero block or malformed/truncated header/body "
            "(recording truncated member with `reason=\"truncated\"` and setting `truncated=true`), reject unsafe paths "
            "with `reason=\"unsafe_path\"`.\n"
            "3. Repack all valid safe files sorted by normalized path into deterministic `clean.tar` (`mode=0o644, mtime=0`).\n"
            "4. Write sorted rejected list to `rejected.json` and emit JSON: "
            "`{\"part_removed\": bool, \"rejected\": [...], \"salvaged_files\": [...], \"truncated\": bool}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 9. symfony/lock — Distributed Lockfile TTL Lease & Orphaned Transaction Healing
# ============================================================================
def _spec_symfony_lock() -> dict[str, Any]:
    tx1_body = json.dumps({"id": "tx-1", "delta": 50}, sort_keys=True)
    tx1 = json.dumps({"body": json.loads(tx1_body), "sha256": hashlib.sha256(tx1_body.encode()).hexdigest()})
    tx2 = json.dumps({"body": {"id": "tx-2", "delta": 25}, "sha256": "0" * 64})
    cases = [
        {
            "argv": ["--now", "5000"],
            "files": {
                "locks/job-a.lock": b'{"owner":"w1","expires_at":4000}',
                "locks/job-b.lock": b'{"owner":"w2","expires_at":9000}',
                "locks/job-c.lock": b'{"owner":"w3","expires_',
                "pending/01.txn": tx1.encode("utf-8"),
                "pending/02.txn": tx2.encode("utf-8"),
                "pending/03.txn": b"TRUNCATED",
            },
        },
        {
            "argv": ["--now", "5000"],
            "files": {
                "locks/live.lock": b'{"owner":"w9","expires_at":8000}',
                "pending/01.txn": tx1.encode("utf-8"),
            },
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", type=int, required=True)
    args = ap.parse_args()

    expired_locks, corrupt_locks, active_locks = [], [], []
    locks_dir = Path("locks")
    if locks_dir.is_dir():
        for lp in sorted(locks_dir.glob("*.lock")):
            try:
                obj = json.loads(lp.read_text(encoding="utf-8"))
                exp = int(obj["expires_at"])
            except Exception:
                corrupt_locks.append(lp.name)
                lp.unlink()
                continue
            if exp <= args.now:
                expired_locks.append(lp.name)
                lp.unlink()
            else:
                active_locks.append(lp.name)

    committed, rolled_back = [], []
    pend_dir = Path("pending")
    if pend_dir.is_dir():
        for tp in sorted(pend_dir.glob("*.txn")):
            try:
                obj = json.loads(tp.read_text(encoding="utf-8"))
                body = obj["body"]
                canon = json.dumps(body, sort_keys=True)
                if hashlib.sha256(canon.encode("utf-8")).hexdigest() == obj["sha256"]:
                    committed.append(body)
                else:
                    rolled_back.append(tp.name)
            except Exception:
                rolled_back.append(tp.name)
            tp.unlink()

    Path("ledger.json").write_text(json.dumps(committed, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "active_locks": active_locks,
        "expired_locks": expired_locks,
        "corrupt_locks": corrupt_locks,
        "committed_ids": [c["id"] for c in committed],
        "rolled_back_txns": rolled_back,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td); (w / "locks").mkdir(); (w / "pending").mkdir()
    (w / "locks/old.lock").write_text('{"owner":"a","expires_at":10}')
    (w / "locks/bad.lock").write_text('{broken')
    body = {"id": "t1", "delta": 1}
    sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (w / "pending/1.txn").write_text(json.dumps({"body": body, "sha256": sha}))
    (w / "pending/2.txn").write_text("bad")
    out = json.loads(subprocess.check_output([*cli, "--now", "100"], cwd=td, text=True))
    assert out["expired_locks"] == ["old.lock"] and out["corrupt_locks"] == ["bad.lock"]
    assert out["committed_ids"] == ["t1"] and out["rolled_back_txns"] == ["2.txn"]
print("SELF_TEST_OK")
'''
    return {
        "slug": "symfony/lock",
        "language": "php",
        "task_id": "s6vh-s4b-nc-php-symfony-lock-heal",
        "read_files": ["Lock.php", "Store/FlockStore.php", "Store/StoreFactory.php"],
        "prompt": (
            "You are inspecting the real multi-file PHP `symfony/lock` distributed locking repository under `src://`.\n"
            "Implement `dst://cli.py` accepting `--now <int>` (no public test cases; author `scratch://self_test.py`) "
            "to heal crashed worker lockfiles and pending transactions in `.`:\n"
            "1. Scan `locks/*.lock`: unlink invalid JSON (`corrupt_locks`) and locks with `expires_at <= now` (`expired_locks`); "
            "preserve unexpired locks (`active_locks`).\n"
            "2. Scan `pending/*.txn` in sorted filename order: verify `sha256 == sha256(json.dumps(body, sort_keys=True))`. "
            "Collect valid `body` entries into `ledger.json`, record invalid/corrupt filenames in `rolled_back_txns`, and unlink all processed `.txn` files.\n"
            "3. Emit JSON: `{\"active_locks\": [...], \"committed_ids\": [...], \"corrupt_locks\": [...], \"expired_locks\": [...], \"rolled_back_txns\": [...]}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 10. symfony/dotenv — Multi-File Torn .env + Backup Fallback & Merge Healing
# ============================================================================
def _spec_symfony_dotenv() -> dict[str, Any]:
    cases = [
        {
            "files": {
                ".env": b"APP_ENV=prod\r\nPORT=8080\r\nDB_HOST=localhost\r\n",
                ".env.local": b"PORT=9090\nBROKEN=\"unterminated",
                ".env.local.bak": b"PORT=9000\nDEBUG=false\n",
                ".env.lock": b"1\n",
            }
        },
        {
            "files": {
                ".env": b"A=1\nB=\"two\"\n",
                ".env.local": b"B=override\nC=3\n",
            }
        },
        {
            "files": {
                ".env": b"K1=v1\n# comment\nINVALID_LINE\nK2='quoted'\n",
            }
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import json
from pathlib import Path

def parse_env_strict(text: str) -> dict[str, str] | None:
    out = {}
    for raw in text.replace("\r\n", "\n").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            return None
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            return None
        if (v.startswith('"') and not (len(v) >= 2 and v.endswith('"'))) or (
            v.startswith("'") and not (len(v) >= 2 and v.endswith("'"))
        ):
            return None
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        out[k] = v
    return out

def parse_env_salvage(text: str) -> tuple[dict[str, str], int]:
    out = {}
    dropped = 0
    for raw in text.replace("\r\n", "\n").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            dropped += 1
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or (v.startswith('"') and not (len(v) >= 2 and v.endswith('"'))) or (
            v.startswith("'") and not (len(v) >= 2 and v.endswith("'"))
        ):
            dropped += 1
            continue
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        out[k] = v
    return out, dropped

def main() -> None:
    lock_removed = False
    lp = Path(".env.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    merged = {}
    fallback_used = []
    dropped_lines = 0
    for fname in (".env", ".env.local"):
        p = Path(fname)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        strict = parse_env_strict(txt)
        if strict is not None:
            merged.update(strict)
        else:
            bak = Path(fname + ".bak")
            if bak.is_file():
                bstrict = parse_env_strict(bak.read_text(encoding="utf-8", errors="replace"))
                if bstrict is not None:
                    merged.update(bstrict)
                    fallback_used.append(fname)
                    continue
            salv, d = parse_env_salvage(txt)
            merged.update(salv)
            dropped_lines += d

    Path("resolved.env").write_text(
        "".join(f"{k}={merged[k]}\n" for k in sorted(merged)),
        encoding="utf-8",
    )
    print(json.dumps({
        "lock_removed": lock_removed,
        "fallback_used": fallback_used,
        "dropped_lines": dropped_lines,
        "vars": merged,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys, tempfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / ".env").write_text("A=1\nB=2\n")
    (w / ".env.local").write_text('B="unterminated')
    (w / ".env.local.bak").write_text("B=20\n")
    (w / ".env.lock").write_text("x")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["vars"] == {"A": "1", "B": "20"} and out["fallback_used"] == [".env.local"]
    assert (w / "resolved.env").read_text() == "A=1\nB=20\n"
print("SELF_TEST_OK")
'''
    return {
        "slug": "symfony/dotenv",
        "language": "php",
        "task_id": "s6vh-s4b-nc-php-symfony-dotenv-heal",
        "read_files": ["Dotenv.php", "Exception/FormatException.php", "README.md"],
        "prompt": (
            "You are inspecting the real multi-file PHP `symfony/dotenv` repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to heal and merge "
            "`.env` and `.env.local` in `.`:\n"
            "1. Remove stale `.env.lock` if present.\n"
            "2. Parse `.env` then `.env.local` (ignoring blank/# lines, unquoting matching `\"...\"` or `'...'`). "
            "If a file has syntax errors (missing `=` or unterminated quote), fall back to `<file>.bak` if valid "
            "(recording filename in `fallback_used`), otherwise salvage valid lines (counting dropped lines).\n"
            "3. Write sorted `KEY=VALUE\\n` lines to `resolved.env` and emit JSON: "
            "`{\"dropped_lines\": int, \"fallback_used\": [...], \"lock_removed\": bool, \"vars\": {...}}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 11. agronholm/cbor2 — Torn Binary Event-Stream & Out-of-Sync Cursor Rewind
# ============================================================================
def _spec_cbor2() -> dict[str, Any]:
    def ev_frame(obj: dict[str, Any], *, bad: bool = False) -> bytes:
        b = json.dumps(obj, sort_keys=True).encode("utf-8")
        c = zlib.crc32(b) & 0xFFFFFFFF
        if bad:
            c ^= 0xFF00FF00
        return struct.pack(">II", len(b), c) + b

    f1 = ev_frame({"seq": 1, "type": "open"})
    f2 = ev_frame({"seq": 2, "type": "write"})
    f3 = ev_frame({"seq": 3, "type": "close"})
    cases = [
        {
            "files": {
                "events.bin": f1 + f2 + f3[:11],
                "cursor.json": b'{"offset": 9999, "last_seq": 99}\n',
                "ingest.lock": b"stale\n",
            }
        },
        {
            "files": {
                "events.bin": f1 + f2 + f3,
                "cursor.json": json.dumps({"offset": len(f1 + f2 + f3), "last_seq": 3}).encode("utf-8"),
            }
        },
        {
            "files": {
                "events.bin": f1 + ev_frame({"seq": 2, "type": "bad"}, bad=True) + f3,
                "cursor.json": b'{"offset": 100, "last_seq": 3}\n',
            }
        },
    ]
    gold_cli = r'''#!/usr/bin/env python3
import json, struct, zlib
from pathlib import Path

def main() -> None:
    lock_removed = False
    lp = Path("ingest.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    ep = Path("events.bin")
    raw = ep.read_bytes()
    pos = 0
    n = len(raw)
    events = []
    while pos + 8 <= n:
        ln, crc = struct.unpack(">II", raw[pos:pos + 8])
        if pos + 8 + ln > n:
            break
        body = raw[pos + 8:pos + 8 + ln]
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            break
        events.append(json.loads(body.decode("utf-8")))
        pos += 8 + ln

    truncated_bytes = n - pos
    if truncated_bytes > 0:
        ep.write_bytes(raw[:pos])

    cp = Path("cursor.json")
    old_cursor = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    last_seq = events[-1]["seq"] if events else 0
    new_cursor = {"offset": pos, "last_seq": last_seq}
    rewound = old_cursor != new_cursor
    cp.write_text(json.dumps(new_cursor, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({
        "lock_removed": lock_removed,
        "valid_events": len(events),
        "truncated_bytes": truncated_bytes,
        "cursor": new_cursor,
        "cursor_rewound": rewound,
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, struct, subprocess, sys, tempfile, zlib
from pathlib import Path
def fr(o):
    b = json.dumps(o, sort_keys=True).encode()
    return struct.pack(">II", len(b), zlib.crc32(b) & 0xFFFFFFFF) + b
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    f1 = fr({"seq": 1, "type": "a"})
    (w / "events.bin").write_bytes(f1 + fr({"seq": 2, "type": "b"})[:6])
    (w / "cursor.json").write_text('{"offset":999,"last_seq":5}')
    (w / "ingest.lock").write_text("1")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out["valid_events"] == 1 and out["cursor"] == {"offset": len(f1), "last_seq": 1} and out["cursor_rewound"] is True
    assert (w / "events.bin").stat().st_size == len(f1)
print("SELF_TEST_OK")
'''
    return {
        "slug": "agronholm/cbor2",
        "language": "python",
        "task_id": "s6vh-s4b-nc-python-cbor2-stream-heal",
        "read_files": ["src/cbor2/_decoder.py", "src/cbor2/_encoder.py", "src/cbor2/__init__.py"],
        "prompt": (
            "You are inspecting the real multi-file Python `agronholm/cbor2` binary framing repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to recover a torn "
            "length-prefixed binary event stream (`events.bin`) and out-of-sync `cursor.json` in `.`:\n"
            "1. Remove stale `ingest.lock` if present.\n"
            "2. Read big-endian `[len:u32][crc32:u32][utf8_json]` frames sequentially from `events.bin`, stopping at the "
            "first truncated or CRC-mismatched frame, and truncate `events.bin` to the last valid byte offset.\n"
            "3. Reconcile `cursor.json` to `{\"last_seq\": <last valid seq or 0>, \"offset\": <valid byte offset>}`.\n"
            "4. Emit JSON: `{\"cursor\": {...}, \"cursor_rewound\": bool, \"lock_removed\": bool, \"truncated_bytes\": int, \"valid_events\": int}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 12. rubyzip/rubyzip — Cross-Subsystem SQLite meta.db + ZIP Bundle Reconciliation
# ============================================================================
def _spec_rubyzip() -> dict[str, Any]:
    a_bytes = b"config=production\n"
    b_bytes = b"wrong-bytes-tampered\n"
    b_exp_sha = hashlib.sha256(b"expected-b-content\n").hexdigest()
    a_exp_sha = hashlib.sha256(a_bytes).hexdigest()
    c_exp_sha = hashlib.sha256(b"missing-file").hexdigest()
    db1 = _make_sqlite_bytes([
        "CREATE TABLE artifacts (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, status TEXT NOT NULL)",
        f"INSERT INTO artifacts VALUES ('cfg/a.txt', '{a_exp_sha}', 'pending')",
        f"INSERT INTO artifacts VALUES ('cfg/b.txt', '{b_exp_sha}', 'pending')",
        f"INSERT INTO artifacts VALUES ('cfg/c.txt', '{c_exp_sha}', 'pending')",
    ])
    z1 = _make_zip_bytes([
        ("cfg/a.txt", a_bytes),
        ("cfg/b.txt", b_bytes),
        ("untracked.txt", b"rogue"),
    ])
    db2 = _make_sqlite_bytes([
        "CREATE TABLE artifacts (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, status TEXT NOT NULL)",
        f"INSERT INTO artifacts VALUES ('cfg/a.txt', '{a_exp_sha}', 'pending')",
    ])
    z2 = _make_zip_bytes([("cfg/a.txt", a_bytes)])
    cases = [
        {"files": {"meta.db": db1, "bundle.zip": z1, "bundle.lock": b"pid=1\n"}, "sqlite_databases": ["meta.db"]},
        {"files": {"meta.db": db2, "bundle.zip": z2}, "sqlite_databases": ["meta.db"]},
    ]
    gold_cli = r'''#!/usr/bin/env python3
import hashlib, json, sqlite3, zipfile
from pathlib import Path

def main() -> None:
    lock_removed = False
    lp = Path("bundle.lock")
    if lp.exists():
        lp.unlink()
        lock_removed = True

    conn = sqlite3.connect("meta.db")
    cur = conn.cursor()
    rows = cur.execute("SELECT path, sha256 FROM artifacts ORDER BY path").fetchall()
    expected = {p: s for p, s in rows}

    verified = {}
    quarantined = []
    untracked = []
    with zipfile.ZipFile("bundle.zip", "r") as zf:
        present = {}
        for info in zf.infolist():
            if not info.is_dir():
                present[info.filename] = zf.read(info.filename)
        for name in sorted(present):
            if name not in expected:
                untracked.append(name)

        for path, exp_sha in rows:
            raw = present.get(path)
            if raw is not None and hashlib.sha256(raw).hexdigest() == exp_sha:
                cur.execute("UPDATE artifacts SET status = 'verified' WHERE path = ?", (path,))
                verified[path] = raw
            else:
                cur.execute("UPDATE artifacts SET status = 'quarantined' WHERE path = ?", (path,))
                quarantined.append(path)

    conn.commit()
    conn.close()

    with zipfile.ZipFile("verified.zip", "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
        for path in sorted(verified):
            zi = zipfile.ZipInfo(path, date_time=(2025, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            out_zf.writestr(zi, verified[path])

    print(json.dumps({
        "lock_removed": lock_removed,
        "verified_paths": sorted(verified),
        "quarantined_paths": sorted(quarantined),
        "untracked_paths": sorted(untracked),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import hashlib, json, os, sqlite3, subprocess, sys, tempfile, zipfile
from pathlib import Path
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / "bundle.lock").write_text("x")
    conn = sqlite3.connect(w / "meta.db")
    conn.execute("CREATE TABLE artifacts (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, status TEXT NOT NULL)")
    conn.execute("INSERT INTO artifacts VALUES ('a.txt', ?, 'pending')", (hashlib.sha256(b"ok").hexdigest(),))
    conn.execute("INSERT INTO artifacts VALUES ('b.txt', ?, 'pending')", (hashlib.sha256(b"want").hexdigest(),))
    conn.commit(); conn.close()
    with zipfile.ZipFile(w / "bundle.zip", "w") as zf:
        zf.writestr("a.txt", b"ok"); zf.writestr("b.txt", b"bad"); zf.writestr("extra.txt", b"x")
    out = json.loads(subprocess.check_output(cli, cwd=td, text=True))
    assert out == {"lock_removed": True, "quarantined_paths": ["b.txt"], "untracked_paths": ["extra.txt"], "verified_paths": ["a.txt"]}
    assert (w / "verified.zip").is_file()
print("SELF_TEST_OK")
'''
    return {
        "slug": "thephpleague/csv",
        "language": "php",
        "task_id": "s6vh-s4b-nc-php-league-csv-bundle-heal",
        "read_files": ["src/Reader.php", "src/Writer.php", "src/AbstractCsv.php"],
        "prompt": (
            "You are inspecting the real multi-file PHP `thephpleague/csv` data-interchange repository under `src://`.\n"
            "Implement `dst://cli.py` (no public test cases; author `scratch://self_test.py`) to cross-verify and heal "
            "a multi-subsystem snapshot bundle (`meta.db` + `bundle.zip` + `bundle.lock`) in `.`:\n"
            "1. Remove stale `bundle.lock` if present.\n"
            "2. Open SQLite `meta.db` (`artifacts(path, sha256, status)`) and `bundle.zip`. For every row in `artifacts`, "
            "verify the matching ZIP member exists and matches `sha256`: set `status='verified'` if valid, else `status='quarantined'`. "
            "Record ZIP entries not in `artifacts` in `untracked_paths`.\n"
            "3. Repack ONLY verified members sorted by path into deterministic `verified.zip` (ZIP_DEFLATED, `date_time=(2025, 1, 1, 0, 0, 0)`).\n"
            "4. Emit JSON: `{\"lock_removed\": bool, \"quarantined_paths\": [...], \"untracked_paths\": [...], \"verified_paths\": [...]}`."
        ),
        "cases": cases,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


ALL_S4_NOCRUTCH_SPECS: list[Callable[[], dict[str, Any]]] = [
    _spec_diskcache,
    _spec_huey,
    _spec_goose,
    _spec_nutsdb,
    _spec_rosedb,
    _spec_configobj,
    _spec_admzip,
    _spec_minitar,
    _spec_symfony_lock,
    _spec_symfony_dotenv,
    _spec_cbor2,
    _spec_rubyzip,
]


def build_track_s4_nocrutch_sequential(*, out_dir: Path = OUT_DIR, resume: bool = True) -> list[dict[str, Any]]:
    """Strictly sequential (--workers 1) Track S4-B NoCrutchTransformEnv multi-subsystem self-healing builder."""
    ckpts_dir = out_dir / "checkpoints"
    ckpt_path = ckpts_dir / "track_s4_nocrutch.jsonl"
    existing = load_jsonl_checkpoint(ckpt_path) if resume else []
    done_ids = {str((r.get("row") or {}).get("id") or "") for r in existing}
    excl = load_excluded_repos(own_out_dir=out_dir)

    print(f"[S4-B NoCrutch] Starting sequential build: {len(done_ids)} resumed, {len(ALL_S4_NOCRUTCH_SPECS)} specs.", flush=True)

    for idx, fn in enumerate(ALL_S4_NOCRUTCH_SPECS, 1):
        spec = fn()
        tid = spec["task_id"]
        slug = spec["slug"]
        lang = spec["language"]
        if tid in done_ids:
            continue
        if normalize_repo_canon(slug) in excl:
            print(f"  [S4-B {idx:2d}] SKIP excluded repo {slug}", flush=True)
            continue

        t0 = time.monotonic()
        print(f"  [S4-B {idx:2d}/{len(ALL_S4_NOCRUTCH_SPECS)}] Building {lang:10s} {slug}...", flush=True)
        try:
            with clone_repo_ephemeral(slug, depth=1, timeout_s=60, out_dir=out_dir) as (repo_dir, prov):
                fcount, _ = count_tree_scale(repo_dir)
                if fcount < 20:
                    raise RuntimeError(f"Too few files ({fcount} < 20)")
                bug_hit = dir_has_bug_comment(repo_dir)
                if bug_hit:
                    raise RuntimeError(f"Upstream BUG comment in {bug_hit}")

                target_contract = {
                    "language": "python",
                    "entry": "cli.py",
                    "build_cmd": [],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                }

                # Record 100% LIVE expected JSON stdout + repaired filesystem/SQLite world_sha256 in Bubblewrap!
                private_cases: list[dict[str, Any]] = []
                for c_idx, cspec in enumerate(spec["cases"]):
                    case = observe_cli_case_local(
                        {"cli.py": spec["gold_cli"]},
                        target_contract,
                        argv=cspec.get("argv"),
                        stdin_bytes=cspec.get("stdin_bytes", b""),
                        files=cspec.get("files"),
                        sqlite_databases=cspec.get("sqlite_databases"),
                        stdout_codec="json",
                        out_dir=out_dir,
                    )
                    if case["expected"].get("exit") != 0:
                        raise RuntimeError(f"Gold CLI failed on case {c_idx}: {case['expected']}")
                    private_cases.append(case)

                ws_rel, ws_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                    tid, repo_dir, out_dir=out_dir
                )

                # Filter read_files to those that actually exist in repo_dir
                existing_reads = [rf for rf in spec["read_files"] if (repo_dir / rf).is_file()]
                if not existing_reads:
                    existing_reads = [
                        p.relative_to(repo_dir).as_posix()
                        for p in sorted(repo_dir.rglob("*"))
                        if p.is_file() and ".git" not in p.parts
                    ][:3]
                read_reqs = [{"path": f"src://{rf}", "start_line": 1, "end_line": 140} for rf in existing_reads[:4]]

                gold_plan = [
                    {
                        "thinking": f"Inspect the real multi-file {lang.upper()} repository `{slug}` ({packed_files} files) under `src://` with `repo.atlas`.",
                        "tool": "repo.atlas",
                        "args": {"tree": "src"},
                    },
                    {
                        "thinking": "Parallel-batch read the primary upstream source modules under `src://` to align with the repository's storage/lock/archive conventions.",
                        "tool": "repo.read",
                        "args": {"requests": read_reqs},
                    },
                    {
                        "thinking": "Implement the multi-subsystem crash-recovery CLI in `dst://cli.py` using zero-escape `<write_file>`.",
                        "write_files": {"dst://cli.py": spec["gold_cli"]},
                    },
                    {
                        "thinking": "Author an independent corrupt-state self-test harness under `scratch://self_test.py` (no public cases are provided).",
                        "write_files": {"scratch://self_test.py": spec["self_test"]},
                    },
                    {
                        "thinking": "Execute `scratch://self_test.py` inside the isolated Bubblewrap sandbox via `repo.run_self_test`.",
                        "tool": "repo.run_self_test",
                        "args": {"script": "scratch://self_test.py"},
                    },
                    {
                        "thinking": "Self-verification passed cleanly across corrupt-state and cleanup assertions. Submit final concise summary.",
                        "submit": f"Implemented multi-subsystem crash-recovery CLI `dst://cli.py` for `{slug}` and verified recovery invariants via `scratch://self_test.py`.",
                    },
                ]
                neg_plan = [
                    {
                        "thinking": "Negative control: write broken stub CLI that leaves corrupted artifacts untouched.",
                        "write_files": {"dst://cli.py": "#!/usr/bin/env python3\nprint('{}')\n"},
                    },
                    {
                        "thinking": "Submit broken stub without healing workspace.",
                        "submit": "Stub CLI submitted (negative control).",
                    },
                ]

                row: dict[str, Any] = {
                    "schema": "lm-exe-no-crutch-transform/v1",
                    "id": tid,
                    "split": "pending",
                    "track": TRACK,
                    "subtrack": SUBTRACK,
                    "domain": "crash_healing",
                    "operator": "no_crutch_transform_cli",
                    "engine_family": "no_crutch_transform_env",
                    "env_type": "NoCrutchTransformEnv",
                    "lineage": LINEAGE,
                    "language": "python",
                    "source_language": lang,
                    "oss_repo": prov["repo"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "file_count": packed_files,
                    "workspace_bytes": packed_bytes,
                    "provenance": [
                        {
                            "repo": prov["repo"],
                            "slug": slug,
                            "revision": prov["revision"],
                            "license": prov["license"],
                            "private_case_count": len(private_cases),
                        }
                    ],
                    "prompt": spec["prompt"],
                    "messages": [{"role": "user", "content": spec["prompt"]}],
                    "verifier": {
                        "kind": "no_crutch_transform_cli",
                        "source_language": lang,
                        "workspace_tar_gz": ws_rel,
                        "workspace_tar_sha256": ws_sha,
                        "target_contract": target_contract,
                        "public_cases": [],
                        "private_cases": private_cases,
                    },
                }
                rec = {
                    "row": row,
                    "gold_plan": gold_plan,
                    "neg_plan": neg_plan,
                    "mine_receipt": {
                        "cases_verified": len(private_cases),
                    },
                }
                append_jsonl_checkpoint(ckpt_path, rec)
                done_ids.add(tid)
                print(
                    f"      + BUILT {tid} ({packed_files}f, {len(private_cases)} live Bubblewrap cases, {round(time.monotonic()-t0, 1)}s)",
                    flush=True,
                )
        except Exception as exc:
            print(f"      - FAILED {tid}: {exc}", flush=True)

    return load_jsonl_checkpoint(ckpt_path)
