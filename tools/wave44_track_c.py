#!/usr/bin/env python3
"""Track 44C — PostgreSQL 18.6 Multi-Session Isolation, Crash Recovery & Physical Streaming Replication.

Harvests directly from upstream `postgres/postgres` (`src/test/isolation/specs/` and `src/test/recovery/t/`),
runs LIVE ephemeral PostgreSQL 18.6 instances (`initdb` + `pg_ctl` + `pg_basebackup -R`) with 2–3 concurrent
`psycopg 3` sessions and explicit barriers, and grades per-session visibility via
`capture_v3.grade_visibility_predicates` plus two-stage crash/replica worlds via
`capture_v3.grade_durability_episode`.

Family-level holdout (strictly disjoint between train and eval):
  - Train (4 families, 20 rows):
      1. `rc_vs_rr_mvcc_visibility` (6 rows)
      2. `lock_wait_and_deadlock` (4 rows)
      3. `crash_recovery_sigkill_wal` (5 rows)
      4. `upsert_and_queue_locking` (5 rows)
  - Eval (2 COMPLETELY HELD-OUT families, 5 rows):
      5. `ssi_write_skew_and_retry` (3 rows)
      6. `physical_streaming_replication_wal` (2 rows)
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from typing import Any, Iterator

import psycopg

from tinker_multilang.capture_v3 import (
    grade_durability_episode,
    grade_visibility_predicates,
)
from wave44_common import (
    TRACK_44C,
    base_env,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    make_base_row,
    venv_python,
)

VERIFIER_KIND_44C = "wave44c_postgres18_live"
PG_REPO = "postgres/postgres"
PG_LICENSE = "PostgreSQL"

_SYSTEM_PROMPT = (
    "You are an expert PostgreSQL 18 internals and concurrency engineer specializing in MVCC isolation levels, "
    "SSI write-skew (`40001`), lock deadlocks (`40P01`), WAL crash recovery, and physical streaming replication.\n"
    "Given an upstream PostgreSQL isolation/recovery spec and scenario description, output a single ```json ... ``` object:\n"
    "  - `mode`: scenario execution mode (`isolation`, `crash_sigkill`, or `streaming_replication`).\n"
    "  - `expected_observations`: list of `{actor, step, value, error}` predicting exact per-session visibility and SQLSTATE errors.\n"
    "  - `expected_worlds`: `{post_reopen_durable_world: {db: ...}, pre_crash_visible_world?: ..., replica_worlds?: ...}`.\n"
    "  - `python_code`: self-contained Python (`psycopg`) scenario runner executed live against ephemeral PostgreSQL 18.6 cluster(s) "
    "accepting a JSON runtime config path in `sys.argv[1]` and printing JSON `{observations: [...], worlds: {...}}`."
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _kill_pg_dir(pgdata: Path) -> None:
    """Guaranteed leak-free teardown for an ephemeral PostgreSQL data directory."""
    if not pgdata.exists():
        return
    try:
        subprocess.run(
            ["pg_ctl", "-D", str(pgdata), "-m", "immediate", "stop"],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        pass
    pid_file = pgdata / "postmaster.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").splitlines()[0].strip())
            os.kill(pid, signal.SIGKILL)
            time.sleep(0.1)
        except Exception:
            pass


def _init_and_start_pg(pgdata: Path, sockdir: Path, port: int, *, enable_replication: bool = False) -> str:
    pgdata.mkdir(parents=True, exist_ok=True)
    sockdir.mkdir(parents=True, exist_ok=True)
    env = base_env({"LC_ALL": "C"})
    subprocess.run(
        ["initdb", "--no-sync", "-A", "trust", "-U", "postgres", "-E", "UTF8", "-D", str(pgdata)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    conf_lines = [
        f"listen_addresses = '127.0.0.1'",
        f"port = {port}",
        f"unix_socket_directories = '{sockdir}'",
        "deadlock_timeout = '40ms'",
        "fsync = on",
        "synchronous_commit = on",
        "max_connections = 32",
        "shared_buffers = '16MB'",
        "logging_collector = off",
    ]
    if enable_replication:
        conf_lines.extend(
            [
                "wal_level = replica",
                "max_wal_senders = 4",
                "max_replication_slots = 4",
                "hot_standby = on",
                "wal_keep_size = '32MB'",
            ]
        )
    with (pgdata / "postgresql.conf").open("a", encoding="utf-8") as fh:
        fh.write("\n# wave44c\n" + "\n".join(conf_lines) + "\n")
    with (pgdata / "pg_hba.conf").open("a", encoding="utf-8") as fh:
        fh.write("\nhost replication all 127.0.0.1/32 trust\nhost all all 127.0.0.1/32 trust\n")

    log_file = pgdata.parent / f"pg_{port}.log"
    subprocess.run(
        ["pg_ctl", "-D", str(pgdata), "-l", str(log_file), "-w", "-t", "15", "start"],
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        check=True,
    )
    return f"host=127.0.0.1 port={port} user=postgres dbname=postgres"


def _create_standby_pg(primary_port: int, standby_dir: Path, sockdir: Path, standby_port: int) -> str:
    env = base_env({"LC_ALL": "C"})
    subprocess.run(
        [
            "pg_basebackup",
            "-h",
            "127.0.0.1",
            "-p",
            str(primary_port),
            "-U",
            "postgres",
            "-D",
            str(standby_dir),
            "-R",
            "-X",
            "stream",
            "-c",
            "fast",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    with (standby_dir / "postgresql.auto.conf").open("a", encoding="utf-8") as fh:
        fh.write(
            f"\nport = {standby_port}\n"
            f"unix_socket_directories = '{sockdir}'\n"
            "hot_standby = on\n"
            "max_connections = 32\n"
        )
    log_file = standby_dir.parent / f"pg_standby_{standby_port}.log"
    subprocess.run(
        ["pg_ctl", "-D", str(standby_dir), "-l", str(log_file), "-w", "-t", "15", "start"],
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        check=True,
    )
    return f"host=127.0.0.1 port={standby_port} user=postgres dbname=postgres"


@contextlib.contextmanager
def ephemeral_pg_cluster(*, replication: bool = False) -> Iterator[dict[str, Any]]:
    td = Path(tempfile.mkdtemp(prefix="w44c_pg_"))
    primary_dir = td / "primary"
    standby_dir = td / "standby"
    sock_dir = td / "sock"
    p_port = _free_port()
    s_port = _free_port() if replication else None
    try:
        p_dsn = _init_and_start_pg(primary_dir, sock_dir, p_port, enable_replication=replication)
        s_dsn = None
        if replication and s_port is not None:
            s_dsn = _create_standby_pg(p_port, standby_dir, sock_dir, s_port)
        yield {
            "primary_dsn": p_dsn,
            "primary_dir": str(primary_dir),
            "primary_port": p_port,
            "standby_dsn": s_dsn,
            "standby_dir": str(standby_dir) if replication else None,
            "standby_port": s_port,
            "log_file": str(td / f"pg_{p_port}.log"),
        }
    finally:
        if replication:
            _kill_pg_dir(standby_dir)
        _kill_pg_dir(primary_dir)
        shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# Shared helper snippet embedded into each runnable PG18 Python scenario
# ---------------------------------------------------------------------------

_PY_PG_HELPERS = r"""
import json, os, signal, subprocess, sys, threading, time
import psycopg

def snap_tables(dsn, tables):
    out = {}
    with psycopg.connect(dsn, autocommit=True) as conn:
        for t in tables:
            cols = [r[0] for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position",
                (t,),
            ).fetchall()]
            rows = conn.execute(f"SELECT {', '.join(cols)} FROM {t} ORDER BY 1").fetchall()
            out[t] = [dict(zip(cols, [int(v) if isinstance(v, bool) is False and isinstance(v, int) else v for v in r])) for r in rows]
    return out

def sigkill_and_restart_primary(cfg):
    pid_path = os.path.join(cfg["primary_dir"], "postmaster.pid")
    pid = int(open(pid_path).read().splitlines()[0].strip())
    os.kill(pid, signal.SIGKILL)
    # Wait for process to vanish
    for _ in range(50):
        try:
            os.kill(pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    # Clean stale pid file if postmaster died abruptly before removing it
    subprocess.run(
        ["pg_ctl", "-D", cfg["primary_dir"], "-l", cfg["log_file"], "-w", "-t", "15", "start"],
        check=True,
        capture_output=True,
        text=True,
    )

def wait_standby_caught_up(primary_dsn, standby_dsn, timeout=10.0):
    with psycopg.connect(primary_dsn, autocommit=True) as pconn:
        target_lsn = pconn.execute("SELECT pg_current_wal_lsn()").fetchone()[0]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with psycopg.connect(standby_dsn, autocommit=True) as sconn:
            caught = sconn.execute("SELECT pg_last_wal_replay_lsn() >= %s::pg_lsn", (target_lsn,)).fetchone()[0]
            if caught:
                return str(target_lsn)
        time.sleep(0.05)
    raise RuntimeError(f"Standby did not catch up to {target_lsn}")
""".lstrip()


# ---------------------------------------------------------------------------
# 25 Live PostgreSQL 18.6 Scenarios across 6 Strictly Disjoint Families
# ---------------------------------------------------------------------------

def _specs_44c() -> list[dict[str, Any]]:
    return [
        # === TRAIN FAMILY 1: rc_vs_rr_mvcc_visibility (6) ===
        {
            "id": "w44c_tr_rc_no_dirty_read",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/read-only-anomaly.spec",
            "title": "READ COMMITTED prevents dirty reads and exposes post-commit values",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE acct (id int PRIMARY KEY, bal int)")
    c.execute("INSERT INTO acct VALUES (1, 100)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    s2.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    s1.execute("UPDATE acct SET bal = 250 WHERE id = 1")
    v_before = s2.execute("SELECT bal FROM acct WHERE id = 1").fetchone()[0]
    obs.append({"actor": "s2", "step": "read_before_s1_commit", "value": v_before, "error": None})
    s1.commit()
    v_after = s2.execute("SELECT bal FROM acct WHERE id = 1").fetchone()[0]
    obs.append({"actor": "s2", "step": "read_after_s1_commit", "value": v_after, "error": None})
    s2.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["acct"])}}}))
""",
            "predicates": [
                {"name": "no_dirty_read", "actor": "s2", "step": "read_before_s1_commit", "allowed_values": [100], "forbidden_values": [250], "must_succeed": True},
                {"name": "sees_committed", "actor": "s2", "step": "read_after_s1_commit", "allowed_values": [250], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_rr_snapshot_stability",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/total-cash.spec",
            "title": "REPEATABLE READ preserves transaction snapshot across concurrent commits",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE vault (id int PRIMARY KEY, amt int)")
    c.execute("INSERT INTO vault VALUES (1, 500), (2, 500)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    s2.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    v1 = s2.execute("SELECT sum(amt) FROM vault").fetchone()[0]
    obs.append({"actor": "s2", "step": "rr_first_read", "value": int(v1), "error": None})
    s1.execute("UPDATE vault SET amt = amt + 150 WHERE id = 1")
    s1.commit()
    v2 = s2.execute("SELECT sum(amt) FROM vault").fetchone()[0]
    obs.append({"actor": "s2", "step": "rr_second_read_after_commit", "value": int(v2), "error": None})
    s2.commit()
    v3 = s3.execute("SELECT sum(amt) FROM vault").fetchone()[0]
    obs.append({"actor": "s3", "step": "fresh_tx_read", "value": int(v3), "error": None})
    s3.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["vault"])}}}))
""",
            "predicates": [
                {"name": "rr_initial", "actor": "s2", "step": "rr_first_read", "allowed_values": [1000], "must_succeed": True},
                {"name": "rr_stable", "actor": "s2", "step": "rr_second_read_after_commit", "allowed_values": [1000], "forbidden_values": [1150], "must_succeed": True},
                {"name": "fresh_sees_new", "actor": "s3", "step": "fresh_tx_read", "allowed_values": [1150], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_rr_concurrent_update_40001",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/eval-plan-qual.spec",
            "title": "REPEATABLE READ rejects concurrent update on same tuple with SQLSTATE 40001",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE inv (id int PRIMARY KEY, qty int)")
    c.execute("INSERT INTO inv VALUES (1, 10)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    s2.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    s1.execute("SELECT qty FROM inv WHERE id = 1").fetchone()
    s2.execute("SELECT qty FROM inv WHERE id = 1").fetchone()
    s1.execute("UPDATE inv SET qty = 20 WHERE id = 1")
    s1.commit()
    obs.append({"actor": "s1", "step": "commit_update", "value": 20, "error": None})
    err = None
    try:
        s2.execute("UPDATE inv SET qty = 30 WHERE id = 1")
        s2.commit()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s2.rollback()
    obs.append({"actor": "s2", "step": "concurrent_update", "value": None, "error": err})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["inv"])}}}))
""",
            "predicates": [
                {"name": "s1_ok", "actor": "s1", "step": "commit_update", "allowed_values": [20], "must_succeed": True},
                {"name": "s2_40001", "actor": "s2", "step": "concurrent_update", "expect_error_contains": "40001"},
            ],
        },
        {
            "id": "w44c_tr_rc_epq_recheck_update",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/lock-update-delete.spec",
            "title": "READ COMMITTED EvalPlanQual re-evaluates WHERE clause after row lock release",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE jobs (id int PRIMARY KEY, status text, worker text)")
    c.execute("INSERT INTO jobs VALUES (1, 'open', 'none')")

obs = []
s2_res = {}
def run_s2():
    with psycopg.connect(dsn, autocommit=False) as s2:
        cur = s2.execute("UPDATE jobs SET status='claimed', worker='s2' WHERE id=1 AND status='open' RETURNING worker")
        rows = cur.fetchall()
        s2.commit()
        s2_res["rows"] = len(rows)

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("UPDATE jobs SET status='claimed', worker='s1' WHERE id=1 AND status='open'")
    t = threading.Thread(target=run_s2)
    t.start()
    time.sleep(0.15)
    s1.commit()
    obs.append({"actor": "s1", "step": "claim_commit", "value": "s1", "error": None})
    t.join(timeout=5)

obs.append({"actor": "s2", "step": "epq_recheck_rows", "value": s2_res.get("rows"), "error": None})
print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["jobs"])}}}))
""",
            "predicates": [
                {"name": "s1_claimed", "actor": "s1", "step": "claim_commit", "allowed_values": ["s1"], "must_succeed": True},
                {"name": "s2_epq_zero", "actor": "s2", "step": "epq_recheck_rows", "allowed_values": [0], "forbidden_values": [1], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_savepoint_partial_rollback_mvcc",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/delete-abort-savept.spec",
            "title": "SAVEPOINT partial rollback visibility across concurrent sessions",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE items (id int PRIMARY KEY, tag text)")
    c.execute("INSERT INTO items VALUES (1, 'orig')")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("INSERT INTO items VALUES (2, 'kept')")
    s1.execute("SAVEPOINT sp1")
    s1.execute("DELETE FROM items WHERE id = 1")
    s1.execute("INSERT INTO items VALUES (3, 'rolled_back')")
    mid_s2 = s2.execute("SELECT count(*) FROM items").fetchone()[0]
    obs.append({"actor": "s2", "step": "read_during_s1", "value": int(mid_s2), "error": None})
    s1.execute("ROLLBACK TO SAVEPOINT sp1")
    s1.commit()
    after_s2 = [r[0] for r in s2.execute("SELECT id FROM items ORDER BY id").fetchall()]
    obs.append({"actor": "s2", "step": "read_after_s1_commit", "value": after_s2, "error": None})
    s2.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["items"])}}}))
""",
            "predicates": [
                {"name": "s2_mid_sees_1", "actor": "s2", "step": "read_during_s1", "allowed_values": [1], "must_succeed": True},
                {"name": "s2_after_sees_1_2", "actor": "s2", "step": "read_after_s1_commit", "allowed_values": [[1, 2]], "forbidden_values": [[2, 3]], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_three_session_snapshot_barrier",
            "split": "train",
            "family": "rc_vs_rr_mvcc_visibility",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/two-ids.spec",
            "title": "Three-session mixed READ COMMITTED vs REPEATABLE READ visibility barriers",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE counter (id int PRIMARY KEY, v int)")
    c.execute("INSERT INTO counter VALUES (1, 1)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    s2.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    s3.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    obs.append({"actor": "s2", "step": "t0_read", "value": s2.execute("SELECT v FROM counter WHERE id=1").fetchone()[0], "error": None})
    obs.append({"actor": "s3", "step": "t0_read", "value": s3.execute("SELECT v FROM counter WHERE id=1").fetchone()[0], "error": None})
    s1.execute("UPDATE counter SET v = 2 WHERE id = 1")
    s1.commit()
    obs.append({"actor": "s2", "step": "t1_read", "value": s2.execute("SELECT v FROM counter WHERE id=1").fetchone()[0], "error": None})
    obs.append({"actor": "s3", "step": "t1_read", "value": s3.execute("SELECT v FROM counter WHERE id=1").fetchone()[0], "error": None})
    s2.commit()
    s3.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["counter"])}}}))
""",
            "predicates": [
                {"name": "s2_t0", "actor": "s2", "step": "t0_read", "allowed_values": [1], "must_succeed": True},
                {"name": "s3_t0", "actor": "s3", "step": "t0_read", "allowed_values": [1], "must_succeed": True},
                {"name": "s2_t1_rr", "actor": "s2", "step": "t1_read", "allowed_values": [1], "forbidden_values": [2], "must_succeed": True},
                {"name": "s3_t1_rc", "actor": "s3", "step": "t1_read", "allowed_values": [2], "must_succeed": True},
            ],
        },
        # === TRAIN FAMILY 2: lock_wait_and_deadlock (4) ===
        {
            "id": "w44c_tr_deadlock_two_session_40p01",
            "split": "train",
            "family": "lock_wait_and_deadlock",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/deadlock-simple.spec",
            "title": "Two-session cyclic row-lock deadlock detection (SQLSTATE 40P01)",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE dl2 (id int PRIMARY KEY, v int)")
    c.execute("INSERT INTO dl2 VALUES (1, 10), (2, 20)")

b_locked = threading.Barrier(2)
res = {}

def worker(name, first_id, second_id, delta):
    err = None
    ok = False
    with psycopg.connect(dsn, autocommit=False) as conn:
        try:
            conn.execute("UPDATE dl2 SET v = v + %s WHERE id = %s", (delta, first_id))
            b_locked.wait(timeout=5)
            if name == "s2":
                time.sleep(0.05)
            conn.execute("UPDATE dl2 SET v = v + %s WHERE id = %s", (delta, second_id))
            conn.commit()
            ok = True
        except psycopg.Error as exc:
            err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
            conn.rollback()
    res[name] = (ok, err)

t1 = threading.Thread(target=worker, args=("s1", 1, 2, 1))
t2 = threading.Thread(target=worker, args=("s2", 2, 1, 2))
t1.start(); t2.start(); t1.join(timeout=10); t2.join(timeout=10)

deadlocks = [k for k, (_, e) in res.items() if e and "40P01" in e]
survivors = [k for k, (ok, _) in res.items() if ok]
obs = [
    {"actor": "cluster", "step": "deadlock_count", "value": len(deadlocks), "error": "40P01: deadlock detected" if deadlocks else None},
    {"actor": "cluster", "step": "survivor_count", "value": len(survivors), "error": None},
]
with psycopg.connect(dsn, autocommit=True) as c:
    total = int(c.execute("SELECT sum(v) FROM dl2").fetchone()[0])
obs.append({"actor": "cluster", "step": "post_sum", "value": total, "error": None})
# Normalize final world via deterministic canonical summary table
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE dl_audit (id int PRIMARY KEY, deadlocks int, survivors int)")
    c.execute("INSERT INTO dl_audit VALUES (1, %s, %s)", (len(deadlocks), len(survivors)))
print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["dl_audit"])}}}))
""",
            "predicates": [
                {"name": "exact_one_deadlock", "actor": "cluster", "step": "deadlock_count", "allowed_values": [1], "expect_error_contains": "40P01"},
                {"name": "exact_one_survivor", "actor": "cluster", "step": "survivor_count", "allowed_values": [1], "must_succeed": True},
                {"name": "consistent_sum", "actor": "cluster", "step": "post_sum", "allowed_values": [32, 34], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_deadlock_three_session_cycle",
            "split": "train",
            "family": "lock_wait_and_deadlock",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/deadlock-hard.spec",
            "title": "Three-session cyclic lock deadlock (s1->s2->s3->s1) breaks cleanly with 40P01",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE dl3 (id int PRIMARY KEY, v int)")
    c.execute("INSERT INTO dl3 VALUES (1, 0), (2, 0), (3, 0)")

bar = threading.Barrier(3)
res = {}

def worker(name, a, b, delay):
    err = None
    ok = False
    with psycopg.connect(dsn, autocommit=False) as conn:
        try:
            conn.execute("UPDATE dl3 SET v = v + 1 WHERE id = %s", (a,))
            bar.wait(timeout=5)
            time.sleep(delay)
            conn.execute("UPDATE dl3 SET v = v + 1 WHERE id = %s", (b,))
            conn.commit()
            ok = True
        except psycopg.Error as exc:
            err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
            conn.rollback()
    res[name] = (ok, err)

threads = [
    threading.Thread(target=worker, args=("s1", 1, 2, 0.0)),
    threading.Thread(target=worker, args=("s2", 2, 3, 0.03)),
    threading.Thread(target=worker, args=("s3", 3, 1, 0.06)),
]
for t in threads: t.start()
for t in threads: t.join(timeout=10)

deadlocks = [k for k, (_, e) in res.items() if e and "40P01" in e]
survivors = [k for k, (ok, _) in res.items() if ok]
obs = [
    {"actor": "cluster", "step": "deadlock_victims", "value": len(deadlocks), "error": "40P01: deadlock detected" if deadlocks else None},
    {"actor": "cluster", "step": "committed_survivors", "value": len(survivors), "error": None},
]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE dl3_audit (id int PRIMARY KEY, victims int, survivors int)")
    c.execute("INSERT INTO dl3_audit VALUES (1, %s, %s)", (len(deadlocks), len(survivors)))
print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["dl3_audit"])}}}))
""",
            "predicates": [
                {"name": "one_victim_40p01", "actor": "cluster", "step": "deadlock_victims", "allowed_values": [1], "expect_error_contains": "40P01"},
                {"name": "two_survivors", "actor": "cluster", "step": "committed_survivors", "allowed_values": [2], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_lock_nowait_55p03",
            "split": "train",
            "family": "lock_wait_and_deadlock",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/nowait.spec",
            "title": "SELECT FOR UPDATE NOWAIT raises SQLSTATE 55P03 on locked tuple",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE seats (id int PRIMARY KEY, holder text)")
    c.execute("INSERT INTO seats VALUES (1, 'free')")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("SELECT holder FROM seats WHERE id = 1 FOR UPDATE").fetchone()
    err = None
    try:
        s2.execute("SELECT holder FROM seats WHERE id = 1 FOR UPDATE NOWAIT").fetchone()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s2.rollback()
    obs.append({"actor": "s2", "step": "nowait_lock", "value": None, "error": err})
    s1.execute("UPDATE seats SET holder = 's1' WHERE id = 1")
    s1.commit()
    obs.append({"actor": "s1", "step": "holder_commit", "value": "s1", "error": None})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["seats"])}}}))
""",
            "predicates": [
                {"name": "s2_nowait_55p03", "actor": "s2", "step": "nowait_lock", "expect_error_contains": "55P03"},
                {"name": "s1_commits", "actor": "s1", "step": "holder_commit", "allowed_values": ["s1"], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_tuplelock_for_share_vs_update",
            "split": "train",
            "family": "lock_wait_and_deadlock",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/tuplelock-conflict.spec",
            "title": "Concurrent FOR KEY SHARE locks coexist while FOR UPDATE NOWAIT fails with 55P03",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE docs (id int PRIMARY KEY, rev int)")
    c.execute("INSERT INTO docs VALUES (1, 1)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    r1 = s1.execute("SELECT rev FROM docs WHERE id = 1 FOR KEY SHARE").fetchone()[0]
    r2 = s2.execute("SELECT rev FROM docs WHERE id = 1 FOR KEY SHARE NOWAIT").fetchone()[0]
    obs.append({"actor": "s1", "step": "key_share", "value": r1, "error": None})
    obs.append({"actor": "s2", "step": "key_share_concurrent", "value": r2, "error": None})
    err = None
    try:
        s3.execute("SELECT rev FROM docs WHERE id = 1 FOR UPDATE NOWAIT").fetchone()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s3.rollback()
    obs.append({"actor": "s3", "step": "exclusive_nowait", "value": None, "error": err})
    s1.commit(); s2.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["docs"])}}}))
""",
            "predicates": [
                {"name": "s1_share", "actor": "s1", "step": "key_share", "allowed_values": [1], "must_succeed": True},
                {"name": "s2_share_ok", "actor": "s2", "step": "key_share_concurrent", "allowed_values": [1], "must_succeed": True},
                {"name": "s3_blocked_55p03", "actor": "s3", "step": "exclusive_nowait", "expect_error_contains": "55P03"},
            ],
        },
        # === TRAIN FAMILY 3: crash_recovery_sigkill_wal (5) ===
        {
            "id": "w44c_tr_crash_commit_vs_uncommitted",
            "split": "train",
            "family": "crash_recovery_sigkill_wal",
            "mode": "crash_sigkill",
            "upstream": "src/test/recovery/t/013_crash_restart.pl",
            "title": "PostgreSQL 18 SIGKILL crash recovery retains committed WAL rows and discards uncommitted writes",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE ledger (id int PRIMARY KEY, status text)")
    c.execute("INSERT INTO ledger VALUES (1, 'committed_init')")

obs = []
s_open = psycopg.connect(dsn, autocommit=False)
with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("INSERT INTO ledger VALUES (2, 'committed_before_kill')")
    s1.commit()
s_open.execute("INSERT INTO ledger VALUES (3, 'uncommitted_in_flight')")
pre_s_open_cnt = s_open.execute("SELECT count(*) FROM ledger").fetchone()[0]
obs.append({"actor": "s_open", "step": "pre_crash_self_view", "value": int(pre_s_open_cnt), "error": None})
pre_world = {"db": snap_tables(dsn, ["ledger"])}

sigkill_and_restart_primary(cfg)
try:
    s_open.close()
except Exception:
    pass

post_world = {"db": snap_tables(dsn, ["ledger"])}
obs.append({"actor": "recovery", "step": "post_reopen_ids", "value": [r["id"] for r in post_world["db"]["ledger"]], "error": None})
print(json.dumps({"observations": obs, "worlds": {"pre_crash_visible_world": pre_world, "post_reopen_durable_world": post_world}}))
""",
            "predicates": [
                {"name": "pre_crash_uncommitted_self", "actor": "s_open", "step": "pre_crash_self_view", "allowed_values": [3], "must_succeed": True},
                {"name": "post_crash_only_committed", "actor": "recovery", "step": "post_reopen_ids", "allowed_values": [[1, 2]], "forbidden_values": [[1, 2, 3]], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_crash_unlogged_table_truncation",
            "split": "train",
            "family": "crash_recovery_sigkill_wal",
            "mode": "crash_sigkill",
            "upstream": "src/test/recovery/t/014_unlogged_reinit.pl",
            "title": "SIGKILL crash recovery truncates UNLOGGED tables while preserving logged WAL tables",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE durable_log (id int PRIMARY KEY, v text)")
    c.execute("CREATE UNLOGGED TABLE scratch_cache (id int PRIMARY KEY, v text)")
    c.execute("INSERT INTO durable_log VALUES (1, 'wal_safe'), (2, 'wal_safe_2')")
    c.execute("INSERT INTO scratch_cache VALUES (1, 'ephemeral'), (2, 'ephemeral_2')")

pre_world = {"db": snap_tables(dsn, ["durable_log", "scratch_cache"])}
obs = [
    {"actor": "s1", "step": "pre_crash_unlogged_count", "value": len(pre_world["db"]["scratch_cache"]), "error": None},
]
sigkill_and_restart_primary(cfg)
post_world = {"db": snap_tables(dsn, ["durable_log", "scratch_cache"])}
obs.extend([
    {"actor": "recovery", "step": "post_crash_logged_count", "value": len(post_world["db"]["durable_log"]), "error": None},
    {"actor": "recovery", "step": "post_crash_unlogged_count", "value": len(post_world["db"]["scratch_cache"]), "error": None},
])
print(json.dumps({"observations": obs, "worlds": {"pre_crash_visible_world": pre_world, "post_reopen_durable_world": post_world}}))
""",
            "predicates": [
                {"name": "pre_unlogged_2", "actor": "s1", "step": "pre_crash_unlogged_count", "allowed_values": [2], "must_succeed": True},
                {"name": "post_logged_2", "actor": "recovery", "step": "post_crash_logged_count", "allowed_values": [2], "must_succeed": True},
                {"name": "post_unlogged_0", "actor": "recovery", "step": "post_crash_unlogged_count", "allowed_values": [0], "forbidden_values": [2], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_crash_subxact_savepoint",
            "split": "train",
            "family": "crash_recovery_sigkill_wal",
            "mode": "crash_sigkill",
            "upstream": "src/test/recovery/t/012_subtransactions.pl",
            "title": "WAL crash recovery preserves committed savepoints and drops aborted/uncommitted subtransactions",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE subx (id int PRIMARY KEY, phase text)")

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("INSERT INTO subx VALUES (1, 'outer_ok')")
    s1.execute("SAVEPOINT sp_a")
    s1.execute("INSERT INTO subx VALUES (2, 'sp_a_ok')")
    s1.execute("SAVEPOINT sp_b")
    s1.execute("INSERT INTO subx VALUES (3, 'sp_b_aborted')")
    s1.execute("ROLLBACK TO SAVEPOINT sp_b")
    s1.commit()

s2 = psycopg.connect(dsn, autocommit=False)
s2.execute("INSERT INTO subx VALUES (4, 'uncommitted_outer')")
s2.execute("SAVEPOINT sp_c")
s2.execute("INSERT INTO subx VALUES (5, 'uncommitted_sub')")

pre_world = {"db": snap_tables(dsn, ["subx"])}
sigkill_and_restart_primary(cfg)
try:
    s2.close()
except Exception:
    pass
post_world = {"db": snap_tables(dsn, ["subx"])}
obs = [
    {"actor": "recovery", "step": "post_crash_ids", "value": [r["id"] for r in post_world["db"]["subx"]], "error": None},
]
print(json.dumps({"observations": obs, "worlds": {"pre_crash_visible_world": pre_world, "post_reopen_durable_world": post_world}}))
""",
            "predicates": [
                {"name": "subx_durable_1_2", "actor": "recovery", "step": "post_crash_ids", "allowed_values": [[1, 2]], "forbidden_values": [[1, 2, 3], [1, 2, 4, 5]], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_crash_multi_table_atomicity",
            "split": "train",
            "family": "crash_recovery_sigkill_wal",
            "mode": "crash_sigkill",
            "upstream": "src/test/recovery/t/018_wal_optimize.pl",
            "title": "Cross-table atomic commit survives SIGKILL while partial uncommitted transfer rolls back",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE bank_a (id int PRIMARY KEY, bal int)")
    c.execute("CREATE TABLE bank_b (id int PRIMARY KEY, bal int)")
    c.execute("INSERT INTO bank_a VALUES (1, 1000)")
    c.execute("INSERT INTO bank_b VALUES (1, 1000)")

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("UPDATE bank_a SET bal = bal - 200 WHERE id = 1")
    s1.execute("UPDATE bank_b SET bal = bal + 200 WHERE id = 1")
    s1.commit()

s2 = psycopg.connect(dsn, autocommit=False)
s2.execute("UPDATE bank_a SET bal = bal - 500 WHERE id = 1")
pre_world = {"db": snap_tables(dsn, ["bank_a", "bank_b"])}
sigkill_and_restart_primary(cfg)
try:
    s2.close()
except Exception:
    pass
post_world = {"db": snap_tables(dsn, ["bank_a", "bank_b"])}
tot = post_world["db"]["bank_a"][0]["bal"] + post_world["db"]["bank_b"][0]["bal"]
obs = [
    {"actor": "recovery", "step": "total_balance", "value": int(tot), "error": None},
    {"actor": "recovery", "step": "bank_a_bal", "value": int(post_world["db"]["bank_a"][0]["bal"]), "error": None},
]
print(json.dumps({"observations": obs, "worlds": {"pre_crash_visible_world": pre_world, "post_reopen_durable_world": post_world}}))
""",
            "predicates": [
                {"name": "conservation_2000", "actor": "recovery", "step": "total_balance", "allowed_values": [2000], "must_succeed": True},
                {"name": "bank_a_800", "actor": "recovery", "step": "bank_a_bal", "allowed_values": [800], "forbidden_values": [300], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_crash_truncate_and_reinsert",
            "split": "train",
            "family": "crash_recovery_sigkill_wal",
            "mode": "crash_sigkill",
            "upstream": "src/test/recovery/t/021_row_visibility.pl",
            "title": "Committed TRUNCATE plus re-insert survives SIGKILL while uncommitted delete vanishes",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE events (id int PRIMARY KEY, epoch int)")
    c.execute("INSERT INTO events VALUES (1, 1), (2, 1)")

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("TRUNCATE events")
    s1.execute("INSERT INTO events VALUES (10, 2), (11, 2)")
    s1.commit()

s2 = psycopg.connect(dsn, autocommit=False)
s2.execute("DELETE FROM events WHERE id = 10")
pre_world = {"db": snap_tables(dsn, ["events"])}
sigkill_and_restart_primary(cfg)
try:
    s2.close()
except Exception:
    pass
post_world = {"db": snap_tables(dsn, ["events"])}
obs = [
    {"actor": "recovery", "step": "surviving_ids", "value": [r["id"] for r in post_world["db"]["events"]], "error": None},
]
print(json.dumps({"observations": obs, "worlds": {"pre_crash_visible_world": pre_world, "post_reopen_durable_world": post_world}}))
""",
            "predicates": [
                {"name": "epoch2_survives", "actor": "recovery", "step": "surviving_ids", "allowed_values": [[10, 11]], "forbidden_values": [[1, 2], [11]], "must_succeed": True},
            ],
        },
        # === TRAIN FAMILY 4: upsert_and_queue_locking (5) ===
        {
            "id": "w44c_tr_insert_conflict_do_nothing",
            "split": "train",
            "family": "upsert_and_queue_locking",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/insert-conflict-do-nothing.spec",
            "title": "Concurrent INSERT ON CONFLICT DO NOTHING waits on speculative insertion then skips",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE kv (k text PRIMARY KEY, v text)")

s2_out = {}
def run_s2():
    with psycopg.connect(dsn, autocommit=False) as s2:
        rows = s2.execute("INSERT INTO kv VALUES ('k1', 'from_s2') ON CONFLICT (k) DO NOTHING RETURNING v").fetchall()
        s2.commit()
        s2_out["inserted"] = len(rows)

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("INSERT INTO kv VALUES ('k1', 'from_s1')")
    t = threading.Thread(target=run_s2)
    t.start()
    time.sleep(0.15)
    s1.commit()
    t.join(timeout=5)

obs = [
    {"actor": "s2", "step": "conflict_do_nothing_inserted", "value": s2_out.get("inserted"), "error": None},
]
print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["kv"])}}}))
""",
            "predicates": [
                {"name": "s2_skipped", "actor": "s2", "step": "conflict_do_nothing_inserted", "allowed_values": [0], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_insert_conflict_do_update",
            "split": "train",
            "family": "upsert_and_queue_locking",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/insert-conflict-do-update.spec",
            "title": "Concurrent INSERT ON CONFLICT DO UPDATE increments committed value after unblock",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE tallies (k text PRIMARY KEY, n int)")

s2_out = {}
def run_s2():
    with psycopg.connect(dsn, autocommit=False) as s2:
        val = s2.execute(
            "INSERT INTO tallies VALUES ('hits', 5) ON CONFLICT (k) DO UPDATE SET n = tallies.n + EXCLUDED.n RETURNING n"
        ).fetchone()[0]
        s2.commit()
        s2_out["val"] = int(val)

with psycopg.connect(dsn, autocommit=False) as s1:
    s1.execute("INSERT INTO tallies VALUES ('hits', 10)")
    t = threading.Thread(target=run_s2)
    t.start()
    time.sleep(0.15)
    s1.commit()
    t.join(timeout=5)

obs = [
    {"actor": "s2", "step": "upsert_returned_n", "value": s2_out.get("val"), "error": None},
]
print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["tallies"])}}}))
""",
            "predicates": [
                {"name": "upsert_15", "actor": "s2", "step": "upsert_returned_n", "allowed_values": [15], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_skip_locked_work_queue",
            "split": "train",
            "family": "upsert_and_queue_locking",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/skip-locked.spec",
            "title": "Three-worker SKIP LOCKED queue claims strictly disjoint jobs without blocking",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE q (id int PRIMARY KEY, owner text)")
    c.execute("INSERT INTO q VALUES (1, 'none'), (2, 'none'), (3, 'none')")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    j1 = s1.execute("SELECT id FROM q ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1").fetchone()[0]
    j2 = s2.execute("SELECT id FROM q ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1").fetchone()[0]
    j3 = s3.execute("SELECT id FROM q ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1").fetchone()[0]
    s1.execute("UPDATE q SET owner='w1' WHERE id=%s", (j1,))
    s2.execute("UPDATE q SET owner='w2' WHERE id=%s", (j2,))
    s3.execute("UPDATE q SET owner='w3' WHERE id=%s", (j3,))
    s1.commit(); s2.commit(); s3.commit()
    obs.extend([
        {"actor": "s1", "step": "claimed", "value": int(j1), "error": None},
        {"actor": "s2", "step": "claimed", "value": int(j2), "error": None},
        {"actor": "s3", "step": "claimed", "value": int(j3), "error": None},
    ])

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["q"])}}}))
""",
            "predicates": [
                {"name": "s1_job1", "actor": "s1", "step": "claimed", "allowed_values": [1], "must_succeed": True},
                {"name": "s2_job2", "actor": "s2", "step": "claimed", "allowed_values": [2], "must_succeed": True},
                {"name": "s3_job3", "actor": "s3", "step": "claimed", "allowed_values": [3], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_advisory_xact_lock_exclusion",
            "split": "train",
            "family": "upsert_and_queue_locking",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/lock-nowait.spec",
            "title": "Transaction-scoped advisory lock exclusion and release on commit",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE leases (id int PRIMARY KEY, winner text)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    g1 = s1.execute("SELECT pg_try_advisory_xact_lock(4401)").fetchone()[0]
    g2 = s2.execute("SELECT pg_try_advisory_xact_lock(4401)").fetchone()[0]
    obs.append({"actor": "s1", "step": "try_lock", "value": bool(g1), "error": None})
    obs.append({"actor": "s2", "step": "try_lock_contended", "value": bool(g2), "error": None})
    s1.execute("INSERT INTO leases VALUES (1, 's1')")
    s1.commit()
    s2.commit()
    g3 = s3.execute("SELECT pg_try_advisory_xact_lock(4401)").fetchone()[0]
    obs.append({"actor": "s3", "step": "try_lock_after_commit", "value": bool(g3), "error": None})
    s3.execute("INSERT INTO leases VALUES (2, 's3')")
    s3.commit()

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["leases"])}}}))
""",
            "predicates": [
                {"name": "s1_true", "actor": "s1", "step": "try_lock", "allowed_values": [True], "must_succeed": True},
                {"name": "s2_false", "actor": "s2", "step": "try_lock_contended", "allowed_values": [False], "must_succeed": True},
                {"name": "s3_true", "actor": "s3", "step": "try_lock_after_commit", "allowed_values": [True], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_tr_fk_concurrent_parent_share",
            "split": "train",
            "family": "upsert_and_queue_locking",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/fk-contention.spec",
            "title": "Non-key parent UPDATE (FOR NO KEY UPDATE) allows concurrent child FK INSERT without blocking",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE parents (id int PRIMARY KEY, note text)")
    c.execute("CREATE TABLE children (id int PRIMARY KEY, pid int REFERENCES parents(id))")
    c.execute("INSERT INTO parents VALUES (1, 'init')")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("UPDATE parents SET note = 'updated' WHERE id = 1")
    s2.execute("INSERT INTO children VALUES (10, 1)")
    s2.commit()
    obs.append({"actor": "s2", "step": "fk_child_insert", "value": 10, "error": None})
    s1.commit()
    obs.append({"actor": "s1", "step": "parent_nonkey_update", "value": "updated", "error": None})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["parents", "children"])}}}))
""",
            "predicates": [
                {"name": "s2_child_ok", "actor": "s2", "step": "fk_child_insert", "allowed_values": [10], "must_succeed": True},
                {"name": "s1_parent_ok", "actor": "s1", "step": "parent_nonkey_update", "allowed_values": ["updated"], "must_succeed": True},
            ],
        },
        # === EVAL HELD-OUT FAMILY 5: ssi_write_skew_and_retry (3) ===
        {
            "id": "w44c_ev_ssi_write_skew_doctors",
            "split": "eval",
            "family": "ssi_write_skew_and_retry",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/simple-write-skew.spec",
            "title": "SERIALIZABLE (SSI) catches on-call doctor write skew with 40001 and retry preserves invariant",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE on_call (doc text PRIMARY KEY, active bool)")
    c.execute("INSERT INTO on_call VALUES ('alice', true), ('bob', true)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    s2.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    c1 = s1.execute("SELECT count(*) FROM on_call WHERE active").fetchone()[0]
    c2 = s2.execute("SELECT count(*) FROM on_call WHERE active").fetchone()[0]
    obs.append({"actor": "s1", "step": "initial_active_count", "value": int(c1), "error": None})
    obs.append({"actor": "s2", "step": "initial_active_count", "value": int(c2), "error": None})
    s1.execute("UPDATE on_call SET active = false WHERE doc = 'alice'")
    s2.execute("UPDATE on_call SET active = false WHERE doc = 'bob'")
    s1.commit()
    obs.append({"actor": "s1", "step": "commit", "value": "committed", "error": None})
    err = None
    try:
        s2.commit()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s2.rollback()
    obs.append({"actor": "s2", "step": "commit_write_skew", "value": None, "error": err})
    # Retry s2 under SERIALIZABLE enforcing invariant count >= 2 before leaving on-call
    s2.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    c2_retry = s2.execute("SELECT count(*) FROM on_call WHERE active").fetchone()[0]
    if c2_retry >= 2:
        s2.execute("UPDATE on_call SET active = false WHERE doc = 'bob'")
    s2.commit()
    obs.append({"actor": "s2", "step": "retry_active_seen", "value": int(c2_retry), "error": None})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["on_call"])}}}))
""",
            "predicates": [
                {"name": "s1_commit_ok", "actor": "s1", "step": "commit", "allowed_values": ["committed"], "must_succeed": True},
                {"name": "s2_ssi_40001", "actor": "s2", "step": "commit_write_skew", "expect_error_contains": "40001"},
                {"name": "s2_retry_sees_1", "actor": "s2", "step": "retry_active_seen", "allowed_values": [1], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_ev_ssi_receipt_report_3sess",
            "split": "eval",
            "family": "ssi_write_skew_and_retry",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/receipt-report.spec",
            "title": "Three-session SSI batch-cutover anomaly (receipt-report) triggers 40001 and resolves on retry",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE ctl (k text PRIMARY KEY, batch_no int)")
    c.execute("CREATE TABLE receipts (id int PRIMARY KEY, batch_no int, amt int)")
    c.execute("INSERT INTO ctl VALUES ('deposit', 1)")
    c.execute("INSERT INTO receipts VALUES (1, 1, 100)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2, psycopg.connect(dsn, autocommit=False) as s3:
    s1.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    s2.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    s3.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")

    # s1 reads current batch=1 (before s2 advances it)
    b1 = s1.execute("SELECT batch_no FROM ctl WHERE k='deposit'").fetchone()[0]
    # s2 advances current batch to 2 and commits
    s2.execute("UPDATE ctl SET batch_no = batch_no + 1 WHERE k='deposit'")
    s2.commit()
    obs.append({"actor": "s2", "step": "advance_batch", "value": 2, "error": None})

    # s3 reads closed batch=1 (sees ctl=2, receipts sum=100) and commits
    b3 = s3.execute("SELECT batch_no FROM ctl WHERE k='deposit'").fetchone()[0]
    tot3 = s3.execute("SELECT sum(amt) FROM receipts WHERE batch_no = %s", (b3 - 1,)).fetchone()[0]
    s3.commit()
    obs.append({"actor": "s3", "step": "report_closed_batch", "value": int(tot3), "error": None})

    # s1 tries to insert late receipt into already-reported batch 1 -> SSI 40001!
    err = None
    try:
        s1.execute("INSERT INTO receipts VALUES (2, %s, 50)", (b1,))
        s1.commit()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s1.rollback()
    obs.append({"actor": "s1", "step": "late_insert_ssi", "value": None, "error": err})

    # s1 retries and inserts into batch 2 cleanly
    s1.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    b1_retry = s1.execute("SELECT batch_no FROM ctl WHERE k='deposit'").fetchone()[0]
    s1.execute("INSERT INTO receipts VALUES (2, %s, 50)", (b1_retry,))
    s1.commit()
    obs.append({"actor": "s1", "step": "retry_batch_no", "value": int(b1_retry), "error": None})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["ctl", "receipts"])}}}))
""",
            "predicates": [
                {"name": "s3_report_100", "actor": "s3", "step": "report_closed_batch", "allowed_values": [100], "must_succeed": True},
                {"name": "s1_ssi_40001", "actor": "s1", "step": "late_insert_ssi", "expect_error_contains": "40001"},
                {"name": "s1_retry_batch2", "actor": "s1", "step": "retry_batch_no", "allowed_values": [2], "must_succeed": True},
            ],
        },
        {
            "id": "w44c_ev_ssi_project_manager_skew",
            "split": "eval",
            "family": "ssi_write_skew_and_retry",
            "mode": "isolation",
            "upstream": "src/test/isolation/specs/project-manager.spec",
            "title": "SERIALIZABLE prevents manager-demotion + project-assignment write skew (40001)",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
dsn = cfg["primary_dsn"]
with psycopg.connect(dsn, autocommit=True) as c:
    c.execute("CREATE TABLE staff (id int PRIMARY KEY, is_mgr bool)")
    c.execute("CREATE TABLE projects (pid int PRIMARY KEY, mgr_id int)")
    c.execute("INSERT INTO staff VALUES (1, true)")

obs = []
with psycopg.connect(dsn, autocommit=False) as s1, psycopg.connect(dsn, autocommit=False) as s2:
    s1.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    s2.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
    # s1 checks staff 1 has no projects, demotes staff 1
    pcnt = s1.execute("SELECT count(*) FROM projects WHERE mgr_id = 1").fetchone()[0]
    # s2 checks staff 1 is manager, assigns project 101 to staff 1
    is_m = s2.execute("SELECT is_mgr FROM staff WHERE id = 1").fetchone()[0]
    if pcnt == 0:
        s1.execute("UPDATE staff SET is_mgr = false WHERE id = 1")
    if is_m:
        s2.execute("INSERT INTO projects VALUES (101, 1)")
    s1.commit()
    obs.append({"actor": "s1", "step": "demote_commit", "value": "committed", "error": None})
    err = None
    try:
        s2.commit()
    except psycopg.Error as exc:
        err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        s2.rollback()
    obs.append({"actor": "s2", "step": "assign_project_ssi", "value": None, "error": err})

print(json.dumps({"observations": obs, "worlds": {"post_reopen_durable_world": {"db": snap_tables(dsn, ["staff", "projects"])}}}))
""",
            "predicates": [
                {"name": "s1_demote_ok", "actor": "s1", "step": "demote_commit", "allowed_values": ["committed"], "must_succeed": True},
                {"name": "s2_ssi_40001", "actor": "s2", "step": "assign_project_ssi", "expect_error_contains": "40001"},
            ],
        },
        # === EVAL HELD-OUT FAMILY 6: physical_streaming_replication_wal (2) ===
        {
            "id": "w44c_ev_stream_rep_committed_and_ro",
            "split": "eval",
            "family": "physical_streaming_replication_wal",
            "mode": "streaming_replication",
            "upstream": "src/test/recovery/t/001_stream_rep.pl",
            "title": "PostgreSQL 18 physical WAL streaming replication: committed rows stream, uncommitted stays primary-only, standby rejects writes (25006)",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
p_dsn = cfg["primary_dsn"]
s_dsn = cfg["standby_dsn"]

with psycopg.connect(p_dsn, autocommit=True) as p:
    p.execute("CREATE TABLE rep_orders (id int PRIMARY KEY, tag text)")
    p.execute("INSERT INTO rep_orders VALUES (1, 'committed_a'), (2, 'committed_b')")

wait_standby_caught_up(p_dsn, s_dsn)

obs = []
with psycopg.connect(p_dsn, autocommit=False) as p_open:
    p_open.execute("INSERT INTO rep_orders VALUES (3, 'uncommitted_primary')")
    with psycopg.connect(s_dsn, autocommit=True) as st:
        in_rec = st.execute("SELECT pg_is_in_recovery()").fetchone()[0]
        ids_st = [r[0] for r in st.execute("SELECT id FROM rep_orders ORDER BY id").fetchall()]
        obs.append({"actor": "standby0", "step": "is_in_recovery", "value": bool(in_rec), "error": None})
        obs.append({"actor": "standby0", "step": "visible_ids", "value": ids_st, "error": None})
        ro_err = None
        try:
            st.execute("INSERT INTO rep_orders VALUES (99, 'illegal_standby_write')")
        except psycopg.Error as exc:
            ro_err = f"{exc.sqlstate}: {str(exc).splitlines()[0]}"
        obs.append({"actor": "standby0", "step": "reject_write_25006", "value": None, "error": ro_err})
    p_open.rollback()

wait_standby_caught_up(p_dsn, s_dsn)
primary_db = snap_tables(p_dsn, ["rep_orders"])
standby_db = snap_tables(s_dsn, ["rep_orders"])
print(json.dumps({
    "observations": obs,
    "worlds": {
        "post_reopen_durable_world": {"db": primary_db},
        "replica_worlds": {"standby0": standby_db},
    },
}))
""",
            "predicates": [
                {"name": "standby_in_recovery", "actor": "standby0", "step": "is_in_recovery", "allowed_values": [True], "must_succeed": True},
                {"name": "standby_only_committed", "actor": "standby0", "step": "visible_ids", "allowed_values": [[1, 2]], "forbidden_values": [[1, 2, 3]], "must_succeed": True},
                {"name": "standby_readonly_25006", "actor": "standby0", "step": "reject_write_25006", "expect_error_contains": "25006"},
            ],
        },
        {
            "id": "w44c_ev_stream_rep_pause_resume_lag",
            "split": "eval",
            "family": "physical_streaming_replication_wal",
            "mode": "streaming_replication",
            "upstream": "src/test/recovery/t/005_replay_delay.pl",
            "title": "Physical standby pg_wal_replay_pause separates primary-only commits until pg_wal_replay_resume catches up",
            "code": _PY_PG_HELPERS + r"""
cfg = json.loads(open(sys.argv[1]).read())
p_dsn = cfg["primary_dsn"]
s_dsn = cfg["standby_dsn"]

with psycopg.connect(p_dsn, autocommit=True) as p:
    p.execute("CREATE TABLE batches (id int PRIMARY KEY, stage text)")
    p.execute("INSERT INTO batches VALUES (1, 'batch_A')")

wait_standby_caught_up(p_dsn, s_dsn)
obs = []

with psycopg.connect(s_dsn, autocommit=True) as st:
    st.execute("SELECT pg_wal_replay_pause()")
    for _ in range(40):
        if st.execute("SELECT pg_get_wal_replay_pause_state()").fetchone()[0] == "paused":
            break
        time.sleep(0.05)

with psycopg.connect(p_dsn, autocommit=True) as p:
    p.execute("INSERT INTO batches VALUES (2, 'batch_B_primary_only_while_paused')")
    p_ids = [r[0] for r in p.execute("SELECT id FROM batches ORDER BY id").fetchall()]
    obs.append({"actor": "primary", "step": "ids_while_standby_paused", "value": p_ids, "error": None})

time.sleep(0.15)
with psycopg.connect(s_dsn, autocommit=True) as st:
    s_paused_ids = [r[0] for r in st.execute("SELECT id FROM batches ORDER BY id").fetchall()]
    obs.append({"actor": "standby0", "step": "ids_while_paused", "value": s_paused_ids, "error": None})
    st.execute("SELECT pg_wal_replay_resume()")

wait_standby_caught_up(p_dsn, s_dsn)
with psycopg.connect(s_dsn, autocommit=True) as st:
    s_resumed_ids = [r[0] for r in st.execute("SELECT id FROM batches ORDER BY id").fetchall()]
    obs.append({"actor": "standby0", "step": "ids_after_resume", "value": s_resumed_ids, "error": None})

primary_db = snap_tables(p_dsn, ["batches"])
standby_db = snap_tables(s_dsn, ["batches"])
print(json.dumps({
    "observations": obs,
    "worlds": {
        "post_reopen_durable_world": {"db": primary_db},
        "replica_worlds": {"standby0": standby_db},
    },
}))
""",
            "predicates": [
                {"name": "primary_has_1_2", "actor": "primary", "step": "ids_while_standby_paused", "allowed_values": [[1, 2]], "must_succeed": True},
                {"name": "standby_paused_only_1", "actor": "standby0", "step": "ids_while_paused", "allowed_values": [[1]], "forbidden_values": [[1, 2]], "must_succeed": True},
                {"name": "standby_resumed_1_2", "actor": "standby0", "step": "ids_after_resume", "allowed_values": [[1, 2]], "must_succeed": True},
            ],
        },
    ]


def _run_pg_scenario(python_code: str, *, mode: str, timeout: int = 35) -> dict[str, Any]:
    repl = mode == "streaming_replication"
    with ephemeral_pg_cluster(replication=repl) as cfg:
        with tempfile.TemporaryDirectory(prefix="w44c_run_") as td:
            cfg_p = Path(td) / "cfg.json"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            script_p = Path(td) / "scenario.py"
            script_p.write_text(python_code, encoding="utf-8")
            proc = subprocess.run(
                [venv_python(), str(script_p), str(cfg_p)],
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                return {
                    "ok": False,
                    "error": f"scenario_exit:{proc.returncode}:{proc.stderr.strip()[:350]}",
                }
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                return {"ok": False, "error": "empty_stdout"}
            try:
                data = json.loads(lines[-1])
            except Exception as exc:
                return {"ok": False, "error": f"stdout_json_error:{exc}"}
            return {"ok": True, "data": data}


def build_track_44c_rows(run_tmp: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest upstream postgres/postgres isolation & recovery specs and run all 25 PG18.6 scenarios live."""
    repo_dir, commit_sha = ensure_repo_cloned_in(
        run_tmp,
        PG_REPO,
        sparse_paths=("src/test/isolation/specs/*.spec", "src/test/recovery/t/*.pl", "COPYRIGHT"),
    )
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in _specs_44c():
        tid = spec["id"]
        try:
            up_path = repo_dir / spec["upstream"]
            if not up_path.is_file():
                raise FileNotFoundError(f"Missing upstream postgres file: {spec['upstream']}")
            up_excerpt = "\n".join(up_path.read_text(encoding="utf-8", errors="replace").splitlines()[:45])

            run = _run_pg_scenario(spec["code"], mode=spec["mode"])
            if not run["ok"]:
                raise RuntimeError(f"Gold PG18 run failed for {tid}: {run['error']}")
            out = run["data"]
            vis_res = grade_visibility_predicates(out["observations"], spec["predicates"])
            if not vis_res["passed"]:
                raise RuntimeError(f"Gold visibility predicates failed for {tid}: {vis_res}")
            dur_res = grade_durability_episode(out["worlds"], out["worlds"])
            if not dur_res["passed"]:
                raise RuntimeError(f"Gold durability check failed for {tid}: {dur_res}")

            gold_obj = {
                "mode": spec["mode"],
                "expected_observations": out["observations"],
                "expected_worlds": out["worlds"],
                "python_code": spec["code"],
            }
            user_prompt = (
                f"### PostgreSQL 18.6 Multi-Session / Recovery Task: {spec['title']}\n"
                f"- Upstream source: `{PG_REPO}` (`{spec['upstream']}`, commit `{commit_sha[:12]}`, license `{PG_LICENSE}`)\n"
                f"- Anomaly / Recovery family: `{spec['family']}` (mode=`{spec['mode']}`)\n\n"
                f"#### Upstream PostgreSQL spec excerpt (`{spec['upstream']}`)\n"
                f"```sql\n{up_excerpt}\n```\n\n"
                f"#### Visibility predicates to satisfy\n"
                f"```json\n{json.dumps(spec['predicates'], indent=2)}\n```\n\n"
                f"Implement a live `psycopg` multi-session runner against ephemeral PostgreSQL 18.6 cluster(s), "
                f"predicting exact per-session visibility observations (`actor`, `step`, `value`, `error`) and "
                f"durable/replica world snapshots."
            )
            verifier = {
                "kind": VERIFIER_KIND_44C,
                "mode": spec["mode"],
                "predicates": spec["predicates"],
                "expected_worlds": out["worlds"],
            }
            metadata = {
                "oss_repo": PG_REPO,
                "oss_commit": commit_sha,
                "oss_subpath": spec["upstream"],
                "oss_license": PG_LICENSE,
                "pg_mode": spec["mode"],
                "predicate_count": len(spec["predicates"]),
                "has_replica_worlds": "replica_worlds" in out["worlds"],
                "has_pre_crash_world": "pre_crash_visible_world" in out["worlds"],
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44C,
                family=spec["family"],
                language="sql+python",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_44c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live ephemeral PostgreSQL 18.6 verification with `grade_visibility_predicates` + `grade_durability_episode`."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict) or not isinstance(pred.get("python_code"), str):
        return {"passed": False, "error": "missing_python_code"}

    ver = row["verifier"]
    if pred.get("mode") != ver["mode"]:
        return {"passed": False, "error": f"mode_mismatch:{pred.get('mode')}!={ver['mode']}"}

    # 1. Grade predicted observations & predicted worlds BEFORE live execution
    pred_vis = grade_visibility_predicates(pred.get("expected_observations") or [], ver["predicates"])
    if not pred_vis["passed"]:
        return {"passed": False, "error": f"predicted_visibility_failed:{pred_vis['failures']}"}
    pred_dur = grade_durability_episode(ver["expected_worlds"], pred.get("expected_worlds") or {})
    if not pred_dur["passed"]:
        return {"passed": False, "error": f"predicted_world_failed:{pred_dur['failures']}"}

    # 2. Execute live against real ephemeral PostgreSQL 18.6 cluster(s)
    run = _run_pg_scenario(pred["python_code"], mode=ver["mode"])
    if not run["ok"]:
        return {"passed": False, "error": run["error"]}
    out = run["data"]
    live_vis = grade_visibility_predicates(out.get("observations") or [], ver["predicates"])
    if not live_vis["passed"]:
        return {"passed": False, "error": f"live_visibility_failed:{live_vis['failures']}"}
    live_dur = grade_durability_episode(ver["expected_worlds"], out.get("worlds") or {})
    if not live_dur["passed"]:
        return {"passed": False, "error": f"live_world_failed:{live_dur['failures']}"}

    return {
        "passed": True,
        "visibility_score": live_vis["score"],
        "durability_score": live_dur["score"],
    }


def make_track_44c_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    negs: dict[str, str] = {}

    # 1. Corrupt predicted visibility observation targeted by predicates (wrong value + cleared SQLSTATE)
    n1 = copy.deepcopy(gold)
    for obs in n1.get("expected_observations") or []:
        obs["value"] = "__CORRUPT_VISIBILITY__"
        obs["error"] = None
    negs["wrong_visibility_prediction"] = format_json_gold(n1)

    # 2. Corrupt expected durable/replica world snapshot
    n2 = copy.deepcopy(gold)
    n2["expected_worlds"]["post_reopen_durable_world"] = {"db": {"corrupted_table": [{"id": -999}]}}
    negs["wrong_durable_world"] = format_json_gold(n2)

    # 3. Live PG18 script bug: prints empty observations / missing tables
    n3 = copy.deepcopy(gold)
    n3["python_code"] = "import json; print(json.dumps({'observations': [], 'worlds': {}}))\n"
    negs["live_pg_empty_runner"] = format_json_gold(n3)

    return negs
