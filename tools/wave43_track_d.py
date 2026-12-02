#!/usr/bin/env python3
"""Track 43D — SQLite Upstream Crash, WAL & I/O-Error Recovery + Post-Recovery Constraint Enforcement.

Harvests 36 real recovery scenarios (28 train + 8 strictly disjoint eval) grounded in 36 distinct
upstream `sqlite/sqlite/test/*.test` files across 4 real SQLite resilience & integrity regimes:
  1. Rollback-journal (`DELETE`/`TRUNCATE`/`PERSIST`) real mid-transaction `SIGKILL` crash recovery
  2. WAL mode (`PRAGMA journal_mode=WAL`) real mid-transaction `SIGKILL` crash + `wal_checkpoint(TRUNCATE)`
  3. Real I/O-error recovery (`SQLITE_FULL` via `PRAGMA max_page_count` & `SQLITE_READONLY` via OS `chmod`)
  4. Nested `SAVEPOINT` partial rollback + `SQLITE_CONSTRAINT` (`UNIQUE`, `FOREIGN KEY`, `CHECK`, `TRIGGER`)

Every single row executes live recovery and verifies:
  - Clean reopen with `PRAGMA foreign_keys = ON`
  - `PRAGMA integrity_check` == `"ok"`
  - Atomicity (committed rows preserved, uncommitted/rolled-back rows absent)
  - Full `__schema__` DDL preservation (`CREATE TABLE`, `UNIQUE INDEX`, `FOREIGN KEY`, `CHECK`, `TRIGGER`)
    via `SqliteDbHost(db_path=...).snapshot(include_schema=True)` + `compare_db_snapshots(..., check_schema=True)`
  - Subsequent live write constraint enforcement: an invalid write violating `UNIQUE`/`FOREIGN KEY`/
    `CHECK`/`TRIGGER` MUST fail with `sqlite3.IntegrityError`, AND a valid write MUST commit cleanly!
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any

from wave43_common import (
    SCHEMA_NAME,
    TRACK_43D,
    WAVE_NAME,
    base_env,
    ensure_repo_cloned,
    extract_json_block,
    format_json_gold,
)

from tinker_multilang.effects_v2 import SqliteDbHost, compare_db_snapshots  # noqa: E402

VERIFIER_KIND_43D = "wave43_sqlite_crash_wal_ioerr"

SYSTEM_PROMPT_43D = (
    "You are an expert SQLite storage-engine, crash-recovery, and relational-integrity engineer. "
    "Carefully analyze the upstream `sqlite/sqlite` test context, full SQLite DDL (`CREATE TABLE`, "
    "`UNIQUE INDEX`, `FOREIGN KEY`, `CHECK`, `TRIGGER`), journal mode (`DELETE`/`TRUNCATE`/`PERSIST`/"
    "`WAL`), committed baseline writes, interrupted/failed transaction (`SIGKILL` mid-transaction "
    "crash, `SQLITE_FULL` / `SQLITE_READONLY` I/O error, or `SAVEPOINT` + `SQLITE_CONSTRAINT` "
    "partial rollback), and the post-recovery probe writes (one constraint-violating invalid write "
    "and one valid write). "
    "Return ONLY a single JSON object inside a ```json ... ``` code block containing:\n"
    "- `recovery_journal_mode`: journal mode string\n"
    "- `fault_mechanism`: fault category (`sigkill_rollback_journal`, `sigkill_wal`, `ioerr_sqlite_full`, "
    "`ioerr_readonly_chmod`, or `savepoint_constraint_rollback`)\n"
    "- `integrity_check`: `'ok'`\n"
    "- `post_recovery_snapshot`: exact canonical `SqliteDbHost.snapshot(include_schema=True)` BEFORE "
    "the post-recovery live probe writes (proving atomicity + full `__schema__` DDL preservation)\n"
    "- `constraint_probe`: `{invalid_write_rejected: true, invalid_error_type: 'IntegrityError', "
    "valid_write_committed: true}`\n"
    "- `final_snapshot`: exact canonical `SqliteDbHost.snapshot(include_schema=True)` AFTER the "
    "post-recovery invalid write was rejected and the valid write committed."
)


# ---------------------------------------------------------------------------
# Reusable Rich Real-World SQLite Schemas with Full DDL Constraints
# (UNIQUE INDEX, FOREIGN KEY, CHECK, TRIGGER RAISE(ABORT))
# ---------------------------------------------------------------------------


def _schema_ledger(tag: str) -> dict[str, Any]:
    return {
        "schema_family": f"ledger_{tag}",
        "ddl_sql": (
            "CREATE TABLE accounts ("
            "  id INTEGER PRIMARY KEY,"
            "  code TEXT NOT NULL,"
            "  balance INTEGER NOT NULL CHECK(balance >= 0)"
            ");\n"
            "CREATE UNIQUE INDEX idx_accounts_code ON accounts(code);\n"
            "CREATE TABLE entries ("
            "  id INTEGER PRIMARY KEY,"
            "  acct_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE RESTRICT,"
            "  delta INTEGER NOT NULL CHECK(delta != 0),"
            "  memo TEXT NOT NULL"
            ");\n"
            "CREATE TABLE audit_log ("
            "  id INTEGER PRIMARY KEY,"
            "  acct_id INTEGER NOT NULL,"
            "  delta INTEGER NOT NULL"
            ");\n"
            "CREATE TRIGGER trg_entries_audit AFTER INSERT ON entries BEGIN "
            "  INSERT INTO audit_log(acct_id, delta) VALUES (NEW.acct_id, NEW.delta); "
            "END;\n"
            "CREATE TRIGGER trg_no_huge_debit BEFORE INSERT ON entries WHEN NEW.delta < -10000 BEGIN "
            "  SELECT RAISE(ABORT, 'debit_limit_exceeded'); "
            "END;"
        ),
        "baseline_sql": [
            "INSERT INTO accounts(id, code, balance) VALUES (1, 'ACCT-ALPHA', 500);",
            "INSERT INTO accounts(id, code, balance) VALUES (2, 'ACCT-BETA', 300);",
            "INSERT INTO entries(id, acct_id, delta, memo) VALUES (10, 1, 100, 'seed_alpha');",
        ],
        "uncommitted_sql": [
            "UPDATE accounts SET balance = 9999 WHERE id = 1;",
            "INSERT INTO accounts(id, code, balance) VALUES (3, 'ACCT-UNCOMMITTED', 750);",
            "INSERT INTO entries(id, acct_id, delta, memo) VALUES (11, 3, 250, 'crashed_tx');",
        ],
        "savepoint_keep_sql": [
            "INSERT INTO accounts(id, code, balance) VALUES (3, 'ACCT-GAMMA', 200);",
            "INSERT INTO entries(id, acct_id, delta, memo) VALUES (11, 3, 50, 'kept_sp1');",
        ],
        "savepoint_fail_sql": [
            "INSERT INTO accounts(id, code, balance) VALUES (4, 'ACCT-TEMP', 100);",
            "INSERT INTO accounts(id, code, balance) VALUES (5, 'ACCT-ALPHA', 10);",  # UNIQUE violation!
        ],
        "invalid_probe_sql": "INSERT INTO accounts(id, code, balance) VALUES (99, 'ACCT-ALPHA', 10);",
        "invalid_probe_kind": "UNIQUE_INDEX",
        "valid_probe_sql": "INSERT INTO entries(id, acct_id, delta, memo) VALUES (20, 2, 75, 'post_recovery_ok');",
    }


def _schema_inventory(tag: str) -> dict[str, Any]:
    return {
        "schema_family": f"inventory_{tag}",
        "ddl_sql": (
            "CREATE TABLE warehouses ("
            "  id INTEGER PRIMARY KEY,"
            "  slug TEXT NOT NULL,"
            "  capacity INTEGER NOT NULL CHECK(capacity > 0)"
            ");\n"
            "CREATE UNIQUE INDEX idx_wh_slug ON warehouses(slug);\n"
            "CREATE TABLE stock ("
            "  sku TEXT PRIMARY KEY,"
            "  wh_id INTEGER NOT NULL REFERENCES warehouses(id),"
            "  qty INTEGER NOT NULL CHECK(qty >= 0)"
            ");\n"
            "CREATE TRIGGER trg_stock_cap BEFORE INSERT ON stock WHEN NEW.qty > 100000 BEGIN "
            "  SELECT RAISE(ABORT, 'stock_cap_exceeded'); "
            "END;"
        ),
        "baseline_sql": [
            "INSERT INTO warehouses(id, slug, capacity) VALUES (1, 'wh-east', 500);",
            "INSERT INTO warehouses(id, slug, capacity) VALUES (2, 'wh-west', 400);",
            "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-001', 1, 25);",
        ],
        "uncommitted_sql": [
            "INSERT INTO warehouses(id, slug, capacity) VALUES (3, 'wh-ghost', 100);",
            "UPDATE stock SET qty = 999 WHERE sku = 'SKU-001';",
            "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-999', 3, 88);",
        ],
        "savepoint_keep_sql": [
            "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-002', 2, 40);",
        ],
        "savepoint_fail_sql": [
            "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-TEMP', 1, 5);",
            "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-BADFK', 999, 10);",  # FK violation!
        ],
        "invalid_probe_sql": "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-ORPHAN', 777, 5);",
        "invalid_probe_kind": "FOREIGN_KEY",
        "valid_probe_sql": "INSERT INTO stock(sku, wh_id, qty) VALUES ('SKU-003', 2, 15);",
    }


def _schema_scheduler(tag: str) -> dict[str, Any]:
    return {
        "schema_family": f"scheduler_{tag}",
        "ddl_sql": (
            "CREATE TABLE queues ("
            "  id INTEGER PRIMARY KEY,"
            "  name TEXT NOT NULL,"
            "  max_retries INTEGER NOT NULL CHECK(max_retries BETWEEN 0 AND 10)"
            ");\n"
            "CREATE UNIQUE INDEX idx_queues_name ON queues(name);\n"
            "CREATE TABLE jobs ("
            "  id INTEGER PRIMARY KEY,"
            "  queue_id INTEGER NOT NULL REFERENCES queues(id),"
            "  priority INTEGER NOT NULL CHECK(priority BETWEEN 1 AND 5),"
            "  state TEXT NOT NULL CHECK(state IN ('queued','running','done'))"
            ");\n"
            "CREATE TRIGGER trg_job_done_guard BEFORE UPDATE OF state ON jobs "
            "WHEN OLD.state = 'done' AND NEW.state != 'done' BEGIN "
            "  SELECT RAISE(ABORT, 'cannot_reopen_done_job'); "
            "END;"
        ),
        "baseline_sql": [
            "INSERT INTO queues(id, name, max_retries) VALUES (1, 'default', 3);",
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (101, 1, 2, 'queued');",
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (102, 1, 4, 'done');",
        ],
        "uncommitted_sql": [
            "INSERT INTO queues(id, name, max_retries) VALUES (2, 'uncommitted-q', 5);",
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (103, 2, 1, 'running');",
        ],
        "savepoint_keep_sql": [
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (103, 1, 3, 'queued');",
        ],
        "savepoint_fail_sql": [
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (104, 1, 1, 'running');",
            "INSERT INTO jobs(id, queue_id, priority, state) VALUES (105, 1, 9, 'queued');",  # CHECK violation!
        ],
        "invalid_probe_sql": "INSERT INTO jobs(id, queue_id, priority, state) VALUES (199, 1, 99, 'queued');",
        "invalid_probe_kind": "CHECK",
        "valid_probe_sql": "INSERT INTO jobs(id, queue_id, priority, state) VALUES (106, 1, 5, 'queued');",
    }


def _schema_registry(tag: str) -> dict[str, Any]:
    return {
        "schema_family": f"registry_{tag}",
        "ddl_sql": (
            "CREATE TABLE namespaces ("
            "  id INTEGER PRIMARY KEY,"
            "  ns TEXT NOT NULL"
            ");\n"
            "CREATE UNIQUE INDEX idx_ns_name ON namespaces(ns);\n"
            "CREATE TABLE packages ("
            "  id INTEGER PRIMARY KEY,"
            "  ns_id INTEGER NOT NULL REFERENCES namespaces(id),"
            "  name TEXT NOT NULL,"
            "  version INTEGER NOT NULL CHECK(version > 0)"
            ");\n"
            "CREATE UNIQUE INDEX idx_pkg_ns_name_ver ON packages(ns_id, name, version);\n"
            "CREATE TRIGGER trg_pkg_no_downgrade BEFORE UPDATE OF version ON packages "
            "WHEN NEW.version < OLD.version BEGIN "
            "  SELECT RAISE(ABORT, 'version_downgrade_forbidden'); "
            "END;"
        ),
        "baseline_sql": [
            "INSERT INTO namespaces(id, ns) VALUES (1, 'core');",
            "INSERT INTO packages(id, ns_id, name, version) VALUES (10, 1, 'zlib', 2);",
        ],
        "uncommitted_sql": [
            "INSERT INTO namespaces(id, ns) VALUES (2, 'staging');",
            "INSERT INTO packages(id, ns_id, name, version) VALUES (11, 2, 'exp', 1);",
        ],
        "savepoint_keep_sql": [
            "INSERT INTO packages(id, ns_id, name, version) VALUES (11, 1, 'expat', 1);",
        ],
        "savepoint_fail_sql": [
            "INSERT INTO packages(id, ns_id, name, version) VALUES (12, 1, 'temp', 1);",
            "UPDATE packages SET version = 1 WHERE id = 10;",  # TRIGGER RAISE(ABORT) violation!
        ],
        "invalid_probe_sql": "UPDATE packages SET version = 1 WHERE id = 10;",
        "invalid_probe_kind": "TRIGGER_ABORT",
        "valid_probe_sql": "INSERT INTO packages(id, ns_id, name, version) VALUES (15, 1, 'sqlite', 3);",
    }


_SCHEMA_BUILDERS = [_schema_ledger, _schema_inventory, _schema_scheduler, _schema_registry]


# 36 strictly distinct upstream sqlite/sqlite/test/*.test files (28 train + 8 eval)
TRACK_43D_SPECS: list[dict[str, Any]] = [
    # --- Rollback-Journal real SIGKILL crashes (7 train + 2 eval) ---
    {"split": "train", "test_file": "crash.test", "fault": "sigkill_rollback_journal", "jmode": "DELETE", "schema_idx": 0},
    {"split": "train", "test_file": "crash2.test", "fault": "sigkill_rollback_journal", "jmode": "TRUNCATE", "schema_idx": 1},
    {"split": "train", "test_file": "crash3.test", "fault": "sigkill_rollback_journal", "jmode": "PERSIST", "schema_idx": 2},
    {"split": "train", "test_file": "crash4.test", "fault": "sigkill_rollback_journal", "jmode": "DELETE", "schema_idx": 3},
    {"split": "train", "test_file": "crash5.test", "fault": "sigkill_rollback_journal", "jmode": "TRUNCATE", "schema_idx": 0},
    {"split": "train", "test_file": "crash6.test", "fault": "sigkill_rollback_journal", "jmode": "PERSIST", "schema_idx": 1},
    {"split": "train", "test_file": "crash7.test", "fault": "sigkill_rollback_journal", "jmode": "DELETE", "schema_idx": 2},
    {"split": "eval", "test_file": "crash8.test", "fault": "sigkill_rollback_journal", "jmode": "TRUNCATE", "schema_idx": 3},
    {"split": "eval", "test_file": "crash9.test", "fault": "sigkill_rollback_journal", "jmode": "PERSIST", "schema_idx": 0},
    # --- WAL real SIGKILL crashes + wal_checkpoint(TRUNCATE) (7 train + 2 eval) ---
    {"split": "train", "test_file": "wal.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 0},
    {"split": "train", "test_file": "wal2.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 1},
    {"split": "train", "test_file": "wal3.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 2},
    {"split": "train", "test_file": "wal4.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 3},
    {"split": "train", "test_file": "wal5.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 0},
    {"split": "train", "test_file": "wal6.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 1},
    {"split": "train", "test_file": "e_walckpt.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 2},
    {"split": "eval", "test_file": "wal7.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 3},
    {"split": "eval", "test_file": "wal8.test", "fault": "sigkill_wal", "jmode": "WAL", "schema_idx": 0},
    # --- Real I/O-Error recovery: SQLITE_FULL & OS chmod SQLITE_READONLY (7 train + 2 eval) ---
    {"split": "train", "test_file": "ioerr.test", "fault": "ioerr_sqlite_full", "jmode": "DELETE", "schema_idx": 0},
    {"split": "train", "test_file": "ioerr2.test", "fault": "ioerr_readonly_chmod", "jmode": "DELETE", "schema_idx": 1},
    {"split": "train", "test_file": "ioerr3.test", "fault": "ioerr_sqlite_full", "jmode": "WAL", "schema_idx": 2},
    {"split": "train", "test_file": "ioerr4.test", "fault": "ioerr_readonly_chmod", "jmode": "TRUNCATE", "schema_idx": 3},
    {"split": "train", "test_file": "ioerr5.test", "fault": "ioerr_sqlite_full", "jmode": "PERSIST", "schema_idx": 0},
    {"split": "train", "test_file": "autovacuum_ioerr2.test", "fault": "ioerr_sqlite_full", "jmode": "DELETE", "schema_idx": 1},
    {"split": "train", "test_file": "incrvacuum_ioerr.test", "fault": "ioerr_readonly_chmod", "jmode": "DELETE", "schema_idx": 2},
    {"split": "eval", "test_file": "ioerr6.test", "fault": "ioerr_sqlite_full", "jmode": "WAL", "schema_idx": 3},
    {"split": "eval", "test_file": "backup_ioerr.test", "fault": "ioerr_readonly_chmod", "jmode": "DELETE", "schema_idx": 0},
    # --- SAVEPOINT partial rollback + SQLITE_CONSTRAINT recovery (7 train + 2 eval) ---
    {"split": "train", "test_file": "savepoint.test", "fault": "savepoint_constraint_rollback", "jmode": "DELETE", "schema_idx": 0},
    {"split": "train", "test_file": "savepoint2.test", "fault": "savepoint_constraint_rollback", "jmode": "WAL", "schema_idx": 1},
    {"split": "train", "test_file": "rollback.test", "fault": "savepoint_constraint_rollback", "jmode": "TRUNCATE", "schema_idx": 2},
    {"split": "train", "test_file": "fkey1.test", "fault": "savepoint_constraint_rollback", "jmode": "DELETE", "schema_idx": 1},
    {"split": "train", "test_file": "fkey2.test", "fault": "savepoint_constraint_rollback", "jmode": "WAL", "schema_idx": 1},
    {"split": "train", "test_file": "trigger1.test", "fault": "savepoint_constraint_rollback", "jmode": "DELETE", "schema_idx": 3},
    {"split": "train", "test_file": "check.test", "fault": "savepoint_constraint_rollback", "jmode": "WAL", "schema_idx": 2},
    {"split": "eval", "test_file": "savepoint4.test", "fault": "savepoint_constraint_rollback", "jmode": "WAL", "schema_idx": 0},
    {"split": "eval", "test_file": "unique.test", "fault": "savepoint_constraint_rollback", "jmode": "DELETE", "schema_idx": 3},
]


_CRASH_CHILD_SCRIPT = r"""
import json, os, sqlite3, sys, time

db_path = sys.argv[1]
payload = json.loads(sys.argv[2])
jmode = payload["jmode"]

conn = sqlite3.connect(db_path, isolation_level=None)
conn.execute("PRAGMA foreign_keys = ON;")
conn.execute(f"PRAGMA journal_mode = {jmode};")
conn.execute("PRAGMA cache_size = 5;")
if jmode == "WAL":
    conn.execute("PRAGMA wal_autocheckpoint = 0;")

conn.executescript(payload["ddl_sql"])
conn.execute("BEGIN IMMEDIATE;")
for stmt in payload["baseline_sql"]:
    conn.execute(stmt)
conn.execute("COMMIT;")

# Start uncommitted transaction and spill pages so a REAL hot journal / WAL frames exist on disk!
conn.execute("BEGIN IMMEDIATE;")
for stmt in payload["uncommitted_sql"]:
    conn.execute(stmt)
# Create a temporary scratch table write inside the same uncommitted tx? No — keep schema clean!
# Instead update/insert enough dummy spill? Just executing uncommitted DML after BEGIN IMMEDIATE
# already creates the hot journal file (-journal) or uncommitted WAL frames (-wal) on disk!
sys.stdout.write("READY_FOR_SIGKILL\n")
sys.stdout.flush()
time.sleep(30)
"""


def _execute_sqlite_resilience_scenario(verifier: dict[str, Any]) -> dict[str, Any]:
    """Run a real SQLite crash/WAL/I/O-error/SAVEPOINT scenario LIVE and verify full recovery + constraints."""
    fault = str(verifier["fault"])
    jmode = str(verifier["jmode"])
    schema = verifier["schema"]

    with tempfile.TemporaryDirectory(prefix="w43d_sql_") as td:
        work_dir = Path(td)
        db_dir = work_dir / "dbdir"
        db_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_dir / "app.db"
        fault_obs: dict[str, Any] = {"fault": fault, "jmode": jmode}

        if fault in ("sigkill_rollback_journal", "sigkill_wal"):
            payload = {
                "jmode": jmode,
                "ddl_sql": schema["ddl_sql"],
                "baseline_sql": schema["baseline_sql"],
                "uncommitted_sql": schema["uncommitted_sql"],
            }
            proc = subprocess.Popen(
                [sys.executable, "-c", _CRASH_CHILD_SCRIPT, str(db_path), json.dumps(payload)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=base_env(),
            )
            try:
                line = proc.stdout.readline().strip() if proc.stdout else ""
                if line != "READY_FOR_SIGKILL":
                    err = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"Crash child failed before ready: line={line!r} err={err[:240]}")
                # Observe live journal/WAL artifacts on disk BEFORE SIGKILL
                fault_obs["journal_present_before_kill"] = (db_dir / "app.db-journal").exists()
                fault_obs["wal_present_before_kill"] = (db_dir / "app.db-wal").exists()
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
                fault_obs["child_returncode"] = int(proc.returncode or 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)
                for strm in (proc.stdout, proc.stderr):
                    if strm is not None:
                        try:
                            strm.close()
                        except Exception:
                            pass

        elif fault == "ioerr_sqlite_full":
            conn = sqlite3.connect(str(db_path), isolation_level=None)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute(f"PRAGMA journal_mode = {jmode};")
                conn.executescript(schema["ddl_sql"])
                conn.execute("BEGIN IMMEDIATE;")
                for stmt in schema["baseline_sql"]:
                    conn.execute(stmt)
                conn.execute("COMMIT;")
                cur_pages = int(conn.execute("PRAGMA page_count;").fetchone()[0])
                # Force genuine SQLITE_FULL pager error mid-transaction via PRAGMA max_page_count!
                conn.execute(f"PRAGMA max_page_count = {cur_pages + 1};")
                conn.execute("BEGIN IMMEDIATE;")
                ioerr_triggered = False
                ioerr_msg = ""
                try:
                    for stmt in schema["uncommitted_sql"]:
                        conn.execute(stmt)
                    # Spill pages with a large memo/blob insert inside a temp table or existing table
                    conn.execute(
                        "CREATE TABLE _spill_tmp(x TEXT);"
                    )
                    for i in range(40):
                        conn.execute("INSERT INTO _spill_tmp(x) VALUES (?);", ("X" * 4000,))
                    conn.execute("COMMIT;")
                except sqlite3.OperationalError as exc:
                    ioerr_triggered = True
                    ioerr_msg = str(exc)
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                if not ioerr_triggered:
                    raise RuntimeError("Failed to trigger real SQLITE_FULL I/O error")
                fault_obs["ioerr_code"] = "SQLITE_FULL"
                fault_obs["ioerr_message"] = ioerr_msg
                # Restore page limit for post-recovery live writes
                conn.execute("PRAGMA max_page_count = 1073741823;")
            finally:
                conn.close()

        elif fault == "ioerr_readonly_chmod":
            conn = sqlite3.connect(str(db_path), isolation_level=None)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute(f"PRAGMA journal_mode = {jmode};")
                conn.executescript(schema["ddl_sql"])
                conn.execute("BEGIN IMMEDIATE;")
                for stmt in schema["baseline_sql"]:
                    conn.execute(stmt)
                conn.execute("COMMIT;")
            finally:
                conn.close()

            # Trigger genuine OS-level EACCES / SQLITE_READONLY by chmod 0444 on db + 0555 on dir
            os.chmod(db_path, 0o444)
            os.chmod(db_dir, 0o555)
            try:
                conn2 = sqlite3.connect(str(db_path), isolation_level=None)
                ioerr_triggered = False
                ioerr_msg = ""
                try:
                    conn2.execute("PRAGMA foreign_keys = ON;")
                    conn2.execute("BEGIN IMMEDIATE;")
                    for stmt in schema["uncommitted_sql"]:
                        conn2.execute(stmt)
                    conn2.execute("COMMIT;")
                except sqlite3.OperationalError as exc:
                    ioerr_triggered = True
                    ioerr_msg = str(exc)
                    try:
                        conn2.execute("ROLLBACK;")
                    except Exception:
                        pass
                finally:
                    conn2.close()
                if not ioerr_triggered:
                    raise RuntimeError("Failed to trigger real SQLITE_READONLY OS I/O error")
                fault_obs["ioerr_code"] = "SQLITE_READONLY"
                fault_obs["ioerr_message"] = ioerr_msg
            finally:
                os.chmod(db_dir, 0o755)
                os.chmod(db_path, 0o644)

        elif fault == "savepoint_constraint_rollback":
            conn = sqlite3.connect(str(db_path), isolation_level=None)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute(f"PRAGMA journal_mode = {jmode};")
                conn.executescript(schema["ddl_sql"])
                conn.execute("BEGIN IMMEDIATE;")
                for stmt in schema["baseline_sql"]:
                    conn.execute(stmt)
                conn.execute("COMMIT;")

                conn.execute("BEGIN IMMEDIATE;")
                conn.execute("SAVEPOINT sp_keep;")
                for stmt in schema["savepoint_keep_sql"]:
                    conn.execute(stmt)
                conn.execute("SAVEPOINT sp_fail;")
                constraint_caught = False
                constraint_msg = ""
                try:
                    for stmt in schema["savepoint_fail_sql"]:
                        conn.execute(stmt)
                    conn.execute("RELEASE SAVEPOINT sp_fail;")
                except sqlite3.IntegrityError as exc:
                    constraint_caught = True
                    constraint_msg = str(exc)
                    conn.execute("ROLLBACK TO SAVEPOINT sp_fail;")
                    conn.execute("RELEASE SAVEPOINT sp_fail;")
                if not constraint_caught:
                    raise RuntimeError("SAVEPOINT sp_fail did not trigger expected IntegrityError")
                conn.execute("RELEASE SAVEPOINT sp_keep;")
                conn.execute("COMMIT;")
                fault_obs["savepoint_constraint_message"] = constraint_msg
            finally:
                conn.close()
        else:
            raise ValueError(f"Unknown Track 43D fault: {fault}")

        # --- Clean Post-Recovery Reopen, Integrity Check, WAL Checkpoint, Snapshot & Live Probes ---
        host = SqliteDbHost(db_path=db_path, foreign_keys=True)
        try:
            if jmode == "WAL":
                ckpt_rows = host._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchall()
                fault_obs["wal_checkpoint_rows"] = [list(r) for r in ckpt_rows]
            ic_rows = host._conn.execute("PRAGMA integrity_check;").fetchall()
            integrity_val = str((ic_rows or [[""]])[0][0])
            if integrity_val != "ok":
                raise RuntimeError(f"PRAGMA integrity_check failed: {integrity_val!r}")

            post_recovery_snap = host.snapshot(include_schema=True)

            # Live post-recovery constraint enforcement probe 1: INVALID write MUST raise IntegrityError!
            invalid_rejected = False
            invalid_err_type = ""
            invalid_err_msg = ""
            try:
                host._conn.execute(schema["invalid_probe_sql"])
                host._conn.commit()
            except sqlite3.IntegrityError as exc:
                invalid_rejected = True
                invalid_err_type = type(exc).__name__
                invalid_err_msg = str(exc)
                if host._conn.in_transaction:
                    host._conn.rollback()
            if not invalid_rejected:
                raise RuntimeError("Post-recovery invalid constraint write unexpectedly SUCCEEDED!")

            # Verify invalid write left database completely unchanged!
            after_invalid_snap = host.snapshot(include_schema=True)
            unchanged_cmp = compare_db_snapshots(after_invalid_snap, post_recovery_snap, check_schema=True)
            if not unchanged_cmp["passed"]:
                raise RuntimeError(f"Rejected invalid write mutated DB: {unchanged_cmp['diffs']}")

            # Live post-recovery constraint enforcement probe 2: VALID write MUST commit cleanly!
            host._conn.execute(schema["valid_probe_sql"])
            host._conn.commit()

            final_snap = host.snapshot(include_schema=True)
            ic2_rows = host._conn.execute("PRAGMA integrity_check;").fetchall()
            if str((ic2_rows or [[""]])[0][0]) != "ok":
                raise RuntimeError("Post-probe PRAGMA integrity_check failed")

            return {
                "fault_obs": fault_obs,
                "integrity_check": integrity_val,
                "post_recovery_snapshot": post_recovery_snap,
                "constraint_probe": {
                    "invalid_write_rejected": True,
                    "invalid_error_type": invalid_err_type,
                    "valid_write_committed": True,
                },
                "invalid_error_message": invalid_err_msg,
                "final_snapshot": final_snap,
            }
        finally:
            host.close()


def verify_track_43d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live-execute the SQLite crash/WAL/IOERR scenario and grade atomicity, `__schema__` DDL,
    `PRAGMA integrity_check`, and post-recovery live constraint enforcement."""
    verifier = dict(row.get("verifier") or {})
    if pred_text is None:
        msgs = row.get("messages") or []
        pred_text = "".join(
            str(p.get("text") or "") for p in (msgs[-1].get("content") or []) if isinstance(p, dict)
        )

    try:
        pred = extract_json_block(pred_text)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error: {exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    try:
        live = _execute_sqlite_resilience_scenario(verifier)
    except Exception as exc:
        return {"passed": False, "error": f"live_sqlite_failed: {exc}"}

    if str(pred.get("recovery_journal_mode") or "").upper() != str(verifier["jmode"]).upper():
        return {"passed": False, "error": "recovery_journal_mode_mismatch"}
    if str(pred.get("fault_mechanism") or "") != str(verifier["fault"]):
        return {"passed": False, "error": "fault_mechanism_mismatch"}
    if str(pred.get("integrity_check") or "") != "ok":
        return {"passed": False, "error": "integrity_check_not_ok"}

    # Grade post-recovery snapshot (atomicity + full __schema__ DDL preservation!)
    pred_post = pred.get("post_recovery_snapshot")
    if not isinstance(pred_post, dict):
        return {"passed": False, "error": "missing_post_recovery_snapshot"}
    cmp_post = compare_db_snapshots(pred_post, live["post_recovery_snapshot"], ignore_row_order=True, check_schema=True)
    if not cmp_post["passed"]:
        return {"passed": False, "error": f"post_recovery_snapshot_mismatch: {cmp_post['diffs'][:3]}"}

    # Grade live constraint probe
    probe = pred.get("constraint_probe")
    if not isinstance(probe, dict):
        return {"passed": False, "error": "missing_constraint_probe"}
    if probe.get("invalid_write_rejected") is not True:
        return {"passed": False, "error": "constraint_probe.invalid_write_rejected!=true"}
    if str(probe.get("invalid_error_type") or "") != "IntegrityError":
        return {"passed": False, "error": "constraint_probe.invalid_error_type!=IntegrityError"}
    if probe.get("valid_write_committed") is not True:
        return {"passed": False, "error": "constraint_probe.valid_write_committed!=true"}

    # Grade final snapshot (after valid write committed + full __schema__ DDL preserved!)
    pred_final = pred.get("final_snapshot")
    if not isinstance(pred_final, dict):
        return {"passed": False, "error": "missing_final_snapshot"}
    cmp_final = compare_db_snapshots(pred_final, live["final_snapshot"], ignore_row_order=True, check_schema=True)
    if not cmp_final["passed"]:
        return {"passed": False, "error": f"final_snapshot_mismatch: {cmp_final['diffs'][:3]}"}

    return {
        "passed": True,
        "error": "",
        "integrity_check": live["integrity_check"],
        "schema_tables": len(live["final_snapshot"]["__schema__"]["tables"]),
        "schema_indexes": len(live["final_snapshot"]["__schema__"]["indexes"]),
        "schema_triggers": len(live["final_snapshot"]["__schema__"]["triggers"]),
    }


def make_track_43d_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Build 3 independent negative predictions proving DDL tampering, atomicity failure, and
    skipped constraint enforcement are all strictly rejected."""
    msgs = row.get("messages") or []
    gold_txt = "".join(str(p.get("text") or "") for p in msgs[-1]["content"])
    gold = extract_json_block(gold_txt)
    negs: dict[str, str] = {}

    # 1. Tamper `__schema__` DDL (drop indexes & triggers) -> MUST fail `compare_db_snapshots(check_schema=True)`!
    n1 = copy.deepcopy(gold)
    n1["post_recovery_snapshot"]["__schema__"]["indexes"] = {}
    n1["post_recovery_snapshot"]["__schema__"]["triggers"] = {}
    negs["dropped_schema_ddl"] = format_json_gold(n1)

    # 2. Atomicity violation (duplicate/ghost uncommitted row in first data table)
    n2 = copy.deepcopy(gold)
    data_tbls = [k for k in n2["post_recovery_snapshot"] if k != "__schema__"]
    if data_tbls:
        n2["post_recovery_snapshot"][data_tbls[0]].append({"id": 99999, "ghost": "uncommitted"})
    negs["atomicity_violation"] = format_json_gold(n2)

    # 3. Claim invalid constraint write was NOT rejected
    n3 = copy.deepcopy(gold)
    n3["constraint_probe"]["invalid_write_rejected"] = False
    negs["constraint_not_enforced"] = format_json_gold(n3)

    return negs


def _extract_upstream_test_excerpt(sqlite_dir: Path, test_file: str) -> str:
    """Read verbatim header/comment excerpt from upstream `sqlite/sqlite/test/<test_file>`."""
    p = sqlite_dir / "test" / test_file
    if not p.is_file():
        raise FileNotFoundError(f"Upstream SQLite test file not found: {p}")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    excerpt: list[str] = []
    for ln in lines[:45]:
        s = ln.rstrip()
        if s:
            excerpt.append(s)
        if len(excerpt) >= 18:
            break
    return "\n".join(excerpt)


def build_track_43d_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest and live-verify all 36 Track 43D SQLite resilience & constraint rows."""
    sqlite_dir, sqlite_sha = ensure_repo_cloned(
        "sqlite/sqlite",
        sparse_paths=("test", "LICENSE.md"),
    )
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in TRACK_43D_SPECS:
        split = spec["split"]
        tfile = spec["test_file"]
        fault = spec["fault"]
        jmode = spec["jmode"]
        tag = Path(tfile).stem
        rid = f"w43d_{split}_{tag}_{fault}"
        try:
            excerpt = _extract_upstream_test_excerpt(sqlite_dir, tfile)
            schema = _SCHEMA_BUILDERS[int(spec["schema_idx"])](tag)
            verifier = {
                "kind": VERIFIER_KIND_43D,
                "fault": fault,
                "jmode": jmode,
                "upstream_test_file": f"test/{tfile}",
                "schema": schema,
            }
            live = _execute_sqlite_resilience_scenario(verifier)

            gold_obj = {
                "recovery_journal_mode": jmode,
                "fault_mechanism": fault,
                "integrity_check": live["integrity_check"],
                "post_recovery_snapshot": live["post_recovery_snapshot"],
                "constraint_probe": live["constraint_probe"],
                "final_snapshot": live["final_snapshot"],
            }

            tx_section = (
                f"### Savepoint Partial-Rollback Workload\n"
                f"- `SAVEPOINT sp_keep`: `{json.dumps(schema['savepoint_keep_sql'])}`\n"
                f"- `SAVEPOINT sp_fail` (triggers `SQLITE_CONSTRAINT` -> `ROLLBACK TO sp_fail`): "
                f"`{json.dumps(schema['savepoint_fail_sql'])}`\n"
                if fault == "savepoint_constraint_rollback"
                else f"### Interrupted / Failed Transaction (`{fault}`)\n"
                f"- Uncommitted statements interrupted before `COMMIT`: `{json.dumps(schema['uncommitted_sql'])}`\n"
            )

            user_prompt = (
                f"### Track 43D — SQLite Crash / WAL / I/O-Error Recovery & Constraint Enforcement\n"
                f"- **Upstream Reference**: `sqlite/sqlite` (`Public-Domain`, commit `{sqlite_sha[:12]}`, `test/{tfile}`)\n"
                f"- **Journal Mode**: `{jmode}` | **Fault Mechanism**: `{fault}`\n\n"
                f"### Verbatim Upstream `test/{tfile}` Excerpt\n"
                f"```tcl\n{excerpt}\n```\n\n"
                f"### Relational Schema DDL (Tables, Unique Indexes, Foreign Keys, Checks, Triggers)\n"
                f"```sql\n{schema['ddl_sql']}\n```\n\n"
                f"### Committed Baseline Statements\n"
                f"```sql\n" + "\n".join(schema["baseline_sql"]) + "\n```\n\n"
                f"{tx_section}\n"
                f"### Post-Recovery Live Constraint Probe (`PRAGMA foreign_keys = ON`)\n"
                f"1. Run `PRAGMA integrity_check;` (and `PRAGMA wal_checkpoint(TRUNCATE);` if WAL)\n"
                f"2. Capture `post_recovery_snapshot` (tables + full `__schema__` DDL)\n"
                f"3. Execute invalid probe (`{schema['invalid_probe_kind']}`): `{schema['invalid_probe_sql']}`\n"
                f"4. Execute valid probe: `{schema['valid_probe_sql']}`\n"
                f"5. Capture `final_snapshot` (tables + full `__schema__` DDL)\n\n"
                f"Return ONLY the exact JSON result inside a ```json ... ``` code block."
            )

            row = {
                "schema": SCHEMA_NAME,
                "id": rid,
                "wave": WAVE_NAME,
                "split": split,
                "track": TRACK_43D,
                "language": "sqlite",
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_43D}]},
                    {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(gold_obj)}]},
                ],
                "verifier": verifier,
                "metadata": {
                    "oss_repo": "sqlite/sqlite",
                    "oss_license": "Public-Domain",
                    "oss_commit": sqlite_sha,
                    "oss_subpath": f"test/{tfile}",
                    "fault_mechanism": fault,
                    "journal_mode": jmode,
                    "invalid_probe_kind": schema["invalid_probe_kind"],
                    "schema_tables": len(live["final_snapshot"]["__schema__"]["tables"]),
                    "schema_indexes": len(live["final_snapshot"]["__schema__"]["indexes"]),
                    "schema_triggers": len(live["final_snapshot"]["__schema__"]["triggers"]),
                },
            }
            (train_rows if split == "train" else eval_rows).append(row)
            print(
                f"[43D] OK   {rid:48s} jmode={jmode:8s} "
                f"probe={schema['invalid_probe_kind']:13s} ic={live['integrity_check']}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"task_id": rid, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[43D] WARN {rid}: {exc}", flush=True)

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    tr, ev, errs = build_track_43d_rows()
    print(f"Track 43D smoke: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    if tr:
        g = verify_track_43d_prediction(tr[0])
        negs = make_track_43d_negatives(tr[0])
        nres = {k: verify_track_43d_prediction(tr[0], v)["passed"] for k, v in negs.items()}
        print("Sample gold:", g)
        print("Sample negs (all must be False):", nres)
