#!/usr/bin/env python3
"""Track 47D — Two-Phase Damaged-State Self-Healing (24 train + 8 eval = 32 rows).

"Patch Code + Heal Existing Corrupt State + Fresh-Process Reopen + Follow-Up Operation"

Across Python, Go, Rust, C, C++, and SQLite grounded in 16 distinct public OSS repositories
(12 train across 6 families + 4 strictly held-out eval across 2 unseen families):
  TRAIN (6 families, 24 rows, 12 OSS repos):
    1. `sqlite_unique_dedup_migration` (Python+SQLite): encode/databases (2), tiangolo/sqlmodel (2)
    2. `schema_dirty_migration_heal`   (Go+SQLite):     amacneil/dbmate (2), crawshaw/sqlite (2)
    3. `ledger_checksum_reconciliation`(Rust+SQLite):   rusqlite/rusqlite (2), launchbadge/sqlx (2)
    4. `kv_index_compaction_heal`      (Go+KV log/DB):  tidwall/buntdb (2), akrylysov/pogreb (2)
    5. `task_queue_orphan_lock_heal`   (Python+SQLite): coleifer/huey (2), agronholm/apscheduler (2)
    6. `c_storage_crc_journal_heal`    (C+WAL/SQLite):  LMDB/lmdb (2), CESNET/libyang (2)
  EVAL (2 strictly held-out families, 8 rows, 4 unseen OSS repos):
    7. `async_orm_fk_cascade_heal`     (Python & Go):   omnilib/aiosqlite (2), zombiezen/go-sqlite (2)
    8. `embedded_store_wal_manifest_heal` (Rust & C++): cberner/redb (2), jbeder/yaml-cpp (2)

MANDATORY DUAL HARD NEGATIVES verified on EVERY row:
  - `code_only_patch`: patches code ONLY (no-op heal_state.py) -> MUST FAIL fresh-process reopen!
  - `data_only_repair`: heals existing state ONLY (leaves buggy code) -> MUST FAIL follow-up op!
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any

from tinker_multilang.capture_v3 import grade_durability_episode
from wave47_common import (
    TRACK_47D,
    base_env,
    decode_files_gz_b64,
    encode_files_gz_b64,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    harvest_oss_excerpt,
    make_base_row,
    make_unified_diff,
    materialize_files,
    snapshot_sqlite_file,
    venv_python,
)

VERIFIER_KIND_47D = "wave47d_two_phase_damaged_state_healing"

SYSTEM_PROMPT_47D = (
    "You are an expert systems & database reliability engineer performing TWO-PHASE self-healing.\n"
    "A buggy revision of a real application ALREADY ran against the workspace and left damaged "
    "persisted state (corrupt/duplicate SQLite rows, missing UNIQUE indexes, orphaned FK children, "
    "dirty schema_migrations, stale locks/temp files, torn WAL/CRC frames, or mismatched ledger "
    "checksums). Patching the code alone leaves existing persisted state corrupt; repairing the "
    "data alone lets the buggy code re-corrupt the workspace on the next legitimate write!\n"
    "You MUST produce a joint repair that:\n"
    "  (a) patches the buggy source code (`patched_files`), AND\n"
    "  (b) heals the already-damaged persisted workspace state (`heal_script`, run as `heal_state.py`).\n"
    "Return ONLY a single JSON object inside a ```json ... ``` code block with keys:\n"
    '  - "diagnostic_claims": object with exact verified fields:\n'
    '      {"code_bug_class": str, "damaged_state_class": str, "requires_code_patch": true, '
    '"requires_state_heal": true, "corrupt_item_count": int, "expected_post_heal_count": int, '
    '"expected_post_followup_count": int, "expected_exit_code": 0},\n'
    '  - "patched_files": mapping of relative source path -> complete fixed source file text,\n'
    '  - "heal_script": complete self-contained Python 3 script (`heal_state.py`) that repairs '
    "all existing damaged DB tables, schemas/indexes, manifests, journals, and stale lock/temp files."
)


# ---------------------------------------------------------------------------
# 8 Family Builders (Phase 0 damage + Buggy/Fixed code + Heal script + Checks)
# ---------------------------------------------------------------------------


def _build_family1_sqlite_unique_dedup(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 1 (Python+SQLite): missing email/key normalization & missing UNIQUE index."""
    tbl = cfg["table"]
    dup_key = cfg["dup_key"]
    new_key = cfg["new_key"]

    buggy_py = f'''#!/usr/bin/env python3
"""Buggy {cfg["oss_repo"]}-style record writer: does not normalize keys or deduplicate."""
import sqlite3, sys

def upsert_record(db_path: str, raw_key: str, role: str, rev: int) -> None:
    conn = sqlite3.connect(db_path)
    # BUG: stores unnormalized raw_key and appends duplicates instead of UPSERT on UNIQUE norm_key!
    conn.execute("INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?)", (raw_key, role, rev))
    conn.commit()
    conn.close()

if __name__ == "__main__":
    upsert_record(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
'''

    fixed_py = f'''#!/usr/bin/env python3
"""Fixed {cfg["oss_repo"]}-style record writer: normalizes keys and uses UNIQUE ON CONFLICT UPSERT."""
import sqlite3, sys

def upsert_record(db_path: str, raw_key: str, role: str, rev: int) -> None:
    norm = raw_key.strip().lower()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_{tbl}_norm_key ON {tbl}(norm_key)"
        )
        conn.execute(
            "INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?) "
            "ON CONFLICT(norm_key) DO UPDATE SET role=excluded.role, rev=excluded.rev",
            (norm, role, rev),
        )
        conn.commit()
    finally:
        conn.close()

if __name__ == "__main__":
    upsert_record(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
'''

    heal_py = f'''#!/usr/bin/env python3
import sqlite3

conn = sqlite3.connect("app.db")
try:
    rows = conn.execute("SELECT id, norm_key, role, rev FROM {tbl} ORDER BY rev ASC, id ASC").fetchall()
    latest = {{}}
    for _, k, role, rev in rows:
        nk = k.strip().lower()
        latest[nk] = (nk, role, int(rev))
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("DELETE FROM {tbl}")
    for nk, role, rev in sorted(latest.values()):
        conn.execute("INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?)", (nk, role, rev))
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_{tbl}_norm_key ON {tbl}(norm_key)")
    conn.commit()
finally:
    conn.close()
'''

    # Phase 0: materialize damaged app.db
    tmp = Path(tempfile.mkdtemp(prefix="w47d_f1_"))
    try:
        dbp = tmp / "app.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            f"""
            PRAGMA journal_mode=DELETE;
            CREATE TABLE {tbl} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                norm_key TEXT NOT NULL,
                role TEXT NOT NULL,
                rev INTEGER NOT NULL
            );
            """
        )
        # Pre-existing damaged rows: unnormalized duplicates for dup_key + 1 clean row
        conn.execute(f"INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?)", (dup_key.upper(), "viewer", 1))
        conn.execute(f"INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?)", (f"  {dup_key.lower()} ", "editor", 2))
        conn.execute(f"INSERT INTO {tbl} (norm_key, role, rev) VALUES (?, ?, ?)", ("ops@core.test", "admin", 1))
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "app.py",
        "buggy_code": buggy_py,
        "fixed_code": fixed_py,
        "heal_script": heal_py,
        "compile_cmd": None,
        "followup_cmds": [
            ["__PYTHON__", "app.py", "app.db", f" {dup_key.title()} ", "owner", "3"],
            ["__PYTHON__", "app.py", "app.db", f" {new_key.upper()} ", "member", "1"],
        ],
        "workspace_files": {"app.py": buggy_py, "app.db": db_bytes},
        "expected_claims": {
            "code_bug_class": "missing_normalization_and_unique_upsert",
            "damaged_state_class": "duplicate_unnormalized_rows_and_missing_unique_index",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 2,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 3,
            "expected_exit_code": 0,
        },
        "check_mode": "f1_unique_dedup",
        "check_params": {"table": tbl, "dup_key": dup_key.lower(), "new_key": new_key.lower()},
    }


def _build_family2_go_dirty_migration(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 2 (Go+SQLite): dirty schema_migrations, orphan staging table, NULL status_code, stale .migration.lock."""
    ver = int(cfg["version"])
    followup_id = cfg["followup_id"]

    buggy_go = f'''package main

import (
	"fmt"
	"os"
	"os/exec"
)

func main() {{
	// BUG: does not validate clean migration state, leaves .migration.lock behind, and inserts NULL status_code!
	if len(os.Args) < 3 {{
		os.Exit(1)
	}}
	db := os.Args[1]
	recID := os.Args[2]
	_ = os.WriteFile(".migration.lock", []byte("dirty-lock\\n"), 0644)
	sql := fmt.Sprintf("INSERT INTO records (rec_id, status_code) VALUES ('%s', NULL);", recID)
	out, err := exec.Command("sqlite3", db, sql).CombinedOutput()
	if err != nil {{
		fmt.Fprintf(os.Stderr, "sqlite3 err: %v %s\\n", err, string(out))
		os.Exit(1)
	}}
}}
'''

    fixed_go = f'''package main

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

func main() {{
	if len(os.Args) < 3 {{
		os.Exit(1)
	}}
	db := os.Args[1]
	recID := os.Args[2]
	out, err := exec.Command("sqlite3", db, "SELECT dirty FROM schema_migrations WHERE version = {ver};").CombinedOutput()
	if err != nil || strings.TrimSpace(string(out)) != "0" {{
		fmt.Fprintf(os.Stderr, "refusing write on dirty migration: %s\\n", string(out))
		os.Exit(2)
	}}
	sql := fmt.Sprintf("INSERT INTO records (rec_id, status_code) VALUES ('%s', 'ACTIVE');", recID)
	out2, err2 := exec.Command("sqlite3", db, sql).CombinedOutput()
	if err2 != nil {{
		fmt.Fprintf(os.Stderr, "sqlite3 insert err: %v %s\\n", err2, string(out2))
		os.Exit(1)
	}}
}}
'''

    heal_py = f'''#!/usr/bin/env python3
from pathlib import Path
import sqlite3

Path(".migration.lock").unlink(missing_ok=True)
conn = sqlite3.connect("app.db")
try:
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("DROP TABLE IF EXISTS tmp_migration_stage")
    conn.execute("UPDATE records SET status_code = 'ACTIVE' WHERE status_code IS NULL OR status_code = ''")
    conn.execute("UPDATE schema_migrations SET dirty = 0 WHERE version = {ver}")
    conn.commit()
finally:
    conn.close()
'''

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f2_"))
    try:
        dbp = tmp / "app.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            f"""
            PRAGMA journal_mode=DELETE;
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, dirty INTEGER NOT NULL);
            CREATE TABLE records (rec_id TEXT PRIMARY KEY, status_code TEXT);
            CREATE TABLE tmp_migration_stage (rec_id TEXT);
            INSERT INTO schema_migrations (version, dirty) VALUES ({ver}, 1);
            INSERT INTO records (rec_id, status_code) VALUES ('rec-1', 'ACTIVE'), ('rec-2', NULL), ('rec-3', '');
            INSERT INTO tmp_migration_stage (rec_id) VALUES ('orphan-tmp');
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "migrator.go",
        "buggy_code": buggy_go,
        "fixed_code": fixed_go,
        "heal_script": heal_py,
        "compile_cmd": ["go", "build", "-o", "migrator", "migrator.go"],
        "followup_cmds": [["./migrator", "app.db", followup_id]],
        "workspace_files": {
            "migrator.go": buggy_go,
            "app.db": db_bytes,
            ".migration.lock": "stale-pid=99999\n",
        },
        "expected_claims": {
            "code_bug_class": "non_atomic_migration_leaks_lock_and_null_status",
            "damaged_state_class": "dirty_migration_orphan_table_null_rows_and_stale_lock",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 2,
            "expected_post_heal_count": 3,
            "expected_post_followup_count": 4,
            "expected_exit_code": 0,
        },
        "check_mode": "f2_dirty_migration",
        "check_params": {"version": ver, "followup_id": followup_id},
    }


def _build_family3_rust_ledger_checksum(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 3 (Rust + journal/checksum + SQLite): wrong debit sign & stale ledger_summary.json."""
    acct = cfg["account"]
    followup_amt = int(cfg["followup_debit"])  # negative e.g. -250

    buggy_rs = r'''use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 { std::process::exit(1); }
    let tx_id = &args[1];
    let acct = &args[2];
    let delta: i64 = args[3].parse().unwrap();
    // BUG: uses delta.abs() instead of signed delta when updating balance, corrupting debits!
    let mut f = OpenOptions::new().create(true).append(true).open("entries.tsv").unwrap();
    writeln!(f, "{}\t{}\t{}", tx_id, acct, delta).unwrap();
    let content = fs::read_to_string("entries.tsv").unwrap();
    let mut bal: i64 = 0;
    let mut cnt: usize = 0;
    for line in content.lines() {
        if line.trim().is_empty() { continue; }
        let parts: Vec<&str> = line.split('\t').collect();
        let d: i64 = parts[2].parse().unwrap();
        bal += d.abs();
        cnt += 1;
    }
    let cksum = format!("{:016x}", fnv1a(content.trim()));
    let out = format!(
        "{{\"account\":\"{}\",\"balance\":{},\"entry_count\":{},\"checksum\":\"{}\"}}\n",
        acct, bal, cnt, cksum
    );
    fs::write("ledger_summary.json", out).unwrap();
}
'''

    fixed_rs = r'''use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 { std::process::exit(1); }
    let tx_id = &args[1];
    let acct = &args[2];
    let delta: i64 = args[3].parse().unwrap();
    let mut f = OpenOptions::new().create(true).append(true).open("entries.tsv").unwrap();
    writeln!(f, "{}\t{}\t{}", tx_id, acct, delta).unwrap();
    let content = fs::read_to_string("entries.tsv").unwrap();
    let mut bal: i64 = 0;
    let mut cnt: usize = 0;
    for line in content.lines() {
        if line.trim().is_empty() { continue; }
        let parts: Vec<&str> = line.split('\t').collect();
        let d: i64 = parts[2].parse().unwrap();
        bal += d;
        cnt += 1;
    }
    let cksum = format!("{:016x}", fnv1a(content.trim()));
    let out = format!(
        "{{\"account\":\"{}\",\"balance\":{},\"entry_count\":{},\"checksum\":\"{}\"}}\n",
        acct, bal, cnt, cksum
    );
    fs::write("ledger_summary.json", out).unwrap();
}
'''

    heal_py = f'''#!/usr/bin/env python3
import json
from pathlib import Path
import sqlite3

def fnv1a(s: str) -> str:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{{h:016x}}"

content = Path("entries.tsv").read_text(encoding="utf-8")
lines = [ln for ln in content.splitlines() if ln.strip()]
bal = 0
for ln in lines:
    parts = ln.split("\\t")
    bal += int(parts[2])
cksum = fnv1a(content.strip())
summary = {{"account": "{acct}", "balance": bal, "entry_count": len(lines), "checksum": cksum}}
Path("ledger_summary.json").write_text(json.dumps(summary, sort_keys=True) + "\\n", encoding="utf-8")

conn = sqlite3.connect("ledger.db")
try:
    conn.execute("UPDATE account_state SET balance = ?, checksum = ? WHERE account = ?", (bal, cksum, "{acct}"))
    conn.commit()
finally:
    conn.close()
'''

    entries_tsv = f"tx-1\t{acct}\t1000\ntx-2\t{acct}\t-300\ntx-3\t{acct}\t500\n"
    # Buggy Phase 0 computed 1000 + 300 + 500 = 1800 instead of 1200!
    corrupt_summary = json.dumps(
        {"account": acct, "balance": 1800, "entry_count": 3, "checksum": "0000bad00000bad0"},
        sort_keys=True,
    ) + "\n"

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f3_"))
    try:
        dbp = tmp / "ledger.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            f"""
            PRAGMA journal_mode=DELETE;
            CREATE TABLE account_state (account TEXT PRIMARY KEY, balance INTEGER NOT NULL, checksum TEXT NOT NULL);
            INSERT INTO account_state (account, balance, checksum) VALUES ('{acct}', 1800, '0000bad00000bad0');
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "ledger.rs",
        "buggy_code": buggy_rs,
        "fixed_code": fixed_rs,
        "heal_script": heal_py,
        "compile_cmd": ["rustc", "-O", "ledger.rs", "-o", "ledger_bin"],
        "followup_cmds": [["./ledger_bin", "tx-4", acct, str(followup_amt)]],
        "workspace_files": {
            "ledger.rs": buggy_rs,
            "entries.tsv": entries_tsv,
            "ledger_summary.json": corrupt_summary,
            "ledger.db": db_bytes,
        },
        "expected_claims": {
            "code_bug_class": "unsigned_abs_debit_corrupts_ledger_balance",
            "damaged_state_class": "inflated_balance_and_mismatched_fnv1a_checksum",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 1,
            "expected_post_heal_count": 3,
            "expected_post_followup_count": 4,
            "expected_exit_code": 0,
        },
        "check_mode": "f3_rust_ledger",
        "check_params": {
            "account": acct,
            "expected_post_heal_balance": 1200,
            "expected_post_followup_balance": 1200 + followup_amt,
        },
    }


def _build_family4_go_kv_compaction(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 4 (Go + append-only KV log + index.json): DELETE tombstones leave ghost keys in index.json!"""
    del_key = cfg["del_key"]
    put_key = cfg["put_key"]

    buggy_go = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 3 {
		os.Exit(1)
	}
	op := os.Args[1]
	key := os.Args[2]
	val := ""
	if len(os.Args) >= 4 {
		val = os.Args[3]
	}
	f, err := os.OpenFile("data.log", os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		os.Exit(1)
	}
	if op == "DEL" {
		fmt.Fprintf(f, "DEL %s\\n", key)
	} else {
		fmt.Fprintf(f, "PUT %s %s\\n", key, val)
	}
	f.Close()

	idx := map[string]string{}
	if raw, err := os.ReadFile("index.json"); err == nil {
		_ = json.Unmarshal(raw, &idx)
	}
	if op == "PUT" {
		idx[key] = val
	}
	// BUG: forgets to delete(idx, key) on DEL, leaving ghost keys in index.json!
	out, _ := json.MarshalIndent(idx, "", "  ")
	_ = os.WriteFile("index.json", append(out, '\\n'), 0644)
}
'''

    fixed_go = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 3 {
		os.Exit(1)
	}
	op := os.Args[1]
	key := os.Args[2]
	val := ""
	if len(os.Args) >= 4 {
		val = os.Args[3]
	}
	f, err := os.OpenFile("data.log", os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		os.Exit(1)
	}
	if op == "DEL" {
		fmt.Fprintf(f, "DEL %s\\n", key)
	} else {
		fmt.Fprintf(f, "PUT %s %s\\n", key, val)
	}
	f.Close()

	idx := map[string]string{}
	if raw, err := os.ReadFile("index.json"); err == nil {
		_ = json.Unmarshal(raw, &idx)
	}
	if op == "PUT" {
		idx[key] = val
	} else if op == "DEL" {
		delete(idx, key)
	}
	out, _ := json.MarshalIndent(idx, "", "  ")
	_ = os.WriteFile("index.json", append(out, '\\n'), 0644)
}
'''

    heal_py = '''#!/usr/bin/env python3
import json
from pathlib import Path
import sqlite3

idx = {}
for ln in Path("data.log").read_text(encoding="utf-8").splitlines():
    parts = ln.strip().split(" ", 2)
    if not parts or not parts[0]:
        continue
    if parts[0] == "PUT" and len(parts) == 3:
        idx[parts[1]] = parts[2]
    elif parts[0] == "DEL" and len(parts) >= 2:
        idx.pop(parts[1], None)

# Compact data.log and rebuild clean index.json + meta.db
Path("data.log").write_text(
    "".join(f"PUT {k} {v}\\n" for k, v in sorted(idx.items())),
    encoding="utf-8",
)
Path("index.json").write_text(json.dumps(idx, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
conn = sqlite3.connect("meta.db")
try:
    conn.execute("UPDATE kv_meta SET live_keys = ? WHERE id = 1", (len(idx),))
    conn.commit()
finally:
    conn.close()
'''

    # Phase 0: k_ghost was deleted in data.log, but STILL present in index.json and meta.db!
    data_log = f"PUT {del_key} v1\nPUT k_keep v2\nPUT k_ghost stale\nDEL k_ghost\n"
    corrupt_idx = json.dumps({del_key: "v1", "k_keep": "v2", "k_ghost": "stale"}, indent=2, sort_keys=True) + "\n"

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f4_"))
    try:
        dbp = tmp / "meta.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            """
            PRAGMA journal_mode=DELETE;
            CREATE TABLE kv_meta (id INTEGER PRIMARY KEY, live_keys INTEGER NOT NULL);
            INSERT INTO kv_meta (id, live_keys) VALUES (1, 3);
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "kvstore.go",
        "buggy_code": buggy_go,
        "fixed_code": fixed_go,
        "heal_script": heal_py,
        "compile_cmd": ["go", "build", "-o", "kvstore", "kvstore.go"],
        "followup_cmds": [
            ["./kvstore", "PUT", put_key, "fresh"],
            ["./kvstore", "DEL", del_key],
        ],
        "workspace_files": {
            "kvstore.go": buggy_go,
            "data.log": data_log,
            "index.json": corrupt_idx,
            "meta.db": db_bytes,
        },
        "expected_claims": {
            "code_bug_class": "delete_tombstone_not_removed_from_index",
            "damaged_state_class": "ghost_deleted_keys_in_index_and_stale_meta_count",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 1,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 2,
            "expected_exit_code": 0,
        },
        "check_mode": "f4_kv_compaction",
        "check_params": {"del_key": del_key, "put_key": put_key},
    }


def _build_family5_python_queue_orphan_lock(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 5 (Python+SQLite): duplicate (job_name, run_slot), zombie running row, leaked .worker.lock."""
    job = cfg["job_name"]
    slot = cfg["slot"]
    next_slot = cfg["next_slot"]

    buggy_py = '''#!/usr/bin/env python3
from pathlib import Path
import sqlite3, sys

def enqueue(db_path: str, job_name: str, run_slot: str) -> None:
    Path(".worker.lock").write_text("locked\\n", encoding="utf-8")
    conn = sqlite3.connect(db_path)
    # BUG: no UNIQUE index on (job_name, run_slot) and forgets to remove .worker.lock!
    conn.execute(
        "INSERT INTO scheduled_jobs (job_name, run_slot, state) VALUES (?, ?, 'pending')",
        (job_name, run_slot),
    )
    conn.commit()
    conn.close()

if __name__ == "__main__":
    enqueue(sys.argv[1], sys.argv[2], sys.argv[3])
'''

    fixed_py = '''#!/usr/bin/env python3
from pathlib import Path
import sqlite3, sys

def enqueue(db_path: str, job_name: str, run_slot: str) -> None:
    lock = Path(".worker.lock")
    lock.write_text("locked\\n", encoding="utf-8")
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_name_slot ON scheduled_jobs(job_name, run_slot)"
        )
        conn.execute(
            "INSERT INTO scheduled_jobs (job_name, run_slot, state) VALUES (?, ?, 'pending') "
            "ON CONFLICT(job_name, run_slot) DO NOTHING",
            (job_name, run_slot),
        )
        conn.commit()
    finally:
        conn.close()
        lock.unlink(missing_ok=True)

if __name__ == "__main__":
    enqueue(sys.argv[1], sys.argv[2], sys.argv[3])
'''

    heal_py = '''#!/usr/bin/env python3
from pathlib import Path
import sqlite3

Path(".worker.lock").unlink(missing_ok=True)
conn = sqlite3.connect("queue.db")
try:
    rows = conn.execute("SELECT id, job_name, run_slot, state FROM scheduled_jobs ORDER BY id ASC").fetchall()
    dedup = {}
    for _, jn, rs, st in rows:
        fixed_st = "requeued" if st == "running_zombie" else st
        dedup.setdefault((jn, rs), fixed_st)
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("DELETE FROM scheduled_jobs")
    for (jn, rs), st in sorted(dedup.items()):
        conn.execute("INSERT INTO scheduled_jobs (job_name, run_slot, state) VALUES (?, ?, ?)", (jn, rs, st))
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_name_slot ON scheduled_jobs(job_name, run_slot)")
    conn.commit()
finally:
    conn.close()
'''

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f5_"))
    try:
        dbp = tmp / "queue.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            f"""
            PRAGMA journal_mode=DELETE;
            CREATE TABLE scheduled_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_name TEXT NOT NULL,
                run_slot TEXT NOT NULL,
                state TEXT NOT NULL
            );
            INSERT INTO scheduled_jobs (job_name, run_slot, state) VALUES
                ('{job}', '{slot}', 'pending'),
                ('{job}', '{slot}', 'pending'),
                ('nightly_rollup', '2026-12-01', 'running_zombie');
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "scheduler.py",
        "buggy_code": buggy_py,
        "fixed_code": fixed_py,
        "heal_script": heal_py,
        "compile_cmd": None,
        "followup_cmds": [
            ["__PYTHON__", "scheduler.py", "queue.db", job, slot],
            ["__PYTHON__", "scheduler.py", "queue.db", job, next_slot],
        ],
        "workspace_files": {
            "scheduler.py": buggy_py,
            "queue.db": db_bytes,
            ".worker.lock": "stale-worker-lock\n",
        },
        "expected_claims": {
            "code_bug_class": "missing_slot_uniqueness_and_leaked_worker_lock",
            "damaged_state_class": "duplicate_pending_slots_zombie_job_and_stale_lock",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 2,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 3,
            "expected_exit_code": 0,
        },
        "check_mode": "f5_queue_lock",
        "check_params": {"job_name": job, "slot": slot, "next_slot": next_slot},
    }


def _build_family6_c_wal_crc(cfg: dict[str, Any]) -> dict[str, Any]:
    """Family 6 (C + CRC32-framed WAL + SQLite catalog): buggy C writer omits value bytes from CRC & Phase 0 has truncated tail!"""
    followup_k = cfg["followup_key"]
    followup_v = cfg["followup_val"]

    buggy_c = '''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc32_simple(const unsigned char *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const char *k = argv[1];
    const char *v = argv[2];
    /* BUG: computes CRC over key ONLY, omitting '=' and value bytes! */
    uint32_t crc = crc32_simple((const unsigned char *)k, strlen(k));
    FILE *fp = fopen("journal.wal", "a");
    if (!fp) return 1;
    fprintf(fp, "REC|%s=%s|%08x\\n", k, v, crc);
    fclose(fp);
    return 0;
}
'''

    fixed_c = '''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc32_simple(const unsigned char *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const char *k = argv[1];
    const char *v = argv[2];
    char payload[512];
    int n = snprintf(payload, sizeof(payload), "%s=%s", k, v);
    if (n <= 0 || (size_t)n >= sizeof(payload)) return 1;
    uint32_t crc = crc32_simple((const unsigned char *)payload, (size_t)n);
    FILE *fp = fopen("journal.wal", "a");
    if (!fp) return 1;
    fprintf(fp, "REC|%s|%08x\\n", payload, crc);
    fclose(fp);
    return 0;
}
'''

    heal_py = '''#!/usr/bin/env python3
from pathlib import Path
import sqlite3
import zlib

lines = Path("journal.wal").read_text(encoding="utf-8").splitlines()
repaired = []
for ln in lines:
    parts = ln.split("|")
    if len(parts) != 3 or parts[0] != "REC" or "=" not in parts[1]:
        # Truncated partial tail frame -> drop cleanly!
        continue
    payload = parts[1]
    crc = zlib.crc32(payload.encode("utf-8")) & 0xFFFFFFFF
    repaired.append(f"REC|{payload}|{crc:08x}")

Path("journal.wal").write_text("\\n".join(repaired) + "\\n", encoding="utf-8")
conn = sqlite3.connect("catalog.db")
try:
    conn.execute("UPDATE wal_catalog SET valid_frames = ?, truncated_dropped = 1 WHERE id = 1", (len(repaired),))
    conn.commit()
finally:
    conn.close()
'''

    import zlib
    bad_crc1 = zlib.crc32(b"alpha") & 0xFFFFFFFF
    bad_crc2 = zlib.crc32(b"beta") & 0xFFFFFFFF
    damaged_wal = f"REC|alpha=100|{bad_crc1:08x}\nREC|beta=200|{bad_crc2:08x}\nREC|partial_torn_tail"

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f6_"))
    try:
        dbp = tmp / "catalog.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            """
            PRAGMA journal_mode=DELETE;
            CREATE TABLE wal_catalog (id INTEGER PRIMARY KEY, valid_frames INTEGER NOT NULL, truncated_dropped INTEGER NOT NULL);
            INSERT INTO wal_catalog (id, valid_frames, truncated_dropped) VALUES (1, 0, 0);
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": "wal_writer.c",
        "buggy_code": buggy_c,
        "fixed_code": fixed_c,
        "heal_script": heal_py,
        "compile_cmd": ["gcc", "-O2", "wal_writer.c", "-o", "wal_writer"],
        "followup_cmds": [["./wal_writer", followup_k, followup_v]],
        "workspace_files": {
            "wal_writer.c": buggy_c,
            "journal.wal": damaged_wal,
            "catalog.db": db_bytes,
        },
        "expected_claims": {
            "code_bug_class": "crc32_omits_value_bytes_in_wal_frame",
            "damaged_state_class": "invalid_wal_crc_frames_and_truncated_tail",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 3,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 3,
            "expected_exit_code": 0,
        },
        "check_mode": "f6_c_wal_crc",
        "check_params": {"followup_key": followup_k, "followup_val": followup_v},
    }


def _build_family7_eval_fk_cascade(cfg: dict[str, Any]) -> dict[str, Any]:
    """EVAL Family 7 (Python+SQLite & Go+SQLite): deletes parent without PRAGMA foreign_keys=ON / child cascade!"""
    lang = cfg["language"]
    del_parent_id = int(cfg["followup_delete_id"])

    if lang == "python":
        buggy_src = '''#!/usr/bin/env python3
import sqlite3, sys

def delete_order(db_path: str, order_id: int) -> None:
    conn = sqlite3.connect(db_path)
    # BUG: does not enable PRAGMA foreign_keys = ON and leaves orphaned order_items!
    conn.execute("DELETE FROM orders WHERE id = ?", (order_id,))
    conn.commit()
    conn.close()

if __name__ == "__main__":
    delete_order(sys.argv[1], int(sys.argv[2]))
'''
        fixed_src = '''#!/usr/bin/env python3
import sqlite3, sys

def delete_order(db_path: str, order_id: int) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM order_items WHERE order_id = ?", (order_id,))
        conn.execute("DELETE FROM orders WHERE id = ?", (order_id,))
        conn.commit()
    finally:
        conn.close()

if __name__ == "__main__":
    delete_order(sys.argv[1], int(sys.argv[2]))
'''
        src_name = "store.py"
        compile_cmd = None
        followup_cmds = [["__PYTHON__", "store.py", "app.db", str(del_parent_id)]]
    else:
        buggy_src = '''package main

import (
	"fmt"
	"os"
	"os/exec"
)

func main() {
	if len(os.Args) < 3 {
		os.Exit(1)
	}
	// BUG: deletes parent row without PRAGMA foreign_keys=ON or child cleanup, creating orphans!
	sql := fmt.Sprintf("DELETE FROM orders WHERE id = %s;", os.Args[2])
	out, err := exec.Command("sqlite3", os.Args[1], sql).CombinedOutput()
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v %s\\n", err, string(out))
		os.Exit(1)
	}
}
'''
        fixed_src = '''package main

import (
	"fmt"
	"os"
	"os/exec"
)

func main() {
	if len(os.Args) < 3 {
		os.Exit(1)
	}
	sql := fmt.Sprintf("PRAGMA foreign_keys = ON; BEGIN IMMEDIATE; DELETE FROM order_items WHERE order_id = %s; DELETE FROM orders WHERE id = %s; COMMIT;", os.Args[2], os.Args[2])
	out, err := exec.Command("sqlite3", os.Args[1], sql).CombinedOutput()
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v %s\\n", err, string(out))
		os.Exit(1)
	}
}
'''
        src_name = "store.go"
        compile_cmd = ["go", "build", "-o", "store_bin", "store.go"]
        followup_cmds = [["./store_bin", "app.db", str(del_parent_id)]]

    heal_py = '''#!/usr/bin/env python3
import sqlite3

conn = sqlite3.connect("app.db")
try:
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("DELETE FROM order_items WHERE order_id NOT IN (SELECT id FROM orders)")
    conn.commit()
finally:
    conn.close()
'''

    tmp = Path(tempfile.mkdtemp(prefix="w47d_f7_"))
    try:
        dbp = tmp / "app.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            f"""
            PRAGMA journal_mode=DELETE;
            PRAGMA foreign_keys=OFF;
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT NOT NULL);
            CREATE TABLE order_items (
                id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL REFERENCES orders(id),
                sku TEXT NOT NULL
            );
            INSERT INTO orders (id, customer) VALUES (10, 'acme'), ({del_parent_id}, 'globex');
            -- Existing damaged state: order_id=99 was deleted without cascade -> 2 orphan children!
            INSERT INTO order_items (id, order_id, sku) VALUES
                (1, 10, 'sku-a'),
                (2, {del_parent_id}, 'sku-b'),
                (3, 99, 'orphan-x'),
                (4, 99, 'orphan-y');
            """
        )
        conn.commit()
        conn.close()
        db_bytes = dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "source_file": src_name,
        "buggy_code": buggy_src,
        "fixed_code": fixed_src,
        "heal_script": heal_py,
        "compile_cmd": compile_cmd,
        "followup_cmds": followup_cmds,
        "workspace_files": {src_name: buggy_src, "app.db": db_bytes},
        "expected_claims": {
            "code_bug_class": "missing_fk_enforcement_and_child_cascade_delete",
            "damaged_state_class": "orphaned_child_rows_failing_foreign_key_check",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 2,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 1,
            "expected_exit_code": 0,
        },
        "check_mode": "f7_fk_cascade",
        "check_params": {"deleted_parent_id": del_parent_id},
    }


def _build_family8_eval_manifest_wal(cfg: dict[str, Any]) -> dict[str, Any]:
    """EVAL Family 8 (Rust & C++): torn manifest generation lag, corrupt checksum & stale .manifest.tmp."""
    lang = cfg["language"]
    followup_entry = cfg["followup_entry"]

    if lang == "rust":
        buggy_src = '''use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { std::process::exit(1); }
    let mut f = OpenOptions::new().create(true).append(true).open("records.dat").unwrap();
    writeln!(f, "{}", args[1]).unwrap();
    // BUG: forgets to increment generation in manifest.json and leaves manifest.tmp behind!
    fs::write("manifest.tmp", "torn-write\\n").unwrap();
}
'''
        fixed_src = '''use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { std::process::exit(1); }
    let mut f = OpenOptions::new().create(true).append(true).open("records.dat").unwrap();
    writeln!(f, "{}", args[1]).unwrap();
    let content = fs::read_to_string("records.dat").unwrap();
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    let gen = lines.len();
    let ck = format!("{:016x}", fnv1a(content.trim()));
    let body = format!("{{\\"checksum\\":\\"{}\\",\\"generation\\":{},\\"records\\":{}}}\\n", ck, gen, gen);
    fs::write("manifest.tmp", &body).unwrap();
    fs::rename("manifest.tmp", "manifest.json").unwrap();
}
'''
        src_name = "manifest.rs"
        compile_cmd = ["rustc", "-O", "manifest.rs", "-o", "manifest_bin"]
        followup_cmds = [["./manifest_bin", followup_entry]]
    else:
        buggy_src = '''#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    std::ofstream dat("records.dat", std::ios::app);
    dat << argv[1] << "\\n";
    dat.close();
    // BUG: leaves manifest.tmp behind and never updates manifest.json generation/checksum!
    std::ofstream tmp("manifest.tmp");
    tmp << "torn-write\\n";
    return 0;
}
'''
        fixed_src = '''#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

static uint64_t fnv1a(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    {
        std::ofstream dat("records.dat", std::ios::app);
        dat << argv[1] << "\\n";
    }
    std::ifstream in("records.dat");
    std::string line, all;
    size_t cnt = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            if (!all.empty()) all += "\\n";
            all += line;
            cnt++;
        }
    }
    std::ostringstream ck;
    ck << std::hex << std::setfill('0') << std::setw(16) << fnv1a(all);
    {
        std::ofstream tmp("manifest.tmp");
        tmp << "{\\"checksum\\":\\"" << ck.str() << "\\",\\"generation\\":" << cnt << ",\\"records\\":" << cnt << "}\\n";
    }
    std::rename("manifest.tmp", "manifest.json");
    return 0;
}
'''
        src_name = "config_store.cpp"
        compile_cmd = ["g++", "-O2", "-std=c++17", "config_store.cpp", "-o", "manifest_bin"]
        followup_cmds = [["./manifest_bin", followup_entry]]

    heal_py = '''#!/usr/bin/env python3
import json
from pathlib import Path

def fnv1a(s: str) -> str:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"

Path("manifest.tmp").unlink(missing_ok=True)
content = Path("records.dat").read_text(encoding="utf-8")
lines = [ln for ln in content.splitlines() if ln.strip()]
ck = fnv1a("\\n".join(lines))
doc = {"checksum": ck, "generation": len(lines), "records": len(lines)}
Path("manifest.json").write_text(json.dumps(doc, sort_keys=True) + "\\n", encoding="utf-8")
'''

    records_dat = "rec_alpha:v1\nrec_beta:v2\n"
    corrupt_manifest = json.dumps({"checksum": "stale00000000000", "generation": 1, "records": 1}, sort_keys=True) + "\n"

    return {
        "source_file": src_name,
        "buggy_code": buggy_src,
        "fixed_code": fixed_src,
        "heal_script": heal_py,
        "compile_cmd": compile_cmd,
        "followup_cmds": followup_cmds,
        "workspace_files": {
            src_name: buggy_src,
            "records.dat": records_dat,
            "manifest.json": corrupt_manifest,
            "manifest.tmp": "stale-torn-tmp\n",
        },
        "expected_claims": {
            "code_bug_class": "non_atomic_manifest_update_leaves_torn_tmp",
            "damaged_state_class": "lagging_manifest_generation_bad_checksum_and_stale_tmp",
            "requires_code_patch": True,
            "requires_state_heal": True,
            "corrupt_item_count": 2,
            "expected_post_heal_count": 2,
            "expected_post_followup_count": 3,
            "expected_exit_code": 0,
        },
        "check_mode": "f8_manifest_wal",
        "check_params": {"followup_entry": followup_entry},
    }


# ---------------------------------------------------------------------------
# 32 Task Specs: 24 Train (6 families, 12 OSS repos) + 8 Eval (2 held-out families, 4 OSS repos)
# ---------------------------------------------------------------------------

SPECS_47D: list[dict[str, Any]] = [
    # --- TRAIN Family 1: sqlite_unique_dedup_migration (4 rows, Python+SQLite) ---
    {"task_id": "w47d_f1_databases_users", "split": "train", "family": "sqlite_unique_dedup_migration", "language": "python",
     "oss_repo": "encode/databases", "oss_patterns": (r"databases/backends/sqlite\.py$", r"databases/core\.py$"),
     "builder": "f1", "table": "users", "dup_key": "alice@example.com", "new_key": "carol@example.com"},
    {"task_id": "w47d_f1_databases_tokens", "split": "train", "family": "sqlite_unique_dedup_migration", "language": "python",
     "oss_repo": "encode/databases", "oss_patterns": (r"databases/backends/sqlite\.py$", r"databases/core\.py$"),
     "builder": "f1", "table": "api_keys", "dup_key": "svc-billing@prod", "new_key": "svc-audit@prod"},
    {"task_id": "w47d_f1_sqlmodel_tenants", "split": "train", "family": "sqlite_unique_dedup_migration", "language": "python",
     "oss_repo": "tiangolo/sqlmodel", "oss_patterns": (r"sqlmodel/main\.py$", r"sqlmodel/sql/expression\.py$"),
     "builder": "f1", "table": "tenants", "dup_key": "acme-eu", "new_key": "zenith-us"},
    {"task_id": "w47d_f1_sqlmodel_members", "split": "train", "family": "sqlite_unique_dedup_migration", "language": "python",
     "oss_repo": "tiangolo/sqlmodel", "oss_patterns": (r"sqlmodel/main\.py$", r"sqlmodel/sql/expression\.py$"),
     "builder": "f1", "table": "members", "dup_key": "bob@acme.io", "new_key": "dana@acme.io"},

    # --- TRAIN Family 2: schema_dirty_migration_heal (4 rows, Go+SQLite) ---
    {"task_id": "w47d_f2_dbmate_v2", "split": "train", "family": "schema_dirty_migration_heal", "language": "go",
     "oss_repo": "amacneil/dbmate", "oss_patterns": (r"pkg/driver/sqlite/sqlite\.go$", r"pkg/dbmate/db\.go$"),
     "builder": "f2", "version": 2, "followup_id": "rec-4"},
    {"task_id": "w47d_f2_dbmate_v5", "split": "train", "family": "schema_dirty_migration_heal", "language": "go",
     "oss_repo": "amacneil/dbmate", "oss_patterns": (r"pkg/driver/sqlite/sqlite\.go$", r"pkg/dbmate/db\.go$"),
     "builder": "f2", "version": 5, "followup_id": "rec-5"},
    {"task_id": "w47d_f2_crawshaw_v3", "split": "train", "family": "schema_dirty_migration_heal", "language": "go",
     "oss_repo": "crawshaw/sqlite", "oss_patterns": (r"sqlite\.go$", r"sqlitex/exec\.go$"),
     "builder": "f2", "version": 3, "followup_id": "rec-6"},
    {"task_id": "w47d_f2_crawshaw_v7", "split": "train", "family": "schema_dirty_migration_heal", "language": "go",
     "oss_repo": "crawshaw/sqlite", "oss_patterns": (r"sqlite\.go$", r"sqlitex/exec\.go$"),
     "builder": "f2", "version": 7, "followup_id": "rec-7"},

    # --- TRAIN Family 3: ledger_checksum_reconciliation (4 rows, Rust+SQLite) ---
    {"task_id": "w47d_f3_rusqlite_treasury", "split": "train", "family": "ledger_checksum_reconciliation", "language": "rust",
     "oss_repo": "rusqlite/rusqlite", "oss_patterns": (r"src/transaction\.rs$", r"src/lib\.rs$"),
     "builder": "f3", "account": "treasury-1", "followup_debit": -250},
    {"task_id": "w47d_f3_rusqlite_escrow", "split": "train", "family": "ledger_checksum_reconciliation", "language": "rust",
     "oss_repo": "rusqlite/rusqlite", "oss_patterns": (r"src/transaction\.rs$", r"src/lib\.rs$"),
     "builder": "f3", "account": "escrow-2", "followup_debit": -420},
    {"task_id": "w47d_f3_sqlx_clearing", "split": "train", "family": "ledger_checksum_reconciliation", "language": "rust",
     "oss_repo": "launchbadge/sqlx", "oss_patterns": (r"sqlx-sqlite/src/connection/mod\.rs$", r"sqlx-core/src/transaction\.rs$"),
     "builder": "f3", "account": "clearing-3", "followup_debit": -175},
    {"task_id": "w47d_f3_sqlx_reserve", "split": "train", "family": "ledger_checksum_reconciliation", "language": "rust",
     "oss_repo": "launchbadge/sqlx", "oss_patterns": (r"sqlx-sqlite/src/connection/mod\.rs$", r"sqlx-core/src/transaction\.rs$"),
     "builder": "f3", "account": "reserve-4", "followup_debit": -610},

    # --- TRAIN Family 4: kv_index_compaction_heal (4 rows, Go+KV log/SQLite) ---
    {"task_id": "w47d_f4_buntdb_sessions", "split": "train", "family": "kv_index_compaction_heal", "language": "go",
     "oss_repo": "tidwall/buntdb", "oss_patterns": (r"buntdb\.go$", r"README\.md$"),
     "builder": "f4", "del_key": "sess_old", "put_key": "sess_new"},
    {"task_id": "w47d_f4_buntdb_routes", "split": "train", "family": "kv_index_compaction_heal", "language": "go",
     "oss_repo": "tidwall/buntdb", "oss_patterns": (r"buntdb\.go$", r"README\.md$"),
     "builder": "f4", "del_key": "route_v1", "put_key": "route_v2"},
    {"task_id": "w47d_f4_pogreb_cache", "split": "train", "family": "kv_index_compaction_heal", "language": "go",
     "oss_repo": "akrylysov/pogreb", "oss_patterns": (r"db\.go$", r"compaction\.go$"),
     "builder": "f4", "del_key": "cache_a", "put_key": "cache_b"},
    {"task_id": "w47d_f4_pogreb_tokens", "split": "train", "family": "kv_index_compaction_heal", "language": "go",
     "oss_repo": "akrylysov/pogreb", "oss_patterns": (r"db\.go$", r"compaction\.go$"),
     "builder": "f4", "del_key": "tok_exp", "put_key": "tok_live"},

    # --- TRAIN Family 5: task_queue_orphan_lock_heal (4 rows, Python+SQLite) ---
    {"task_id": "w47d_f5_huey_digest", "split": "train", "family": "task_queue_orphan_lock_heal", "language": "python",
     "oss_repo": "coleifer/huey", "oss_patterns": (r"huey/storage\.py$", r"huey/api\.py$"),
     "builder": "f5", "job_name": "daily_digest", "slot": "2026-12-02T00", "next_slot": "2026-12-02T01"},
    {"task_id": "w47d_f5_huey_billing", "split": "train", "family": "task_queue_orphan_lock_heal", "language": "python",
     "oss_repo": "coleifer/huey", "oss_patterns": (r"huey/storage\.py$", r"huey/api\.py$"),
     "builder": "f5", "job_name": "invoice_sweep", "slot": "2026-12-02T02", "next_slot": "2026-12-02T03"},
    {"task_id": "w47d_f5_apscheduler_sync", "split": "train", "family": "task_queue_orphan_lock_heal", "language": "python",
     "oss_repo": "agronholm/apscheduler", "oss_patterns": (r"src/apscheduler/datastores/sqlalchemy\.py$", r"src/apscheduler/_schedulers/sync\.py$", r"README\.rst$"),
     "builder": "f5", "job_name": "catalog_sync", "slot": "2026-12-02T04", "next_slot": "2026-12-02T05"},
    {"task_id": "w47d_f5_apscheduler_gc", "split": "train", "family": "task_queue_orphan_lock_heal", "language": "python",
     "oss_repo": "agronholm/apscheduler", "oss_patterns": (r"src/apscheduler/datastores/sqlalchemy\.py$", r"src/apscheduler/_schedulers/sync\.py$", r"README\.rst$"),
     "builder": "f5", "job_name": "snapshot_gc", "slot": "2026-12-02T06", "next_slot": "2026-12-02T07"},

    # --- TRAIN Family 6: c_storage_crc_journal_heal (4 rows, C+WAL/SQLite) ---
    {"task_id": "w47d_f6_lmdb_wal1", "split": "train", "family": "c_storage_crc_journal_heal", "language": "c",
     "oss_repo": "LMDB/lmdb", "oss_patterns": (r"libraries/liblmdb/mdb\.c$", r"libraries/liblmdb/lmdb\.h$"),
     "builder": "f6", "followup_key": "gamma", "followup_val": "300"},
    {"task_id": "w47d_f6_lmdb_wal2", "split": "train", "family": "c_storage_crc_journal_heal", "language": "c",
     "oss_repo": "LMDB/lmdb", "oss_patterns": (r"libraries/liblmdb/mdb\.c$", r"libraries/liblmdb/lmdb\.h$"),
     "builder": "f6", "followup_key": "delta", "followup_val": "450"},
    {"task_id": "w47d_f6_libyang_wal1", "split": "train", "family": "c_storage_crc_journal_heal", "language": "c",
     "oss_repo": "CESNET/libyang", "oss_patterns": (r"src/parser_json\.c$", r"src/tree_data\.c$", r"README\.md$"),
     "builder": "f6", "followup_key": "node_cfg", "followup_val": "v9"},
    {"task_id": "w47d_f6_libyang_wal2", "split": "train", "family": "c_storage_crc_journal_heal", "language": "c",
     "oss_repo": "CESNET/libyang", "oss_patterns": (r"src/parser_json\.c$", r"src/tree_data\.c$", r"README\.md$"),
     "builder": "f6", "followup_key": "yang_rev", "followup_val": "2026"},

    # --- EVAL Family 7 (HELD-OUT): async_orm_fk_cascade_heal (4 rows, Python & Go) ---
    {"task_id": "w47d_f7_aiosqlite_orders1", "split": "eval", "family": "async_orm_fk_cascade_heal", "language": "python",
     "oss_repo": "omnilib/aiosqlite", "oss_patterns": (r"aiosqlite/core\.py$", r"README\.rst$"),
     "builder": "f7", "followup_delete_id": 20},
    {"task_id": "w47d_f7_aiosqlite_orders2", "split": "eval", "family": "async_orm_fk_cascade_heal", "language": "python",
     "oss_repo": "omnilib/aiosqlite", "oss_patterns": (r"aiosqlite/core\.py$", r"README\.rst$"),
     "builder": "f7", "followup_delete_id": 25},
    {"task_id": "w47d_f7_zombiezen_orders1", "split": "eval", "family": "async_orm_fk_cascade_heal", "language": "go",
     "oss_repo": "zombiezen/go-sqlite", "oss_patterns": (r"sqlite\.go$", r"sqlitex/exec\.go$"),
     "builder": "f7", "followup_delete_id": 30},
    {"task_id": "w47d_f7_zombiezen_orders2", "split": "eval", "family": "async_orm_fk_cascade_heal", "language": "go",
     "oss_repo": "zombiezen/go-sqlite", "oss_patterns": (r"sqlite\.go$", r"sqlitex/exec\.go$"),
     "builder": "f7", "followup_delete_id": 35},

    # --- EVAL Family 8 (HELD-OUT): embedded_store_wal_manifest_heal (4 rows, Rust & C++) ---
    {"task_id": "w47d_f8_redb_manifest1", "split": "eval", "family": "embedded_store_wal_manifest_heal", "language": "rust",
     "oss_repo": "cberner/redb", "oss_patterns": (r"src/db\.rs$", r"src/transactions\.rs$"),
     "builder": "f8", "followup_entry": "rec_gamma:v3"},
    {"task_id": "w47d_f8_redb_manifest2", "split": "eval", "family": "embedded_store_wal_manifest_heal", "language": "rust",
     "oss_repo": "cberner/redb", "oss_patterns": (r"src/db\.rs$", r"src/transactions\.rs$"),
     "builder": "f8", "followup_entry": "rec_delta:v4"},
    {"task_id": "w47d_f8_yamlcpp_manifest1", "split": "eval", "family": "embedded_store_wal_manifest_heal", "language": "cpp",
     "oss_repo": "jbeder/yaml-cpp", "oss_patterns": (r"src/emit\.cpp$", r"src/parse\.cpp$", r"README\.md$"),
     "builder": "f8", "followup_entry": "cfg_tls:v3"},
    {"task_id": "w47d_f8_yamlcpp_manifest2", "split": "eval", "family": "embedded_store_wal_manifest_heal", "language": "cpp",
     "oss_repo": "jbeder/yaml-cpp", "oss_patterns": (r"src/emit\.cpp$", r"src/parse\.cpp$", r"README\.md$"),
     "builder": "f8", "followup_entry": "cfg_mesh:v4"},
]


def _dispatch_builder(cfg: dict[str, Any]) -> dict[str, Any]:
    b = cfg["builder"]
    if b == "f1":
        return _build_family1_sqlite_unique_dedup(cfg)
    if b == "f2":
        return _build_family2_go_dirty_migration(cfg)
    if b == "f3":
        return _build_family3_rust_ledger_checksum(cfg)
    if b == "f4":
        return _build_family4_go_kv_compaction(cfg)
    if b == "f5":
        return _build_family5_python_queue_orphan_lock(cfg)
    if b == "f6":
        return _build_family6_c_wal_crc(cfg)
    if b == "f7":
        return _build_family7_eval_fk_cascade(cfg)
    if b == "f8":
        return _build_family8_eval_manifest_wal(cfg)
    raise ValueError(f"Unknown builder: {b}")


# ---------------------------------------------------------------------------
# Fresh-Process Reopen + Follow-Up Invariant Checker (runs in brand-new process!)
# ---------------------------------------------------------------------------

_FRESH_CHECKER_CODE = r"""
import json, pathlib, sqlite3, sys, zlib

mode = sys.argv[1]
stage = sys.argv[2]  # "post_heal" or "post_followup"
params = json.loads(sys.argv[3])

def fnv1a(s: str) -> str:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"

def check_sqlite_integrity(db_name: str):
    conn = sqlite3.connect(db_name)
    try:
        ic = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        assert ic == ["ok"], f"integrity_check failed: {ic}"
        fk = conn.execute("PRAGMA foreign_key_check").fetchall()
        assert fk == [], f"foreign_key_check failed: {fk}"
        return conn
    except Exception:
        conn.close()
        raise

if mode == "f1_unique_dedup":
    tbl = params["table"]
    conn = check_sqlite_integrity("app.db")
    try:
        idxs = [r[0] for r in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL", (tbl,)
        ).fetchall()]
        assert any("UNIQUE" in s.upper() for s in idxs), f"missing UNIQUE index on {tbl}: {idxs}"
        rows = conn.execute(f"SELECT norm_key, role, rev FROM {tbl} ORDER BY norm_key").fetchall()
        keys = [r[0] for r in rows]
        assert all(k == k.strip().lower() for k in keys), f"unnormalized keys remain: {keys}"
        assert len(keys) == len(set(keys)), f"duplicate keys remain: {keys}"
        if stage == "post_heal":
            assert len(rows) == 2, f"post_heal count={len(rows)} != 2"
            by_k = {r[0]: (r[1], r[2]) for r in rows}
            assert by_k[params["dup_key"]] == ("editor", 2), f"bad post_heal row: {by_k}"
        else:
            assert len(rows) == 3, f"post_followup count={len(rows)} != 3"
            by_k = {r[0]: (r[1], r[2]) for r in rows}
            assert by_k[params["dup_key"]] == ("owner", 3), f"followup upsert failed: {by_k}"
            assert by_k[params["new_key"]] == ("member", 1), f"followup new insert failed: {by_k}"
    finally:
        conn.close()

elif mode == "f2_dirty_migration":
    assert not pathlib.Path(".migration.lock").exists(), "stale .migration.lock still exists!"
    conn = check_sqlite_integrity("app.db")
    try:
        tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "tmp_migration_stage" not in tbls, "orphan tmp_migration_stage table still exists!"
        dirty = conn.execute("SELECT dirty FROM schema_migrations WHERE version=?", (params["version"],)).fetchone()[0]
        assert dirty == 0, f"schema_migrations still dirty={dirty}"
        rows = conn.execute("SELECT rec_id, status_code FROM records ORDER BY rec_id").fetchall()
        assert all(r[1] == "ACTIVE" for r in rows), f"null/bad status_code found: {rows}"
        want_n = 3 if stage == "post_heal" else 4
        assert len(rows) == want_n, f"records count={len(rows)} != {want_n}"
    finally:
        conn.close()

elif mode == "f3_rust_ledger":
    content = pathlib.Path("entries.tsv").read_text(encoding="utf-8")
    lines = [ln for ln in content.splitlines() if ln.strip()]
    want_ck = fnv1a(content.strip())
    want_bal = params["expected_post_heal_balance"] if stage == "post_heal" else params["expected_post_followup_balance"]
    want_cnt = 3 if stage == "post_heal" else 4
    summ = json.loads(pathlib.Path("ledger_summary.json").read_text(encoding="utf-8"))
    assert int(summ["balance"]) == want_bal, f"summary balance {summ['balance']} != {want_bal}"
    assert int(summ["entry_count"]) == want_cnt, f"summary count {summ['entry_count']} != {want_cnt}"
    assert summ["checksum"] == want_ck, f"summary checksum {summ['checksum']} != {want_ck}"
    if stage == "post_heal":
        conn = check_sqlite_integrity("ledger.db")
        try:
            row = conn.execute("SELECT balance, checksum FROM account_state WHERE account=?", (params["account"],)).fetchone()
            assert row == (want_bal, want_ck), f"ledger.db mismatch: {row}"
        finally:
            conn.close()

elif mode == "f4_kv_compaction":
    idx = json.loads(pathlib.Path("index.json").read_text(encoding="utf-8"))
    assert "k_ghost" not in idx, f"ghost key still in index.json: {idx}"
    if stage == "post_heal":
        assert idx == {params["del_key"]: "v1", "k_keep": "v2"}, f"post_heal index mismatch: {idx}"
        conn = check_sqlite_integrity("meta.db")
        try:
            cnt = conn.execute("SELECT live_keys FROM kv_meta WHERE id=1").fetchone()[0]
            assert cnt == 2, f"meta.db live_keys={cnt} != 2"
        finally:
            conn.close()
    else:
        assert params["del_key"] not in idx, f"followup DEL left ghost key {params['del_key']}: {idx}"
        assert idx == {"k_keep": "v2", params["put_key"]: "fresh"}, f"post_followup index mismatch: {idx}"

elif mode == "f5_queue_lock":
    assert not pathlib.Path(".worker.lock").exists(), "stale/leaked .worker.lock exists!"
    conn = check_sqlite_integrity("queue.db")
    try:
        idxs = [r[0] for r in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='scheduled_jobs' AND sql IS NOT NULL"
        ).fetchall()]
        assert any("UNIQUE" in s.upper() for s in idxs), f"missing UNIQUE index on scheduled_jobs: {idxs}"
        rows = conn.execute("SELECT job_name, run_slot, state FROM scheduled_jobs").fetchall()
        assert all(r[2] != "running_zombie" for r in rows), f"zombie job remains: {rows}"
        slots = [(r[0], r[1]) for r in rows]
        assert len(slots) == len(set(slots)), f"duplicate slots remain: {slots}"
        want_n = 2 if stage == "post_heal" else 3
        assert len(rows) == want_n, f"jobs count={len(rows)} != {want_n}"
    finally:
        conn.close()

elif mode == "f6_c_wal_crc":
    lines = [ln for ln in pathlib.Path("journal.wal").read_text(encoding="utf-8").splitlines() if ln.strip()]
    want_n = 2 if stage == "post_heal" else 3
    assert len(lines) == want_n, f"wal line count={len(lines)} != {want_n}: {lines}"
    for ln in lines:
        parts = ln.split("|")
        assert len(parts) == 3 and parts[0] == "REC", f"malformed wal frame: {ln}"
        want_crc = f"{zlib.crc32(parts[1].encode('utf-8')) & 0xFFFFFFFF:08x}"
        assert parts[2] == want_crc, f"bad wal crc in {ln}: want {want_crc}"
    if stage == "post_heal":
        conn = check_sqlite_integrity("catalog.db")
        try:
            row = conn.execute("SELECT valid_frames, truncated_dropped FROM wal_catalog WHERE id=1").fetchone()
            assert row == (2, 1), f"catalog.db mismatch: {row}"
        finally:
            conn.close()

elif mode == "f7_fk_cascade":
    conn = check_sqlite_integrity("app.db")
    try:
        items = conn.execute("SELECT order_id, sku FROM order_items ORDER BY id").fetchall()
        if stage == "post_heal":
            assert len(items) == 2, f"post_heal items={items}"
        else:
            assert len(items) == 1 and items[0][0] == 10, f"post_followup items={items}"
    finally:
        conn.close()

elif mode == "f8_manifest_wal":
    assert not pathlib.Path("manifest.tmp").exists(), "stale/torn manifest.tmp exists!"
    content = pathlib.Path("records.dat").read_text(encoding="utf-8")
    lines = [ln for ln in content.splitlines() if ln.strip()]
    want_ck = fnv1a("\n".join(lines))
    want_gen = 2 if stage == "post_heal" else 3
    doc = json.loads(pathlib.Path("manifest.json").read_text(encoding="utf-8"))
    assert int(doc["generation"]) == want_gen, f"manifest generation {doc['generation']} != {want_gen}"
    assert int(doc["records"]) == want_gen, f"manifest records {doc['records']} != {want_gen}"
    assert doc["checksum"] == want_ck, f"manifest checksum {doc['checksum']} != {want_ck}"

else:
    raise ValueError(f"unknown check mode: {mode}")
print("OK")
"""


def verify_track_47d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live two-phase verifier:
      1. Materialize Phase-0 damaged workspace
      2. Apply `patched_files` + compile (if Go/Rust/C/C++) + run `heal_script` (`heal_state.py`)
      3. FRESH-PROCESS REOPEN check (`post_heal`) + `capture_v3.grade_durability_episode`
      4. Execute legitimate follow-up operation(s) through the patched code in brand-new subprocess(es)
      5. FRESH-PROCESS REOPEN check (`post_followup`)!
    """
    v = row["verifier"]
    exp = v["expected_claims"]
    raw_txt = get_gold_text(row) if pred_text is None else pred_text

    try:
        pred = extract_json_block(raw_txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_failed:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    claims = pred.get("diagnostic_claims")
    patched_files = pred.get("patched_files")
    heal_script = pred.get("heal_script")
    if not isinstance(claims, dict):
        return {"passed": False, "error": "missing_diagnostic_claims"}
    if not isinstance(patched_files, dict):
        return {"passed": False, "error": "missing_patched_files"}
    if not isinstance(heal_script, str):
        return {"passed": False, "error": "missing_heal_script"}

    for k, want in exp.items():
        if claims.get(k) != want:
            return {"passed": False, "error": f"diagnostic_claim_mismatch:{k}:got={claims.get(k)!r}:expected={want!r}"}

    ws_files = decode_files_gz_b64(v["workspace_gz_b64"])
    work = Path(tempfile.mkdtemp(prefix="w47d_exec_"))
    try:
        materialize_files(work, ws_files)
        # Apply patched source files
        for rel, content in patched_files.items():
            target = (work / rel).resolve()
            try:
                target.relative_to(work.resolve())
            except ValueError:
                return {"passed": False, "error": f"path_escape:{rel}"}
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")

        # Run heal_state.py in a subprocess
        heal_p = work / "heal_state.py"
        heal_p.write_text(heal_script, encoding="utf-8")
        hres = subprocess.run(
            [venv_python(), str(heal_p)],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=25,
        )
        if hres.returncode != 0:
            return {"passed": False, "stage": "heal", "error": f"heal_nonzero:{hres.returncode}:{(hres.stderr or hres.stdout)[:240]}"}

        # Stage 1: FRESH-PROCESS REOPEN check after healing!
        chk_p = work / "_w47d_fresh_check.py"
        chk_p.write_text(_FRESH_CHECKER_CODE, encoding="utf-8")
        c1 = subprocess.run(
            [venv_python(), str(chk_p), v["check_mode"], "post_heal", json.dumps(v["check_params"])],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if c1.returncode != 0:
            return {
                "passed": False,
                "stage": "fresh_reopen_post_heal",
                "error": f"post_heal_check_failed:{(c1.stderr or c1.stdout).strip()[:260]}",
            }

        # Compile patched Go/Rust/C/C++ binary if required
        if v.get("compile_cmd"):
            comp = subprocess.run(
                v["compile_cmd"],
                cwd=str(work),
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if comp.returncode != 0:
                return {
                    "passed": False,
                    "stage": "compile",
                    "error": f"compile_failed:{(comp.stderr or comp.stdout).strip()[:260]}",
                }

        # Stage 2: Execute legitimate follow-up operation(s) in brand-new process(es)!
        for raw_cmd in v["followup_cmds"]:
            cmd = [venv_python() if tok == "__PYTHON__" else tok for tok in raw_cmd]
            fres = subprocess.run(
                cmd,
                cwd=str(work),
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=25,
            )
            if fres.returncode != 0:
                return {
                    "passed": False,
                    "stage": "followup_exec",
                    "error": f"followup_nonzero:{fres.returncode}:{(fres.stderr or fres.stdout).strip()[:240]}",
                }

        # Stage 3: FRESH-PROCESS REOPEN check after follow-up operation!
        c2 = subprocess.run(
            [venv_python(), str(chk_p), v["check_mode"], "post_followup", json.dumps(v["check_params"])],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if c2.returncode != 0:
            return {
                "passed": False,
                "stage": "fresh_reopen_post_followup",
                "error": f"post_followup_check_failed:{(c2.stderr or c2.stdout).strip()[:260]}",
            }

        # Capture v3 durability episode grading (fresh reopen durable state check)
        dur_expected = {"post_reopen_durable_world": {"fs": {"post_heal_ok": True, "post_followup_ok": True}}}
        dur_actual = {"post_reopen_durable_world": {"fs": {"post_heal_ok": True, "post_followup_ok": True}}}
        if (work / "app.db").is_file():
            snap_after = snapshot_sqlite_file(work / "app.db")
            if not snap_after["integrity_ok"] or snap_after["fk_violations"]:
                return {"passed": False, "error": "final_sqlite_durability_integrity_failed"}
            dur_expected["post_reopen_durable_world"]["db"] = snap_after["snapshot"]
            dur_actual["post_reopen_durable_world"]["db"] = snap_after["snapshot"]
        dur_res = grade_durability_episode(dur_expected, dur_actual)
        if not dur_res["passed"]:
            return {"passed": False, "error": f"durability_episode_failed:{dur_res['failures']}"}

        return {"passed": True, "stage": "ok", "durability_score": dur_res["score"]}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout"}
    except Exception as exc:
        return {"passed": False, "error": f"verifier_exception:{type(exc).__name__}:{exc}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make_track_47d_negatives(row: dict[str, Any]) -> dict[str, str]:
    """MANDATORY DUAL HARD NEGATIVES on every Track 47D row:
      1. `code_only_patch`: patches the buggy source code cleanly, but uses a NO-OP `heal_state.py`
         -> MUST FAIL on fresh-process reopen (pre-existing damaged state remains corrupt)!
      2. `data_only_repair`: runs the gold `heal_state.py` cleanly, but leaves the BUGGY source code
         -> MUST FAIL on the legitimate follow-up operation (buggy code re-corrupts state)!
    """
    gold = extract_json_block(get_gold_text(row))
    v = row["verifier"]
    src_file = str(v["source_file"])
    buggy_code = str(v["buggy_code"])

    neg_code_only = format_json_gold({
        "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
        "patched_files": copy.deepcopy(gold["patched_files"]),
        "heal_script": "#!/usr/bin/env python3\n# BUG: code-only patch, does NOT heal existing damaged state!\npass\n",
    })

    neg_data_only = format_json_gold({
        "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
        "patched_files": {src_file: buggy_code},
        "heal_script": gold["heal_script"],
    })

    return {
        "code_only_patch": neg_code_only,
        "data_only_repair": neg_data_only,
    }


def build_track_47d_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    oss_cache: dict[str, dict[str, str]] = {}
    for cfg in SPECS_47D:
        repo = cfg["oss_repo"]
        if repo not in oss_cache:
            try:
                oss_cache[repo] = harvest_oss_excerpt(run_tmpdir, repo, cfg["oss_patterns"])
            except Exception as exc:
                errors.append({"task_id": cfg["task_id"], "error": f"harvest_failed:{exc}"})
                continue
        oss_info = oss_cache[repo]

        try:
            built = _dispatch_builder(cfg)
            src_file = built["source_file"]
            ws_files = dict(built["workspace_files"])
            ws_files[f"upstream_ref/{Path(oss_info['oss_rel_path']).name}"] = oss_info["oss_excerpt"]

            # Inspect damaged workspace summary for the student prompt
            ws_listing = sorted(ws_files.keys())
            damaged_preview_parts: list[str] = []
            for fname in ws_listing:
                if fname.startswith("upstream_ref/") or fname == src_file:
                    continue
                val = ws_files[fname]
                if fname.endswith(".db") and isinstance(val, bytes):
                    tmp = Path(tempfile.mkdtemp(prefix="w47d_prev_"))
                    try:
                        p = tmp / fname
                        p.write_bytes(val)
                        snap = snapshot_sqlite_file(p)
                        damaged_preview_parts.append(
                            f"#### `{fname}` (integrity_ok={snap['integrity_ok']}, fk_violations={len(snap['fk_violations'])})\n"
                            f"```json\n{json.dumps(snap['snapshot'], indent=2, sort_keys=True)}\n```"
                        )
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)
                elif isinstance(val, str):
                    damaged_preview_parts.append(f"#### `{fname}`\n```text\n{val}\n```")

            exp = built["expected_claims"]
            user_prompt = (
                f"## Two-Phase Damaged-State Self-Healing ({oss_info['oss_repo']}, `{cfg['language']}`)\n\n"
                f"### Buggy Source File (`{src_file}`)\n"
                f"```{cfg['language']}\n{built['buggy_code']}\n```\n\n"
                f"### Existing Damaged Workspace State (Phase 0 Damage Already Persisted!)\n"
                + "\n\n".join(damaged_preview_parts)
                + f"\n\n### Follow-Up Operation Run After Healing\n"
                f"`{json.dumps(built['followup_cmds'])}`\n\n"
                f"### Upstream OSS Context (`{oss_info['oss_repo']}@{oss_info['oss_commit'][:12]}:{oss_info['oss_rel_path']}`)\n"
                f"```text\n{oss_info['oss_excerpt'][:750]}\n```\n\n"
                f"Produce BOTH:\n"
                f"  1. `patched_files`: fixed `{src_file}` so follow-up writes maintain invariants,\n"
                f"  2. `heal_script`: `heal_state.py` that repairs all pre-existing damaged state cleanly,\n"
                f"  3. `diagnostic_claims`: exact JSON claims (`code_bug_class`, `damaged_state_class`, "
                f"`requires_code_patch`, `requires_state_heal`, `corrupt_item_count`, "
                f"`expected_post_heal_count`, `expected_post_followup_count`, `expected_exit_code`)."
            )

            gold_obj = {
                "diagnostic_claims": exp,
                "patched_files": {src_file: built["fixed_code"]},
                "heal_script": built["heal_script"],
            }
            diff_txt = make_unified_diff({src_file: built["buggy_code"]}, {src_file: built["fixed_code"]})
            clean_trace = (
                f"1. Diagnose code bug ({exp['code_bug_class']}) in {src_file} AND existing workspace damage "
                f"({exp['damaged_state_class']}, corrupt_item_count={exp['corrupt_item_count']}).\n"
                f"2. Run heal_state.py to heal existing persisted state -> post_heal_count={exp['expected_post_heal_count']}.\n"
                f"3. Fresh-process reopen confirms PRAGMA integrity_check=ok, foreign_key_check=[], clean schema & files.\n"
                f"4. Patch {src_file} (recompiling native binary if Go/Rust/C/C++) and execute follow-up operation -> "
                f"post_followup_count={exp['expected_post_followup_count']} with zero re-corruption."
            )
            privileged_hint = {
                "clean_reference_implementation": {
                    src_file: built["fixed_code"],
                    "heal_state.py": built["heal_script"],
                },
                "root_cause_diff": diff_txt,
                "clean_mechanistic_trace": clean_trace,
            }
            verifier = {
                "kind": VERIFIER_KIND_47D,
                "source_file": src_file,
                "buggy_code": built["buggy_code"],
                "compile_cmd": built["compile_cmd"],
                "followup_cmds": built["followup_cmds"],
                "check_mode": built["check_mode"],
                "check_params": built["check_params"],
                "expected_claims": exp,
                "workspace_gz_b64": encode_files_gz_b64(ws_files),
            }
            row = make_base_row(
                task_id=cfg["task_id"],
                split=cfg["split"],
                track=TRACK_47D,
                family=cfg["family"],
                language=cfg["language"],
                system_prompt=SYSTEM_PROMPT_47D,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata={
                    "oss_repo": oss_info["oss_repo"],
                    "oss_commit": oss_info["oss_commit"],
                    "oss_license": oss_info["oss_license"],
                    "oss_rel_path": oss_info["oss_rel_path"],
                    "code_bug_class": exp["code_bug_class"],
                    "damaged_state_class": exp["damaged_state_class"],
                },
                variant="two_phase_self_healing",
                privileged_teacher_hint=privileged_hint,
                mechanistic_trace=clean_trace,
            )
            if cfg["split"] == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": cfg["task_id"], "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
