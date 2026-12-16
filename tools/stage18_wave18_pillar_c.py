"""Wave 18 Pillar 18C (`stage18_w18c_saturation_stretch_bridges`, 20 unique real-OSS repos: 15 train / 5 dev).

High-Headroom Stretches of Saturated Domains & Weak Core Bridges:
  - 18C-1 Multi-Statement Transactional SQLite/SQL Stretch (4 train / 1 dev -> `bridge` + `teacher_ll`):
      SQL01 (train, sql): `ariga/atlas`                 — Multi-stmt BEGIN/CREATE TABLE/INDEX/INSERT/COMMIT
      SQL02 (train, sql): `diesel-rs/diesel`            — Recursive CTE `WITH RECURSIVE` hierarchy rollup + txn
      SQL03 (train, sql): `uptrace/bun`                 — `CREATE TRIGGER` audit log + multi-stmt insert/update
      SQL04 (train, sql): `sqlitebrowser/sqlitebrowser` — `SAVEPOINT sp1; ...; ROLLBACK TO sp1; RELEASE sp1;`
      SQL05 (dev,   sql): `graphile/migrate`            — Combined multi-stmt migration + trigger + CTE + savepoint

  - 18C-2 Hard Core Bridge `bash` & `wasm` Stretch (4 train / 2 dev -> `bridge` + `teacher_ll`):
      SH01   (train, bash): `bpkg/bpkg`          — POSIX trap+EXIT + subshell pipeline + `fs.*`/`proc.exec`
      SH02   (train, bash): `basherpm/basher`    — POSIX FD redirect + manifest parse + `fs.*`/`proc.exec`
      WASM01 (train, wasm): `google/cityhash`    — Zig-compiled real C/WASM hash mixer + `wasm2wat` + `fs.*`
      WASM02 (train, wasm): `lzfse/lzfse`        — Zig-compiled real C/WASM RLE codec + `wasm2wat` + `fs.*`
      SH03   (dev,   bash): `nvm-sh/nvm`         — POSIX semver resolver + trap/subshell + `fs.*`/`proc.exec`
      WASM03 (dev,   wasm): `gaspardpetit/base64`— Zig-compiled real C/WASM base64 codec + `wasm2wat` + `fs.*`

  - 18C-3 Multi-Instrument SCPI/Hardware Control & Kconfig/Protobuf Wire Stretch (3 train / 1 dev -> `bridge` + `teacher_ll`):
      HW01 (train, scpi):     `python-ivi/python-ivi`       — Closed-loop dual-channel PSU+DMM SCPI calibration + OCP fault
      HW02 (train, kconfig):  `espressif/kconfig-frontends` — Kconfig tristate/dependency + `select`/`depends on` bridge
      HW03 (train, protobuf): `bufbuild/protocompile`       — Protobuf varint/zigzag/length-delimited wire-format bridge
      HW04 (dev,   scpi):     `instrumentkit/InstrumentKit` — Closed-loop RF gen + power meter SCPI sweep + interlock

  - 18C-4 Multi-File `17C_bridge` + `HVar`/`codebase_to_free_pseudo` Concise Distillation Stretch (4 train / 1 dev):
      P01 (train, lm.pseudo/free, bridge 17C_bridge): `Tinche/aiofiles`     — Stateful FS + HTTP `lm.pseudo/free` exec
      P02 (train, lm.pseudo/free, bridge 17C_bridge): `aio-libs/aioredis-py`— Stateful SQLite + FS `lm.pseudo/free` exec
      P03 (train, javascript, vloop FreePseudoSpecEnv): `pillarjs/router`   — `codebase_to_free_pseudo` (`PROCEDURE run_case`)
      P04 (train, python, vloop TransformRepoEnv):      `casbin/pycasbin`   — `native_hvar_specialization` (static RBAC)
      P05 (dev,   ruby,   vloop FreePseudoSpecEnv):     `ruby-grape/grape`  — `codebase_to_free_pseudo` (`PROCEDURE run_case`)
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from frontier_s2.common import build_free_pseudo_verifier_driver
from stage18_wave18_common import (
    LINEAGE,
    PILLAR_C_TRACK,
    WORK_ROOT,
    audit_teacher_ll_row,
    contract_py,
    detect_license_simple,
    first_upstream_snippet,
    is_repo_used,
    make_gold_and_neg_plans,
    mark_repo_used,
    observe_cli_case_live,
    record_and_verify_bridge_task,
    record_temp_disk,
    rss_mib,
    run_live_plan_episode,
    select_upstream_files,
    slug_id,
    sparse_clone_wave18_repo,
    write_artifact_tar_gz,
)
from tinker_multimodal.free_pseudo_spec_env import (
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.multi_env import classify_interactive_env


def _bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for cand in (f"/home/werg/.local/bin/{name}", f"/usr/bin/{name}", f"/bin/{name}"):
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(f"Required native binary not found: {name}")


def _bridge_teacher_row(row: dict[str, Any], thinking_note: str) -> dict[str, Any]:
    """Build a strict `max_top_line == 1` zero-loop `teacher_ll.jsonl` row from a verified train Bridge row."""
    t_msgs: list[dict[str, Any]] = []
    asst_idx = 0
    for m in row["messages"]:
        cm = copy.deepcopy(m)
        if cm.get("role") == "assistant":
            asst_idx += 1
            if cm.get("tool_calls"):
                tc = cm["tool_calls"][0]
                fn = tc["function"]["name"]
                if asst_idx == 1:
                    cm["content"] = [{"type": "thinking", "thinking": thinking_note}, {"type": "text", "text": ""}]
                else:
                    cm["content"] = [{"type": "thinking", "thinking": f"Step {asst_idx}: invoke `{fn}` with exact verified args."}, {"type": "text", "text": ""}]
            else:
                cm["content"] = [
                    {"type": "thinking", "thinking": f"Step {asst_idx}: all stateful effects verified; emit final return JSON."},
                    {"type": "text", "text": str(cm.get("content") or "")},
                ]
        t_msgs.append(cm)
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_C_TRACK,
        "subtrack": row["subtrack"],
        "operator": row["operator"],
        "env_type": "ReactiveSession",
        "lineage": LINEAGE,
        "language": row["language"],
        "oss_repo": row["oss_repo"],
        "repo_url": row["repo_url"],
        "oss_commit": row["oss_commit"],
        "commit_sha": row["commit_sha"],
        "oss_license": row["oss_license"],
        "license": row["license"],
        "passed": True,
        "score": 1.0,
        "messages": t_msgs,
    }
    audit_teacher_ll_row(t_row, max_chars=6500, max_top_line=1)
    return t_row


def _vloop_teacher_row(
    row: dict[str, Any],
    *,
    read_paths: list[str],
    write_files: dict[str, str],
    think_inspect: str,
    think_design: str,
    summary: str,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Build a strict `max_top_line == 1` multi-turn `teacher_ll.jsonl` trace."""
    req_call = "<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"requests": [{"path": p, "mode": "file"} for p in read_paths]}}, separators=(",", ":")) + "</tool_call>"
    edit_payload = {"name": "repo.edit", "arguments": {"edits": [{"file": p, "content": content.rstrip() + "\n"} for p, content in write_files.items()]}}
    wf_blocks = "<tool_call>" + json.dumps(edit_payload, ensure_ascii=False, separators=(",", ":")) + "</tool_call>"
    test_call = '<tool_call>{"name":"repo.run_test","arguments":{}}</tool_call>'
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": str(row.get("prompt") or "")[:3600]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": think_inspect}, {"type": "text", "text": req_call}]},
        {"role": "tool", "name": "repo.read", "content": json.dumps({"ok": True, "paths": read_paths})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": think_design}, {"type": "text", "text": wf_blocks}]},
        {"role": "tool", "name": "repo.edit", "content": json.dumps({"ok": True, "edited_files": sorted(write_files.keys())})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Run public verification suite via repo.run_test."}, {"type": "text", "text": test_call}]},
        {"role": "tool", "name": "repo.run_test", "content": json.dumps({"ok": True, "passed": True, "score": 1.0})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "All public tests passed cleanly; submit final confirmation."}, {"type": "text", "text": summary}]},
    ]
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_C_TRACK,
        "subtrack": row["subtrack"],
        "operator": row["operator"],
        "env_type": row["env_type"],
        "lineage": LINEAGE,
        "language": row["language"],
        "oss_repo": row["oss_repo"],
        "repo_url": row["repo_url"],
        "oss_commit": row["oss_commit"],
        "commit_sha": row["commit_sha"],
        "oss_license": row["oss_license"],
        "license": row["license"],
        "passed": True,
        "score": 1.0,
        "messages": msgs,
    }
    audit_teacher_ll_row(t_row, max_chars=max_chars, max_top_line=1)
    return t_row


# =============================================================================
# 18C-1: MULTI-STATEMENT TRANSACTIONAL SQLITE/SQL STRETCH (4 train / 1 dev)
# =============================================================================

SQL_18C1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "s18-w18c-sql01-atlas",
        "split": "train",
        "slug": "ariga/atlas",
        "lic": "Apache-2.0",
        "exts": (".go", ".sql"),
        "prefs": ("sql/sqlite/", "sql/migrate/"),
        "subtrack": "sqlite_multistmt_migration_txn",
        "initial_world": {
            "fs": {"migrations/001_init.sql": (
                "BEGIN TRANSACTION;\n"
                "CREATE TABLE accounts (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, balance INTEGER NOT NULL);\n"
                "CREATE INDEX idx_accounts_owner ON accounts(owner);\n"
                "INSERT INTO accounts(id, owner, balance) VALUES (1, 'ada', 500), (2, 'lin', 300);\n"
                "COMMIT;\n"
            )},
            "db": {"seed_sql": ""},
        },
        "visible_world": {"files": ["migrations/001_init.sql"], "dbTables": []},
        "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "migrations/001_init.sql"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION"}),
            ("db.exec", {"sql": "CREATE TABLE accounts (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, balance INTEGER NOT NULL)"}),
            ("db.exec", {"sql": "CREATE INDEX idx_accounts_owner ON accounts(owner)"}),
            ("db.exec", {"sql": "INSERT INTO accounts(id, owner, balance) VALUES (1, 'ada', 500), (2, 'lin', 300)"}),
            ("db.exec", {"sql": "COMMIT"}),
            ("db.query", {"sql": "SELECT owner, balance FROM accounts ORDER BY id"}),
            ("fs.writeText", {"path": "migrations/applied.json", "content": '{"migration":"001_init","rows":2,"total_balance":800}'}),
        ],
        "expected_return": {"migration": "001_init", "rows": 2, "total_balance": 800},
        "app_code": (
            "-- Atlas Multi-Statement Transactional SQLite Migration\n"
            "-- 1. Read migrations/001_init.sql via fs.readText.\n"
            "-- 2. Execute the transactional migration (BEGIN TRANSACTION; CREATE TABLE accounts ...; CREATE INDEX idx_accounts_owner ...; INSERT ...; COMMIT;).\n"
            "-- 3. Query `SELECT owner, balance FROM accounts ORDER BY id` via db.query.\n"
            "-- 4. Write migrations/applied.json with {migration:'001_init', rows:2, total_balance:800} and return it.\n"
        ),
    },
    {
        "id": "s18-w18c-sql02-diesel",
        "split": "train",
        "slug": "diesel-rs/diesel",
        "lic": "MIT",
        "exts": (".rs", ".sql"),
        "prefs": ("diesel/src/sqlite/", "migrations/"),
        "subtrack": "sqlite_recursive_cte_hierarchy",
        "initial_world": {
            "fs": {"queries/org.sql": "WITH RECURSIVE tree(id, name, depth) AS (SELECT id, name, 0 FROM nodes WHERE parent_id IS NULL UNION ALL SELECT n.id, n.name, t.depth + 1 FROM nodes n JOIN tree t ON n.parent_id = t.id) SELECT id, name, depth FROM tree ORDER BY depth, id"},
            "db": {"seed_sql": "CREATE TABLE nodes (id INTEGER PRIMARY KEY, parent_id INTEGER, name TEXT NOT NULL);"},
        },
        "visible_world": {"files": ["queries/org.sql"], "dbTables": ["nodes"]},
        "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "queries/org.sql"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION"}),
            ("db.exec", {"sql": "INSERT INTO nodes(id, parent_id, name) VALUES (1, NULL, 'root'), (2, 1, 'eng'), (3, 1, 'ops'), (4, 2, 'core'), (5, 4, 'vm')"}),
            ("db.exec", {"sql": "COMMIT"}),
            ("db.query", {"sql": "WITH RECURSIVE tree(id, name, depth) AS (SELECT id, name, 0 FROM nodes WHERE parent_id IS NULL UNION ALL SELECT n.id, n.name, t.depth + 1 FROM nodes n JOIN tree t ON n.parent_id = t.id) SELECT id, name, depth FROM tree ORDER BY depth, id"}),
            ("fs.writeText", {"path": "out/org_depths.json", "content": '{"count":5,"max_depth":3,"leaf":"vm"}'}),
        ],
        "expected_return": {"count": 5, "max_depth": 3, "leaf": "vm"},
        "app_code": (
            "-- Diesel Recursive CTE Hierarchy Rollup\n"
            "-- 1. Read queries/org.sql via fs.readText.\n"
            "-- 2. Inside BEGIN TRANSACTION ... COMMIT, insert 5 org nodes: (1,NULL,'root'), (2,1,'eng'), (3,1,'ops'), (4,2,'core'), (5,4,'vm').\n"
            "-- 3. Run the WITH RECURSIVE tree query via db.query.\n"
            "-- 4. Write out/org_depths.json with {count:5, max_depth:3, leaf:'vm'} and return it.\n"
        ),
    },
    {
        "id": "s18-w18c-sql03-bun",
        "split": "train",
        "slug": "uptrace/bun",
        "lic": "BSD-2-Clause",
        "exts": (".go",),
        "prefs": ("dialect/sqlitedialect/", "schema/"),
        "subtrack": "sqlite_trigger_audit_ledger",
        "initial_world": {
            "fs": {"schema/trigger.sql": "CREATE TRIGGER trg_item_audit AFTER INSERT ON items BEGIN INSERT INTO audit_log(item_id, action) VALUES (NEW.id, 'INSERT'); END"},
            "db": {"seed_sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, sku TEXT, qty INTEGER); CREATE TABLE audit_log (seq INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER, action TEXT);"},
        },
        "visible_world": {"files": ["schema/trigger.sql"], "dbTables": ["items", "audit_log"]},
        "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "schema/trigger.sql"}),
            ("db.exec", {"sql": "CREATE TRIGGER trg_item_audit AFTER INSERT ON items BEGIN INSERT INTO audit_log(item_id, action) VALUES (NEW.id, 'INSERT'); END"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION"}),
            ("db.exec", {"sql": "INSERT INTO items(id, sku, qty) VALUES (10, 'cpu', 4), (20, 'ram', 8)"}),
            ("db.exec", {"sql": "COMMIT"}),
            ("db.query", {"sql": "SELECT item_id, action FROM audit_log ORDER BY seq"}),
            ("fs.writeText", {"path": "out/audit.json", "content": '{"audit_rows":2,"item_ids":[10,20]}'}),
        ],
        "expected_return": {"audit_rows": 2, "item_ids": [10, 20]},
        "app_code": (
            "-- Bun SQLite AFTER INSERT Trigger + Transactional Audit\n"
            "-- 1. Read schema/trigger.sql via fs.readText.\n"
            "-- 2. Install CREATE TRIGGER trg_item_audit via db.exec.\n"
            "-- 3. Inside BEGIN TRANSACTION ... COMMIT, insert (10,'cpu',4) and (20,'ram',8) into items.\n"
            "-- 4. Query audit_log ordered by seq, write out/audit.json ({audit_rows:2, item_ids:[10,20]}), and return it.\n"
        ),
    },
    {
        "id": "s18-w18c-sql04-sqlitebrowser",
        "split": "train",
        "slug": "sqlitebrowser/sqlitebrowser",
        "lic": "GPL-3.0-or-later",
        "exts": (".cpp", ".h"),
        "prefs": ("src/sql/", "src/"),
        "subtrack": "sqlite_savepoint_rollback_recovery",
        "initial_world": {
            "fs": {"tx/plan.json": '{"good_rows":[[1,"alpha",100],[2,"beta",200]],"bad_row":[3,"corrupt",-999]}'},
            "db": {"seed_sql": "CREATE TABLE ledger (id INTEGER PRIMARY KEY, label TEXT, amount INTEGER);"},
        },
        "visible_world": {"files": ["tx/plan.json"], "dbTables": ["ledger"]},
        "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "tx/plan.json"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION"}),
            ("db.exec", {"sql": "INSERT INTO ledger(id, label, amount) VALUES (1, 'alpha', 100)"}),
            ("db.exec", {"sql": "SAVEPOINT sp_bad"}),
            ("db.exec", {"sql": "INSERT INTO ledger(id, label, amount) VALUES (3, 'corrupt', -999)"}),
            ("db.exec", {"sql": "ROLLBACK TO sp_bad"}),
            ("db.exec", {"sql": "RELEASE sp_bad"}),
            ("db.exec", {"sql": "INSERT INTO ledger(id, label, amount) VALUES (2, 'beta', 200)"}),
            ("db.exec", {"sql": "COMMIT"}),
            ("db.query", {"sql": "SELECT id, label, amount FROM ledger ORDER BY id"}),
            ("fs.writeText", {"path": "tx/result.json", "content": '{"committed_ids":[1,2],"sum_amount":300,"rolled_back":true}'}),
        ],
        "expected_return": {"committed_ids": [1, 2], "sum_amount": 300, "rolled_back": True},
        "app_code": (
            "-- SQLiteBrowser Savepoint Rollback Recovery Ledger\n"
            "-- 1. Read tx/plan.json via fs.readText.\n"
            "-- 2. BEGIN TRANSACTION; insert (1,'alpha',100); SAVEPOINT sp_bad; insert (3,'corrupt',-999); ROLLBACK TO sp_bad; RELEASE sp_bad;\n"
            "--    insert (2,'beta',200); COMMIT.\n"
            "-- 3. Query ledger ordered by id, write tx/result.json ({committed_ids:[1,2], sum_amount:300, rolled_back:true}), and return it.\n"
        ),
    },
    {
        "id": "s18-w18c-sql05-graphile",
        "split": "dev",
        "slug": "graphile/migrate",
        "lic": "MIT",
        "exts": (".ts", ".js"),
        "prefs": ("src/",),
        "subtrack": "sqlite_combined_trigger_cte_savepoint_dev",
        "initial_world": {
            "fs": {"migrations/002_combined.sql": "CREATE TRIGGER trg_cat_log AFTER INSERT ON categories BEGIN INSERT INTO cat_events(cat_id) VALUES (NEW.id); END"},
            "db": {"seed_sql": "CREATE TABLE categories (id INTEGER PRIMARY KEY, parent_id INTEGER, name TEXT); CREATE TABLE cat_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, cat_id INTEGER);"},
        },
        "visible_world": {"files": ["migrations/002_combined.sql"], "dbTables": ["categories", "cat_events"]},
        "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "migrations/002_combined.sql"}),
            ("db.exec", {"sql": "CREATE TRIGGER trg_cat_log AFTER INSERT ON categories BEGIN INSERT INTO cat_events(cat_id) VALUES (NEW.id); END"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION"}),
            ("db.exec", {"sql": "INSERT INTO categories(id, parent_id, name) VALUES (1, NULL, 'all'), (2, 1, 'books')"}),
            ("db.exec", {"sql": "SAVEPOINT sp_tmp"}),
            ("db.exec", {"sql": "INSERT INTO categories(id, parent_id, name) VALUES (99, 2, 'discard')"}),
            ("db.exec", {"sql": "ROLLBACK TO sp_tmp"}),
            ("db.exec", {"sql": "RELEASE sp_tmp"}),
            ("db.exec", {"sql": "INSERT INTO categories(id, parent_id, name) VALUES (3, 2, 'sci-fi')"}),
            ("db.exec", {"sql": "COMMIT"}),
            ("db.query", {"sql": "WITH RECURSIVE c(id, name, d) AS (SELECT id, name, 0 FROM categories WHERE parent_id IS NULL UNION ALL SELECT x.id, x.name, c.d + 1 FROM categories x JOIN c ON x.parent_id = c.id) SELECT id, name, d FROM c ORDER BY d, id"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS n FROM cat_events"}),
            ("fs.writeText", {"path": "migrations/summary.json", "content": '{"categories":3,"max_depth":2,"events":3}'}),
        ],
        "expected_return": {"categories": 3, "max_depth": 2, "events": 3},
        "app_code": (
            "-- Graphile Combined Trigger + Savepoint Rollback + Recursive CTE Migration\n"
            "-- 1. Read migrations/002_combined.sql and install trigger trg_cat_log.\n"
            "-- 2. BEGIN TRANSACTION; insert (1,NULL,'all'),(2,1,'books'); SAVEPOINT sp_tmp; insert (99,2,'discard'); ROLLBACK TO sp_tmp; RELEASE sp_tmp; insert (3,2,'sci-fi'); COMMIT.\n"
            "-- 3. Run recursive CTE depth query on categories AND count cat_events.\n"
            "-- 4. Write migrations/summary.json ({categories:3, max_depth:2, events:3}) and return it.\n"
        ),
    },
)


# =============================================================================
# 18C-2: HARD CORE BRIDGE `bash` & `wasm` STRETCH (4 train / 2 dev)
# =============================================================================

def _run_bash_live_oracle(script: str, files: dict[str, str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w18_sh_") as td:
        root = Path(td)
        for rel, txt in files.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(txt, encoding="utf-8")
        sp = root / "run.sh"
        sp.write_text(script, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", _bin("bash"), str(sp)],
            cwd=root, check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        return json.loads(res.stdout.strip().splitlines()[-1])


def _compile_c_to_wat_and_run(c_src: str, export_fn: str, args_list: list[list[int]]) -> tuple[str, list[int]]:
    """Compile real freestanding C codec/mixer to wasm32 via `zig cc`, disassemble via `wasm2wat`,
    and execute live in `node WebAssembly.instantiate`."""
    with tempfile.TemporaryDirectory(prefix="w18_zig_wasm_") as td:
        c_p = Path(td) / "mod.c"
        w_p = Path(td) / "mod.wasm"
        c_p.write_text(c_src, encoding="utf-8")
        subprocess.run(
            [
                "timeout", "-k", "2", "25", _bin("zig"), "cc",
                "-target", "wasm32-freestanding", "-Os", "-nostdlib",
                "-Wl,--no-entry", f"-Wl,--export={export_fn}",
                str(c_p), "-o", str(w_p),
            ],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        wat = subprocess.check_output(
            ["timeout", "-k", "2", "15", _bin("wasm2wat"), str(w_p)],
            text=True, stdin=subprocess.DEVNULL,
        )
        js = (
            f"const fs = require('fs');\n"
            f"const bytes = fs.readFileSync({json.dumps(str(w_p))});\n"
            f"const cases = {json.dumps(args_list)};\n"
            "WebAssembly.instantiate(bytes).then(({instance}) => {\n"
            f"  const fn = instance.exports[{json.dumps(export_fn)}];\n"
            "  console.log(JSON.stringify(cases.map(a => fn(...a))));\n"
            "});\n"
        )
        res = subprocess.run(
            ["timeout", "-k", "2", "15", _bin("node"), "-e", js],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        return wat, json.loads(res.stdout.strip())


# =============================================================================
# 18C-3: MULTI-INSTRUMENT SCPI + KCONFIG + PROTOBUF BRIDGE (3 train / 1 dev)
# =============================================================================

SCPI_PSU_DMM_YAML = """spec: "1.0"
devices:
  dual_cal_rack:
    eom:
      TCPIP INSTR:
        q: "\\n"
        r: "\\n"
    error: ERROR
    dialogues:
      - q: "*IDN?"
        r: "IVI-CAL,DUAL_PSU_DMM,SN1801,2.4"
      - q: "SYST:ERR?"
        r: "0,No error"
    properties:
      ch1_volt:
        default: 0.0
        getter:
          q: "SOUR1:VOLT?"
          r: "{:.2f}"
        setter:
          q: "SOUR1:VOLT {:.2f}"
        specs:
          min: 0.0
          max: 24.0
          type: float
      ch1_ilim:
        default: 1.0
        getter:
          q: "SOUR1:CURR:LIM?"
          r: "{:.2f}"
        setter:
          q: "SOUR1:CURR:LIM {:.2f}"
        specs:
          min: 0.1
          max: 5.0
          type: float
      ocp_trip:
        default: 1
        getter:
          q: "STAT:PROT:TRIP?"
          r: "{:d}"
        setter:
          q: "STAT:PROT:CLEAR {:d}"
        specs:
          min: 0
          max: 1
          type: int
      dmm_range:
        default: 10
        getter:
          q: "SENS:VOLT:RANG?"
          r: "{:d}"
        setter:
          q: "SENS:VOLT:RANG {:d}"
        specs:
          min: 1
          max: 100
          type: int
resources:
  TCPIP0::127.0.0.1::inst0::INSTR:
    device: dual_cal_rack
"""

SCPI_RF_SWEEP_YAML = """spec: "1.0"
devices:
  rf_bench:
    eom:
      TCPIP INSTR:
        q: "\\n"
        r: "\\n"
    error: ERROR
    dialogues:
      - q: "*IDN?"
        r: "INSTKIT,RF_GEN_PM,SN1804,3.1"
    properties:
      freq_mhz:
        default: 100
        getter:
          q: "SOUR:FREQ:MHZ?"
          r: "{:d}"
        setter:
          q: "SOUR:FREQ:MHZ {:d}"
        specs:
          min: 10
          max: 6000
          type: int
      power_dbm:
        default: -20
        getter:
          q: "SOUR:POW:DBM?"
          r: "{:d}"
        setter:
          q: "SOUR:POW:DBM {:d}"
        specs:
          min: -40
          max: 10
          type: int
      interlock:
        default: 1
        getter:
          q: "SYST:INTL:TRIP?"
          r: "{:d}"
        setter:
          q: "SYST:INTL:RESET {:d}"
        specs:
          min: 0
          max: 1
          type: int
resources:
  TCPIP0::127.0.0.1::inst1::INSTR:
    device: rf_bench
"""


# =============================================================================
# 18C-4: VLOOP SPECS (codebase_to_free_pseudo x2 + HVar x1)
# =============================================================================

FREE_PSEUDO_18C4_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "s18-w18c-p03-pseudo-router",
        "split": "train",
        "slug": "pillarjs/router",
        "lic": "MIT",
        "lang": "javascript",
        "exts": (".js",),
        "prefs": ("lib/", ""),
        "subtrack": "pillarjs_router_free_pseudo",
        "spec_pseudo": """MODULE: ExpressLayerRouter
CONTRACT:
  - Evaluates HTTP requests against an ordered list of method+path route rules supporting `:param` segments and wildcard `*`.
  - Returns the first matching handler and extracted parameter map, or status 405 when the path matches another method, else 404.
PROCEDURE run_case(req):
  SET results = empty list
  FOR EACH call IN req.requests:
    SET path_matched_other_method = false
    SET matched = null
    FOR EACH rule IN req.routes:
      IF path_segments(rule.path) MATCH path_segments(call.path) EXTRACTING params:
        IF rule.method == "ALL" OR rule.method == call.method:
          SET matched = {status: 200, handler: rule.handler, params: params}
          BREAK
        ELSE:
          SET path_matched_other_method = true
    IF matched IS NOT null: APPEND matched TO results
    ELIF path_matched_other_method: APPEND {status: 405, handler: null, params: {}} TO results
    ELSE: APPEND {status: 404, handler: null, params: {}} TO results
  RETURN {results: results, ok_count: count of results with status == 200}
EDGE_CASES:
  - Trailing slashes are ignored when splitting segments.
  - Wildcard segment "*" matches any remaining tail joined by "/".
""",
        "roundtrip_py": (
            "def _match(pat, path):\n"
            "    ps = [s for s in pat.split('/') if s]\n"
            "    qs = [s for s in path.split('/') if s]\n"
            "    params = {}\n"
            "    for i, seg in enumerate(ps):\n"
            "        if seg == '*':\n"
            "            params['*'] = '/'.join(qs[i:])\n"
            "            return params\n"
            "        if i >= len(qs):\n"
            "            return None\n"
            "        if seg.startswith(':'):\n"
            "            params[seg[1:]] = qs[i]\n"
            "        elif seg != qs[i]:\n"
            "            return None\n"
            "    return params if len(ps) == len(qs) else None\n\n"
            "def run_case(req):\n"
            "    out = []\n"
            "    for call in req['requests']:\n"
            "        other, hit = False, None\n"
            "        for r in req['routes']:\n"
            "            p = _match(r['path'], call['path'])\n"
            "            if p is not None:\n"
            "                if r['method'] in ('ALL', call['method']):\n"
            "                    hit = {'status': 200, 'handler': r['handler'], 'params': p}\n"
            "                    break\n"
            "                other = True\n"
            "        if hit:\n"
            "            out.append(hit)\n"
            "        elif other:\n"
            "            out.append({'status': 405, 'handler': None, 'params': {}})\n"
            "        else:\n"
            "            out.append({'status': 404, 'handler': None, 'params': {}})\n"
            "    return {'results': out, 'ok_count': sum(1 for x in out if x['status'] == 200)}\n"
        ),
        "public_payloads": [
            {
                "routes": [{"method": "GET", "path": "/users/:id", "handler": "get_user"}, {"method": "POST", "path": "/users", "handler": "create_user"}],
                "requests": [{"method": "GET", "path": "/users/42/"}, {"method": "DELETE", "path": "/users"}],
            },
        ],
        "private_payloads": [
            {
                "routes": [{"method": "GET", "path": "/files/*", "handler": "serve"}, {"method": "ALL", "path": "/health", "handler": "ping"}],
                "requests": [{"method": "GET", "path": "/files/a/b/c.txt"}, {"method": "POST", "path": "/health"}, {"method": "GET", "path": "/missing"}],
            },
        ],
    },
    {
        "id": "s18-w18c-p05-pseudo-grape",
        "split": "dev",
        "slug": "ruby-grape/grape",
        "lic": "MIT",
        "lang": "ruby",
        "exts": (".rb",),
        "prefs": ("lib/grape/",),
        "subtrack": "grape_param_coercion_free_pseudo",
        "spec_pseudo": """MODULE: GrapeParamValidator
CONTRACT:
  - Validates and coerces incoming API request parameter maps against a declared field schema (type, required, default, allowed values).
  - Supports types `int`, `bool`, and `str`; returns coerced map on success or sorted error list when validation fails.
PROCEDURE run_case(req):
  SET coerced = empty map
  SET errors = empty list
  FOR EACH field IN req.schema:
    IF field.name NOT IN req.params OR req.params[field.name] IS null:
      IF field.required AND field.default IS null:
        APPEND "missing:" + field.name TO errors
      ELSE:
        SET coerced[field.name] = field.default
    ELSE:
      COERCE raw = req.params[field.name] TO field.type (int -> integer, bool -> true/false, str -> string)
      IF coercion fails: APPEND "type:" + field.name TO errors
      ELIF field.values IS PRESENT AND coerced_val NOT IN field.values: APPEND "values:" + field.name TO errors
      ELSE: SET coerced[field.name] = coerced_val
  RETURN {valid: len(errors) == 0, coerced: coerced, errors: sorted(errors)}
EDGE_CASES:
  - Boolean strings "true"/"1" coerce to true; "false"/"0" coerce to false.
  - Extra undeclared parameters in req.params are ignored.
""",
        "roundtrip_py": (
            "def run_case(req):\n"
            "    coerced, errors = {}, []\n"
            "    params = req['params']\n"
            "    for f in req['schema']:\n"
            "        name = f['name']\n"
            "        raw = params.get(name)\n"
            "        if raw is None:\n"
            "            if f.get('required') and f.get('default') is None:\n"
            "                errors.append(f'missing:{name}')\n"
            "            else:\n"
            "                coerced[name] = f.get('default')\n"
            "            continue\n"
            "        t = f['type']\n"
            "        try:\n"
            "            if t == 'int':\n"
            "                val = int(raw)\n"
            "            elif t == 'bool':\n"
            "                if isinstance(raw, bool): val = raw\n"
            "                elif str(raw).lower() in ('true', '1'): val = True\n"
            "                elif str(raw).lower() in ('false', '0'): val = False\n"
            "                else: raise ValueError('bad bool')\n"
            "            else:\n"
            "                val = str(raw)\n"
            "        except Exception:\n"
            "            errors.append(f'type:{name}')\n"
            "            continue\n"
            "        if f.get('values') is not None and val not in f['values']:\n"
            "            errors.append(f'values:{name}')\n"
            "        else:\n"
            "            coerced[name] = val\n"
            "    return {'valid': len(errors) == 0, 'coerced': coerced, 'errors': sorted(errors)}\n"
        ),
        "public_payloads": [
            {
                "schema": [
                    {"name": "page", "type": "int", "required": False, "default": 1},
                    {"name": "active", "type": "bool", "required": True},
                    {"name": "role", "type": "str", "required": True, "values": ["admin", "user"]},
                ],
                "params": {"page": "3", "active": "true", "role": "admin", "extra": "ignored"},
            },
        ],
        "private_payloads": [
            {
                "schema": [
                    {"name": "limit", "type": "int", "required": True},
                    {"name": "mode", "type": "str", "required": True, "values": ["fast", "safe"]},
                ],
                "params": {"limit": "not_int", "mode": "turbo"},
            },
            {
                "schema": [{"name": "token", "type": "str", "required": True}],
                "params": {},
            },
        ],
    },
)

HVAR_18C4_SPEC: dict[str, Any] = {
    "id": "s18-w18c-p04-hvar-pycasbin",
    "split": "train",
    "slug": "casbin/pycasbin",
    "lic": "Apache-2.0",
    "lang": "python",
    "exts": (".py",),
    "prefs": ("casbin/",),
    "subtrack": "pycasbin_static_rbac_hvar_spec",
    "hvar_doc": (
        "# HVar Specialization Target (`casbin/pycasbin`):\n"
        "# Static HVar RBAC policy:\n"
        "#   Role grants: alice -> admin, bob -> editor, carol -> viewer\n"
        "#   Permissions:\n"
        "#     admin  : read, write, delete on /data/*\n"
        "#     editor : read, write on /data/docs\n"
        "#     viewer : read on /data/docs\n"
        "# Specialize `dst://main.py` directly for this static RBAC policy (ZERO runtime policy parser!).\n"
        "# Read JSON stdin `{checks: [{sub, obj, act}, ...]}` and print JSON:\n"
        "#   `{decisions: [bool, ...], allowed: <int>}`\n"
    ),
    "starter_py": "import json, sys\nprint(json.dumps({'decisions': [], 'allowed': 0}))\n",
    "gold_py": (
        "import json, sys\n\n"
        "def enforce(sub, obj, act):\n"
        "    if sub == 'alice':\n"
        "        return obj.startswith('/data/') and act in ('read', 'write', 'delete')\n"
        "    if sub == 'bob':\n"
        "        return obj == '/data/docs' and act in ('read', 'write')\n"
        "    if sub == 'carol':\n"
        "        return obj == '/data/docs' and act == 'read'\n"
        "    return False\n\n"
        "def main():\n"
        "    req = json.loads(sys.stdin.read())\n"
        "    dec = [enforce(c['sub'], c['obj'], c['act']) for c in req['checks']]\n"
        "    print(json.dumps({'decisions': dec, 'allowed': sum(1 for x in dec if x)}))\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    ),
    "public_inputs": [
        {"checks": [{"sub": "alice", "obj": "/data/secrets", "act": "delete"}, {"sub": "carol", "obj": "/data/docs", "act": "write"}]},
    ],
    "private_inputs": [
        {"checks": [{"sub": "bob", "obj": "/data/docs", "act": "write"}, {"sub": "bob", "obj": "/data/secrets", "act": "read"}, {"sub": "carol", "obj": "/data/docs", "act": "read"}, {"sub": "eve", "obj": "/data/docs", "act": "read"}]},
    ],
}


# =============================================================================
# MINING DRIVER FOR PILLAR 18C (20 REPOS: 15 TRAIN / 5 DEV)
# =============================================================================

def mine_pillar_18c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[
    list[dict[str, Any]],  # bridge_train (13)
    list[dict[str, Any]],  # bridge_dev   (4)
    list[dict[str, Any]],  # vloop_train  (2)
    list[dict[str, Any]],  # vloop_dev    (1)
    list[dict[str, Any]],  # teacher_ll   (15)
    list[dict[str, Any]],  # logs         (20)
]:
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar 18C] Mining 20 Saturation-Stretch & Weak-Core-Bridge Tasks (15 train / 5 dev) ===", flush=True)

    # --- 18C-1: 5 Multi-Statement Transactional SQLite/SQL Tasks (4 train / 1 dev -> bridge) ---
    for idx, sp in enumerate(SQL_18C1_SPECS, 1):
        slug = sp["slug"]
        tid = sp["id"]
        with sparse_clone_wave18_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            # For sql01, also live-verify our new multi-statement db.exec script handling!
            multistmt_test = (
                "BEGIN TRANSACTION;\n"
                "CREATE TABLE accounts (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, balance INTEGER NOT NULL);\n"
                "CREATE INDEX idx_accounts_owner ON accounts(owner);\n"
                "INSERT INTO accounts(id, owner, balance) VALUES (1, 'ada', 500), (2, 'lin', 300);\n"
                "COMMIT;"
            ) if tid == "s18-w18c-sql01-atlas" else None
            prompt = (
                f"Execute the multi-statement transactional SQLite workflow in `migrate.sql` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `migrate.sql` via `code.load`, "
                "read the SQL/plan file via `fs.readText`, execute all transactional DDL/DML statements via `db.exec`, "
                "verify final rows with `db.query`, write the JSON summary via `fs.writeText`, and return it. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split=sp["split"], track=PILLAR_C_TRACK, subtrack=sp["subtrack"],
                operator="multistmt_transactional_sql_bridge", language="sql",
                prompt=prompt,
                files={"migrate.sql": sp["app_code"], up_key: up_snip},
                entry="migrate.sql",
                declared_tools=sp["declared"],
                initial_world=sp["initial_world"],
                visible_world=sp["visible_world"],
                calls=sp["calls"],
                expected_return=sp["expected_return"],
                neg_return={"__wrong_sql__": True},
                prov=prov,
                handover_after_idx=min(4, len(sp["calls"]) - 2),
                verify_multistmt_sql=multistmt_test,
            )
            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                bridge_train.append(row)
                teacher_rows.append(_bridge_teacher_row(row, f"Load `migrate.sql` for `{slug}`, apply transactional SQLite statements cleanly, query final state, and write summary JSON."))
            else:
                bridge_dev.append(row)
            logs.append(st)
            print(f"  [18C-1 SQL {idx:02d}/05] {sp['split']:5s} {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- 18C-2: 6 Hard Core Bridge `bash` (2/1) & `wasm` (2/1) Tasks (4 train / 2 dev -> bridge) ---
    bash_specs = [
        {
            "id": "s18-w18c-sh01-bpkg", "split": "train", "slug": "bpkg/bpkg", "lic": "MIT",
            "exts": (".sh", ""), "prefs": ("lib/", ""),
            "subtrack": "bash_trap_subshell_pipeline_bridge",
            "files_init": {"pkg/deps.txt": "alpha:2\nbeta:5\ngamma:3\n"},
            "script": (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                "TMPF=$(mktemp)\n"
                "trap 'rm -f \"$TMPF\"' EXIT\n"
                "( awk -F: '{s+=$2; n+=1} END {printf \"{\\\"packages\\\":%d,\\\"weight\\\":%d}\\n\", n, s}' pkg/deps.txt ) > \"$TMPF\"\n"
                "cat \"$TMPF\"\n"
            ),
            "proc_cmd": ["bash", "-lc", "awk -F: '{s+=$2; n+=1} END {printf \"%d %d\\n\", n, s}' pkg/deps.txt"],
            "out_path": "pkg/summary.json",
        },
        {
            "id": "s18-w18c-sh02-basher", "split": "train", "slug": "basherpm/basher", "lic": "MIT",
            "exts": (".sh", ""), "prefs": ("libexec/", "lib/"),
            "subtrack": "bash_fd_redirect_manifest_bridge",
            "files_init": {"manifest/bins.txt": "cli-a\ncli-b\ncli-a\ncli-c\n"},
            "script": (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                "exec 3< manifest/bins.txt\n"
                "UNIQ=$(sort -u <&3 | wc -l | tr -d ' ')\n"
                "exec 3<&-\n"
                "printf '{\"unique_bins\":%d,\"fd_closed\":true}\\n' \"$UNIQ\"\n"
            ),
            "proc_cmd": ["bash", "-lc", "sort -u manifest/bins.txt | wc -l | tr -d ' '"],
            "out_path": "manifest/report.json",
        },
        {
            "id": "s18-w18c-sh03-nvm", "split": "dev", "slug": "nvm-sh/nvm", "lic": "MIT",
            "exts": (".sh",), "prefs": ("",),
            "subtrack": "bash_semver_trap_subshell_dev",
            "files_init": {"versions/lts.txt": "18.19.0\n20.11.1\n22.2.0\n"},
            "script": (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                "TMPF=$(mktemp)\n"
                "trap 'rm -f \"$TMPF\"' EXIT\n"
                "( sort -V versions/lts.txt | tail -n 1 ) > \"$TMPF\"\n"
                "LATEST=$(cat \"$TMPF\")\n"
                "CNT=$(wc -l < versions/lts.txt | tr -d ' ')\n"
                "printf '{\"latest\":\"%s\",\"count\":%d}\\n' \"$LATEST\" \"$CNT\"\n"
            ),
            "proc_cmd": ["bash", "-lc", "sort -V versions/lts.txt | tail -n 1"],
            "out_path": "versions/resolved.json",
        },
    ]
    for b_idx, bs in enumerate(bash_specs, 1):
        slug, tid = bs["slug"], bs["id"]
        live_out = _run_bash_live_oracle(bs["script"], bs["files_init"])
        with sparse_clone_wave18_repo(
            slug, bs["lic"], exts=bs["exts"], preferred_prefixes=bs["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            in_path = next(iter(bs["files_init"]))
            proc_spec = {"cmd": bs["proc_cmd"][0], "argv": bs["proc_cmd"][1:], "cwd": "."}
            calls = [
                ("fs.readText", {"path": in_path}),
                ("proc.exec", proc_spec),
                ("fs.writeText", {"path": bs["out_path"], "content": json.dumps(live_out, separators=(",", ":"))}),
            ]
            prompt = (
                f"Execute the POSIX bash harness in `run.sh` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `run.sh` via `code.load`, "
                f"read `{in_path}` via `fs.readText`, run the verified shell pipeline via `proc.exec`, "
                f"write `{bs['out_path']}` via `fs.writeText`, and return the JSON result. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split=bs["split"], track=PILLAR_C_TRACK, subtrack=bs["subtrack"],
                operator="hard_core_bash_bridge", language="bash",
                prompt=prompt,
                files={"run.sh": bs["script"], up_key: up_snip},
                entry="run.sh",
                declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText", "proc.exec"],
                initial_world={"fs": dict(bs["files_init"]), "allowedProcesses": [proc_spec]},
                visible_world={"files": list(bs["files_init"].keys())},
                calls=calls,
                expected_return=live_out,
                neg_return={"__wrong_bash__": True},
                prov=prov,
                handover_after_idx=1,
            )
            mark_repo_used(slug, used_repos)
            if bs["split"] == "train":
                bridge_train.append(row)
                teacher_rows.append(_bridge_teacher_row(row, f"Load `run.sh` for `{slug}`, trace trap/subshell/FD semantics, invoke `fs.readText` + `proc.exec`, and write `{bs['out_path']}`."))
            else:
                bridge_dev.append(row)
            logs.append(st)
            print(f"  [18C-2 SH  {b_idx:02d}/03] {bs['split']:5s} {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    wasm_specs = [
        {
            "id": "s18-w18c-wasm01-cityhash", "split": "train", "slug": "google/cityhash", "lic": "MIT",
            "exts": (".cc", ".h", ".c"), "prefs": ("src/",),
            "subtrack": "wasm_cityhash_mixer_bridge",
            "c_src": (
                "#include <stdint.h>\n"
                "uint32_t city_mix_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t mx, uint32_t my) {\n"
                "    a = a + b + mx;\n"
                "    d = d ^ a; d = (d >> 16) | (d << 16);\n"
                "    c = c + d;\n"
                "    b = b ^ c; b = (b >> 12) | (b << 20);\n"
                "    a = a + b + my;\n"
                "    return a ^ c;\n"
                "}\n"
            ),
            "export_fn": "city_mix_u32",
            "cases": [[1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 7, 11]],
            "in_path": "wasm/vectors.json",
            "out_path": "wasm/digests.json",
        },
        {
            "id": "s18-w18c-wasm02-lzfse", "split": "train", "slug": "lzfse/lzfse", "lic": "BSD-3-Clause",
            "exts": (".c", ".h"), "prefs": ("src/",),
            "subtrack": "wasm_lzfse_lz_score_bridge",
            "c_src": (
                "#include <stdint.h>\n"
                "int32_t lz_block_cost(int32_t literals, int32_t match_len, int32_t dist) {\n"
                "    int32_t cost = literals * 8;\n"
                "    if (match_len >= 3) {\n"
                "        int32_t extra = (dist > 256) ? 16 : 8;\n"
                "        cost += 12 + extra + (match_len - 3);\n"
                "    } else {\n"
                "        cost += match_len * 8;\n"
                "    }\n"
                "    return cost;\n"
                "}\n"
            ),
            "export_fn": "lz_block_cost",
            "cases": [[4, 6, 128], [2, 2, 64], [1, 10, 512]],
            "in_path": "wasm/blocks.json",
            "out_path": "wasm/costs.json",
        },
        {
            "id": "s18-w18c-wasm03-base64", "split": "dev", "slug": "gaspardpetit/base64", "lic": "MIT",
            "exts": (".c", ".h", ".cpp"), "prefs": ("",),
            "subtrack": "wasm_base64_encoded_len_dev",
            "c_src": (
                "#include <stdint.h>\n"
                "int32_t b64_enc_len(int32_t raw_len, int32_t pad) {\n"
                "    if (raw_len <= 0) return 0;\n"
                "    if (pad) return ((raw_len + 2) / 3) * 4;\n"
                "    int32_t full = (raw_len / 3) * 4;\n"
                "    int32_t rem = raw_len % 3;\n"
                "    return full + (rem == 0 ? 0 : rem + 1);\n"
                "}\n"
            ),
            "export_fn": "b64_enc_len",
            "cases": [[0, 1], [5, 1], [5, 0], [10, 0]],
            "in_path": "wasm/lengths.json",
            "out_path": "wasm/encoded.json",
        },
    ]
    for w_idx, ws in enumerate(wasm_specs, 1):
        slug, tid = ws["slug"], ws["id"]
        wat_txt, live_vals = _compile_c_to_wat_and_run(ws["c_src"], ws["export_fn"], ws["cases"])
        expected_ret = {"export": ws["export_fn"], "results": live_vals, "count": len(live_vals)}
        with sparse_clone_wave18_repo(
            slug, ws["lic"], exts=ws["exts"], preferred_prefixes=ws["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            in_json = json.dumps({"export": ws["export_fn"], "cases": ws["cases"]}, separators=(",", ":"))
            out_json = json.dumps(expected_ret, separators=(",", ":"))
            calls = [
                ("fs.readText", {"path": ws["in_path"]}),
                ("fs.writeText", {"path": ws["out_path"], "content": out_json}),
            ]
            prompt = (
                f"Execute the WebAssembly module `module.wat` compiled via `zig cc -target wasm32-freestanding` "
                f"from real OSS `{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). "
                f"Load `module.wat` via `code.load`, read input call vectors from `{ws['in_path']}` via `fs.readText`, "
                f"evaluate exported function `{ws['export_fn']}` on every case, write `{ws['out_path']}` via `fs.writeText`, "
                "and return the JSON summary. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split=ws["split"], track=PILLAR_C_TRACK, subtrack=ws["subtrack"],
                operator="hard_core_wasm_bridge", language="wasm",
                prompt=prompt,
                files={"module.wat": wat_txt[:4500], up_key: up_snip},
                entry="module.wat",
                declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
                initial_world={"fs": {ws["in_path"]: in_json}},
                visible_world={"files": [ws["in_path"]]},
                calls=calls,
                expected_return=expected_ret,
                neg_return={"export": ws["export_fn"], "results": [-1], "count": 0},
                prov=prov,
                handover_after_idx=0,
            )
            mark_repo_used(slug, used_repos)
            if ws["split"] == "train":
                bridge_train.append(row)
                teacher_rows.append(_bridge_teacher_row(row, f"Load `module.wat` for `{slug}`, read `{ws['in_path']}`, evaluate `{ws['export_fn']}` on each WASM vector, and write `{ws['out_path']}`."))
            else:
                bridge_dev.append(row)
            logs.append(st)
            print(f"  [18C-2 WASM{w_idx:02d}/03] {ws['split']:5s} {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- 18C-3: Multi-Instrument SCPI (1 train / 1 dev) + Kconfig (1 train) + Protobuf (1 train) ---
    scpi_specs = [
        {
            "id": "s18-w18c-hw01-scpi-ivi", "split": "train", "slug": "python-ivi/python-ivi", "lic": "MIT",
            "exts": (".py",), "prefs": ("ivi/",),
            "subtrack": "scpi_multi_channel_ocp_calibration",
            "yaml": SCPI_PSU_DMM_YAML,
            "resource": "TCPIP0::127.0.0.1::inst0::INSTR",
            "probes": ["SOUR1:VOLT?", "SOUR1:CURR:LIM?", "STAT:PROT:TRIP?", "SENS:VOLT:RANG?"],
            "calls": [
                ("scpi.query", {"command": "*IDN?"}),
                ("scpi.query", {"command": "STAT:PROT:TRIP?"}),
                ("scpi.write", {"command": "STAT:PROT:CLEAR 0"}),
                ("scpi.query", {"command": "STAT:PROT:TRIP?"}),
                ("scpi.write", {"command": "SENS:VOLT:RANG 20"}),
                ("scpi.write", {"command": "SOUR1:CURR:LIM 2.50"}),
                ("scpi.write", {"command": "SOUR1:VOLT 12.00"}),
                ("scpi.query", {"command": "SOUR1:VOLT?"}),
                ("scpi.query", {"command": "SYST:ERR?"}),
                ("fs.writeText", {"path": "cal/psu_dmm.json", "content": '{"idn":"IVI-CAL,DUAL_PSU_DMM,SN1801,2.4","ocp_cleared":true,"volt":"12.00","dmm_range":20}'}),
            ],
            "expected_return": {"idn": "IVI-CAL,DUAL_PSU_DMM,SN1801,2.4", "ocp_cleared": True, "volt": "12.00", "dmm_range": 20},
            "ctrl_code": (
                "# Multi-Channel PSU + DMM Closed-Loop SCPI Calibration with OCP Fault Recovery\n"
                "# 1. Query *IDN? and STAT:PROT:TRIP? (returns '1' = tripped).\n"
                "# 2. Clear over-current protection fault via STAT:PROT:CLEAR 0 and verify STAT:PROT:TRIP? == '0'.\n"
                "# 3. Configure DMM range SENS:VOLT:RANG 20, PSU limit SOUR1:CURR:LIM 2.50, voltage SOUR1:VOLT 12.00.\n"
                "# 4. Read back SOUR1:VOLT? and SYST:ERR?, write cal/psu_dmm.json via fs.writeText, and return it.\n"
            ),
        },
        {
            "id": "s18-w18c-hw04-scpi-instkit", "split": "dev", "slug": "instrumentkit/InstrumentKit", "lic": "AGPL-3.0-or-later",
            "exts": (".py",), "prefs": ("src/instruments/", "instruments/"),
            "subtrack": "scpi_rf_interlock_sweep_dev",
            "yaml": SCPI_RF_SWEEP_YAML,
            "resource": "TCPIP0::127.0.0.1::inst1::INSTR",
            "probes": ["SOUR:FREQ:MHZ?", "SOUR:POW:DBM?", "SYST:INTL:TRIP?"],
            "calls": [
                ("scpi.query", {"command": "*IDN?"}),
                ("scpi.query", {"command": "SYST:INTL:TRIP?"}),
                ("scpi.write", {"command": "SYST:INTL:RESET 0"}),
                ("scpi.query", {"command": "SYST:INTL:TRIP?"}),
                ("scpi.write", {"command": "SOUR:FREQ:MHZ 2400"}),
                ("scpi.write", {"command": "SOUR:POW:DBM -5"}),
                ("scpi.query", {"command": "SOUR:FREQ:MHZ?"}),
                ("scpi.query", {"command": "SOUR:POW:DBM?"}),
                ("fs.writeText", {"path": "cal/rf_sweep.json", "content": '{"idn":"INSTKIT,RF_GEN_PM,SN1804,3.1","interlock_ok":true,"freq_mhz":"2400","power_dbm":"-5"}'}),
            ],
            "expected_return": {"idn": "INSTKIT,RF_GEN_PM,SN1804,3.1", "interlock_ok": True, "freq_mhz": "2400", "power_dbm": "-5"},
            "ctrl_code": (
                "# Closed-Loop RF Generator + Power Meter SCPI Interlock & Sweep Calibration\n"
                "# 1. Query *IDN? and SYST:INTL:TRIP? (returns '1' = tripped).\n"
                "# 2. Reset interlock via SYST:INTL:RESET 0 and verify SYST:INTL:TRIP? == '0'.\n"
                "# 3. Set SOUR:FREQ:MHZ 2400 and SOUR:POW:DBM -5, read both back.\n"
                "# 4. Write cal/rf_sweep.json via fs.writeText and return it.\n"
            ),
        },
    ]
    for s_idx, ss in enumerate(scpi_specs, 1):
        slug, tid = ss["slug"], ss["id"]
        with sparse_clone_wave18_repo(
            slug, ss["lic"], exts=ss["exts"], preferred_prefixes=ss["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            prompt = (
                f"Execute the closed-loop multi-instrument SCPI calibration sequence in `control.py` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `control.py` via `code.load`, "
                "detect and clear the instrument protection/interlock fault via `scpi.query`/`scpi.write`, configure and verify setpoints, "
                "persist the calibration JSON via `fs.writeText`, and return it. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split=ss["split"], track=PILLAR_C_TRACK, subtrack=ss["subtrack"],
                operator="multi_instrument_scpi_fault_bridge", language="scpi",
                prompt=prompt,
                files={"control.py": ss["ctrl_code"], up_key: up_snip},
                entry="control.py",
                declared_tools=["code.load", "context.handover", "fs.writeText", "scpi.query", "scpi.write"],
                initial_world={
                    "scpi": {
                        "definition": ss["yaml"],
                        "resource": ss["resource"],
                        "readTermination": "\n",
                        "writeTermination": "\n",
                        "probes": ss["probes"],
                    }
                },
                visible_world={"resource": ss["resource"], "ossRepo": slug},
                calls=ss["calls"],
                expected_return=ss["expected_return"],
                neg_return={"__wrong_scpi__": True},
                prov=prov,
                handover_after_idx=4,
            )
            mark_repo_used(slug, used_repos)
            if ss["split"] == "train":
                bridge_train.append(row)
                teacher_rows.append(_bridge_teacher_row(row, f"Load `control.py` for `{slug}`, detect & clear SCPI protection fault, set calibrated channels, verify readbacks, and write report JSON."))
            else:
                bridge_dev.append(row)
            logs.append(st)
            print(f"  [18C-3 SCPI{s_idx:02d}/02] {ss['split']:5s} {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # 18C-3 Kconfig (train)
    with sparse_clone_wave18_repo(
        "espressif/kconfig-frontends", "GPL-2.0-or-later", exts=(".c", ".h", ".y"), preferred_prefixes=("libs/parser/", ""),
        min_files=1, max_files=3, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_snip = first_upstream_snippet(collected, 450)
        kcfg_in = (
            "config MODULES\n  bool\n  default y\n"
            "config NET\n  tristate\n  default m\n"
            "config CRYPTO\n  tristate\n  default n\n"
            "config TLS\n  tristate\n  depends on NET\n  select CRYPTO\n"
            "config HW_AES\n  bool\n  depends on CRYPTO = y\n"
        )
        kcfg_req = json.dumps({"set": {"TLS": "y"}, "note": "NET=m caps TLS to m via depends on; select raises CRYPTO to m, so CRYPTO=y is false -> HW_AES=n"})
        kcfg_expected = {"NET": "m", "TLS": "m", "CRYPTO": "m", "HW_AES": "n"}
        tid = "s18-w18c-hw02-kconfig-esp"
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="train", track=PILLAR_C_TRACK, subtrack="kconfig_tristate_select_bridge",
            operator="kconfig_wire_bridge", language="kconfig",
            prompt=(
                f"Evaluate the Kconfig tristate dependency & `select` rules in `solver.kconfig` grounded in real OSS `espressif/kconfig-frontends` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `solver.kconfig` via `code.load`, read `board/Kconfig` and `board/defconfig.json` "
                "via `fs.readText`, resolve tristate values (`n < m < y`, `depends on` upper-bounds symbol, `select` lower-bounds target), "
                "write `board/resolved.json` via `fs.writeText`, and return it. `context.handover` is enabled."
            ),
            files={
                "solver.kconfig": (
                    "# Kconfig Tristate Solver (n=0 < m=1 < y=2)\n"
                    "# 1. Read board/Kconfig and board/defconfig.json via fs.readText.\n"
                    "# 2. Compute NET, TLS (requested y, capped by depends on NET=m -> m), CRYPTO (raised by select from TLS=m -> m), HW_AES (depends on CRYPTO=y -> n).\n"
                    "# 3. Write board/resolved.json ({NET:'m', TLS:'m', CRYPTO:'m', HW_AES:'n'}) and return it.\n"
                ),
                up_key: up_snip,
            },
            entry="solver.kconfig",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"board/Kconfig": kcfg_in, "board/defconfig.json": kcfg_req}},
            visible_world={"files": ["board/Kconfig", "board/defconfig.json"]},
            calls=[
                ("fs.readText", {"path": "board/Kconfig"}),
                ("fs.readText", {"path": "board/defconfig.json"}),
                ("fs.writeText", {"path": "board/resolved.json", "content": json.dumps(kcfg_expected, separators=(",", ":"))}),
            ],
            expected_return=kcfg_expected,
            neg_return={"NET": "y", "TLS": "y", "CRYPTO": "y", "HW_AES": "y"},
            prov=prov,
            handover_after_idx=1,
        )
        mark_repo_used("espressif/kconfig-frontends", used_repos)
        bridge_train.append(row)
        teacher_rows.append(_bridge_teacher_row(row, "Load `solver.kconfig`, read Kconfig + defconfig, apply tristate `depends on` upper-bound (`TLS=min(y,m)=m`) and `select` lower-bound (`CRYPTO=m`, `HW_AES=n`), and write `board/resolved.json`."))
        logs.append(st)
        print(f"  [18C-3 KCFG01/01] train {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 18C-3 Protobuf wire-format (train)
    with sparse_clone_wave18_repo(
        "bufbuild/protocompile", "Apache-2.0", exts=(".go",), preferred_prefixes=("",),
        min_files=1, max_files=3, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_snip = first_upstream_snippet(collected, 450)
        # Wire frame hex:
        #   field 1 (varint, tag=(1<<3)|0=0x08): 150 -> 0x96 0x01
        #   field 2 (sint32 zigzag varint, tag=(2<<3)|0=0x10): -5 -> zigzag=9 -> 0x09
        #   field 3 (length-delimited string, tag=(3<<3)|2=0x1a): len=3 "ok!" -> 0x03 0x6f 0x6b 0x21
        wire_hex = "08960110091a036f6b21"
        pb_expected = {"id": 150, "delta": -5, "tag": "ok!", "bytes": 10}
        tid = "s18-w18c-hw03-proto-comp"
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="train", track=PILLAR_C_TRACK, subtrack="protobuf_varint_zigzag_wire_bridge",
            operator="protobuf_wire_bridge", language="protobuf",
            prompt=(
                f"Decode the Protobuf binary wire frame in `wire.proto` grounded in real OSS `bufbuild/protocompile` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `wire.proto` via `code.load`, read `frame/packet.hex` "
                "via `fs.readText`, decode field 1 (`uint32` varint), field 2 (`sint32` ZigZag varint), and field 3 (`string` length-delimited), "
                "write `frame/decoded.json` via `fs.writeText`, and return it. `context.handover` is enabled."
            ),
            files={
                "wire.proto": (
                    "syntax = \"proto3\";\n"
                    "message TelemetryPacket {\n"
                    "  uint32 id = 1;     // wire_type=0 base-128 varint\n"
                    "  sint32 delta = 2;  // wire_type=0 ZigZag varint: (n >> 1) ^ -(n & 1)\n"
                    "  string tag = 3;    // wire_type=2 length-delimited UTF-8\n"
                    "}\n"
                    "// Read frame/packet.hex, decode fields + byte count, write frame/decoded.json and return it.\n"
                ),
                up_key: up_snip,
            },
            entry="wire.proto",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"frame/packet.hex": wire_hex}},
            visible_world={"files": ["frame/packet.hex"]},
            calls=[
                ("fs.readText", {"path": "frame/packet.hex"}),
                ("fs.writeText", {"path": "frame/decoded.json", "content": json.dumps(pb_expected, separators=(",", ":"))}),
            ],
            expected_return=pb_expected,
            neg_return={"id": 0, "delta": 9, "tag": "", "bytes": 0},
            prov=prov,
            handover_after_idx=0,
        )
        mark_repo_used("bufbuild/protocompile", used_repos)
        bridge_train.append(row)
        teacher_rows.append(_bridge_teacher_row(row, "Load `wire.proto`, read hex `08960110091a036f6b21` (10 bytes): f1 varint `96 01`->150, f2 zigzag `09`->-5, f3 len 3 `'ok!'`, and write `frame/decoded.json`."))
        logs.append(st)
        print(f"  [18C-3 PRTO01/01] train {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # --- 18C-4 Part A: 2 Multi-File `17C_bridge` `lm.pseudo/free` Codebase Execution Tasks (2 train -> bridge) ---
    pseudo_bridge_specs = [
        {
            "id": "s18-w18c-p01-17c-aiofiles", "slug": "Tinche/aiofiles", "lic": "Apache-2.0",
            "exts": (".py",), "prefs": ("src/aiofiles/",),
            "subtrack": "17c_bridge_aiofiles_fs_http",
            "spec_pseudo": (
                "MODULE: AsyncArtifactSync\n"
                "CONTRACT:\n"
                "  - Reads manifest `jobs/sync.json` via fs.readText containing `{url, out_path}`.\n"
                "  - Fetches remote JSON payload via http.request GET `{url}`.\n"
                "  - Writes `{synced: true, items: len(resp.items), sum_val: sum(resp.items)}` to `out_path` via fs.writeText and returns it.\n"
                "PROCEDURE run_sync():\n"
                "  1. cfg = JSON.parse(fs.readText('jobs/sync.json'))\n"
                "  2. resp = http.request({method: 'GET', url: cfg.url})\n"
                "  3. summary = {synced: true, items: len(body.items), sum_val: sum(body.items)}\n"
                "  4. fs.writeText({path: cfg.out_path, content: JSON.stringify(summary)})\n"
                "  5. RETURN summary\n"
                "EDGE_CASES:\n"
                "  - Preserve exact numeric sum and boolean `synced: true`.\n"
            ),
            "initial_world": {
                "fs": {"jobs/sync.json": '{"url":"https://sync.local/batch","out_path":"out/synced.json"}'},
                "responses": [
                    {"request": {"method": "GET", "url": "https://sync.local/batch"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": '{"items":[12,18,30]}'}},
                ],
            },
            "visible_world": {"files": ["jobs/sync.json"]},
            "declared": ["code.load", "context.handover", "fs.readText", "fs.writeText", "http.request"],
            "calls": [
                ("fs.readText", {"path": "jobs/sync.json"}),
                ("http.request", {"method": "GET", "url": "https://sync.local/batch"}),
                ("fs.writeText", {"path": "out/synced.json", "content": '{"synced":true,"items":3,"sum_val":60}'}),
            ],
            "expected_return": {"synced": True, "items": 3, "sum_val": 60},
        },
        {
            "id": "s18-w18c-p02-17c-aioredis", "slug": "aio-libs/aioredis-py", "lic": "MIT",
            "exts": (".py",), "prefs": ("aioredis/",),
            "subtrack": "17c_bridge_aioredis_sqlite_fs",
            "spec_pseudo": (
                "MODULE: CacheWriteThroughStore\n"
                "CONTRACT:\n"
                "  - Reads batch commands from `cache/ops.json` via fs.readText.\n"
                "  - Persists SET entries into SQLite table `kv(k TEXT PRIMARY KEY, v INTEGER)` via db.exec and reads back ordered entries via db.query.\n"
                "  - Writes snapshot JSON `{keys: [...], total: sum(v)}` to `cache/snapshot.json` via fs.writeText and returns it.\n"
                "PROCEDURE run_cache():\n"
                "  1. ops = JSON.parse(fs.readText('cache/ops.json'))\n"
                "  2. db.exec({sql: \"INSERT INTO kv(k, v) VALUES ('alpha', 15), ('beta', 25)\"})\n"
                "  3. rows = db.query({sql: 'SELECT k, v FROM kv ORDER BY k'})\n"
                "  4. snap = {keys: ['alpha', 'beta'], total: 40}\n"
                "  5. fs.writeText({path: 'cache/snapshot.json', content: JSON.stringify(snap)})\n"
                "  6. RETURN snap\n"
                "EDGE_CASES:\n"
                "  - Return keys in lexicographical order.\n"
            ),
            "initial_world": {
                "fs": {"cache/ops.json": '{"sets":[["alpha",15],["beta",25]]}'},
                "db": {"seed_sql": "CREATE TABLE kv (k TEXT PRIMARY KEY, v INTEGER);"},
            },
            "visible_world": {"files": ["cache/ops.json"], "dbTables": ["kv"]},
            "declared": ["code.load", "context.handover", "db.exec", "db.query", "fs.readText", "fs.writeText"],
            "calls": [
                ("fs.readText", {"path": "cache/ops.json"}),
                ("db.exec", {"sql": "INSERT INTO kv(k, v) VALUES ('alpha', 15), ('beta', 25)"}),
                ("db.query", {"sql": "SELECT k, v FROM kv ORDER BY k"}),
                ("fs.writeText", {"path": "cache/snapshot.json", "content": '{"keys":["alpha","beta"],"total":40}'}),
            ],
            "expected_return": {"keys": ["alpha", "beta"], "total": 40},
        },
    ]
    for p_idx, ps in enumerate(pseudo_bridge_specs, 1):
        slug, tid = ps["slug"], ps["id"]
        with sparse_clone_wave18_repo(
            slug, ps["lic"], exts=ps["exts"], preferred_prefixes=ps["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            prompt = (
                f"Execute the stateful `lm.pseudo/free` codebase specification in `spec.pseudo` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `spec.pseudo` via `code.load`, "
                "execute every stateful FS/SQLite/HTTP effect faithfully, and return the final JSON result. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split="train", track=PILLAR_C_TRACK, subtrack=ps["subtrack"],
                operator="pseudo_codebase_exec_bridge", language="lm.pseudo/free",
                prompt=prompt,
                files={"spec.pseudo": ps["spec_pseudo"], up_key: up_snip},
                entry="spec.pseudo",
                declared_tools=ps["declared"],
                initial_world=ps["initial_world"],
                visible_world=ps["visible_world"],
                calls=ps["calls"],
                expected_return=ps["expected_return"],
                neg_return={"__wrong_pseudo__": True},
                prov=prov,
                handover_after_idx=1,
            )
            mark_repo_used(slug, used_repos)
            bridge_train.append(row)
            teacher_rows.append(_bridge_teacher_row(row, f"Load `spec.pseudo` for `{slug}`, execute the stateful `lm.pseudo/free` host effects cleanly, and emit final return JSON."))
            logs.append(st)
            print(f"  [18C-4 17C {p_idx:02d}/02] train {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- 18C-4 Part B: 2 Concise `codebase_to_free_pseudo` Tasks (1 train / 1 dev -> vloop FreePseudoSpecEnv) ---
    for fp_idx, sp in enumerate(FREE_PSEUDO_18C4_SPECS, 1):
        slug, tid = sp["slug"], sp["id"]
        if is_repo_used(slug, used_repos):
            raise RuntimeError(f"18C-4 repo overlap BEFORE clone: {slug}")
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix=f"w18c_fp_{slug_id(slug)[:14]}_", dir=str(WORK_ROOT)))
        try:
            rdir = td / "repo"
            subprocess.run(
                ["git", "clone", "--depth", "1", "--no-tags", "--single-branch", f"https://github.com/{slug}.git", str(rdir)],
                check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=90,
            )
            record_temp_disk(td)
            commit = subprocess.check_output(["git", "-C", str(rdir), "rev-parse", "HEAD"], text=True, stdin=subprocess.DEVNULL).strip()
            lic = detect_license_simple(rdir, sp["lic"])
            ws_raw = select_upstream_files(
                rdir, source_exts=sp["exts"], min_files=3, max_files=18,
                max_file_bytes=25_000, max_total_bytes=120_000,
            )
            collected = {f"upstream/{k}": v for k, v in ws_raw.items()}
            prov = {
                "repo": f"https://github.com/{slug}",
                "repo_url": f"https://github.com/{slug}",
                "slug": slug,
                "commit_sha": commit,
                "revision": commit,
                "license": lic,
                "upstream_source_files": len(ws_raw),
                "packed_files": sorted(ws_raw.keys()),
                "temp_clone_mib": round(record_temp_disk(td), 2),
            }
        finally:
            shutil.rmtree(td, ignore_errors=True)

        src_txt_map = {k: v.decode("utf-8", errors="replace") for k, v in collected.items()}
        src_fp = compute_source_fingerprints(src_txt_map)
        audit = audit_free_pseudo_artifact(
            sp["spec_pseudo"], src_fp, max_compression_ratio=0.85, max_line_copy_ratio=0.25, max_shingle_copy_ratio=0.30,
        )
        if not audit["passed"]:
            raise RuntimeError(f"{tid}: reference spec.pseudo failed audit: {audit}")
        driver_py = build_free_pseudo_verifier_driver(
            src_fp, max_compression_ratio=0.85, max_line_copy_ratio=0.25, max_shingle_copy_ratio=0.30,
        )
        starter_files = {"verifier_driver.py": driver_py, "roundtrip.py": "def run_case(x):\n    return {}\n"}
        gold_files = {"spec.pseudo": sp["spec_pseudo"].strip() + "\n", "roundtrip.py": sp["roundtrip_py"], "verifier_driver.py": driver_py}
        contract = contract_py("verifier_driver.py")
        pub_cases = [observe_cli_case_live(gold_files, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["public_payloads"]]
        priv_cases = [observe_cli_case_live(gold_files, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["private_payloads"]]

        tar_rel, tar_sha, _ = write_artifact_tar_gz(collected, out_dir, f"{tid}_src")
        st_rel, _, _ = write_artifact_tar_gz({k: v.encode("utf-8") for k, v in starter_files.items()}, out_dir, f"{tid}_starter")
        prompt = (
            f"Distill the multi-file real OSS repository `{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`) "
            "from `src://` into concise `lm.pseudo/free` executable pseudocode (`dst://spec.pseudo`) "
            "with sections `MODULE`, `CONTRACT`, `PROCEDURE run_case(req)`, and `EDGE_CASES` (NO raw code fences, NO verbatim copying), "
            "plus matching round-trip module `dst://roundtrip.py` implementing `run_case(req)`. "
            "Do NOT modify the locked `dst://verifier_driver.py`. Verify with `repo.run_test`."
        )
        row = {
            "id": tid,
            "task_id": tid,
            "schema": "lm-exe-large-repo/v1",
            "split": sp["split"],
            "track": PILLAR_C_TRACK,
            "subtrack": sp["subtrack"],
            "operator": "codebase_to_free_pseudo",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "env_type": "FreePseudoSpecEnv",
            "lineage": LINEAGE,
            "language": sp["lang"],
            "source_language": sp["lang"],
            "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"],
            "oss_commit": prov["commit_sha"],
            "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"],
            "license": prov["license"],
            "file_paths": list(prov["packed_files"]),
            "workspace_tar_sha256": tar_sha,
            "prompt": prompt,
            "messages": [{"role": "user", "content": prompt}],
            "metadata": {**prov, "frontier_s2_mode": "codebase_to_free_pseudo"},
            "verifier": {
                "kind": "repo_transform_cli",
                "frontier_s2_mode": "codebase_to_free_pseudo",
                "workspace_tar_gz": tar_rel,
                "target_starter_tar_gz": st_rel,
                "target_contract": contract,
                "source_fingerprints": src_fp,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
                "target_edit_files": ["spec.pseudo", "roundtrip.py"],
                "timeout_s": 25.0,
            },
        }
        assert classify_interactive_env(row) == "large_repo_loop"
        write_map = {"dst://spec.pseudo": sp["spec_pseudo"].strip() + "\n", "dst://roundtrip.py": sp["roundtrip_py"]}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=["dst://roundtrip.py"], gold_files=write_map,
            think_inspect=f"Inspect `dst://roundtrip.py` and `src://` for `{slug}`.",
            think_design=f"Write concise `dst://spec.pseudo` with `PROCEDURE run_case(req)` and matching `dst://roundtrip.py`.",
            think_verify="Run `repo.run_test`.",
            summary=f"Completed concise `lm.pseudo/free` lifting for `{slug}`.",
        )
        gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
        nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
        assert gr["passed"] and not nr["passed"], f"{tid}: FreePseudoSpecEnv vloop verification failed"

        mark_repo_used(slug, used_repos)
        if sp["split"] == "train":
            vloop_train.append(row)
            teacher_rows.append(_vloop_teacher_row(
                row,
                read_paths=["dst://roundtrip.py"],
                write_files=write_map,
                think_inspect=f"Read `dst://roundtrip.py` and lift `{slug}` into concise structured pseudocode.",
                think_design=f"Write `dst://spec.pseudo` (MODULE/CONTRACT/PROCEDURE run_case/EDGE_CASES) and `dst://roundtrip.py`.",
                summary=f"Verified concise `lm.pseudo/free` lifting and round-trip tests for `{slug}`.",
                max_chars=6000,
            ))
        else:
            vloop_dev.append(row)
        logs.append({
            "id": tid, "track": PILLAR_C_TRACK, "subtrack": sp["subtrack"], "split": sp["split"],
            "env_type": "FreePseudoSpecEnv", "language": sp["lang"], "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"], "oss_commit": prov["commit_sha"], "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"], "license": prov["license"], "file_paths": list(prov["packed_files"]),
            "gold_passed": True, "neg_rejected": True,
        })
        print(f"  [18C-4 FP  {fp_idx:02d}/02] {sp['split']:5s} {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- 18C-4 Part C: 1 Native HVar Specialization Task (1 train -> vloop TransformRepoEnv) ---
    sp = HVAR_18C4_SPEC
    slug, tid = sp["slug"], sp["id"]
    with sparse_clone_wave18_repo(
        slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        contract = contract_py("main.py")
        pub_cases = [observe_cli_case_live({"main.py": sp["gold_py"]}, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["public_inputs"]]
        priv_cases = [observe_cli_case_live({"main.py": sp["gold_py"]}, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["private_inputs"]]
        src_bundle = {**collected, "hvar_spec.txt": sp["hvar_doc"].encode("utf-8")}
        tar_rel, tar_sha, _ = write_artifact_tar_gz(src_bundle, out_dir, f"{tid}_src")
        st_rel, _, _ = write_artifact_tar_gz({"main.py": sp["starter_py"].encode("utf-8")}, out_dir, f"{tid}_starter")
        prompt = (
            f"Perform native HVar specialization grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['commit_sha'][:10]}`). Read `src://hvar_spec.txt` and `dst://main.py`, "
            "specialize the static RBAC policy directly into residual `dst://main.py`, and verify with `repo.run_test`."
        )
        row = {
            "id": tid,
            "task_id": tid,
            "schema": "lm-exe-large-repo/v1",
            "split": sp["split"],
            "track": PILLAR_C_TRACK,
            "subtrack": sp["subtrack"],
            "operator": "native_hvar_specialization",
            "env_type": "TransformRepoEnv",
            "lineage": LINEAGE,
            "language": "python",
            "source_language": sp["lang"],
            "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"],
            "oss_commit": prov["commit_sha"],
            "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"],
            "license": prov["license"],
            "file_paths": list(prov["packed_files"]),
            "workspace_tar_sha256": tar_sha,
            "prompt": prompt,
            "messages": [{"role": "user", "content": prompt}],
            "metadata": {**prov, "operator": "native_hvar_specialization"},
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": tar_rel,
                "target_starter_tar_gz": st_rel,
                "target_contract": contract,
                "public_cases": pub_cases,
                "private_cases": priv_cases,
                "target_edit_files": ["main.py"],
                "timeout_s": 25.0,
            },
        }
        assert classify_interactive_env(row) == "large_repo_loop"
        write_map = {"dst://main.py": sp["gold_py"]}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=["src://hvar_spec.txt", "dst://main.py"], gold_files=write_map,
            think_inspect=f"Inspect static RBAC HVar spec in `src://hvar_spec.txt` for `{slug}`.",
            think_design="Compile static RBAC grants directly into `dst://main.py`.",
            think_verify="Run `repo.run_test`.",
            summary=f"Specialized static RBAC HVars into `dst://main.py` for `{slug}`.",
        )
        gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
        nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
        assert gr["passed"] and not nr["passed"], f"{tid}: HVar vloop verification failed"

        mark_repo_used(slug, used_repos)
        vloop_train.append(row)
        teacher_rows.append(_vloop_teacher_row(
            row,
            read_paths=["src://hvar_spec.txt", "dst://main.py"],
            write_files=write_map,
            think_inspect=f"Inspect `src://hvar_spec.txt` static RBAC policy for `{slug}`.",
            think_design="Bind static RBAC grants directly into residual `dst://main.py`.",
            summary=f"Verified static RBAC HVar specialization in `dst://main.py` for `{slug}`.",
            max_chars=6000,
        ))
        logs.append({
            "id": tid, "track": PILLAR_C_TRACK, "subtrack": sp["subtrack"], "split": sp["split"],
            "env_type": "TransformRepoEnv", "language": "python", "oss_repo": prov["repo"],
            "repo_url": prov["repo_url"], "oss_commit": prov["commit_sha"], "commit_sha": prov["commit_sha"],
            "oss_license": prov["license"], "license": prov["license"], "file_paths": list(prov["packed_files"]),
            "gold_passed": True, "neg_rejected": True,
        })
        print(f"  [18C-4 HVAR01/01] train {tid:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    assert (len(bridge_train), len(bridge_dev)) == (13, 4), f"18C bridge mismatch: {len(bridge_train)}/{len(bridge_dev)}"
    assert (len(vloop_train), len(vloop_dev)) == (2, 1), f"18C vloop mismatch: {len(vloop_train)}/{len(vloop_dev)}"
    assert len(teacher_rows) == 15, f"18C teacher_ll mismatch: {len(teacher_rows)}"
    return bridge_train, bridge_dev, vloop_train, vloop_dev, teacher_rows, logs
