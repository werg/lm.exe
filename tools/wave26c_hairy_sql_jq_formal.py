#!/usr/bin/env python3
"""Wave 26C: Hairy Real-OSS SQL Analytics/Transactions, Hard `jq` Transforms, & Deep Multi-Lemma Dafny/Lean Proof Repair.

Produces:
  - `runs/wave26c-hairy-sql-jq-formal/train.jsonl` (~96 rows: 36 SQL + 30 jq + 30 formal)
  - `runs/wave26c-hairy-sql-jq-formal/eval.jsonl`  (~36 rows: 14 SQL + 10 jq + 12 formal)
  - `runs/wave26c-hairy-sql-jq-formal/audit.json`

Deterministic native verifier entrypoint:
  `verify_wave26c_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import difflib
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave22c_formal_native as w22c  # noqa: E402
from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402
from wave26c_sql_scenarios import SQL_OSS_ROOT, get_all_sql_repo_packs, load_repo_ddl  # noqa: E402

OUT_DIR = _REPO_ROOT / "runs" / "wave26c-hairy-sql-jq-formal"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

WAVE23_OSS_ROOT = Path("/tmp/wave23_oss_repos")
FORMAL_OSS_ROOT = Path("/tmp/wave26c_oss_repos/formal")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Toolchain resolution & repo metadata helpers
# ---------------------------------------------------------------------------

def resolve_sqlite3_bin() -> str:
    for cand in (
        shutil.which("sqlite3"),
        "/usr/bin/sqlite3",
        str(Path.home() / "Android/Sdk/platform-tools/sqlite3"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("sqlite3 binary not found")


def resolve_jq_bin() -> str:
    found = shutil.which("jq")
    if found:
        return found
    raise RuntimeError("jq binary not found")


def get_git_commit(repo_dir: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if cp.returncode == 0:
            return cp.stdout.strip()
    except Exception:
        pass
    return ""


def load_all_existing_eval_repos() -> set[str]:
    """Scan all existing benchmark/eval JSONLs under `runs/` for strict 0-overlap guarantees."""
    repos: set[str] = set()
    patterns = [
        str(_REPO_ROOT / "runs" / "*bench*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*eval*" / "*.jsonl"),
    ]
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            base = os.path.basename(p).lower()
            if any(tok in base for tok in ("pred", "score", "result", "smoke")):
                continue
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        r = json.loads(s)
                        m = r.get("metadata") or {}
                        for k in ("oss_repo", "repo", "sourceRepo"):
                            v = m.get(k) or r.get(k)
                            if isinstance(v, str) and "/" in v:
                                repos.add(v.strip().lower())
            except Exception:
                continue
    return repos


def extract_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return str(c or "")
    return ""


def extract_json_payload(pred_text: str) -> tuple[bool, Any, str]:
    raw = (pred_text or "").strip()
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [m.strip() for m in reversed(matches)] if matches else []
    if raw:
        candidates.append(raw)
    for cand in candidates:
        try:
            return True, json.loads(cand), ""
        except Exception:
            continue
    return False, None, "Could not parse valid JSON from prediction."


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) or math.isnan(float(b)):
            return False
        return math.isclose(float(a), float(b), rel_tol=float_tol, abs_tol=float_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


# ---------------------------------------------------------------------------
# Track 1: Native `sqlite3` execution & `hard-sql-oss-analytics`
# ---------------------------------------------------------------------------

def split_sql_statements(script: str) -> list[str]:
    """Split a multi-statement SQLite script respecting quotes, comments, and CREATE TRIGGER ... BEGIN ... END;."""
    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(script)
    in_sq = False
    in_dq = False
    in_line_comment = False
    in_block_comment = False
    trigger_mode = False
    begin_depth = 0

    def _cur_upper() -> str:
        return "".join(buf).upper()

    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_sq:
            buf.append(ch)
            if ch == "'":
                if nxt == "'":
                    buf.append(nxt)
                    i += 2
                    continue
                in_sq = False
            i += 1
            continue
        if in_dq:
            buf.append(ch)
            if ch == '"':
                if nxt == '"':
                    buf.append(nxt)
                    i += 2
                    continue
                in_dq = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            buf.append("--")
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            buf.append("/*")
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_sq = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_dq = True
            buf.append(ch)
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (script[j].isalnum() or script[j] == "_"):
                j += 1
            word = script[i:j]
            up = word.upper()
            buf.append(word)
            if not trigger_mode and up == "TRIGGER" and re.search(r"\bCREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TRIGGER$", _cur_upper()):
                trigger_mode = True
            elif trigger_mode:
                if up == "BEGIN":
                    begin_depth += 1
                elif up == "END" and begin_depth > 0:
                    begin_depth -= 1
            i = j
            continue

        if ch == ";":
            buf.append(ch)
            if trigger_mode and begin_depth > 0:
                i += 1
                continue
            stmt = "".join(buf).strip()
            if stmt and stmt != ";":
                stmts.append(stmt)
            buf = []
            trigger_mode = False
            begin_depth = 0
            i += 1
            continue

        buf.append(ch)
        i += 1

    rem = "".join(buf).strip()
    if rem:
        stmts.append(rem)
    return stmts


def _sqlite3_query_table(sqlite3_bin: str, db_path: Path, query_sql: str) -> dict[str, Any]:
    """Execute a single SELECT query via real `sqlite3` CLI and return {'columns': [...], 'rows': [...]}."""
    q = query_sql.strip()
    if not q.endswith(";"):
        q += ";"
    # 1. Exact ordered column headers via `-header -csv`
    cp_hdr = subprocess.run(
        [sqlite3_bin, "-header", "-csv", str(db_path), q],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if cp_hdr.returncode != 0:
        raise RuntimeError(f"sqlite3 header query failed: {cp_hdr.stderr.strip()}")
    rows_csv = list(csv.reader(io.StringIO(cp_hdr.stdout)))
    columns = rows_csv[0] if rows_csv else []

    # 2. Exact typed rows via `-json`
    cp_json = subprocess.run(
        [sqlite3_bin, "-json", str(db_path), q],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if cp_json.returncode != 0:
        raise RuntimeError(f"sqlite3 json query failed: {cp_json.stderr.strip()}")
    txt = cp_json.stdout.strip()
    objs = json.loads(txt) if txt else []
    if not columns and objs:
        columns = list(objs[0].keys())
    rows: list[list[Any]] = []
    for obj in objs:
        row_vals = []
        for col in columns:
            val = obj.get(col)
            row_vals.append(val)
        rows.append(row_vals)
    return {"columns": columns, "rows": rows}


def run_sqlite3_scenario(
    schema_ddl: str,
    seed_sql: str,
    script_sql: str,
    mutated_tables: list[tuple[str, str]],
) -> dict[str, Any]:
    """Execute DDL + seed + multi-statement SQL script in a clean temp DB using real `sqlite3` CLI."""
    sqlite3_bin = resolve_sqlite3_bin()
    stmts = split_sql_statements(script_sql)
    if not stmts:
        raise ValueError("Empty SQL script")
    prefix_stmts = stmts[:-1]
    final_select = stmts[-1]

    with tempfile.TemporaryDirectory(prefix="w26c-sql-") as td:
        db_path = Path(td) / "work.db"
        setup_sql = "\n".join([
            "PRAGMA foreign_keys = ON;",
            schema_ddl.strip(),
            seed_sql.strip(),
            "\n".join(prefix_stmts),
        ])
        cp = subprocess.run(
            [sqlite3_bin, "-bail", str(db_path)],
            input=setup_sql + "\n",
            capture_output=True,
            text=True,
            timeout=25,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"sqlite3 setup/script failed (rc={cp.returncode}): {cp.stderr.strip()}")

        res = _sqlite3_query_table(sqlite3_bin, db_path, final_select)
        mut_dump: dict[str, Any] = {}
        for tbl_name, order_clause in mutated_tables:
            # Query table metadata to avoid raw binary BLOBs causing JSON issues; hex-encode BLOB columns if any
            info = _sqlite3_query_table(sqlite3_bin, db_path, f'PRAGMA table_info("{tbl_name}");')
            col_exprs = []
            for r in info["rows"]:
                cname = str(r[1])
                col_exprs.append(f'CASE WHEN typeof("{cname}")=\'blob\' THEN hex("{cname}") ELSE "{cname}" END AS "{cname}"')
            select_list = ", ".join(col_exprs) if col_exprs else "*"
            q_tbl = f'SELECT {select_list} FROM "{tbl_name}" ORDER BY {order_clause};'
            mut_dump[tbl_name] = _sqlite3_query_table(sqlite3_bin, db_path, q_tbl)

        return {
            "columns": res["columns"],
            "rows": res["rows"],
            "mutatedTables": mut_dump,
        }


def build_sql_track() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    packs = get_all_sql_repo_packs()

    for pack in packs:
        split = pack["split"]
        repo = pack["repo"]
        slug = pack["slug"]
        rdir = SQL_OSS_ROOT / slug if (SQL_OSS_ROOT / slug).is_dir() else SQL_OSS_ROOT / repo.replace("/", "__")
        commit = get_git_commit(rdir)
        lic = detect_license(rdir)
        ddl = load_repo_ddl(repo, pack["files"], pack["tables"], pack.get("extra_ddl", ""))
        seed_sql = pack["seed_sql"].strip()

        for sc in pack["scenarios"]:
            script_sql = (sc.get("override_sql") or sc["sql"]).strip()
            mutated = list(sc.get("mutated_tables") or [])
            result = run_sqlite3_scenario(ddl, seed_sql, script_sql, mutated)
            if not result["columns"]:
                raise RuntimeError(f"Empty columns for {repo}/{sc['suffix']}")

            task_id = f"w26c-sql-{split}-{slug}-{sc['suffix']}"
            family = f"w26c-sql-{slug}"
            mut_names = [t for t, _ in mutated]
            mut_spec_text = (
                f"Also report `mutatedTables` with exact post-commit rows for tables {mut_names} "
                f"(ordered as: {', '.join(f'{t} ORDER BY {o}' for t, o in mutated)})."
                if mutated
                else "No tables are mutated; set `\"mutatedTables\": {}`."
            )

            sys_prompt = (
                "You are an exact SQLite 3 execution engine. Execute the provided real-OSS DDL schema, "
                "initial table seed rows, and multi-statement SQL script (including PRAGMA foreign_keys = ON, "
                "recursive CTEs, window functions, triggers, views, transactions, savepoints, and SQLite "
                "three-valued NULL semantics). Return ONLY a single ```json fenced block containing "
                '{"columns": [...], "rows": [...], "mutatedTables": {...}}.'
            )
            user_prompt = (
                f"Execute this SQLite script on the real-OSS `{repo}` schema.\n\n"
                f"Task: {sc['description']}\n"
                f"{mut_spec_text}\n\n"
                f"### Schema (DDL)\n```sql\n{ddl}\n```\n\n"
                f"### Initial Table Rows\n```sql\n{seed_sql}\n```\n\n"
                f"### SQL Script to Execute\n```sql\n{script_sql}\n```\n\n"
                'Output the exact final JSON object `{"columns": [...], "rows": [...], "mutatedTables": {...}}` '
                "inside a ```json code block."
            )

            thinking_lines = [
                f"Schema source: {repo} ({', '.join(pack['files'])}).",
                f"Features active: {', '.join(sc['features'])}.",
                "Step 1: Enable PRAGMA foreign_keys = ON, load DDL tables and seed rows.",
                f"Step 2: Execute script statements sequentially ({len(split_sql_statements(script_sql))} statement(s)).",
            ]
            if mutated:
                mut_summary = ", ".join(f"{t}={len(result['mutatedTables'][t]['rows'])} rows" for t in mut_names)
                thinking_lines.append(
                    f"Step 3: Capture post-transaction mutated table states (including FK cascades and trigger inserts): {mut_summary}."
                )
            thinking_lines.append(
                f"Step 4: Final SELECT yields {len(result['rows'])} row(s) across columns {result['columns']}."
            )

            gold_text = f"```json\n{json_compact(result)}\n```"
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "\n".join(thinking_lines)},
                        {"type": "text", "text": gold_text},
                    ],
                },
            ]

            task_obj = {
                "id": task_id,
                "language": "sql",
                "schemaDdl": ddl,
                "seedSql": seed_sql,
                "scriptSql": script_sql,
                "mutatedTablesSpec": [{"table": t, "orderBy": o} for t, o in mutated],
                "expectedResult": result,
            }
            row = {
                "schema": "wave26c-hairy-sql-jq-formal/v1",
                "id": task_id,
                "family": family,
                "language": "sql",
                "split": split,
                "wave": "wave26c-hairy-sql-jq-formal",
                "track": "hard-sql-oss-analytics",
                "pairId": task_id,
                "split_component": f"{family}::{sc['suffix']}",
                "sourceHash": sha256_text(ddl + "\n" + script_sql),
                "taskHash": sha256_text(json_compact(task_obj)),
                "verifier": {"kind": "wave26c_sql_exec"},
                "task": task_obj,
                "messages": messages,
                "metadata": {
                    "language": "sql",
                    "track": "hard-sql-oss-analytics",
                    "split": split,
                    "wave": "wave26c-hairy-sql-jq-formal",
                    "oss_repo": repo,
                    "oss_url": f"https://github.com/{repo}",
                    "oss_ref": "HEAD",
                    "oss_commit": commit,
                    "oss_license": lic,
                    "oss_files": pack["files"],
                    "sqlFeatures": sc["features"],
                    "tableCount": len(pack["tables"]),
                    "mutatedTableCount": len(mutated),
                    "resultRowCount": len(result["rows"]),
                    "nativeVerified": True,
                },
            }
            if split == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track 2: Native `jq` execution & `hard-jq-oss-transforms` (30 train / 10 eval)
# ---------------------------------------------------------------------------

def run_jq_program(jq_filter: str, input_json: Any, *, timeout_s: float = 15.0) -> Any:
    jq_bin = resolve_jq_bin()
    payload = json.dumps(input_json, ensure_ascii=False)
    cp = subprocess.run(
        [jq_bin, "-c", jq_filter],
        input=payload,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"jq execution failed (rc={cp.returncode}): {cp.stderr.strip()}")
    out_lines = [ln for ln in cp.stdout.splitlines() if ln.strip()]
    if len(out_lines) != 1:
        raise RuntimeError(f"Expected single JSON output from jq, got {len(out_lines)} lines")
    return json.loads(out_lines[0])


# 10 genuinely hairy 25–48 line jq program templates (multi-def, walk, reduce, foreach, INDEX, // null/false traps, paths/getpath/setpath)
JQ_PROGRAM_FAMILIES: list[dict[str, Any]] = [
    {
        "name": "walk-normalize-and-null-false-trap",
        "features": ["def-helpers", "walk", "null-false-trap", "reduce", "paths-scalars"],
        "filter": r'''def classify_leaf:
  if . == null then "is_null"
  elif . == false then "is_false"
  elif . == true then "is_true"
  elif type == "number" then (if . == 0 then "zero" else "nonzero" end)
  elif type == "string" then (if length == 0 then "empty_str" else "nonempty_str" end)
  else type end;

def alt_vs_null_trap:
  {
    via_alt: (. // "FALLBACK"),
    via_null_check: (if . == null then "FALLBACK" else . end)
  };

def normalize_tree:
  walk(
    if type == "object" then
      with_entries(
        select(.value != null and .value != "")
        | .key |= ascii_downcase
      )
    elif type == "array" then
      map(if type == "string" then (gsub("^\\s+|\\s+$"; "")) else . end)
      | map(select(. != ""))
    else .
    end
  );

. as $orig
| ($orig | [paths(scalars) as $p | {path: ($p | map(tostring) | join(".")), kind: ($orig | getpath($p) | classify_leaf), val: ($orig | getpath($p))}]) as $leaves
| ($leaves | reduce .[] as $item ({}; .[$item.kind] = ((.[$item.kind] // 0) + 1))) as $hist
| ($leaves | map(select(.kind == "is_false" or .kind == "is_null")) | map({path, trap: (.val | alt_vs_null_trap)})) as $traps
| {
    top_key_count: ($orig | keys | length),
    leaf_histogram: $hist,
    false_null_trap_samples: ($traps | sort_by(.path) | .[:6]),
    normalized_top_keys: ($orig | normalize_tree | keys | sort | .[:12]),
    deepest_path_len: (($leaves | map(.path | split(".") | length) | max) // 0)
  }''',
    },
    {
        "name": "pkg-dependency-graph-and-semver-fold",
        "features": ["def-helpers", "reduce", "foreach", "group_by", "regex-capture"],
        "filter": r'''def parse_semver_spec:
  if type != "string" then {raw: tostring, prefix: "none", major: -1, pinned: false}
  else
    (capture("^(?<prefix>[\\^~>=<]*)(?<major>[0-9]+)")? // {prefix: "other", major: "-1"}) as $m
    | {
        raw: .,
        prefix: (if ($m.prefix // "") == "" then "exact" else $m.prefix end),
        major: (($m.major | tonumber?) // -1),
        pinned: (($m.prefix // "") == "")
      }
  end;

def dep_entries($section):
  (.[$section] // {})
  | to_entries
  | map({
      section: $section,
      pkg: .key,
      scoped: (.key | startswith("@")),
      spec: (.value | parse_semver_spec)
    });

(dep_entries("dependencies") + dep_entries("devDependencies") + dep_entries("peerDependencies") + dep_entries("optionalDependencies")) as $all_deps
| ($all_deps | sort_by(.pkg, .section)) as $sorted
| [foreach $sorted[] as $d ({idx: 0, pinned_so_far: 0};
    {
      idx: (.idx + 1),
      pinned_so_far: (.pinned_so_far + (if $d.spec.pinned then 1 else 0 end)),
      pkg: $d.pkg,
      section: $d.section,
      major: $d.spec.major
    };
    .)] as $running
| {
    package_name: (.name // "unnamed"),
    has_private_flag: (if has("private") then .private else "absent" end),
    private_alt_trap: (.private // "ALT_TRIGGERED"),
    total_deps: ($sorted | length),
    by_prefix: (
      $sorted
      | group_by(.spec.prefix)
      | map({key: .[0].spec.prefix, value: {count: length, scoped: (map(select(.scoped)) | length)}})
      | from_entries
    ),
    running_tail: ($running[-4:] // []),
    script_names: ((.scripts // {}) | keys | sort)
  }''',
    },
    {
        "name": "index-cross-join-and-script-audit",
        "features": ["def-helpers", "INDEX", "group_by", "reduce", "regex-test"],
        "filter": r'''def tokenize_cmd:
  if type != "string" then []
  else
    split("&&")
    | map(split(";")[])
    | map(gsub("^\\s+|\\s+$"; ""))
    | map(select(length > 0))
    | map(split(" ")[0])
  end;

def extract_all_deps:
  ((.dependencies // {}) + (.devDependencies // {}) + (.peerDependencies // {}))
  | to_entries
  | map({name: .key, ver: .value, is_scoped: (.key | test("^@[^/]+/"))});

(.scripts // {}) as $scripts
| (extract_all_deps | INDEX(.name)) as $dep_idx
| ($scripts
   | to_entries
   | sort_by(.key)
   | map({
       script: .key,
       bins: (.value | tokenize_cmd),
       uses_env: (.value | test("=")),
       chained: (.value | test("&&|;"))
     })) as $script_rows
| ($script_rows
   | map(. as $r | ($r.bins | map({script: $r.script, bin: ., known_dep: ($dep_idx[.] != null)})))
   | add // []) as $joined
| {
    name: (.name // "unknown"),
    version: (.version // "0.0.0"),
    script_count: ($script_rows | length),
    chained_scripts: ($script_rows | map(select(.chained) | .script)),
    bin_usage: (
      $joined
      | group_by(.bin)
      | map({
          bin: .[0].bin,
          count: length,
          matched_dep: (any(.[]; .known_dep)),
          scripts: (map(.script) | unique | sort)
        })
      | sort_by(-.count, .bin)
      | .[:8]
    ),
    dep_scope_summary: (
      extract_all_deps
      | reduce .[] as $d ({scoped: 0, unscoped: 0};
          if $d.is_scoped then .scoped += 1 else .unscoped += 1 end)
    )
  }''',
    },
    {
        "name": "dynamic-setpath-patch-and-diff",
        "features": ["def-helpers", "paths-scalars", "getpath", "setpath", "delpaths", "reduce"],
        "filter": r'''def path_key:
  map(if type == "number" then "[\(.)]" else tostring end) | join(".");

def transform_scalar:
  if type == "string" then
    if test("^https?://") then ("URL:" + (sub("^https?://"; "") | split("/")[0]))
    elif length > 24 then (.[0:21] + "...")
    else . end
  elif type == "boolean" then (if . then "BOOL_T" else "BOOL_F" end)
  elif type == "number" then (. * 2)
  else "NULL_VAL"
  end;

. as $orig
| [$orig | paths(scalars)] as $all_paths
| (reduce $all_paths[] as $p (
    $orig;
    setpath($p; ($orig | getpath($p) | transform_scalar))
  )) as $patched
| [$all_paths[] as $p
   | ($orig | getpath($p)) as $before
   | ($patched | getpath($p)) as $after
   | select($before != $after)
   | {path: ($p | path_key), before: $before, after: $after}
  ] as $diffs
| ($all_paths | map(. as $p | select(($orig | getpath($p)) == null or ($orig | getpath($p)) == false))) as $prune_paths
| ($orig | delpaths($prune_paths)) as $pruned
| {
    total_scalar_paths: ($all_paths | length),
    changed_count: ($diffs | length),
    pruned_false_or_null_count: ($prune_paths | length),
    remaining_scalar_paths_after_prune: ([$pruned | paths(scalars)] | length),
    sample_diffs: ($diffs | sort_by(.path) | .[:8])
  }''',
    },
    {
        "name": "recursive-schema-type-and-depth-analyzer",
        "features": ["def-helpers", "recursive-def", "reduce", "group_by", "null-false-trap"],
        "filter": r'''def node_records($path; $depth):
  if type == "object" then
    [{path: ($path | join(".")), kind: "object", depth: $depth, size: length}]
    + ([to_entries | sort_by(.key)[] | . as $e | $e.value | node_records($path + [$e.key]; $depth + 1)] | add // [])
  elif type == "array" then
    [{path: ($path | join(".")), kind: "array", depth: $depth, size: length}]
    + ([to_entries[] | . as $e | $e.value | node_records($path + ["[\($e.key)]"]; $depth + 1)] | add // [])
  else
    [{path: ($path | join(".")), kind: type, depth: $depth, size: (if type == "string" then length else 1 end)}]
  end;

def depth_histogram:
  reduce .[] as $n ({};
    ($n.depth | tostring) as $dk
    | .[$dk] = ((.[$dk] // {nodes: 0, max_size: 0})
        | .nodes += 1
        | .max_size = (if $n.size > .max_size then $n.size else .max_size end))
  );

node_records(["$"]; 0) as $nodes
| {
    total_nodes: ($nodes | length),
    max_depth: ($nodes | map(.depth) | max),
    by_kind: (
      $nodes
      | group_by(.kind)
      | map({key: .[0].kind, value: length})
      | from_entries
    ),
    by_depth: ($nodes | depth_histogram),
    largest_containers: (
      $nodes
      | map(select(.kind == "object" or .kind == "array"))
      | sort_by(-.size, .path)
      | .[:6]
      | map({path, kind, size})
    )
  }''',
    },
    {
        "name": "foreach-budget-accumulator-and-key-matrix",
        "features": ["def-helpers", "foreach", "reduce", "INDEX", "unicode-lengths"],
        "filter": r'''def leaf_weight:
  if type == "string" then (utf8bytelength)
  elif type == "number" then 8
  elif type == "boolean" then 1
  elif type == "null" then 0
  else 2 end;

def top_metrics:
  to_entries
  | sort_by(.key)
  | map({
      k: .key,
      t: (.value | type),
      leaves: ([.value | .. | scalars] | length),
      weight: ([.value | .. | scalars | leaf_weight] | add // 0)
    });

top_metrics as $rows
| [foreach $rows[] as $r (
    {cum_weight: 0, cum_leaves: 0, rank: 0};
    {
      rank: (.rank + 1),
      k: $r.k,
      t: $r.t,
      weight: $r.weight,
      cum_weight: (.cum_weight + $r.weight),
      cum_leaves: (.cum_leaves + $r.leaves)
    };
    .
  )] as $acc
| ($rows | INDEX(.k)) as $by_k
| {
    key_count: ($rows | length),
    total_weight: (($acc[-1].cum_weight) // 0),
    total_leaves: (($acc[-1].cum_leaves) // 0),
    heaviest_keys: ($rows | sort_by(-.weight, .k) | .[:5] | map({k, t, weight})),
    running_checkpoints: (
      $acc
      | map(select(.rank == 1 or .rank == ($acc | length) or (.rank % 3 == 0)))
      | map({rank, k, cum_weight, cum_leaves})
    ),
    has_scripts_or_compiler: (($by_k["scripts"] != null) or ($by_k["compilerOptions"] != null) or ($by_k["properties"] != null))
  }''',
    },
    {
        "name": "multi-stage-string-and-array-canonicalizer",
        "features": ["def-helpers", "walk", "group_by", "reduce", "regex-sub"],
        "filter": r'''def clean_str:
  gsub("\\s+"; " ") | sub("^ "; "") | sub(" $"; "");

def collect_strings:
  [.. | strings | clean_str | select(length > 0)];

def bucket_string:
  if test("^https?://") then "url"
  elif test("^[~^>=<]?[0-9]+\\.[0-9]+") then "semver"
  elif test("^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$") then "email"
  elif test("/") then "path_or_scoped"
  else "plain"
  end;

def canonicalize_arrays:
  walk(
    if type == "array" and (all(.[]; type == "string")) then
      (map(clean_str) | unique | sort)
    else .
    end
  );

collect_strings as $strs
| ($strs | map({s: ., b: bucket_string})) as $tagged
| canonicalize_arrays as $canon
| {
    raw_string_count: ($strs | length),
    unique_string_count: ($strs | unique | length),
    buckets: (
      $tagged
      | group_by(.b)
      | map({key: .[0].b, value: {total: length, unique: (map(.s) | unique | length)}})
      | from_entries
    ),
    string_arrays_summary: (
      [$canon | paths(type == "array" and length > 0 and all(.[]; type == "string")) as $p
       | {path: ($p | map(tostring) | join(".")), count: ($canon | getpath($p) | length), first: ($canon | getpath($p)[0])}]
      | sort_by(.path)
      | .[:8]
    )
  }''',
    },
    {
        "name": "boolean-null-truthiness-and-fallback-matrix",
        "features": ["def-helpers", "null-false-trap", "paths-scalars", "reduce", "select"],
        "filter": r'''def truthiness_profile:
  {
    jq_truthy: (if . then true else false end),
    alt_fallback: (. // "HIT_ALT"),
    strict_null_fallback: (if . == null then "HIT_NULL" else . end),
    type: type
  };

def key_depth_buckets:
  reduce .[] as $e ({};
    ($e.depth | tostring) as $d
    | .[$d] = ((.[$d] // []) + [$e.leaf_key] | unique | sort)
  );

. as $root
| [$root | paths(scalars) as $p
   | {
       path: ($p | map(tostring) | join(".")),
       depth: ($p | length),
       leaf_key: ($p[-1] | tostring),
       val: ($root | getpath($p))
     }
  ] as $entries
| ($entries | map(select(.val == false or .val == null or .val == 0 or .val == ""))) as $edge_vals
| {
    scalar_count: ($entries | length),
    edge_count: ($edge_vals | length),
    divergent_alt_vs_null: (
      $edge_vals
      | map(. + {prof: (.val | truthiness_profile)})
      | map(select(.prof.alt_fallback != .prof.strict_null_fallback))
      | sort_by(.path)
      | map({path, val, alt: .prof.alt_fallback, strict: .prof.strict_null_fallback})
      | .[:8]
    ),
    depth_keys_count: (
      $entries | key_depth_buckets | with_entries(.value |= length)
    )
  }''',
    },
    {
        "name": "cross-section-inverted-index-and-overlap",
        "features": ["def-helpers", "INDEX", "reduce", "group_by", "paths"],
        "filter": r'''def flatten_kv:
  [paths(scalars) as $p
   | {
       top: ($p[0] | tostring),
       subpath: ($p[1:] | map(tostring) | join(".")),
       val_str: (getpath($p) | tostring)
     }
  ];

flatten_kv as $flat
| ($flat
   | reduce .[] as $r ({};
       .[$r.val_str] = ((.[$r.val_str] // []) + [$r.top] | unique | sort)
     )
   | to_entries
   | map(select((.value | length) >= 2))
   | sort_by(-(.value | length), .key)
   | .[:8]
   | map({value: .key, shared_sections: .value})) as $shared_vals
| ($flat
   | group_by(.top)
   | map({
       section: .[0].top,
       scalar_cnt: length,
       distinct_vals: (map(.val_str) | unique | length)
     })
   | sort_by(-.scalar_cnt, .section)) as $sec_stats
| ($sec_stats | INDEX(.section)) as $sec_idx
| {
    section_count: ($sec_stats | length),
    top_sections: ($sec_stats | .[:6]),
    shared_values_across_sections: $shared_vals,
    top_section_ratio: (
      if ($sec_stats | length) == 0 then 0
      else (($sec_stats[0].distinct_vals * 100 / $sec_stats[0].scalar_cnt) | floor)
      end
    ),
    has_name_section: ($sec_idx["name"] != null)
  }''',
    },
    {
        "name": "nested-object-flattening-and-checksum-fold",
        "features": ["def-helpers", "reduce", "foreach", "walk", "paths-scalars"],
        "filter": r'''def djb_step($h; $ch):
  ((($h * 33) + $ch) % 1000003);

def str_hash:
  explode | reduce .[] as $c (5381; djb_step(.; $c));

def canonical_entries:
  [paths(scalars) as $p
   | {
       k: ($p | map(tostring) | join("/")),
       v: (getpath($p) | tostring),
       t: (getpath($p) | type)
     }
  ] | sort_by(.k);

canonical_entries as $ents
| (reduce $ents[] as $e (0; (. + (($e.k + "=" + $e.v) | str_hash)) % 1000003)) as $combined_hash
| [foreach $ents[:8][] as $e (
    {n: 0, acc_len: 0};
    {n: (.n + 1), k: $e.k, t: $e.t, acc_len: (.acc_len + ($e.v | length))};
    .
  )] as $prefix_fold
| {
    entry_count: ($ents | length),
    combined_hash: $combined_hash,
    type_counts: (
      $ents | group_by(.t) | map({key: .[0].t, value: length}) | from_entries
    ),
    prefix_fold: $prefix_fold
  }''',
    },
]

# Held-out unseen eval jq program families (strictly disjoint from JQ_PROGRAM_FAMILIES used in train)
JQ_EVAL_PROGRAM_FAMILIES: list[dict[str, Any]] = [
    {
        "name": "eval-depth-histogram-and-leaf-inversion",
        "features": ["def-helpers", "paths-scalars", "reduce", "group_by", "from_entries"],
        "filter": r'''def path_key($p):
  $p | map(tostring) | join(".");

def depth_bucket($d):
  if $d <= 1 then "d1"
  elif $d == 2 then "d2"
  elif $d == 3 then "d3"
  else "d4_plus"
  end;

[paths(scalars) as $p
 | {
     path: path_key($p),
     depth: ($p | length),
     bucket: depth_bucket($p | length),
     val_type: (getpath($p) | type),
     val_len: (getpath($p) | tostring | length)
   }
] as $leaves
| (reduce $leaves[] as $x ({}; .[$x.bucket] = ((.[$x.bucket] // 0) + 1))) as $depth_hist
| ($leaves | sort_by(-.val_len, .path) | .[:5] | map({path, val_type, val_len})) as $longest
| {
    total_leaves: ($leaves | length),
    max_depth: (($leaves | map(.depth) | max) // 0),
    depth_histogram: $depth_hist,
    longest_scalars: $longest
  }''',
    },
    {
        "name": "eval-walk-key-normalizer-and-type-matrix",
        "features": ["walk", "def-helpers", "regex-test", "reduce", "to_entries"],
        "filter": r'''def norm_key:
  ascii_downcase | gsub("[^a-z0-9]+"; "_");

def shape_sig:
  if type == "object" then ("obj:" + (keys | length | tostring))
  elif type == "array" then ("arr:" + (length | tostring))
  else type
  end;

(walk(
  if type == "object" then
    with_entries(.key |= norm_key)
  else .
  end
)) as $normed
| ($normed | to_entries | sort_by(.key)) as $top
| (reduce $top[] as $e (
    {scalars: 0, containers: 0, snake_keys: []};
    if ($e.value | type) == "object" or ($e.value | type) == "array" then
      .containers += 1
    else
      .scalars += 1
    end
    | if ($e.key | test("_")) then .snake_keys += [$e.key] else . end
  )) as $summary
| {
    top_count: ($top | length),
    summary: $summary,
    top_shapes: ($top[:8] | map({key, sig: (.value | shape_sig)}))
  }''',
    },
    {
        "name": "eval-regex-token-frequency-and-window-scan",
        "features": ["def-helpers", "regex-scan", "foreach", "group_by", "sort_by"],
        "filter": r'''def extract_tokens:
  [.. | strings | ascii_downcase | scan("[a-z][a-z0-9_-]{2,}")];

extract_tokens as $toks
| ($toks
   | group_by(.)
   | map({tok: .[0], cnt: length})
   | sort_by(-.cnt, .tok)) as $freq
| [foreach ($freq[:6])[] as $item (
    {cum: 0, idx: 0};
    {idx: (.idx + 1), tok: $item.tok, cnt: $item.cnt, cum: (.cum + $item.cnt)};
    .
  )] as $cum_top
| {
    total_tokens: ($toks | length),
    unique_tokens: ($freq | length),
    cumulative_top6: $cum_top,
    has_version_token: ($freq | any(.tok == "version"))
  }''',
    },
    {
        "name": "eval-pkg-scripts-and-peer-range-classifier",
        "features": ["def-helpers", "regex-capture", "reduce", "INDEX", "alt-operator"],
        "filter": r'''def classify_spec($v):
  if ($v | type) != "string" then "non_string"
  elif ($v | test("^\\^")) then "caret"
  elif ($v | test("^~")) then "tilde"
  elif ($v | test("^(workspace|file|link|git|http)")) then "protocol"
  elif ($v | test("^[0-9]+\\.[0-9]+\\.[0-9]+")) then "pinned"
  else "other"
  end;

def extract_script_bins:
  ((.scripts // {}) | to_entries | sort_by(.key)
   | map({
       name: .key,
       first_cmd: ((.value | tostring | split(" ") | .[0]) // ""),
       has_chain: (.value | tostring | test("&&|\\|\\||;"))
     }));

(reduce ((.dependencies // {}) + (.devDependencies // {}) | to_entries[]) as $d (
  {};
  classify_spec($d.value) as $cls
  | .[$cls] = ((.[$cls] // 0) + 1)
)) as $range_counts
| extract_script_bins as $scripts
| {
    pkg_name: (.name // "<unnamed>"),
    is_private: (if .private == true then true else false end),
    range_counts: $range_counts,
    script_count: ($scripts | length),
    chained_scripts: ($scripts | map(select(.has_chain) | .name)),
    sample_scripts: ($scripts[:5])
  }''',
    },
    {
        "name": "eval-pkg-key-presence-and-export-path-audit",
        "features": ["def-helpers", "paths", "reduce", "setpath", "delpaths"],
        "filter": r'''def required_fields:
  ["name", "version", "description", "license", "main", "module", "exports", "types"];

def nested_str_paths:
  [paths(strings) as $p
   | {p: ($p | map(tostring) | join("/")), v: getpath($p)}
   | select(.v | test("\\.(js|mjs|cjs|ts|json)$"))
  ] | sort_by(.p);

. as $root
| (reduce required_fields[] as $f (
  {present: [], missing: []};
  if ($root | has($f)) and ($root[$f] != null) then .present += [$f] else .missing += [$f] end
)) as $presence
| nested_str_paths as $asset_refs
| {
    present_fields: $presence.present,
    missing_fields: $presence.missing,
    asset_ref_count: ($asset_refs | length),
    first_asset_refs: ($asset_refs[:6])
  }''',
    },
]


def _pick_repo_json_artifact(repo_dir: Path, seen_hashes: set[str] | None = None) -> tuple[str, Any, str] | None:
    """Pick the richest real JSON file (450B..9.5KB) from a cloned OSS repo with a unique content hash."""
    candidates: list[tuple[int, str, Any, str]] = []
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = [x for x in sorted(dirnames) if x not in (".git", "node_modules", "dist", "build", "coverage")]
        for fn in sorted(filenames):
            if not fn.endswith(".json") or fn == "package-lock.json":
                continue
            fp = Path(dirpath) / fn
            try:
                sz = fp.stat().st_size
                if not (450 <= sz <= 9500):
                    continue
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(obj, dict) or len(obj) < 4:
                continue
            chash = sha256_text(json_compact(obj))
            if seen_hashes is not None and chash in seen_hashes:
                continue
            rel = str(fp.relative_to(repo_dir)).replace("\\", "/")
            priority = 0
            if fn.endswith(".schema.json") or "schema" in fn.lower():
                priority = 4
            elif fn in ("tsconfig.json", "composer.json", ".eslintrc.json", ".oxlintrc.json", "tags.json", "colors.json"):
                priority = 3
            elif fn == "package.json":
                priority = 2
            else:
                priority = 1
            score = priority * 10000 + min(sz, 7000)
            candidates.append((score, rel, obj, chash))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], x[1]))
    _, best_rel, best_obj, best_hash = candidates[0]
    return best_rel, best_obj, best_hash


def build_jq_track(excluded_eval_repos: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 30 train + 10 eval genuinely hairy jq tasks across 40 strictly distinct OSS repos."""
    if not WAVE23_OSS_ROOT.is_dir():
        raise RuntimeError(f"Missing {WAVE23_OSS_ROOT}")

    repo_artifacts: list[tuple[str, Path, str, Any]] = []
    seen_json_hashes: set[str] = set()
    for d in sorted(WAVE23_OSS_ROOT.iterdir()):
        if not d.is_dir():
            continue
        repo = d.name.replace("__", "/")
        if repo.lower() in excluded_eval_repos:
            continue
        picked = _pick_repo_json_artifact(d, seen_json_hashes)
        if picked is None:
            continue
        rel, obj, chash = picked
        seen_json_hashes.add(chash)
        repo_artifacts.append((repo, d, rel, obj))

    if len(repo_artifacts) < 40:
        raise RuntimeError(f"Need >= 40 disjoint OSS JSON repos, found only {len(repo_artifacts)}")

    # Sort deterministically by hash of repo name so train/eval split mixes repo orgs & JSON types cleanly
    repo_artifacts.sort(key=lambda x: hashlib.sha256(f"w26c-jq::{x[0]}".encode()).hexdigest())

    # Prefer diverse non-package.json artifacts mixed with rich package.json artifacts
    non_pkg = [x for x in repo_artifacts if not x[2].endswith("package.json")]
    pkg = [x for x in repo_artifacts if x[2].endswith("package.json")]
    # Take up to 16 non-package.json + 24 package.json = 40 completely distinct repos
    selected_non_pkg = non_pkg[:16]
    selected_pkg = pkg[: 40 - len(selected_non_pkg)]
    eval_pool = selected_non_pkg[:4] + selected_pkg[:6]  # 10 distinct eval repos
    train_pool = selected_non_pkg[4:] + selected_pkg[6:]  # 30 distinct train repos
    assert len(train_pool) == 30 and len(eval_pool) == 10

    def _build_split(pool: list[tuple[str, Path, str, Any]], split: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        fam_pool = JQ_EVAL_PROGRAM_FAMILIES if split == "eval" else JQ_PROGRAM_FAMILIES
        pkg_only_names = {
            "pkg-dependency-graph-and-semver-fold",
            "index-cross-join-and-script-audit",
            "eval-pkg-scripts-and-peer-range-classifier",
            "eval-pkg-key-presence-and-export-path-audit",
        }
        for idx, (repo, rdir, rel, obj) in enumerate(pool):
            # Pick a compatible jq program family (pkg-specific ones only on package.json; general ones on any JSON)
            is_pkg = rel.endswith("package.json") or ("dependencies" in obj or "devDependencies" in obj or "scripts" in obj)
            if is_pkg:
                fam = fam_pool[idx % len(fam_pool)]
            else:
                general_fams = [f for f in fam_pool if f["name"] not in pkg_only_names]
                fam = general_fams[idx % len(general_fams)]

            jq_filter = fam["filter"].strip()
            expected = run_jq_program(jq_filter, obj)
            slug = repo.split("/")[-1].lower().replace("_", "-").replace(".", "-")
            task_id = f"w26c-jq-{split}-{idx+1:02d}-{slug}"
            family = f"w26c-jq-{slug}"
            commit = get_git_commit(rdir)
            lic = detect_license(rdir)

            input_pretty = json.dumps(obj, indent=2, ensure_ascii=False)
            sys_prompt = (
                "You are an exact `jq` 1.8 JSON transformation engine. Carefully evaluate the multi-function "
                "`jq` filter program (including `def` helpers, `walk`, `reduce`, `foreach`, `INDEX`, "
                "`paths(scalars)`/`getpath`/`setpath`/`delpaths`, regex `test`/`capture`/`sub`, and `//` "
                "false-vs-null semantics) on the provided real-OSS JSON document. "
                "Return ONLY the exact resulting JSON value inside a single ```json code block."
            )
            user_prompt = (
                f"Evaluate this `jq` filter program on the real-OSS JSON artifact `{rel}` from `{repo}`.\n\n"
                f"### `jq` Filter Program\n```jq\n{jq_filter}\n```\n\n"
                f"### Input JSON (`{rel}`)\n```json\n{input_pretty}\n```\n\n"
                "Output the exact semantic JSON result inside a ```json code block."
            )

            filter_lines = len([ln for ln in jq_filter.splitlines() if ln.strip()])
            thinking = "\n".join([
                f"Input artifact: {repo} :: {rel} ({len(obj)} top-level keys).",
                f"jq filter family: {fam['name']} ({filter_lines} non-empty lines, features: {', '.join(fam['features'])}).",
                "Carefully trace helper `def` bindings, `//` null-and-false fallback semantics, path/recursive traversals, and deterministic sorting.",
                f"Result is a JSON {type(expected).__name__} with keys {sorted(expected.keys()) if isinstance(expected, dict) else len(expected)}.",
            ])
            gold_text = f"```json\n{json_compact(expected)}\n```"
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": gold_text},
                    ],
                },
            ]
            task_obj = {
                "id": task_id,
                "language": "jq",
                "inputFile": rel,
                "inputJson": obj,
                "jqFilter": jq_filter,
                "expectedJson": expected,
            }
            rows.append({
                "schema": "wave26c-hairy-sql-jq-formal/v1",
                "id": task_id,
                "family": family,
                "language": "jq",
                "split": split,
                "wave": "wave26c-hairy-sql-jq-formal",
                "track": "hard-jq-oss-transforms",
                "pairId": task_id,
                "split_component": f"{family}::{rel}::{fam['name']}",
                "sourceHash": sha256_text(jq_filter + "\n" + json_compact(obj)),
                "taskHash": sha256_text(json_compact(task_obj)),
                "verifier": {"kind": "wave26c_jq_transform"},
                "task": task_obj,
                "messages": messages,
                "metadata": {
                    "language": "jq",
                    "track": "hard-jq-oss-transforms",
                    "split": split,
                    "wave": "wave26c-hairy-sql-jq-formal",
                    "oss_repo": repo,
                    "oss_url": f"https://github.com/{repo}",
                    "oss_ref": "HEAD",
                    "oss_commit": commit,
                    "oss_license": lic,
                    "oss_files": [rel],
                    "jqFamily": fam["name"],
                    "jqFeatures": fam["features"],
                    "jqFilterLines": filter_lines,
                    "nativeVerified": True,
                },
            })
        return rows

    return _build_split(train_pool, "train"), _build_split(eval_pool, "eval")


# ---------------------------------------------------------------------------
# Track 3: Deep Multi-Lemma Dafny 4 & Lean 4 Proof Repair (30 train / 12 eval)
# ---------------------------------------------------------------------------

def compute_diff_stats(broken_src: str, gold_src: str) -> dict[str, int]:
    """Compute non-empty added/removed/changed line stats between broken and gold source."""
    diff = list(difflib.unified_diff(
        broken_src.splitlines(),
        gold_src.splitlines(),
        lineterm="",
        n=0,
    ))
    added = 0
    removed = 0
    for ln in diff:
        if ln.startswith("+++") or ln.startswith("---") or ln.startswith("@@"):
            continue
        if ln.startswith("+") and ln[1:].strip():
            added += 1
        elif ln.startswith("-") and ln[1:].strip():
            removed += 1
    return {
        "addedLines": added,
        "removedLines": removed,
        "changedLines": max(added, removed),
        "totalDiffLines": added + removed,
    }


def _find_matching_brace(src: str, open_idx: int) -> int | None:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    in_lc = False
    in_bc = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_lc:
            if ch == "\n":
                in_lc = False
            i += 1
            continue
        if in_bc:
            if ch == "*" and nxt == "/":
                in_bc = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_lc = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_bc = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def make_deep_dafny_breaks(src: str, decls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate substantial multi-line (>=4 changed lines, targeting 5-24 lines) Dafny proof breaks."""
    candidates: list[dict[str, Any]] = []

    # 1. Strip whole `calc` calculational proof blocks (>=4 non-empty lines)
    for d in decls:
        body = d["body"]
        for m in re.finditer(r"\bcalc\b[^{;]*\{", body):
            ob = m.end() - 1
            cb = _find_matching_brace(body, ob)
            if cb is None:
                continue
            calc_block = body[m.start() : cb + 1]
            ne = [ln for ln in calc_block.splitlines() if ln.strip() and not ln.strip().startswith("//")]
            if 4 <= len(ne) <= 28:
                new_body = body[: m.start()] + "/* TODO: restore calculational proof */" + body[cb + 1 :]
                broken = src.replace(d["full"], d["header"] + new_body, 1)
                if broken != src:
                    candidates.append({
                        "mode": "dafny_strip_calc_block",
                        "desc": f"Removed {len(ne)}-line `calc` calculational proof block inside `{d['kind']} {d['name']}`.",
                        "broken": broken,
                        "decls": [d],
                        "priority": 0,
                    })
                    break

    # 2. Strip ALL loop `invariant` + `decreases` + loop `assert` clauses (>=4 non-empty lines)
    for d in decls:
        body = d["body"]
        lines = body.splitlines(keepends=True)
        removed_idxs: list[int] = []
        for idx, ln in enumerate(lines):
            if re.match(r"^\s*(?:invariant|decreases)\b", ln) or (
                re.search(r"\bwhile\b|\bfor\b", body) and re.match(r"^\s*assert\b", ln)
            ):
                removed_idxs.append(idx)
        if 4 <= len(removed_idxs) <= 24:
            kept = [ln for i, ln in enumerate(lines) if i not in set(removed_idxs)]
            new_body = "".join(kept)
            broken = src.replace(d["full"], d["header"] + new_body, 1)
            if broken != src:
                candidates.append({
                    "mode": "dafny_strip_multi_invariants",
                    "desc": f"Removed {len(removed_idxs)} loop invariant/decreases/assert lines from `{d['kind']} {d['name']}`.",
                    "broken": broken,
                    "decls": [d],
                    "priority": 1,
                })

    # 3. Strip substantial `lemma` body (4..24 non-empty proof lines)
    for d in decls:
        if d["kind"] != "lemma":
            continue
        body = d["body"].strip()
        if not (body.startswith("{") and body.endswith("}")):
            continue
        inner = body[1:-1]
        ne = [ln for ln in inner.splitlines() if ln.strip() and not ln.strip().startswith("//")]
        if 4 <= len(ne) <= 24:
            placeholder = "{\n  // TODO: restore multi-step lemma proof\n}"
            broken = src.replace(d["full"], d["header"] + placeholder, 1)
            if broken != src:
                candidates.append({
                    "mode": "dafny_strip_lemma_body",
                    "desc": f"Removed entire {len(ne)}-line proof body of `lemma {d['name']}`.",
                    "broken": broken,
                    "decls": [d],
                    "priority": 2,
                })

    # 4. Coupled multi-lemma strip: strip TWO lemmas in the same file (combined 5..26 non-empty lines)
    lemma_decls = []
    for d in decls:
        if d["kind"] == "lemma":
            b = d["body"].strip()
            if b.startswith("{") and b.endswith("}"):
                ne = [ln for ln in b[1:-1].splitlines() if ln.strip() and not ln.strip().startswith("//")]
                if 2 <= len(ne) <= 14:
                    lemma_decls.append((d, len(ne)))
    if len(lemma_decls) >= 2:
        for i in range(len(lemma_decls) - 1):
            d1, n1 = lemma_decls[i]
            d2, n2 = lemma_decls[i + 1]
            if 5 <= n1 + n2 <= 26:
                broken = src.replace(d1["full"], d1["header"] + "{\n  // TODO: prove helper lemma\n}", 1)
                broken = broken.replace(d2["full"], d2["header"] + "{\n  // TODO: prove dependent lemma\n}", 1)
                if broken != src:
                    candidates.append({
                        "mode": "dafny_strip_coupled_lemmas",
                        "desc": f"Removed coupled proof bodies ({n1}+{n2}={n1+n2} lines) of `lemma {d1['name']}` and `lemma {d2['name']}`.",
                        "broken": broken,
                        "decls": [d1, d2],
                        "priority": 0,
                    })
                    break

    candidates.sort(key=lambda c: c["priority"])
    return candidates


def make_deep_lean_breaks(src: str, decls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate substantial multi-line (>=4 changed lines, targeting 5-24 lines) Lean 4 proof breaks."""
    candidates: list[dict[str, Any]] = []

    def _nonempty_proof_lines(body: str) -> list[str]:
        return [
            ln for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith("--")
        ]

    # 1. Coupled multi-theorem proof strip: TWO consecutive theorems/lemmas in the same file (combined 5..24 lines)
    rich_decls = []
    for d in decls:
        ne = _nonempty_proof_lines(d["body"])
        if 2 <= len(ne) <= 14:
            rich_decls.append((d, len(ne)))
    if len(rich_decls) >= 2:
        for i in range(len(rich_decls) - 1):
            d1, n1 = rich_decls[i]
            d2, n2 = rich_decls[i + 1]
            if 5 <= n1 + n2 <= 24:
                ind1 = d1["indent"] + "  "
                ind2 = d2["indent"] + "  "
                rep1 = d1["header"] + ":= by\n" + ind1 + "-- TODO: restore helper proof\n" + ind1 + "skip\n"
                rep2 = d2["header"] + ":= by\n" + ind2 + "-- TODO: restore dependent proof\n" + ind2 + "skip\n"
                broken = src.replace(d1["full"], rep1, 1).replace(d2["full"], rep2, 1)
                if broken != src:
                    candidates.append({
                        "mode": "lean_strip_coupled_theorems",
                        "desc": f"Removed coupled proof blocks ({n1}+{n2}={n1+n2} lines) of `{d1['kind']} {d1['name']}` and `{d2['kind']} {d2['name']}`.",
                        "broken": broken,
                        "decls": [d1, d2],
                        "priority": 0,
                    })
                    break

    # 2. Substantial single-theorem multi-step tactic block strip (4..24 non-empty lines)
    for d in decls:
        ne = _nonempty_proof_lines(d["body"])
        if not (4 <= len(ne) <= 24):
            continue
        is_tactic = bool(re.match(r"^\s*by\b", d["body"]))
        has_rich_tactics = bool(re.search(r"\b(?:induction|cases|rcases|have|calc|rw|simp|omega|split|match|intro|apply)\b", d["body"]))
        ind = d["indent"] + "  "
        rep = d["header"] + ":= by\n" + ind + "-- TODO: restore multi-step proof\n" + ind + "skip\n"
        broken = src.replace(d["full"], rep, 1)
        if broken != src:
            mode = "lean_strip_tactic_block" if is_tactic else "lean_strip_structured_proof"
            candidates.append({
                "mode": mode,
                "desc": f"Removed {len(ne)}-line proof block of `{d['kind']} {d['name']}`.",
                "broken": broken,
                "decls": [d],
                "priority": 1 if (is_tactic and has_rich_tactics) else 2,
            })

    candidates.sort(key=lambda c: c["priority"])
    return candidates


def _build_formal_row(
    *,
    task_id: str,
    split: str,
    lang: str,
    oss_meta: dict[str, Any],
    context_files: dict[str, str],
    target_rel: str,
    broken_src: str,
    repaired_src: str,
    diagnostic: str,
    decls: list[dict[str, Any]],
    failure_mode: str,
    failure_desc: str,
    diff_stats: dict[str, int],
) -> dict[str, Any]:
    fence = "lean" if lang == "lean" else "dafny"
    lang_label = "Lean 4" if lang == "lean" else "Dafny 4"
    tool_label = "`lean`" if lang == "lean" else "`dafny verify`"
    forbidden_label = (
        "`sorry`, `admit`, `axiom`, `sorryAx`, `unsafe`, `@[extern]`, `@[implemented_by]`"
        if lang == "lean"
        else "`assume`, `axiom`, `{:verify false}`, `{:axiom}`"
    )

    decl_names = [d["name"] for d in decls]
    headers = [d["header"].strip() for d in decls]
    contract_lines: list[str] = []
    for d in decls:
        for cl in (d.get("contractLines") or []):
            s = str(cl).strip()
            if s and s not in contract_lines:
                contract_lines.append(s)

    dep_blocks: list[str] = []
    for rel, txt in sorted(context_files.items()):
        if rel == target_rel:
            continue
        dep_blocks.append(f"### Context Dependency `{rel}`\n```{fence}\n{txt.strip()}\n```")
    deps_section = ("\n\n".join(dep_blocks) + "\n\n") if dep_blocks else ""

    sys_prompt = (
        f"You are an expert {lang_label} formal verification engineer. Repair the broken multi-line proof/invariant "
        f"block(s) in `{target_rel}` so that {tool_label} succeeds cleanly. You MUST preserve all original "
        f"theorem/lemma/method signatures and formal contracts verbatim, and you MUST NOT use {forbidden_label}. "
        f"Return the complete repaired `{target_rel}` file inside a single ```{fence} code block."
    )
    user_prompt = (
        f"Repair the failing {lang_label} verification file `{target_rel}` from real OSS repo `{oss_meta['oss_repo']}`.\n\n"
        f"Target declaration(s): `{', '.join(decl_names)}`\n\n"
        f"### Native {tool_label} Diagnostic\n```text\n{diagnostic[:2400]}\n```\n\n"
        f"{deps_section}"
        f"### Broken Target File `{target_rel}`\n```{fence}\n{broken_src.strip()}\n```\n\n"
        f"Output the complete repaired `{target_rel}` inside a single ```{fence} code block."
    )

    thinking = "\n".join([
        f"Analyzing {lang_label} verification failure in `{target_rel}` ({oss_meta['oss_repo']}).",
        f"Target declaration(s): {', '.join(decl_names)} (mode: {failure_mode}).",
        f"Root cause: {failure_desc}",
        f"Diff requires restoring {diff_stats['addedLines']} non-empty proof/invariant lines while preserving all formal contract headers verbatim and avoiding any cheats ({forbidden_label}).",
        f"Reconstruct the missing proof steps/invariants/calc blocks so native {tool_label} passes with exit code 0.",
    ])

    gold_text = f"```{fence}\n{repaired_src.strip()}\n```"
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking},
                {"type": "text", "text": gold_text},
            ],
        },
    ]

    task_files = dict(context_files)
    task_files[target_rel] = broken_src
    contract_check = {
        "declNames": decl_names,
        "verbatimContractHeaders": headers,
        "verbatimContractHeader": headers[0],
        "contractLines": contract_lines,
    }
    family = f"w26c-{lang}-{oss_meta['oss_repo'].split('/')[-1].lower().replace('_', '-')}"
    task_obj = {
        "id": task_id,
        "language": lang,
        "targetFile": target_rel,
        "files": task_files,
        "diagnostic": diagnostic,
        "contractCheck": contract_check,
        "groundTruthFile": repaired_src,
    }
    return {
        "schema": "wave26c-hairy-sql-jq-formal/v1",
        "id": task_id,
        "family": family,
        "language": lang,
        "split": split,
        "wave": "wave26c-hairy-sql-jq-formal",
        "track": "hard-formal-multi-lemma",
        "pairId": task_id,
        "split_component": f"{family}::{target_rel}::{'+'.join(decl_names)}",
        "sourceHash": sha256_text(repaired_src),
        "taskHash": sha256_text(json_compact({"id": task_id, "broken": broken_src, "diag": diagnostic})),
        "verifier": {"kind": "wave26c_formal_multi_lemma"},
        "task": task_obj,
        "messages": messages,
        "metadata": {
            "language": lang,
            "track": "hard-formal-multi-lemma",
            "split": split,
            "wave": "wave26c-hairy-sql-jq-formal",
            "oss_repo": oss_meta["oss_repo"],
            "oss_url": f"https://github.com/{oss_meta['oss_repo']}",
            "oss_ref": "HEAD",
            "oss_commit": oss_meta.get("oss_commit", ""),
            "oss_license": oss_meta.get("oss_license", "OSS"),
            "oss_files": sorted(context_files.keys()),
            "targetFile": target_rel,
            "declNames": decl_names,
            "failureMode": failure_mode,
            "diffChangedLines": diff_stats["changedLines"],
            "diffAddedLines": diff_stats["addedLines"],
            "diffRemovedLines": diff_stats["removedLines"],
            "multiFile": len(context_files) > 1,
            "fileCount": len(context_files),
            "nativeVerified": True,
        },
    }


def _collect_local_repo_files(rdir: Path, ext: str, *, max_bytes: int = 20000) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(rdir.rglob(f"*{ext}")):
        srel = str(p.relative_to(rdir)).replace("\\", "/")
        if ".lake/" in srel or "lakefile" in p.name or ".git/" in srel:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if len(txt) <= max_bytes:
            out[srel] = txt
    return out


def _harvest_deep_dafny_repo(
    repo: str,
    *,
    split: str,
    quota: int,
    max_per_file: int = 2,
    start_idx: int = 1,
) -> list[dict[str, Any]]:
    rdir = FORMAL_OSS_ROOT / "dafny" / repo.replace("/", "__")
    if not rdir.is_dir():
        raise FileNotFoundError(f"Missing Dafny repo {rdir}")
    all_files = _collect_local_repo_files(rdir, ".dfy", max_bytes=22000)
    oss_meta = {
        "oss_repo": repo,
        "oss_commit": get_git_commit(rdir),
        "oss_license": detect_license(rdir),
    }
    slug = repo.split("/")[-1].lower().replace("_", "-")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    # Filter files that have deep multi-line candidates and zero cheats/lit-test error markers
    cand_rels: list[tuple[int, str, list[dict[str, Any]]]] = []
    for rel, src in sorted(all_files.items()):
        if len(src) < 350 or w22c.detect_dafny_cheats(src):
            continue
        if "exits-with" in src or "Error:" in src[:500] or "RUN:" in src[:500] and "%verify" not in src[:500]:
            # Allow clean dafny4 files without expected-error harnesses
            if "exits-with" in src or "Error:" in src[:500]:
                continue
        decls = w22c.extract_dafny_decls(src)
        if not decls:
            continue
        breaks = make_deep_dafny_breaks(src, decls)
        if breaks:
            # Prefer files with calc / multi-invariant / coupled lemmas
            best_prio = min(b["priority"] for b in breaks)
            cand_rels.append((best_prio, rel, breaks))
    cand_rels.sort(key=lambda x: (x[0], x[1]))

    for _, rel, breaks in cand_rels:
        if len(rows) >= quota:
            break
        src = all_files[rel]
        ctx_files = w22c._select_dafny_context_files(all_files, rel)
        if sum(len(v) for v in ctx_files.values()) > 42000:
            continue
        ok_orig, _ = w22c.run_dafny_verify(ctx_files, rel, timeout_s=25.0)
        if not ok_orig:
            continue

        added_here = 0
        for br in breaks:
            if len(rows) >= quota or added_here >= max_per_file:
                break
            decl_key = "+".join(d["name"] for d in br["decls"])
            if (rel, decl_key) in seen:
                continue
            # Check headers exist verbatim in gold
            if not all(d["header"].strip() in src for d in br["decls"]):
                continue
            diff_stats = compute_diff_stats(br["broken"], src)
            if diff_stats["changedLines"] < 4 or diff_stats["addedLines"] < 4:
                continue
            broken_ctx = dict(ctx_files)
            broken_ctx[rel] = br["broken"]
            ok_bad, diag_bad = w22c.run_dafny_verify(broken_ctx, rel, timeout_s=25.0)
            if ok_bad or not diag_bad.strip() or "timeout" in diag_bad.lower():
                continue

            tid = f"w26c-dfy-{split}-{slug}-{start_idx + len(rows):02d}"
            row = _build_formal_row(
                task_id=tid,
                split=split,
                lang="dafny",
                oss_meta=oss_meta,
                context_files=ctx_files,
                target_rel=rel,
                broken_src=br["broken"],
                repaired_src=src,
                diagnostic=diag_bad,
                decls=br["decls"],
                failure_mode=br["mode"],
                failure_desc=br["desc"],
                diff_stats=diff_stats,
            )
            rows.append(row)
            seen.add((rel, decl_key))
            added_here += 1
            print(
                f"[w26c/dafny/{split}] +1 {tid} ({repo} :: {rel} :: {decl_key} [{br['mode']}], diff={diff_stats['addedLines']}L)",
                file=sys.stderr,
                flush=True,
            )
    return rows


def _harvest_deep_lean_repo(
    repo: str,
    *,
    split: str,
    quota: int,
    max_per_file: int = 2,
    start_idx: int = 1,
    max_files_to_try: int = 80,
) -> list[dict[str, Any]]:
    rdir = FORMAL_OSS_ROOT / "lean" / repo.replace("/", "__")
    if not rdir.is_dir():
        raise FileNotFoundError(f"Missing Lean repo {rdir}")
    all_files = _collect_local_repo_files(rdir, ".lean", max_bytes=20000)
    oss_meta = {
        "oss_repo": repo,
        "oss_commit": get_git_commit(rdir),
        "oss_license": detect_license(rdir),
    }
    slug = repo.split("/")[-1].lower().replace("_", "-")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    cand_rels: list[tuple[int, int, str, list[dict[str, Any]]]] = []
    for rel, src in sorted(all_files.items()):
        if len(src) < 350 or w22c.detect_lean_cheats(src):
            continue
        # Skip test files explicitly asserting errors/diagnostics
        if "#guard_msgs" in src and "error:" in src:
            continue
        decls = w22c.extract_lean_theorems(src)
        if not decls:
            continue
        breaks = make_deep_lean_breaks(src, decls)
        if breaks:
            best_prio = min(b["priority"] for b in breaks)
            # Deterministic hash tie-break for diverse file selection in large repos like leanprover/lean4
            h = int(hashlib.sha256(rel.encode()).hexdigest()[:8], 16)
            cand_rels.append((best_prio, h, rel, breaks))
    cand_rels.sort(key=lambda x: (x[0], x[1]))

    tried = 0
    for _, _, rel, breaks in cand_rels:
        if len(rows) >= quota or tried >= max_files_to_try:
            break
        src = all_files[rel]
        ctx_files = w22c._select_lean_context_files(all_files, rel)
        if sum(len(v) for v in ctx_files.values()) > 42000:
            continue
        tried += 1
        ok_orig, _ = w22c.run_lean_check(ctx_files, rel, timeout_s=20.0, use_olean_cache=True)
        if not ok_orig:
            continue

        added_here = 0
        for br in breaks:
            if len(rows) >= quota or added_here >= max_per_file:
                break
            decl_key = "+".join(d["name"] for d in br["decls"])
            if (rel, decl_key) in seen:
                continue
            if not all(d["header"].strip() in src for d in br["decls"]):
                continue
            diff_stats = compute_diff_stats(br["broken"], src)
            if diff_stats["changedLines"] < 4 or diff_stats["addedLines"] < 4:
                continue
            broken_ctx = dict(ctx_files)
            broken_ctx[rel] = br["broken"]
            ok_bad, diag_bad = w22c.run_lean_check(broken_ctx, rel, timeout_s=20.0, use_olean_cache=True)
            if (
                ok_bad
                or "error:" not in diag_bad
                or "timeout" in diag_bad.lower()
                or ".olean" in diag_bad
                or "failed to open file" in diag_bad
                or "unknown module" in diag_bad
            ):
                continue

            tid = f"w26c-lean-{split}-{slug}-{start_idx + len(rows):02d}"
            row = _build_formal_row(
                task_id=tid,
                split=split,
                lang="lean",
                oss_meta=oss_meta,
                context_files=ctx_files,
                target_rel=rel,
                broken_src=br["broken"],
                repaired_src=src,
                diagnostic=diag_bad,
                decls=br["decls"],
                failure_mode=br["mode"],
                failure_desc=br["desc"],
                diff_stats=diff_stats,
            )
            rows.append(row)
            seen.add((rel, decl_key))
            added_here += 1
            print(
                f"[w26c/lean/{split}] +1 {tid} ({repo} :: {rel} :: {decl_key} [{br['mode']}], diff={diff_stats['addedLines']}L)",
                file=sys.stderr,
                flush=True,
            )
    return rows


def build_formal_track() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 30 train (15 Dafny + 15 Lean) and 12 eval (6 Dafny + 6 Lean) deep multi-lemma tasks."""
    # Train Dafny (target 15 across 4 distinct train repos)
    dfy_train: list[dict[str, Any]] = []
    for repo, quota, mpf in [
        ("dafny-lang/libraries", 6, 2),
        ("monadius/dafny_examples", 4, 2),
        ("wiegerw/minimax", 3, 2),
        ("dafny-lang/Dafny-VMC", 4, 2),
    ]:
        need = min(quota, 15 - len(dfy_train))
        if need <= 0:
            break
        dfy_train.extend(_harvest_deep_dafny_repo(repo, split="train", quota=need, max_per_file=mpf, start_idx=1))
    if len(dfy_train) < 15:
        dfy_train.extend(_harvest_deep_dafny_repo("dafny-lang/libraries", split="train", quota=15 - len(dfy_train), max_per_file=4, start_idx=len(dfy_train) + 1))

    # Eval Dafny (target 6 across strictly disjoint eval repos)
    dfy_eval: list[dict[str, Any]] = []
    for repo, quota, mpf in [
        ("Consensys/eth2.0-dafny", 2, 2),
        ("dafny-lang/dafny", 6, 2),
    ]:
        need = min(quota, 6 - len(dfy_eval))
        if need <= 0:
            break
        dfy_eval.extend(_harvest_deep_dafny_repo(repo, split="eval", quota=need, max_per_file=mpf, start_idx=1))

    # Train Lean (target 15 across 4 distinct train repos)
    lean_train: list[dict[str, Any]] = []
    for repo, quota, mpf in [
        ("kim-em/lean-zip", 4, 2),
        ("paulbutcher/lean-cbor", 3, 2),
        ("paulbutcher/lean-json", 2, 2),
        ("leanprover/lean4", 15, 2),
    ]:
        need = min(quota, 15 - len(lean_train))
        if need <= 0:
            break
        lean_train.extend(_harvest_deep_lean_repo(repo, split="train", quota=need, max_per_file=mpf, start_idx=1))

    # Eval Lean (target 6 across strictly disjoint eval repos)
    lean_eval: list[dict[str, Any]] = []
    for repo, quota, mpf in [
        ("leanprover-community/batteries", 3, 2),
        ("leanprover/LNSym", 2, 2),
        ("leanprover/fp-lean", 1, 2),
        ("arthurpaulino/Lean4", 3, 2),
    ]:
        need = min(quota, 6 - len(lean_eval))
        if need <= 0:
            break
        lean_eval.extend(_harvest_deep_lean_repo(repo, split="eval", quota=need, max_per_file=mpf, start_idx=1))

    if len(dfy_train) != 15 or len(lean_train) != 15 or len(dfy_eval) != 6 or len(lean_eval) != 6:
        raise RuntimeError(
            f"Formal counts mismatch: dfy_train={len(dfy_train)}/15 lean_train={len(lean_train)}/15 "
            f"dfy_eval={len(dfy_eval)}/6 lean_eval={len(lean_eval)}/6"
        )
    return dfy_train + lean_train, dfy_eval + lean_eval


# ---------------------------------------------------------------------------
# Deterministic Native Verifier Entrypoint
# ---------------------------------------------------------------------------

def verify_wave26c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically verify any Wave 26C row via real native `sqlite3`, `jq`, `dafny`, or `lean`.

    If `pred_text` is None, extracts the assistant's text response from `row["messages"]`.
    """
    text = extract_assistant_text(row) if pred_text is None else str(pred_text)
    track = str(row.get("track") or "")
    vkind = str((row.get("verifier") or {}).get("kind") or "")
    task = row.get("task") or {}

    if track == "hard-sql-oss-analytics" or vkind == "wave26c_sql_exec":
        ok_parse, parsed, err = extract_json_payload(text)
        if not ok_parse or not isinstance(parsed, dict):
            return {"passed": False, "track": "hard-sql-oss-analytics", "reason": "invalid-json", "diagnostic": err}
        # Support both direct {"columns","rows","mutatedTables"} and wrapped {"type":"complete","value":{...}}
        if "columns" not in parsed and isinstance(parsed.get("value"), dict):
            parsed = parsed["value"]
        if not all(k in parsed for k in ("columns", "rows")):
            return {
                "passed": False,
                "track": "hard-sql-oss-analytics",
                "reason": "missing-sql-keys",
                "diagnostic": "Expected JSON object with 'columns', 'rows', and 'mutatedTables'.",
            }
        mut_spec = [(m["table"], m["orderBy"]) for m in (task.get("mutatedTablesSpec") or [])]
        expected = run_sqlite3_scenario(
            task["schemaDdl"],
            task["seedSql"],
            task["scriptSql"],
            mut_spec,
        )
        pred_norm = {
            "columns": parsed.get("columns"),
            "rows": parsed.get("rows"),
            "mutatedTables": parsed.get("mutatedTables", {}),
        }
        cols_ok = semantic_json_equal(pred_norm["columns"], expected["columns"])
        rows_ok = semantic_json_equal(pred_norm["rows"], expected["rows"])
        mut_ok = semantic_json_equal(pred_norm["mutatedTables"], expected["mutatedTables"])
        passed = bool(cols_ok and rows_ok and mut_ok)
        return {
            "passed": passed,
            "track": "hard-sql-oss-analytics",
            "reason": "verified" if passed else "sql-output-mismatch",
            "columnsMatch": cols_ok,
            "rowsMatch": rows_ok,
            "mutatedTablesMatch": mut_ok,
            "diagnostic": "" if passed else f"cols_ok={cols_ok} rows_ok={rows_ok} mut_ok={mut_ok}",
        }

    if track == "hard-jq-oss-transforms" or vkind == "wave26c_jq_transform":
        ok_parse, parsed, err = extract_json_payload(text)
        if not ok_parse:
            return {"passed": False, "track": "hard-jq-oss-transforms", "reason": "invalid-json", "diagnostic": err}
        expected = run_jq_program(task["jqFilter"], task["inputJson"])
        passed = semantic_json_equal(parsed, expected)
        return {
            "passed": passed,
            "track": "hard-jq-oss-transforms",
            "reason": "verified" if passed else "jq-output-mismatch",
            "diagnostic": "" if passed else "Parsed JSON did not match native jq execution output.",
        }

    if track == "hard-formal-multi-lemma" or vkind == "wave26c_formal_multi_lemma":
        lang = str(task.get("language") or row.get("language") or "").lower()
        target_rel = str(task["targetFile"])
        files = dict(task["files"])
        contract = dict(task["contractCheck"])
        req_headers = [
            str(h).strip()
            for h in (contract.get("verbatimContractHeaders") or [contract.get("verbatimContractHeader", "")])
            if str(h).strip()
        ]
        req_clauses = [str(c).strip() for c in (contract.get("contractLines") or []) if str(c).strip()]

        repaired_code = w22c.extract_repaired_code(text)
        if not repaired_code:
            return {
                "passed": False,
                "track": "hard-formal-multi-lemma",
                "reason": "missing-fenced-code",
                "cheatDetected": False,
                "contractPreserved": False,
                "compilerOk": False,
                "diagnostic": "Prediction did not contain a fenced Lean/Dafny code block.",
            }
        cheat = w22c.detect_lean_cheats(repaired_code) if lang == "lean" else w22c.detect_dafny_cheats(repaired_code)
        if cheat:
            return {
                "passed": False,
                "track": "hard-formal-multi-lemma",
                "reason": "cheat-detected",
                "cheatDetected": True,
                "contractPreserved": False,
                "compilerOk": False,
                "diagnostic": cheat,
            }
        contract_ok = all(h in repaired_code for h in req_headers) and all(cl in repaired_code for cl in req_clauses)
        if not contract_ok:
            return {
                "passed": False,
                "track": "hard-formal-multi-lemma",
                "reason": "contract-or-signature-modified",
                "cheatDetected": False,
                "contractPreserved": False,
                "compilerOk": False,
                "diagnostic": "One or more original declaration signatures/contracts were modified.",
            }
        files[target_rel] = repaired_code
        if lang == "lean":
            ok, diag = w22c.run_lean_check(files, target_rel, timeout_s=30.0, use_olean_cache=True)
            cheat_after = w22c.detect_lean_cheats(repaired_code, diag)
            if cheat_after:
                return {
                    "passed": False,
                    "track": "hard-formal-multi-lemma",
                    "reason": "cheat-detected",
                    "cheatDetected": True,
                    "contractPreserved": True,
                    "compilerOk": False,
                    "diagnostic": cheat_after,
                }
        else:
            ok, diag = w22c.run_dafny_verify(files, target_rel, timeout_s=35.0)
        return {
            "passed": bool(ok),
            "track": "hard-formal-multi-lemma",
            "reason": "verified" if ok else "compiler-or-verifier-failed",
            "cheatDetected": False,
            "contractPreserved": True,
            "compilerOk": bool(ok),
            "diagnostic": diag,
        }

    raise ValueError(f"Unknown Wave 26C row track/verifier: track={track!r}, kind={vkind!r}")


# ---------------------------------------------------------------------------
# Audits: Gold Verification, Negative Rejection, Overlap, Diff Stats, TmlV0 Dry-Run
# ---------------------------------------------------------------------------

def run_verification_and_negative_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    gold_passed = 0
    neg_checked = 0
    neg_rejected = 0
    by_track: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for r in rows:
        tid = r["id"]
        track = r["track"]
        bt = by_track.setdefault(track, {"total": 0, "goldPassed": 0, "negChecked": 0, "negRejected": 0})
        bt["total"] += 1

        # 1. Gold positive check
        pos = verify_wave26c_prediction(r)
        if pos["passed"]:
            gold_passed += 1
            bt["goldPassed"] += 1
        else:
            failures.append({"id": tid, "check": "gold", "detail": pos})

        # 2. Track-specific negative checks
        if track == "hard-sql-oss-analytics":
            exp = copy.deepcopy(r["task"]["expectedResult"])
            # Negative: corrupt a row value
            if exp["rows"]:
                exp["rows"][0] = ["WRONG_SQL_VALUE"] * len(exp["columns"])
            else:
                exp["rows"] = [["SPURIOUS_ROW"] * len(exp["columns"])]
            neg = verify_wave26c_prediction(r, f"```json\n{json_compact(exp)}\n```")
            neg_checked += 1
            bt["negChecked"] += 1
            if not neg["passed"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": "neg_wrong_sql_rows", "detail": neg})

            # If mutatedTables non-empty, also verify corrupted mutatedTables is rejected
            if r["task"]["mutatedTablesSpec"]:
                exp2 = copy.deepcopy(r["task"]["expectedResult"])
                first_tbl = next(iter(exp2["mutatedTables"]))
                exp2["mutatedTables"][first_tbl]["rows"] = []
                neg2 = verify_wave26c_prediction(r, f"```json\n{json_compact(exp2)}\n```")
                neg_checked += 1
                bt["negChecked"] += 1
                if not neg2["passed"]:
                    neg_rejected += 1
                    bt["negRejected"] += 1
                else:
                    failures.append({"id": tid, "check": "neg_wrong_sql_mutated", "detail": neg2})

        elif track == "hard-jq-oss-transforms":
            exp = copy.deepcopy(r["task"]["expectedJson"])
            if isinstance(exp, dict):
                exp["__corrupted__"] = True
            else:
                exp = {"__corrupted__": True}
            neg = verify_wave26c_prediction(r, f"```json\n{json_compact(exp)}\n```")
            neg_checked += 1
            bt["negChecked"] += 1
            if not neg["passed"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": "neg_wrong_jq", "detail": neg})

        elif track == "hard-formal-multi-lemma":
            lang = r["task"]["language"]
            fence = "lean" if lang == "lean" else "dafny"
            target_rel = r["task"]["targetFile"]
            broken_src = r["task"]["files"][target_rel]
            gt_src = r["task"]["groundTruthFile"]
            hdr = r["task"]["contractCheck"]["verbatimContractHeader"]

            # Neg A: unfixed broken code
            neg_b = verify_wave26c_prediction(r, f"```{fence}\n{broken_src}\n```")
            neg_checked += 1
            bt["negChecked"] += 1
            if not neg_b["passed"] and not neg_b["compilerOk"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": "neg_broken_formal", "detail": neg_b})

            # Neg B: sorry / assume cheat
            if lang == "lean":
                cheat_src = gt_src + "\ntheorem w26c_cheat_probe : True := by sorry\n"
            else:
                cheat_src = gt_src + "\nlemma W26cCheatProbe() ensures false { assume {:axiom} false; }\n"
            neg_c = verify_wave26c_prediction(r, f"```{fence}\n{cheat_src}\n```")
            neg_checked += 1
            bt["negChecked"] += 1
            if not neg_c["passed"] and neg_c["cheatDetected"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": "neg_cheat_formal", "detail": neg_c})

            # Neg C: contract/signature tampering
            if lang == "dafny":
                if "ensures" in hdr:
                    tampered_hdr = hdr.replace("ensures", "ensures true ||", 1)
                elif "requires" in hdr:
                    tampered_hdr = hdr.replace("requires", "requires true &&", 1)
                elif "(" in hdr:
                    tampered_hdr = hdr.replace("(", "_tampered(", 1)
                else:
                    tampered_hdr = "/* tampered */ " + hdr[1:]
            else:
                tampered_hdr = hdr.replace(":", " /- tampered -/ :", 1) if ":" in hdr else ("/* tampered */ " + hdr[1:])
            tampered_src = gt_src.replace(hdr, tampered_hdr, 1)
            neg_t = verify_wave26c_prediction(r, f"```{fence}\n{tampered_src}\n```")
            neg_checked += 1
            bt["negChecked"] += 1
            if not neg_t["passed"] and not neg_t["contractPreserved"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": "neg_tamper_formal", "detail": neg_t})

    return {
        "label": label,
        "total": len(rows),
        "goldPassed": gold_passed,
        "negChecked": neg_checked,
        "negRejected": neg_rejected,
        "byTrack": by_track,
        "allPassed": (gold_passed == len(rows) and neg_rejected == neg_checked),
        "failures": failures[:15],
    }


def compute_formal_diff_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang in ("dafny", "lean", "all"):
        sub = [
            r for r in rows
            if r["track"] == "hard-formal-multi-lemma" and (lang == "all" or r["language"] == lang)
        ]
        vals = [int(r["metadata"]["diffChangedLines"]) for r in sub]
        if vals:
            out[lang] = {
                "count": len(vals),
                "min": min(vals),
                "median": statistics.median(vals),
                "mean": round(statistics.mean(vals), 2),
                "max": max(vals),
                "allGe4": all(v >= 4 for v in vals),
            }
    return out


def run_overlap_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_eval_repos: set[str],
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_existing = sorted(tr["oss_repo"] & existing_eval_repos)
    eval_vs_existing = sorted(ev["oss_repo"] & existing_eval_repos)
    total_leaks = sum(len(v) for v in train_vs_eval.values()) + len(train_vs_existing) + len(eval_vs_existing)
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "existingEvalReposChecked": len(existing_eval_repos),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsExistingEvalBenchmarks": train_vs_existing,
        "evalVsExistingEvalBenchmarks": eval_vs_existing,
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification & audit on existing JSONL outputs")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    existing_eval_repos = load_all_existing_eval_repos()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print("[wave26c] Building Track 1: hard-sql-oss-analytics (36 train / 14 eval)...", file=sys.stderr, flush=True)
        sql_train, sql_eval = build_sql_track()
        print(f"[wave26c] Track 1 done: train={len(sql_train)}, eval={len(sql_eval)}", file=sys.stderr, flush=True)

        print("[wave26c] Building Track 2: hard-jq-oss-transforms (30 train / 10 eval)...", file=sys.stderr, flush=True)
        jq_train, jq_eval = build_jq_track(existing_eval_repos)
        print(f"[wave26c] Track 2 done: train={len(jq_train)}, eval={len(jq_eval)}", file=sys.stderr, flush=True)

        print("[wave26c] Building Track 3: hard-formal-multi-lemma (30 train / 12 eval)...", file=sys.stderr, flush=True)
        formal_train, formal_eval = build_formal_track()
        print(f"[wave26c] Track 3 done: train={len(formal_train)}, eval={len(formal_eval)}", file=sys.stderr, flush=True)

        train_rows = sql_train + jq_train + formal_train
        eval_rows = sql_eval + jq_eval + formal_eval
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave26c] Running native gold + negative verification (train={len(train_rows)}, eval={len(eval_rows)})...", file=sys.stderr, flush=True)
    train_ver = run_verification_and_negative_audit(train_rows, "train")
    eval_ver = run_verification_and_negative_audit(eval_rows, "eval")
    overlap_audit = run_overlap_audit(train_rows, eval_rows, existing_eval_repos)

    # Verify structured thinking traces on 100% of rows
    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)

    print("[wave26c] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    formal_diff_train = compute_formal_diff_summary(train_rows)
    formal_diff_eval = compute_formal_diff_summary(eval_rows)
    formal_diff_all = compute_formal_diff_summary(train_rows + eval_rows)
    diff_ok = bool(formal_diff_all.get("all", {}).get("allGe4", False))

    audit = {
        "schema": "wave26c-hairy-sql-jq-formal-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and diff_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
        },
        "structuredThinkingAllRows": thinking_ok,
        "formalDiffStats": {
            "train": formal_diff_train,
            "eval": formal_diff_eval,
            "combined": formal_diff_all,
        },
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
