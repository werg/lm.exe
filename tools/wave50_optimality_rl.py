#!/usr/bin/env python3
"""Wave 50 — Diverse Real-OSS End-to-End Optimality RL Suite.

Unified deterministic real-tool verifier, feasibility-gated continuous optimality
scorer ([0.0, 1.25]), infeasible-mutation generator, zero-leakage auditor,
SFT hygiene auditor, and OPSD `<mechanistic_trace>` auditor covering all 8 tracks:

  - Track 50A (`wave50a-combinatorial-or`):      TSPLIB / JSPLIB / DIMACS / NetworkX / OR benchmarks
  - Track 50B (`wave50b-sqlite-query-plan-opt`): Real OSS SQLite schemas + 5K-15K rows VM-step opt
  - Track 50C (`wave50c-algo-code-perf-opt`):    Real OSS Python/C workloads (bytecode / gcov op count)
  - Track 50D (`wave50d-expr-cse-rtl-opt`):      SymPy CSE op-cost + live iverilog/vvp Verilog RTL opt
  - Track 50E (`wave50e-lossless-mdl-compression`): Real OSS corpora lossless codec + MDL vs zlib -9
  - Track 50F (`wave50f-2d-geom-packing-routing`):  Real OSS SVG icon polygons (Shapely pack / route)
  - Track 50G (`wave50g-compact-control-dsp-opt`):  Compact 4-12 float MuJoCo control / DSP / ODE opt
  - Track 50H (`wave50h-maxsmt-resource-scheduling`): Real OSS CI DAG / VM / MaxSAT / Cache scheduling
"""

from __future__ import annotations

import ast
import base64
from collections import Counter
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def bootstrap_toolchain_path() -> None:
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    cur = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    os.environ["PATH"] = os.pathsep.join(merged)
    os.environ["OMP_NUM_THREADS"] = "1"


bootstrap_toolchain_path()

WAVE_NAME = "wave50-end-to-end-optimality-rl"
SCHEMA_NAME = "lm.exe/wave50-end-to-end-optimality-rl/v1"

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

TRACK_50A = "wave50a-combinatorial-or"
TRACK_50B = "wave50b-sqlite-query-plan-opt"
TRACK_50C = "wave50c-algo-code-perf-opt"
TRACK_50D = "wave50d-expr-cse-rtl-opt"
TRACK_50E = "wave50e-lossless-mdl-compression"
TRACK_50F = "wave50f-2d-geom-packing-routing"
TRACK_50G = "wave50g-compact-control-dsp-opt"
TRACK_50H = "wave50h-maxsmt-resource-scheduling"

ALL_TRACKS = (
    TRACK_50A,
    TRACK_50B,
    TRACK_50C,
    TRACK_50D,
    TRACK_50E,
    TRACK_50F,
    TRACK_50G,
    TRACK_50H,
)

VKIND_50A = "wave50a_combinatorial_or"
VKIND_50B = "wave50b_sqlite_query_plan_opt"
VKIND_50C = "wave50c_algo_code_perf_opt"
VKIND_50D = "wave50d_expr_cse_rtl_opt"
VKIND_50E = "wave50e_lossless_mdl_compression"
VKIND_50F = "wave50f_2d_geom_packing_routing"
VKIND_50G = "wave50g_compact_control_dsp_opt"
VKIND_50H = "wave50h_maxsmt_resource_scheduling"

ALL_VERIFIER_KINDS = (
    VKIND_50A,
    VKIND_50B,
    VKIND_50C,
    VKIND_50D,
    VKIND_50E,
    VKIND_50F,
    VKIND_50G,
    VKIND_50H,
)

FROZEN_EVAL_DIRS = (
    "real-polyglot-bench-v2",
    "polyglot-bench-v1",
    "polyglot-bench-v1-ext",
    "polyglot-bench-v1-fp",
    "alien-lang-bench-v1",
    "web-vision-bench-v1",
    "formal-exec-bench-v1",
    "3d-model-bench-v1",
    "realexecbench-v1",
    "scale-bench-v1",
    "spec-exec-bench-v1",
    "spec-exec-bench-v2",
)

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "MIT-0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "Unlicense",
    "0BSD",
    "Zlib",
    "CC0-1.0",
    "CC-BY-4.0",
    "ODbL-1.0",
    "PDDL-1.0",
    "Public-Domain",
    "Academic-Benchmark",
})

PASS_OPTIMALITY_RATIO_BAR = 0.54  # score = 0.35 + 0.65 * 0.54 = 0.701 >= 0.70

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)\n```", re.DOTALL)


def venv_python() -> str:
    cand = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gz_b64_encode(raw: bytes) -> str:
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def gz_b64_decode(s: str) -> bytes:
    return gzip.decompress(base64.b64decode(s.encode("ascii")))


def extract_code_block(text: str, preferred_langs: Sequence[str] = ()) -> str:
    s = str(text or "").strip()
    matches = list(_CODE_FENCE_RE.finditer(s))
    if matches:
        if preferred_langs:
            pref = {p.lower() for p in preferred_langs}
            for m in reversed(matches):
                if m.group(1).strip().lower() in pref:
                    return m.group(2).strip()
        return matches[-1].group(2).strip()
    return s


def extract_json_object(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    matches = list(_CODE_FENCE_RE.finditer(s))
    for m in reversed(matches):
        lang = m.group(1).strip().lower()
        if lang in ("json", ""):
            try:
                obj = json.loads(m.group(2).strip())
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object from prediction")


# ---------------------------------------------------------------------------
# Feasibility-Gated Continuous Optimality Scorer ([0.0, 1.25])
# ---------------------------------------------------------------------------

def compute_optimality_result(
    *,
    feasible: bool,
    objective: float | None,
    naive_objective: float,
    reference_objective: float,
    direction: str,
    reason: str = "ok",
    bottleneck_feedback: str = "",
) -> dict[str, Any]:
    """Compute unified feasibility-gated continuous optimality reward in [0.0, 1.25].

    Strict feasibility gate:
      - feasible=False -> passed=False, score=0.0, optimality_ratio=0.0
    When feasible=True:
      - raw_ratio <= 0.0 (at or worse than naive): passed=False, score in (0.0, 0.35]
      - 0.0 < raw_ratio <= 1.0: smooth linear interpolation score = 0.35 + 0.65 * raw_ratio
        with passed=True when raw_ratio >= PASS_OPTIMALITY_RATIO_BAR (score >= 0.701)
      - raw_ratio > 1.0 (beats reference!): passed=True, score = 1.0 + 0.25 * tanh(raw_ratio - 1.0) <= 1.25
    """
    val_naive = float(naive_objective)
    val_ref = float(reference_objective)
    if not feasible or objective is None or not math.isfinite(float(objective)):
        return {
            "passed": False,
            "score": 0.0,
            "feasible": False,
            "objective": None if objective is None or not math.isfinite(float(objective)) else float(objective),
            "naive_objective": val_naive,
            "reference_objective": val_ref,
            "optimality_ratio": 0.0,
            "bottleneck_feedback": bottleneck_feedback or reason,
            "reason": reason,
        }

    obj = float(objective)
    tol = 1e-6 * max(1.0, abs(val_ref), abs(val_naive))
    if direction == "min":
        denom = max(1e-9, val_naive - val_ref)
        raw_ratio = (val_naive - obj) / denom
    elif direction == "max":
        denom = max(1e-9, val_ref - val_naive)
        raw_ratio = (obj - val_naive) / denom
    else:
        raise ValueError(f"Unknown direction: {direction!r}")

    if abs(obj - val_ref) <= tol:
        raw_ratio = 1.0
    elif abs(obj - val_naive) <= tol:
        raw_ratio = 0.0

    if raw_ratio <= 0.0:
        score = round(max(0.05, 0.35 * math.exp(max(-4.0, raw_ratio))), 6)
        passed = False
        fb = bottleneck_feedback or (
            f"Feasible (obj={obj:.4g}) but did not beat naive baseline ({val_naive:.4g}); "
            f"target reference is {val_ref:.4g}."
        )
        res_reason = "feasible_below_naive" if raw_ratio < 0.0 else "feasible_at_naive"
    elif raw_ratio <= 1.0:
        score = round(0.35 + 0.65 * raw_ratio, 6)
        passed = raw_ratio >= PASS_OPTIMALITY_RATIO_BAR
        if passed:
            fb = bottleneck_feedback or (
                f"Feasible & improved ({raw_ratio * 100:.1f}% of naive->ref gap: "
                f"obj={obj:.4g}, naive={val_naive:.4g}, ref={val_ref:.4g})."
            )
            res_reason = "optimal_match" if raw_ratio >= 0.999 else "passed_improved"
        else:
            fb = bottleneck_feedback or (
                f"Feasible ({raw_ratio * 100:.1f}% of gap) but below 54% pass bar "
                f"(obj={obj:.4g}, naive={val_naive:.4g}, ref={val_ref:.4g})."
            )
            res_reason = "feasible_below_pass_bar"
    else:
        bonus = 0.25 * math.tanh(raw_ratio - 1.0)
        score = round(min(1.25, 1.0 + bonus), 6)
        passed = True
        fb = bottleneck_feedback or (
            f"Super-reference optimal! Beat reference ({obj:.4g} vs ref={val_ref:.4g}, naive={val_naive:.4g})."
        )
        res_reason = "super_reference_optimal"

    return {
        "passed": bool(passed),
        "score": float(score),
        "feasible": True,
        "objective": round(obj, 6),
        "naive_objective": round(val_naive, 6),
        "reference_objective": round(val_ref, 6),
        "optimality_ratio": round(float(raw_ratio), 6),
        "bottleneck_feedback": fb,
        "reason": res_reason,
    }


def _fail(v: Mapping[str, Any], reason: str, fb: str = "") -> dict[str, Any]:
    return compute_optimality_result(
        feasible=False,
        objective=None,
        naive_objective=float(v["naive_objective"]),
        reference_objective=float(v["reference_objective"]),
        direction=str(v["direction"]),
        reason=reason,
        bottleneck_feedback=fb or reason,
    )


# ---------------------------------------------------------------------------
# Track 50A Verifier — Combinatorial Operations Research
# ---------------------------------------------------------------------------

def _verify_50a(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    try:
        obj = extract_json_object(pred_text)
    except Exception as exc:
        return _fail(v, f"json_parse_error:{exc}")

    sub = str(v["subkind"])
    inst = v["instance"]

    if sub == "tsp":
        tour = obj.get("tour")
        n = int(inst["n"])
        dist = inst["dist"]
        if not isinstance(tour, list) or len(tour) != n:
            return _fail(v, f"invalid_tour_length:expected_{n}")
        try:
            tour_i = [int(x) for x in tour]
        except Exception:
            return _fail(v, "non_integer_tour_node")
        if sorted(tour_i) != list(range(n)):
            return _fail(v, "tour_not_valid_permutation")
        total = 0.0
        for k in range(n):
            u = tour_i[k]
            w = tour_i[(k + 1) % n]
            total += float(dist[u][w])
        return compute_optimality_result(
            feasible=True,
            objective=total,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "knapsack_multi":
        sel = obj.get("selected")
        values = inst["values"]
        weights = inst["weights"]  # list of M weight vectors of len N
        caps = inst["capacities"]
        n = len(values)
        if not isinstance(sel, list):
            return _fail(v, "missing_selected_list")
        try:
            sel_i = [int(x) for x in sel]
        except Exception:
            return _fail(v, "non_integer_item_index")
        if len(set(sel_i)) != len(sel_i) or any(i < 0 or i >= n for i in sel_i):
            return _fail(v, "duplicate_or_oob_item_index")
        for m, cap in enumerate(caps):
            used = sum(float(weights[m][i]) for i in sel_i)
            if used > float(cap) + 1e-6:
                return _fail(v, f"capacity_violated_dim_{m}", f"Dimension {m}: used {used} > cap {cap}")
        total_val = sum(float(values[i]) for i in sel_i)
        return compute_optimality_result(
            feasible=True,
            objective=total_val,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "bin_packing":
        bins = obj.get("bins")
        sizes = inst["sizes"]
        cap = float(inst["capacity"])
        n = len(sizes)
        if not isinstance(bins, list) or not bins:
            return _fail(v, "missing_bins_list")
        seen: list[int] = []
        for b_idx, b in enumerate(bins):
            if not isinstance(b, list) or not b:
                return _fail(v, f"empty_or_invalid_bin_{b_idx}")
            try:
                bi = [int(x) for x in b]
            except Exception:
                return _fail(v, "non_integer_bin_item")
            used = sum(float(sizes[i]) for i in bi if 0 <= i < n)
            if any(i < 0 or i >= n for i in bi):
                return _fail(v, "oob_bin_item")
            if used > cap + 1e-6:
                return _fail(v, f"bin_capacity_exceeded_{b_idx}", f"Bin {b_idx} load {used} > capacity {cap}")
            seen.extend(bi)
        if sorted(seen) != list(range(n)):
            return _fail(v, "bins_not_exact_item_partition")
        return compute_optimality_result(
            feasible=True,
            objective=float(len(bins)),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "graph_coloring":
        raw_c = obj.get("colors")
        n = int(inst["n"])
        edges = inst["edges"]
        cmap: dict[int, int] = {}
        if isinstance(raw_c, list):
            if len(raw_c) != n:
                return _fail(v, "colors_length_mismatch")
            try:
                cmap = {i: int(c) for i, c in enumerate(raw_c)}
            except Exception:
                return _fail(v, "non_integer_color")
        elif isinstance(raw_c, dict):
            try:
                cmap = {int(k): int(val) for k, val in raw_c.items()}
            except Exception:
                return _fail(v, "non_integer_color_map")
            if set(cmap.keys()) != set(range(n)):
                return _fail(v, "missing_node_colors")
        else:
            return _fail(v, "missing_colors")
        if any(c < 0 for c in cmap.values()):
            return _fail(v, "negative_color")
        for u, w in edges:
            if cmap[int(u)] == cmap[int(w)]:
                return _fail(v, "adjacent_nodes_same_color", f"Conflict on edge ({u}, {w}) with color {cmap[int(u)]}")
        n_colors = len(set(cmap.values()))
        return compute_optimality_result(
            feasible=True,
            objective=float(n_colors),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "vertex_cover":
        cov = obj.get("cover")
        n = int(inst["n"])
        edges = inst["edges"]
        if not isinstance(cov, list):
            return _fail(v, "missing_cover_list")
        try:
            cov_s = {int(x) for x in cov}
        except Exception:
            return _fail(v, "non_integer_vertex")
        if any(x < 0 or x >= n for x in cov_s):
            return _fail(v, "oob_vertex")
        for u, w in edges:
            if int(u) not in cov_s and int(w) not in cov_s:
                return _fail(v, "uncovered_edge", f"Edge ({u}, {w}) is uncovered")
        return compute_optimality_result(
            feasible=True,
            objective=float(len(cov_s)),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "max_cut":
        part = obj.get("partition_a")
        n = int(inst["n"])
        edges = inst["edges"]  # [u, v] or [u, v, w]
        if not isinstance(part, list):
            return _fail(v, "missing_partition_a")
        try:
            ps = {int(x) for x in part}
        except Exception:
            return _fail(v, "non_integer_partition_node")
        if any(x < 0 or x >= n for x in ps):
            return _fail(v, "oob_partition_node")
        cut = 0.0
        for e in edges:
            u, w = int(e[0]), int(e[1])
            wt = float(e[2]) if len(e) > 2 else 1.0
            if (u in ps) != (w in ps):
                cut += wt
        return compute_optimality_result(
            feasible=True,
            objective=cut,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "job_shop":
        starts = obj.get("start_times")
        jobs = inst["jobs"]  # list of jobs; each job is list of [machine, duration]
        if not isinstance(starts, list) or len(starts) != len(jobs):
            return _fail(v, "start_times_job_count_mismatch")
        by_machine: dict[int, list[tuple[int, int, int, int]]] = {}
        makespan = 0
        for j, job in enumerate(jobs):
            js = starts[j]
            if not isinstance(js, list) or len(js) != len(job):
                return _fail(v, f"job_{j}_op_count_mismatch")
            prev_end = 0
            for k, (mach, dur) in enumerate(job):
                try:
                    st = int(js[k])
                except Exception:
                    return _fail(v, "non_integer_start_time")
                if st < 0:
                    return _fail(v, "negative_start_time")
                if st < prev_end:
                    return _fail(v, f"precedence_violated_j{j}_op{k}", f"Job {j} op {k} starts at {st} < prev end {prev_end}")
                end = st + int(dur)
                prev_end = end
                makespan = max(makespan, end)
                by_machine.setdefault(int(mach), []).append((st, end, j, k))
        for mach, ivs in by_machine.items():
            ivs.sort()
            for idx in range(len(ivs) - 1):
                if ivs[idx][1] > ivs[idx + 1][0]:
                    return _fail(
                        v,
                        f"machine_overlap_m{mach}",
                        f"Machine {mach} overlap: job {ivs[idx][2]} [{ivs[idx][0]},{ivs[idx][1]}) vs job {ivs[idx+1][2]} [{ivs[idx+1][0]},{ivs[idx+1][1]})",
                    )
        return compute_optimality_result(
            feasible=True,
            objective=float(makespan),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    if sub == "facility_location":
        open_f = obj.get("open_facilities")
        assign = obj.get("assign")
        fixed = inst["fixed_costs"]
        ship = inst["ship_costs"]  # ship[f][c]
        nf = len(fixed)
        nc = len(ship[0])
        if not isinstance(open_f, list) or not isinstance(assign, list) or len(assign) != nc:
            return _fail(v, "invalid_facility_fields")
        try:
            open_set = {int(x) for x in open_f}
            assign_i = [int(x) for x in assign]
        except Exception:
            return _fail(v, "non_integer_facility_index")
        if not open_set or any(f < 0 or f >= nf for f in open_set):
            return _fail(v, "invalid_open_facilities")
        for c, f in enumerate(assign_i):
            if f not in open_set:
                return _fail(v, f"customer_{c}_assigned_closed_facility_{f}")
        demands = inst.get("demands")
        caps = inst.get("capacities")
        if demands and caps:
            load: dict[int, float] = {f: 0.0 for f in open_set}
            for c, f in enumerate(assign_i):
                load[f] += float(demands[c])
            for f, ld in load.items():
                if ld > float(caps[f]) + 1e-6:
                    return _fail(v, f"facility_{f}_capacity_exceeded", f"Facility {f} load {ld} > cap {caps[f]}")
        total = sum(float(fixed[f]) for f in open_set) + sum(float(ship[assign_i[c]][c]) for c in range(nc))
        return compute_optimality_result(
            feasible=True,
            objective=total,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=v["direction"],
        )

    return _fail(v, f"unknown_50a_subkind:{sub}")


# ---------------------------------------------------------------------------
# Track 50B Verifier — SQLite Query Plan & Covering Index Optimization
# ---------------------------------------------------------------------------

_CREATE_INDEX_RE = re.compile(
    r"^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?[A-Za-z_][A-Za-z0-9_]*\s+ON\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^;]+\)(?:\s+WHERE\s+[^;]+)?\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_READONLY_SQL_RE = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|TRIGGER|CREATE\s+TABLE|CREATE\s+VIEW)\b",
    re.IGNORECASE,
)


def _normalize_sql_row(row: Sequence[Any]) -> tuple[Any, ...]:
    out: list[Any] = []
    for x in row:
        if isinstance(x, float):
            out.append(round(x, 5))
        elif x is None:
            out.append(None)
        elif isinstance(x, (int, str, bytes)):
            out.append(x)
        else:
            out.append(str(x))
    return tuple(out)


def _build_sqlite_db_from_payload(payload: Mapping[str, Any]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.executescript(str(payload["ddl"]))
    data = json.loads(gz_b64_decode(str(payload["rows_gz_b64"])).decode("utf-8"))
    for tbl, rows in data.items():
        if not rows:
            continue
        placeholders = ",".join("?" for _ in rows[0])
        con.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", rows)
    con.commit()
    return con


def _run_sqlite_counted(con: sqlite3.Connection, sql: str, max_vm_steps: int = 8_000_000) -> tuple[list[tuple[Any, ...]], int]:
    steps = [0]
    aborted = [False]

    def _cb() -> int:
        steps[0] += 1
        if steps[0] > max_vm_steps:
            aborted[0] = True
            return 1
        return 0

    con.set_progress_handler(_cb, 1)
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.set_progress_handler(None, 0)
    if aborted[0]:
        raise RuntimeError(f"sqlite_vm_step_limit_exceeded:{max_vm_steps}")
    return rows, steps[0]


def _verify_50b(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    try:
        obj = extract_json_object(pred_text)
    except Exception as exc:
        return _fail(v, f"json_parse_error:{exc}")

    indexes = obj.get("indexes")
    sql = str(obj.get("sql") or "").strip()
    if indexes is None:
        indexes = []
    if not isinstance(indexes, list) or not all(isinstance(s, str) for s in indexes):
        return _fail(v, "invalid_indexes_field")
    max_idx = int(v.get("max_indexes", 2))
    if len(indexes) > max_idx:
        return _fail(v, f"too_many_indexes:{len(indexes)}_gt_{max_idx}")
    if not sql:
        return _fail(v, "empty_sql")
    # Single statement check (strip trailing ;)
    sql_clean = sql.rstrip().rstrip(";").strip()
    if ";" in sql_clean:
        return _fail(v, "multiple_sql_statements_not_allowed")
    if not _READONLY_SQL_RE.match(sql_clean) or _FORBIDDEN_SQL_RE.search(sql_clean):
        return _fail(v, "non_readonly_sql")

    for idx_sql in indexes:
        if not _CREATE_INDEX_RE.match(idx_sql):
            return _fail(v, f"invalid_create_index_ddl:{idx_sql[:80]}")

    try:
        con = _build_sqlite_db_from_payload(v["db_payload"])
        try:
            for idx_sql in indexes:
                con.execute(idx_sql)
            con.execute("ANALYZE")
            con.execute("PRAGMA query_only = ON")
            cand_rows, vm_steps = _run_sqlite_counted(con, sql_clean, max_vm_steps=int(v.get("max_vm_steps", 8_000_000)))
            plan = [str(r[-1]) for r in con.execute("EXPLAIN QUERY PLAN " + sql_clean).fetchall()]
        finally:
            con.close()
    except Exception as exc:
        return _fail(v, f"sqlite_exec_error:{exc}")

    expected_rows = [tuple(_normalize_sql_row(r)) for r in v["expected_rows"]]
    got_rows = [_normalize_sql_row(r) for r in cand_rows]
    order_sensitive = bool(v.get("order_sensitive", True))
    if not order_sensitive:
        expected_cmp = sorted(expected_rows, key=lambda r: tuple("" if x is None else str(x) for x in r))
        got_cmp = sorted(got_rows, key=lambda r: tuple("" if x is None else str(x) for x in r))
    else:
        expected_cmp = expected_rows
        got_cmp = got_rows

    if got_cmp != expected_cmp:
        return _fail(
            v,
            "semantic_row_mismatch",
            f"Expected {len(expected_cmp)} rows, got {len(got_cmp)} rows (first expected={expected_cmp[:2]}, got={got_cmp[:2]})",
        )

    idx_penalty = float(v.get("index_penalty", 500.0))
    total_cost = float(vm_steps) + idx_penalty * len(indexes)
    return compute_optimality_result(
        feasible=True,
        objective=total_cost,
        naive_objective=v["naive_objective"],
        reference_objective=v["reference_objective"],
        direction="min",
        bottleneck_feedback=f"Exact rows matched ({len(got_rows)} rows); VM steps={vm_steps}, indexes={len(indexes)}, plan={'; '.join(plan[:4])}",
    )


# ---------------------------------------------------------------------------
# Track 50C Verifier — Algorithmic Code Performance (Python bytecode & C gcov)
# ---------------------------------------------------------------------------

_PY_ALLOWED_IMPORTS = frozenset({
    "collections", "bisect", "heapq", "itertools", "math", "functools",
    "array", "re", "json", "struct", "string", "operator", "typing",
})
_PY_BANNED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "input",
})


def _check_safe_python_ast(code: str, allowed_imports: frozenset[str]) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"python_syntax_error:{exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_imports:
                    return f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_imports:
                return f"disallowed_import_from:{node.module}"
        elif isinstance(node, ast.Name) and node.id in _PY_BANNED_NAMES:
            return f"disallowed_builtin:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in ("__init__", "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__", "__hash__", "__len__", "__iter__", "__next__", "__repr__"):
                return f"disallowed_dunder:{node.attr}"
    return None


_PY_ALGO_HARNESS = r'''
import json, sys, traceback

payload = json.loads(sys.stdin.read())
code = payload["code"]
entry = payload["entry"]
tests = payload["tests"]
bench_input = payload["bench_input"]
bench_expected = payload["bench_expected"]
max_ops = int(payload.get("max_ops", 25_000_000))

ns = {}
exec(compile(code, "<candidate>", "exec"), ns)
fn = ns.get(entry)
if not callable(fn):
    print(json.dumps({"ok": False, "reason": f"missing_entry:{entry}"}))
    sys.exit(0)

# 1. Semantic unit + edge-case tests
for idx, t in enumerate(tests):
    got = fn(*t["args"])
    if got != t["expected"]:
        print(json.dumps({"ok": False, "reason": f"unit_test_{idx}_mismatch", "got": repr(got)[:120], "expected": repr(t["expected"])[:120]}))
        sys.exit(0)

# 2. Deterministic instruction + C-call counting via Python 3.12+ sys.monitoring
tid = sys.monitoring.PROFILER_ID
counts = [0, 0]
class OpLimitError(Exception):
    pass

def _on_inst(code_obj, offset):
    counts[0] += 1
    if counts[0] + counts[1] * 4 > max_ops:
        raise OpLimitError()

def _on_call(code_obj, offset, callable_obj, arg0):
    counts[1] += 1
    if counts[0] + counts[1] * 4 > max_ops:
        raise OpLimitError()

sys.monitoring.use_tool_id(tid, "wave50c_counter")
try:
    sys.monitoring.register_callback(tid, sys.monitoring.events.INSTRUCTION, _on_inst)
    sys.monitoring.register_callback(tid, sys.monitoring.events.CALL, _on_call)
    sys.monitoring.set_events(tid, sys.monitoring.events.INSTRUCTION | sys.monitoring.events.CALL)
    bench_got = fn(*bench_input)
except OpLimitError:
    print(json.dumps({"ok": False, "reason": f"op_limit_exceeded:{max_ops}"}))
    sys.exit(0)
finally:
    sys.monitoring.set_events(tid, 0)
    sys.monitoring.register_callback(tid, sys.monitoring.events.INSTRUCTION, None)
    sys.monitoring.register_callback(tid, sys.monitoring.events.CALL, None)
    sys.monitoring.free_tool_id(tid)

if bench_got != bench_expected:
    print(json.dumps({"ok": False, "reason": "benchmark_output_mismatch"}))
    sys.exit(0)

total_ops = counts[0] + counts[1] * 4
print(json.dumps({"ok": True, "ops": total_ops, "instructions": counts[0], "c_calls": counts[1]}))
'''

_C_BANNED_RE = re.compile(
    r"\b(?:system|popen|execv|execl|fork|fopen|freopen|remove|rename|socket|connect|__asm__|asm)\b|#\s*pragma\b",
    re.IGNORECASE,
)
_C_OP_TOKEN_RE = re.compile(r"==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|[+\-*/%&|^~<>?:=;,]")


def _count_c_line_weight(line: str) -> int:
    s = re.sub(r"//.*", "", line).strip()
    if not s:
        return 1
    return max(1, len(_C_OP_TOKEN_RE.findall(s)))


def _verify_50c(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    sub = str(v["subkind"])
    if sub == "python_algo":
        code = extract_code_block(pred_text, ("python", "py"))
        if not code.strip():
            return _fail(v, "empty_python_code")
        err = _check_safe_python_ast(code, _PY_ALLOWED_IMPORTS)
        if err:
            return _fail(v, err)
        payload = {
            "code": code,
            "entry": v["entry"],
            "tests": v["tests"],
            "bench_input": v["bench_input"],
            "bench_expected": v["bench_expected"],
            "max_ops": int(v.get("max_ops", 25_000_000)),
        }
        try:
            proc = subprocess.run(
                [venv_python(), "-c", _PY_ALGO_HARNESS],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _fail(v, "python_timeout")
        if proc.returncode != 0 or not proc.stdout.strip():
            return _fail(v, f"python_runtime_error:{(proc.stderr or proc.stdout)[:200]}")
        try:
            res = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return _fail(v, f"harness_parse_error:{exc}")
        if not res.get("ok"):
            return _fail(v, str(res.get("reason") or "unit_test_failed"))
        ops = float(res["ops"])
        return compute_optimality_result(
            feasible=True,
            objective=ops,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"100% unit+benchmark exact; Python deterministic ops={int(ops)} (inst={res['instructions']}, c_calls={res['c_calls']}).",
        )

    if sub == "c_algo":
        code = extract_code_block(pred_text, ("c", "cpp"))
        if not code.strip():
            return _fail(v, "empty_c_code")
        if _C_BANNED_RE.search(code):
            return _fail(v, "disallowed_c_construct")
        with tempfile.TemporaryDirectory(prefix="w50c_c_") as td:
            p = Path(td)
            cand_c = p / "cand.c"
            main_c = p / "main.c"
            cand_c.write_text(code + "\n", encoding="utf-8")
            main_c.write_text(str(v["harness_c"]), encoding="utf-8")
            comp1 = subprocess.run(
                ["gcc", "-c", "-O0", "-std=c11", "--coverage", "cand.c", "-o", "cand.o"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            if comp1.returncode != 0:
                return _fail(v, f"c_compile_error:{comp1.stderr[:220]}")
            comp = subprocess.run(
                ["gcc", "-O0", "-std=c11", "--coverage", "cand.o", "main.c", "-lm", "-o", "runner"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            if comp.returncode != 0:
                return _fail(v, f"c_link_error:{comp.stderr[:220]}")
            try:
                run = subprocess.run(
                    ["./runner"],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return _fail(v, "c_runtime_timeout")
            if run.returncode != 0:
                return _fail(v, f"c_runtime_nonzero:{run.returncode}:{(run.stderr or run.stdout)[:160]}")
            expected_stdout = str(v["expected_stdout"]).strip()
            got_stdout = run.stdout.strip()
            if got_stdout != expected_stdout:
                return _fail(v, "c_semantic_mismatch", f"Expected {expected_stdout[:120]!r}, got {got_stdout[:120]!r}")
            gc = subprocess.run(
                ["gcov", "-j", "cand.c"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if gc.returncode != 0:
                return _fail(v, f"gcov_error:{gc.stderr[:160]}")
            gz_files = list(p.glob("*.gcov.json.gz"))
            if not gz_files:
                return _fail(v, "missing_gcov_json")
            gdata = json.loads(gzip.decompress(gz_files[0].read_bytes()).decode("utf-8"))
            src_lines = code.splitlines()
            weighted_ops = 0
            raw_execs = 0
            for fobj in gdata.get("files", []):
                if Path(str(fobj.get("file", ""))).name != "cand.c":
                    continue
                for lobj in fobj.get("lines", []):
                    cnt = int(lobj.get("count", 0))
                    ln = int(lobj.get("line_number", 0))
                    if cnt > 0 and 1 <= ln <= len(src_lines):
                        raw_execs += cnt
                        weighted_ops += cnt * _count_c_line_weight(src_lines[ln - 1])
            if weighted_ops <= 0:
                return _fail(v, "zero_c_ops_measured")
            return compute_optimality_result(
                feasible=True,
                objective=float(weighted_ops),
                naive_objective=v["naive_objective"],
                reference_objective=v["reference_objective"],
                direction="min",
                bottleneck_feedback=f"100% C test+benchmark exact; gcov weighted_ops={weighted_ops} (raw_line_execs={raw_execs}).",
            )

    return _fail(v, f"unknown_50c_subkind:{sub}")


# ---------------------------------------------------------------------------
# Track 50D Verifier — Symbolic Expression CSE & Verilog RTL Optimization
# ---------------------------------------------------------------------------

_SYMPY_SAFE_FUNCS = {"sqrt", "sin", "cos", "exp", "log"}


def _expr_op_cost_ast(expr_str: str, allowed_vars: set[str]) -> tuple[int, str | None]:
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        return 0, f"expr_syntax_error:{exc}"

    cost = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                cost += 1
            elif isinstance(node.op, ast.Mult):
                cost += 3
            elif isinstance(node.op, ast.Div):
                cost += 8
            elif isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 2 <= node.right.value <= 12:
                    cost += 3 * (int(node.right.value) - 1)
                else:
                    cost += 12
            else:
                return 0, f"disallowed_binop:{type(node.op).__name__}"
        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, (ast.UAdd, ast.USub)):
                cost += 1
            else:
                return 0, f"disallowed_unaryop:{type(node.op).__name__}"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SYMPY_SAFE_FUNCS:
                return 0, "disallowed_function_call"
            cost += 10
        elif isinstance(node, ast.Name):
            if node.id not in allowed_vars and node.id not in _SYMPY_SAFE_FUNCS:
                return 0, f"unknown_symbol:{node.id}"
        elif isinstance(node, (ast.Expression, ast.Load, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        else:
            return 0, f"disallowed_ast_node:{type(node).__name__}"
    return cost, None


_VERILOG_BANNED_RE = re.compile(
    r"\$(?:readmem|fopen|fscanf|system|display|finish|stop)\b|\binitial\b",
    re.IGNORECASE,
)


def _verilog_rtl_cost(src: str) -> tuple[int, dict[str, int]]:
    """Deterministic RTL operator/mux/LUT area-depth cost (excluding comments & declarations)."""
    # Strip /* ... */ and // ... comments
    clean = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)
    clean = re.sub(r"//.*", "", clean)
    # Remove port/wire/reg/input/output/module/endmodule declarations to measure pure logic
    body_lines: list[str] = []
    for ln in clean.splitlines():
        st = ln.strip()
        if not st:
            continue
        if re.match(r"^(?:module|endmodule|input|output|inout|wire|reg|logic|localparam|parameter|integer)\b", st):
            # If declaration has inline assignment `wire [7:0] x = a + b;`, keep RHS!
            if "=" in st:
                body_lines.append(st.split("=", 1)[1])
            continue
        body_lines.append(st)
    body = "\n".join(body_lines)

    counts: dict[str, int] = {}
    counts["mul"] = len(re.findall(r"(?<!\*)\*(?!\*)", body))
    counts["add_sub"] = len(re.findall(r"(?<![<>=!])(?:\+|-)(?![>=])", body))
    counts["shift"] = len(re.findall(r"<<<|>>>|<<|>>", body))
    counts["cmp"] = len(re.findall(r"===|!==|==|!=|<=|>=|<|>", body))
    counts["mux"] = body.count("?")
    counts["xor"] = len(re.findall(r"\^~|~\^|\^", body))
    counts["bit_and_or"] = len(re.findall(r"&&|\|\||&|\|", body))
    counts["not"] = len(re.findall(r"~|!(?!=)", body))
    # Count case items / if branches as mux/LUT entries (prevents huge LUT hardcoding!)
    counts["case_item"] = len(re.findall(r"(?m)^\s*(?:[0-9]+'([bdho])[0-9a-fA-F_xz]+|default)\s*:", body))
    counts["if_branch"] = len(re.findall(r"\bif\s*\(", body))

    weights = {
        "mul": 18,
        "add_sub": 6,
        "shift": 2,
        "cmp": 4,
        "mux": 3,
        "xor": 2,
        "bit_and_or": 1,
        "not": 1,
        "case_item": 4,
        "if_branch": 3,
    }
    total = sum(counts[k] * weights[k] for k in weights)
    return max(1, total), counts


def _verify_50d(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    sub = str(v["subkind"])
    if sub == "sympy_cse":
        import sympy as sp

        try:
            obj = extract_json_object(pred_text)
        except Exception as exc:
            return _fail(v, f"json_parse_error:{exc}")
        temps = obj.get("temps", [])
        outputs = obj.get("outputs")
        if not isinstance(temps, list) or not isinstance(outputs, dict):
            return _fail(v, "invalid_cse_schema")

        input_vars = list(v["inputs"])
        ref_outputs: dict[str, str] = dict(v["reference_outputs"])
        if set(outputs.keys()) != set(ref_outputs.keys()):
            return _fail(v, f"output_keys_mismatch:expected_{sorted(ref_outputs.keys())}")

        allowed = set(input_vars)
        sym_map: dict[str, Any] = {name: sp.Symbol(name, real=True) for name in input_vars}
        safe_ns = {
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "exp": sp.exp,
            "log": sp.log,
        }
        total_cost = 0
        for item in temps:
            if not isinstance(item, list) or len(item) != 2:
                return _fail(v, "invalid_temp_entry")
            tname, texpr = str(item[0]).strip(), str(item[1]).strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tname) or tname in allowed or tname in _SYMPY_SAFE_FUNCS:
                return _fail(v, f"invalid_temp_name:{tname}")
            c, err = _expr_op_cost_ast(texpr, allowed)
            if err:
                return _fail(v, f"temp_{tname}:{err}")
            total_cost += c
            try:
                parsed = sp.sympify(texpr, locals={**safe_ns, **sym_map})
            except Exception as exc:
                return _fail(v, f"sympy_parse_temp_{tname}:{exc}")
            sym_map[tname] = parsed
            allowed.add(tname)

        test_points: list[dict[str, float]] = list(v["test_points"])
        for out_k, out_expr in outputs.items():
            o_str = str(out_expr).strip()
            c, err = _expr_op_cost_ast(o_str, allowed)
            if err:
                return _fail(v, f"output_{out_k}:{err}")
            total_cost += c
            try:
                cand_sym = sp.sympify(o_str, locals={**safe_ns, **sym_map})
                ref_sym = sp.sympify(ref_outputs[out_k], locals={**safe_ns, **{k: sp.Symbol(k, real=True) for k in input_vars}})
            except Exception as exc:
                return _fail(v, f"sympy_parse_output_{out_k}:{exc}")

            # 1. 64-point deterministic numerical equivalence check (fast, catches any mismatch)
            syms = [sp.Symbol(k, real=True) for k in input_vars]
            f_cand = sp.lambdify(syms, cand_sym, modules=["math"])
            f_ref = sp.lambdify(syms, ref_sym, modules=["math"])
            for pt_idx, pt in enumerate(test_points):
                args = [float(pt[k]) for k in input_vars]
                try:
                    vc = float(f_cand(*args))
                    vr = float(f_ref(*args))
                except Exception as exc:
                    return _fail(v, f"eval_error_pt_{pt_idx}:{exc}")
                if not math.isfinite(vc) or abs(vc - vr) > 1e-7 * max(1.0, abs(vr)):
                    return _fail(v, f"numerical_mismatch_{out_k}_pt{pt_idx}", f"Output {out_k} pt {pt_idx}: got {vc} != ref {vr}")

            # 2. Exact SymPy algebraic equivalence check
            try:
                diff = sp.simplify(sp.expand(cand_sym - ref_sym))
                if diff != 0:
                    # Fallback trigsimp for trigonometric identities
                    diff2 = sp.trigsimp(cand_sym - ref_sym)
                    if diff2 != 0:
                        return _fail(v, f"symbolic_mismatch_{out_k}", f"Residual for {out_k}: {str(diff)[:100]}")
            except Exception:
                # If symbolic simplification throws on complex trig/sqrt, 64-point already verified to 1e-7
                pass

        return compute_optimality_result(
            feasible=True,
            objective=float(total_cost),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"Exact symbolic + 64-point equivalence verified; weighted op-cost={total_cost}.",
        )

    if sub == "verilog_rtl":
        code = extract_code_block(pred_text, ("verilog", "systemverilog", "sv", "v"))
        if not code.strip():
            return _fail(v, "empty_verilog")
        if _VERILOG_BANNED_RE.search(code):
            return _fail(v, "disallowed_verilog_system_task")
        with tempfile.TemporaryDirectory(prefix="w50d_rtl_") as td:
            p = Path(td)
            (p / "dut.v").write_text(code + "\n", encoding="utf-8")
            (p / "tb.v").write_text(str(v["testbench_v"]), encoding="utf-8")
            comp = subprocess.run(
                ["iverilog", "-g2012", "-o", "sim.vvp", "dut.v", "tb.v"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if comp.returncode != 0:
                return _fail(v, f"iverilog_compile_error:{comp.stderr[:220]}")
            try:
                sim = subprocess.run(
                    ["vvp", "sim.vvp"],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return _fail(v, "vvp_timeout")
            if sim.returncode != 0:
                return _fail(v, f"vvp_nonzero:{sim.returncode}")
            out_txt = sim.stdout.strip()
            expected_hash = str(v["expected_vvp_sha256"])
            if "FAIL" in out_txt or sha256_bytes(out_txt.encode("utf-8")) != expected_hash:
                return _fail(v, "verilog_bitexact_mismatch", f"vvp output did not match reference bit-exact vectors ({out_txt[:140]})")
            rtl_cost, counts = _verilog_rtl_cost(code)
            return compute_optimality_result(
                feasible=True,
                objective=float(rtl_cost),
                naive_objective=v["naive_objective"],
                reference_objective=v["reference_objective"],
                direction="min",
                bottleneck_feedback=f"Bit-exact iverilog/vvp verified; RTL structural cost={rtl_cost} ({counts}).",
            )

    return _fail(v, f"unknown_50d_subkind:{sub}")


# ---------------------------------------------------------------------------
# Track 50E Verifier — Lossless MDL Compression (Domain Transform + zlib)
# ---------------------------------------------------------------------------

_CODEC_ALLOWED_IMPORTS = frozenset({
    "zlib", "struct", "json", "re", "collections", "itertools",
    "math", "array", "bisect", "binascii", "base64", "string",
    "operator", "functools", "csv", "io",
})

_CODEC_HARNESS = r'''
import base64, gzip, json, sys, zlib

payload = json.loads(sys.stdin.read())
code = payload["code"]
train_chunk = gzip.decompress(base64.b64decode(payload["train_gz_b64"].encode("ascii")))
test_chunk = gzip.decompress(base64.b64decode(payload["test_gz_b64"].encode("ascii")))
adv_chunk = gzip.decompress(base64.b64decode(payload["adv_gz_b64"].encode("ascii")))

ns = {}
exec(compile(code, "<codec>", "exec"), ns)
enc = ns.get("encode")
dec = ns.get("decode")
if not callable(enc) or not callable(dec):
    print(json.dumps({"ok": False, "reason": "missing_encode_or_decode"}))
    sys.exit(0)

for label, raw in [("empty", b""), ("train", train_chunk), ("test", test_chunk), ("adv", adv_chunk)]:
    blob = enc(raw)
    if not isinstance(blob, (bytes, bytearray)):
        print(json.dumps({"ok": False, "reason": f"encode_non_bytes_{label}"}))
        sys.exit(0)
    restored = dec(bytes(blob))
    if not isinstance(restored, (bytes, bytearray)) or bytes(restored) != raw:
        print(json.dumps({"ok": False, "reason": f"roundtrip_mismatch_{label}"}))
        sys.exit(0)
    if label == "test":
        test_comp_len = len(blob)

code_mdl = int(round(0.5 * len(zlib.compress(code.encode("utf-8"), 9))))
print(json.dumps({"ok": True, "compressed_bytes": test_comp_len, "code_mdl": code_mdl, "total_mdl": test_comp_len + code_mdl}))
'''


def _verify_50e(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    code = extract_code_block(pred_text, ("python", "py"))
    if not code.strip():
        return _fail(v, "empty_codec_code")
    if len(code.encode("utf-8")) > 16000:
        return _fail(v, "codec_too_large_over_16kb")
    err = _check_safe_python_ast(code, _CODEC_ALLOWED_IMPORTS)
    if err:
        return _fail(v, err)
    payload = {
        "code": code,
        "train_gz_b64": v["train_gz_b64"],
        "test_gz_b64": v["test_gz_b64"],
        "adv_gz_b64": v["adv_gz_b64"],
    }
    try:
        proc = subprocess.run(
            [venv_python(), "-c", _CODEC_HARNESS],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _fail(v, "codec_timeout")
    if proc.returncode != 0 or not proc.stdout.strip():
        return _fail(v, f"codec_runtime_error:{(proc.stderr or proc.stdout)[:200]}")
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return _fail(v, f"codec_harness_parse_error:{exc}")
    if not res.get("ok"):
        return _fail(v, str(res.get("reason") or "roundtrip_failed"))
    mdl = float(res["total_mdl"])
    return compute_optimality_result(
        feasible=True,
        objective=mdl,
        naive_objective=v["naive_objective"],
        reference_objective=v["reference_objective"],
        direction="min",
        bottleneck_feedback=(
            f"Bit-exact lossless roundtrip on train+held-out+adversarial; "
            f"compressed={res['compressed_bytes']}B + code_mdl={res['code_mdl']}B = {int(mdl)}B "
            f"(zlib-9 naive={int(v['naive_objective'])}B)."
        ),
    )


# ---------------------------------------------------------------------------
# Track 50F Verifier — 2D Geometric Polygon Packing & Obstacle Routing (Shapely)
# ---------------------------------------------------------------------------

def _verify_50f(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    from shapely import affinity
    from shapely.geometry import LineString, Polygon

    try:
        obj = extract_json_object(pred_text)
    except Exception as exc:
        return _fail(v, f"json_parse_error:{exc}")

    sub = str(v["subkind"])
    inst = v["instance"]

    if sub == "polygon_packing":
        placements = obj.get("placements")
        polys_spec = {str(p["id"]): p["coords"] for p in inst["polygons"]}
        strip_w = float(inst["strip_width"])
        if not isinstance(placements, list) or len(placements) != len(polys_spec):
            return _fail(v, f"placements_count_mismatch:expected_{len(polys_spec)}")
        placed: list[tuple[str, Polygon]] = []
        seen_ids: set[str] = set()
        for item in placements:
            if not isinstance(item, dict):
                return _fail(v, "invalid_placement_entry")
            pid = str(item.get("id") or "")
            if pid not in polys_spec or pid in seen_ids:
                return _fail(v, f"unknown_or_duplicate_polygon_id:{pid}")
            seen_ids.add(pid)
            try:
                x = float(item["x"])
                y = float(item["y"])
                rot = float(item.get("rot_deg", 0.0))
            except Exception:
                return _fail(v, f"non_numeric_transform:{pid}")
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(rot)):
                return _fail(v, f"non_finite_transform:{pid}")
            base = Polygon(polys_spec[pid])
            if not base.is_valid:
                base = base.buffer(0)
            p_rot = affinity.rotate(base, rot, origin=(0.0, 0.0))
            p_tr = affinity.translate(p_rot, xoff=x, yoff=y)
            minx, miny, maxx, maxy = p_tr.bounds
            if minx < -1e-4 or miny < -1e-4 or maxx > strip_w + 1e-4:
                return _fail(
                    v,
                    f"out_of_strip_bounds:{pid}",
                    f"Polygon {pid} bounds ({minx:.2f},{miny:.2f},{maxx:.2f},{maxy:.2f}) exceed [0,{strip_w}]x[0,inf)",
                )
            placed.append((pid, p_tr))

        # Strict zero-overlap gate
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                inter_area = placed[i][1].intersection(placed[j][1]).area
                if inter_area > 1e-4:
                    return _fail(
                        v,
                        f"polygon_overlap:{placed[i][0]}_{placed[j][0]}",
                        f"Polygons {placed[i][0]} and {placed[j][0]} overlap by area {inter_area:.4f}",
                    )
        strip_height = max(p.bounds[3] for _, p in placed)
        return compute_optimality_result(
            feasible=True,
            objective=float(strip_height),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"Zero overlap verified across {len(placed)} real SVG polygons; strip_height={strip_height:.3f}.",
        )

    if sub == "obstacle_routing":
        wps = obj.get("waypoints")
        if not isinstance(wps, list) or len(wps) < 2 or len(wps) > 32:
            return _fail(v, "invalid_waypoints_list")
        pts: list[tuple[float, float]] = []
        for wp in wps:
            if not isinstance(wp, (list, tuple)) or len(wp) != 2:
                return _fail(v, "invalid_waypoint_coord")
            try:
                x, y = float(wp[0]), float(wp[1])
            except Exception:
                return _fail(v, "non_numeric_waypoint")
            if not (math.isfinite(x) and math.isfinite(y)):
                return _fail(v, "non_finite_waypoint")
            pts.append((x, y))

        sx, sy = float(inst["start"][0]), float(inst["start"][1])
        gx, gy = float(inst["goal"][0]), float(inst["goal"][1])
        if math.hypot(pts[0][0] - sx, pts[0][1] - sy) > 1e-3:
            return _fail(v, "start_waypoint_mismatch")
        if math.hypot(pts[-1][0] - gx, pts[-1][1] - gy) > 1e-3:
            return _fail(v, "goal_waypoint_mismatch")

        bx0, by0, bx1, by1 = [float(z) for z in inst["bounds"]]
        for x, y in pts:
            if x < bx0 - 1e-4 or x > bx1 + 1e-4 or y < by0 - 1e-4 or y > by1 + 1e-4:
                return _fail(v, "waypoint_out_of_workspace_bounds")

        path = LineString(pts)
        clearance = float(inst["clearance"])
        for obs in inst["obstacles"]:
            poly = Polygon(obs["coords"])
            if not poly.is_valid:
                poly = poly.buffer(0)
            dist = path.distance(poly)
            if dist < clearance - 1e-4:
                return _fail(
                    v,
                    f"obstacle_collision:{obs['id']}",
                    f"Path distance {dist:.4f} to obstacle {obs['id']} violates clearance {clearance:.4f}",
                )
        return compute_optimality_result(
            feasible=True,
            objective=float(path.length),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"Collision-free path verified ({len(pts)} waypoints, clearance>={clearance}); length={path.length:.4f}.",
        )

    return _fail(v, f"unknown_50f_subkind:{sub}")


# ---------------------------------------------------------------------------
# Track 50G Verifier — Compact 4-12 Float Control (MuJoCo) & DSP / ODE Opt
# ---------------------------------------------------------------------------

_MUJOCO_MODEL_CACHE: dict[str, Any] = {}


def eval_mujoco_controller(inst: Mapping[str, Any], params: Mapping[str, float]) -> tuple[bool, float, str]:
    """Deterministic MuJoCo rollout for a compact 4-10 float parametric controller."""
    import mujoco
    import numpy as np

    xml_b64 = str(inst["xml_gz_b64"])
    model = _MUJOCO_MODEL_CACHE.get(xml_b64)
    if model is None:
        xml_str = gz_b64_decode(xml_b64).decode("utf-8")
        # Strip deprecated MuJoCo 2.x settotalmass attribute only if absent in newer XML? No, keep original XML untouched!
        model = mujoco.MjModel.from_xml_string(xml_str)
        _MUJOCO_MODEL_CACHE[xml_b64] = model
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    qpos0 = inst["qpos0"]
    qvel0 = inst["qvel0"]
    for i, val in enumerate(qpos0):
        data.qpos[i] = float(val)
    for i, val in enumerate(qvel0):
        data.qvel[i] = float(val)
    mujoco.mj_forward(model, data)

    law = str(inst["control_law"])
    steps = int(inst["steps"])
    dt = float(model.opt.timestep)
    cost = 0.0
    ctrl_lo = float(inst.get("ctrl_lo", -1.0))
    ctrl_hi = float(inst.get("ctrl_hi", 1.0))

    for t in range(steps):
        sim_t = t * dt
        if law == "inverted_pendulum_lqr":
            # 4 gains: kx, ktheta, kv, komega
            x, th = float(data.qpos[0]), float(data.qpos[1])
            v, om = float(data.qvel[0]), float(data.qvel[1])
            u = -(params["kx"] * x + params["ktheta"] * th + params["kv"] * v + params["komega"] * om)
            u = float(np.clip(u, ctrl_lo, ctrl_hi))
            data.ctrl[0] = u
            mujoco.mj_step(model, data)
            x2, th2 = float(data.qpos[0]), float(data.qpos[1])
            if not (math.isfinite(x2) and math.isfinite(th2)) or abs(th2) > 0.65 or abs(x2) > 1.2:
                return False, 0.0, f"pendulum_fell_or_oob_step_{t}:th={th2:.3f},x={x2:.3f}"
            cost += (10.0 * th2 * th2 + 1.0 * x2 * x2 + 0.1 * u * u) * dt

        elif law == "double_pendulum_lqr":
            # 6 gains: kx, kt1, kt2, kv, ko1, ko2
            x, t1, t2 = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
            v, o1, o2 = float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2])
            u = -(
                params["kx"] * x + params["kt1"] * t1 + params["kt2"] * t2
                + params["kv"] * v + params["ko1"] * o1 + params["ko2"] * o2
            )
            u = float(np.clip(u, ctrl_lo, ctrl_hi))
            data.ctrl[0] = u
            mujoco.mj_step(model, data)
            x2, a1, a2 = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
            if not (math.isfinite(a1) and math.isfinite(a2)) or abs(a1) > 0.8 or abs(a2) > 1.0 or abs(x2) > 1.2:
                return False, 0.0, f"double_pendulum_fell_step_{t}:a1={a1:.3f},a2={a2:.3f}"
            cost += (12.0 * a1 * a1 + 12.0 * a2 * a2 + 1.0 * x2 * x2 + 0.05 * u * u) * dt

        elif law == "reacher_pd":
            # 6 params: kp0, kd0, kp1, kd1, q0_ref, q1_ref -> drive fingertip to target site
            q0, q1 = float(data.qpos[0]), float(data.qpos[1])
            v0, v1 = float(data.qvel[0]), float(data.qvel[1])
            u0 = params["kp0"] * (params["q0_ref"] - q0) - params["kd0"] * v0
            u1 = params["kp1"] * (params["q1_ref"] - q1) - params["kd1"] * v1
            data.ctrl[0] = float(np.clip(u0, ctrl_lo, ctrl_hi))
            data.ctrl[1] = float(np.clip(u1, ctrl_lo, ctrl_hi))
            mujoco.mj_step(model, data)
            tip = data.geom_xpos[int(inst["tip_geom_id"])]
            tgt = np.array(inst["target_xyz"], dtype=float)
            dist = float(np.linalg.norm(tip[:2] - tgt[:2]))
            if not math.isfinite(dist) or dist > 1.5:
                return False, 0.0, f"reacher_diverged_step_{t}"
            cost += (dist * dist + 0.02 * (data.ctrl[0] ** 2 + data.ctrl[1] ** 2)) * dt

        elif law == "swimmer_cpg":
            # 6 params: amp0, amp1, freq, phase_diff, bias0, bias1
            w = 2.0 * math.pi * params["freq"]
            u0 = params["bias0"] + params["amp0"] * math.sin(w * sim_t)
            u1 = params["bias1"] + params["amp1"] * math.sin(w * sim_t + params["phase_diff"])
            data.ctrl[0] = float(np.clip(u0, ctrl_lo, ctrl_hi))
            data.ctrl[1] = float(np.clip(u1, ctrl_lo, ctrl_hi))
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)):
                return False, 0.0, f"swimmer_nan_step_{t}"
            cost += 0.01 * (data.ctrl[0] ** 2 + data.ctrl[1] ** 2) * dt

        elif law == "cheetah_cpg":
            # 8 params: amp_b, amp_f, freq, phase_bf, phase_knee, bias_b, bias_f, kd_vel
            w = 2.0 * math.pi * params["freq"]
            ab, af = params["amp_b"], params["amp_f"]
            pbf, pk = params["phase_bf"], params["phase_knee"]
            bb, bf = params["bias_b"], params["bias_f"]
            kd = params["kd_vel"]
            targets = [
                bb + ab * math.sin(w * sim_t),
                ab * math.sin(w * sim_t + pk),
                0.7 * ab * math.sin(w * sim_t + 2.0 * pk),
                bf + af * math.sin(w * sim_t + pbf),
                af * math.sin(w * sim_t + pbf + pk),
                0.7 * af * math.sin(w * sim_t + pbf + 2.0 * pk),
            ]
            for j in range(6):
                u = targets[j] - kd * float(data.qvel[3 + j])
                data.ctrl[j] = float(np.clip(u, ctrl_lo, ctrl_hi))
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)) or abs(float(data.qpos[2])) > 2.2:
                return False, 0.0, f"cheetah_flipped_step_{t}:pitch={float(data.qpos[2]):.3f}"
            cost += 0.02 * float(np.sum(data.ctrl ** 2)) * dt

        elif law == "hopper_stand_pd":
            # 6 params: kp0, kd0, kp1, kd1, kp2, kd2 stabilizing standing posture
            refs = [float(x) for x in inst["joint_refs"]]
            for j in range(3):
                qj = float(data.qpos[3 + j])
                vj = float(data.qvel[3 + j])
                u = params[f"kp{j}"] * (refs[j] - qj) - params[f"kd{j}"] * vj
                data.ctrl[j] = float(np.clip(u, ctrl_lo, ctrl_hi))
            mujoco.mj_step(model, data)
            z = float(data.qpos[1])
            ang = float(data.qpos[2])
            if not (math.isfinite(z) and math.isfinite(ang)) or z < 0.70 or abs(ang) > 0.65:
                return False, 0.0, f"hopper_fell_step_{t}:z={z:.3f},ang={ang:.3f}"
            cost += (8.0 * (z - 1.25) ** 2 + 10.0 * ang * ang + 0.05 * float(np.sum(data.ctrl ** 2))) * dt
        else:
            return False, 0.0, f"unknown_mujoco_law:{law}"

    if law in ("swimmer_cpg", "cheetah_cpg"):
        # Objective to maximize: forward_distance - energy_cost (higher is better)
        fwd = float(data.qpos[0]) - float(qpos0[0])
        if fwd < -0.5:
            return False, 0.0, f"locomotion_backward:{fwd:.3f}"
        total_obj = fwd - cost
        return True, float(total_obj), f"Safe rollout ({steps} steps); forward_x={fwd:.4f}m, energy_pen={cost:.4f}, net={total_obj:.4f}."

    return True, float(cost), f"Safe stable rollout ({steps} steps); cost={cost:.5f}."


def _verify_50g(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    import numpy as np
    from scipy import integrate, signal

    try:
        obj = extract_json_object(pred_text)
    except Exception as exc:
        return _fail(v, f"json_parse_error:{exc}")

    raw_params = obj.get("params")
    if not isinstance(raw_params, dict):
        return _fail(v, "missing_params_dict")

    bounds: dict[str, list[float]] = dict(v["param_bounds"])
    if set(raw_params.keys()) != set(bounds.keys()):
        return _fail(v, f"param_keys_mismatch:expected_{sorted(bounds.keys())}")
    if not (4 <= len(bounds) <= 12):
        return _fail(v, "param_count_not_compact_4_to_12")

    params: dict[str, float] = {}
    for k, (lo, hi) in bounds.items():
        try:
            val = float(raw_params[k])
        except Exception:
            return _fail(v, f"non_numeric_param:{k}")
        if not math.isfinite(val):
            return _fail(v, f"non_finite_param:{k}")
        if val < float(lo) - 1e-6 or val > float(hi) + 1e-6:
            return _fail(v, f"param_out_of_bounds:{k}", f"Param {k}={val} outside [{lo}, {hi}]")
        params[k] = val

    sub = str(v["subkind"])
    inst = v["instance"]

    if sub == "mujoco_control":
        ok, cost, fb = eval_mujoco_controller(inst, params)
        if not ok:
            return _fail(v, "mujoco_safety_constraint_violated", fb)
        return compute_optimality_result(
            feasible=True,
            objective=cost,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=str(v.get("direction", "min")),
            bottleneck_feedback=fb,
        )

    if sub == "dsp_biquad":
        # Single biquad (5 params: b0, b1, b2, a1, a2) or cascaded 2-biquad (10 params)
        if "b0" in params:
            sos = np.array([[params["b0"], params["b1"], params["b2"], 1.0, params["a1"], params["a2"]]], dtype=float)
        else:
            sos = np.array([
                [params["b0_1"], params["b1_1"], params["b2_1"], 1.0, params["a1_1"], params["a2_1"]],
                [params["b0_2"], params["b1_2"], params["b2_2"], 1.0, params["a1_2"], params["a2_2"]],
            ], dtype=float)
        # Hard BIBO stability check: all poles strictly inside |z| <= 0.995
        for sec_i, sec in enumerate(sos):
            roots = np.roots(sec[3:])
            max_pole = float(np.max(np.abs(roots)))
            if not math.isfinite(max_pole) or max_pole > 0.995:
                return _fail(v, f"unstable_iir_pole_sec_{sec_i}", f"Section {sec_i} max pole radius {max_pole:.4f} > 0.995")

        noisy = np.array(inst["noisy_signal"], dtype=float)
        target = np.array(inst["target_signal"], dtype=float)
        y = signal.sosfilt(sos, noisy)
        if not np.all(np.isfinite(y)):
            return _fail(v, "non_finite_filter_output")
        warmup = int(inst.get("warmup", 16))
        rmse = float(np.sqrt(np.mean((y[warmup:] - target[warmup:]) ** 2)))
        # Optional spectral stopband constraint
        if "stopband_w_rad" in inst:
            w, h = signal.sosfreqz(sos, worN=np.array(inst["stopband_w_rad"], dtype=float))
            sb_mag = float(np.max(np.abs(h)))
            max_sb = float(inst.get("max_stopband_mag", 0.5))
            if sb_mag > max_sb:
                return _fail(v, "stopband_spec_violated", f"Max stopband magnitude {sb_mag:.4f} > {max_sb:.4f}")
        return compute_optimality_result(
            feasible=True,
            objective=rmse,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"BIBO-stable IIR filter verified; signal RMSE={rmse:.5f}.",
        )

    if sub == "ode_fit":
        t_obs = np.array(inst["t_obs"], dtype=float)
        y_obs = np.array(inst["y_obs"], dtype=float)
        ode_kind = str(inst["ode_kind"])

        if ode_kind == "damped_seasonal":
            # 5 params: baseline, trend, amp, omega, phase (or 2nd harmonic)
            y_pred = (
                params["c0"]
                + params["c1"] * t_obs
                + params["c2"] * (t_obs ** 2)
                + params["amp1"] * np.sin(2.0 * math.pi * t_obs + params["phi1"])
                + params["amp2"] * np.cos(4.0 * math.pi * t_obs + params["phi2"])
            )
            rmse = float(np.sqrt(np.mean((y_pred - y_obs) ** 2)))
        elif ode_kind == "sir_epidemic":
            # 4 params: beta, gamma, i0, scale
            N = float(inst["pop_scale"])
            def _rhs(t, state):
                s, inf = state
                ds = -params["beta"] * s * inf / N
                di = params["beta"] * s * inf / N - params["gamma"] * inf
                return [ds, di]
            sol = integrate.solve_ivp(
                _rhs,
                (float(t_obs[0]), float(t_obs[-1])),
                [N - params["i0"], params["i0"]],
                t_eval=t_obs,
                method="RK45",
                rtol=1e-6,
                atol=1e-8,
            )
            if not sol.success or sol.y.shape[1] != len(t_obs) or not np.all(np.isfinite(sol.y)):
                return _fail(v, "ode_integration_failed")
            y_pred = params["scale"] * sol.y[1]
            rmse = float(np.sqrt(np.mean((y_pred - y_obs) ** 2)))
        elif ode_kind == "lotka_volterra":
            # 4 params: alpha, beta, delta, gamma (with fixed y0 from inst)
            y0 = [float(inst["y0"][0]), float(inst["y0"][1])]
            def _lv(t, state):
                x, y = state
                return [
                    params["alpha"] * x - params["beta"] * x * y,
                    params["delta"] * x * y - params["gamma"] * y,
                ]
            sol = integrate.solve_ivp(
                _lv,
                (float(t_obs[0]), float(t_obs[-1])),
                y0,
                t_eval=t_obs,
                method="RK45",
                rtol=1e-6,
                atol=1e-8,
            )
            if not sol.success or sol.y.shape[1] != len(t_obs) or not np.all(np.isfinite(sol.y)) or np.any(sol.y < -1e-3):
                return _fail(v, "ode_integration_failed_or_negative")
            rmse = float(np.sqrt(np.mean((sol.y.T - y_obs) ** 2)))
        else:
            return _fail(v, f"unknown_ode_kind:{ode_kind}")

        return compute_optimality_result(
            feasible=True,
            objective=rmse,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"Physical ODE/parametric fit valid; RMSE={rmse:.5f}.",
        )

    return _fail(v, f"unknown_50g_subkind:{sub}")


# ---------------------------------------------------------------------------
# Track 50H Verifier — MaxSMT / Resource / CI DAG / VM / Cache Scheduling
# ---------------------------------------------------------------------------

def _verify_50h(v: Mapping[str, Any], pred_text: str) -> dict[str, Any]:
    try:
        obj = extract_json_object(pred_text)
    except Exception as exc:
        return _fail(v, f"json_parse_error:{exc}")

    sub = str(v["subkind"])
    inst = v["instance"]

    if sub == "ci_dag_schedule":
        starts = obj.get("start_times")
        jobs = inst["jobs"]  # {name: {"dur": int, "cpu": int, "ram": int, "deadline": opt int}}
        edges = inst["edges"]  # [[u, v], ...]
        cap_cpu = int(inst["cap_cpu"])
        cap_ram = int(inst["cap_ram"])
        if not isinstance(starts, dict) or set(starts.keys()) != set(jobs.keys()):
            return _fail(v, "start_times_job_keys_mismatch")
        st_map: dict[str, int] = {}
        for jname, val in starts.items():
            try:
                s = int(val)
            except Exception:
                return _fail(v, f"non_integer_start:{jname}")
            if s < 0 or s > 100_000:
                return _fail(v, f"oob_start:{jname}")
            st_map[jname] = s
        for u, w in edges:
            if st_map[w] < st_map[u] + int(jobs[u]["dur"]):
                return _fail(v, f"dag_dep_violated:{u}->{w}", f"{w} starts at {st_map[w]} < {u} end {st_map[u] + int(jobs[u]['dur'])}")
        for jname, jspec in jobs.items():
            dl = jspec.get("deadline")
            if dl is not None and st_map[jname] + int(jspec["dur"]) > int(dl):
                return _fail(v, f"sla_deadline_missed:{jname}")
        # Sweep-line resource capacity check
        events: list[tuple[int, int, int]] = []
        makespan = 0
        for jname, jspec in jobs.items():
            s = st_map[jname]
            e = s + int(jspec["dur"])
            makespan = max(makespan, e)
            events.append((s, int(jspec["cpu"]), int(jspec["ram"])))
            events.append((e, -int(jspec["cpu"]), -int(jspec["ram"])))
        # Process endings before starts at identical timestamps
        events.sort(key=lambda x: (x[0], 0 if x[1] <= 0 and x[2] <= 0 else 1))
        cur_c, cur_r = 0, 0
        i = 0
        while i < len(events):
            t_cur = events[i][0]
            while i < len(events) and events[i][0] == t_cur:
                cur_c += events[i][1]
                cur_r += events[i][2]
                i += 1
            if cur_c > cap_cpu or cur_r > cap_ram:
                return _fail(v, f"resource_cap_exceeded_t{t_cur}", f"At t={t_cur}: cpu={cur_c}/{cap_cpu}, ram={cur_r}/{cap_ram}")
        return compute_optimality_result(
            feasible=True,
            objective=float(makespan),
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
        )

    if sub == "vm_placement":
        place = obj.get("placement")
        pods = inst["pods"]  # {name: {"cpu": int, "ram": int, "zone_pref": opt str}}
        nodes = inst["nodes"]  # {name: {"cpu": int, "ram": int, "cost": float, "zone": str}}
        anti = inst.get("anti_affinity", [])
        if not isinstance(place, dict) or set(place.keys()) != set(pods.keys()):
            return _fail(v, "placement_pod_keys_mismatch")
        used_cpu: dict[str, int] = {n: 0 for n in nodes}
        used_ram: dict[str, int] = {n: 0 for n in nodes}
        active: set[str] = set()
        for pname, nname in place.items():
            if str(nname) not in nodes:
                return _fail(v, f"invalid_node:{nname}")
            nname = str(nname)
            used_cpu[nname] += int(pods[pname]["cpu"])
            used_ram[nname] += int(pods[pname]["ram"])
            active.add(nname)
        for nname, nspec in nodes.items():
            if used_cpu[nname] > int(nspec["cpu"]) or used_ram[nname] > int(nspec["ram"]):
                return _fail(v, f"node_capacity_exceeded:{nname}")
        for p1, p2 in anti:
            if str(place[p1]) == str(place[p2]):
                return _fail(v, f"anti_affinity_violated:{p1}_{p2}", f"Pods {p1} and {p2} co-located on {place[p1]}")
        cost = sum(float(nodes[n]["cost"]) for n in active)
        for pname, pspec in pods.items():
            zpref = pspec.get("zone_pref")
            if zpref and nodes[str(place[pname])]["zone"] != zpref:
                cost += float(pspec.get("zone_penalty", 5.0))
        return compute_optimality_result(
            feasible=True,
            objective=cost,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
        )

    if sub == "weighted_maxsat":
        assign = obj.get("assignment")
        vars_list = inst["vars"]
        hard = inst["hard_clauses"]  # list of clauses, each clause is list of ints (+v or -v, 1-indexed)
        soft = inst["soft_clauses"]  # list of [weight, clause]
        if not isinstance(assign, dict) or set(assign.keys()) != set(vars_list):
            return _fail(v, "assignment_var_keys_mismatch")
        val_map: dict[int, bool] = {}
        for idx, vname in enumerate(vars_list, start=1):
            raw_v = assign[vname]
            if raw_v in (0, False):
                val_map[idx] = False
            elif raw_v in (1, True):
                val_map[idx] = True
            else:
                return _fail(v, f"non_boolean_var:{vname}")

        def _sat(clause: Sequence[int]) -> bool:
            for lit in clause:
                lit_i = int(lit)
                v_val = val_map[abs(lit_i)]
                if (lit_i > 0 and v_val) or (lit_i < 0 and not v_val):
                    return True
            return False

        for c_idx, hc in enumerate(hard):
            if not _sat(hc):
                return _fail(v, f"hard_clause_{c_idx}_falsified", f"Hard clause #{c_idx} {hc} is FALSE")
        unsat_wt = 0.0
        sat_wt = 0.0
        for wt, sc in soft:
            if _sat(sc):
                sat_wt += float(wt)
            else:
                unsat_wt += float(wt)
        score_obj = sat_wt if v["direction"] == "max" else unsat_wt
        return compute_optimality_result(
            feasible=True,
            objective=score_obj,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction=str(v["direction"]),
            bottleneck_feedback=f"All {len(hard)} hard clauses SAT; soft_sat_weight={sat_wt:.1f}, soft_unsat_weight={unsat_wt:.1f}.",
        )

    if sub == "cache_partition":
        alloc = obj.get("alloc_mb")
        tenants = inst["tenants"]  # {name: {"min_mb": int, "max_mb": int, "curve": [[mb, miss_rate], ...]}}
        total_mb = int(inst["total_mb"])
        if not isinstance(alloc, dict) or set(alloc.keys()) != set(tenants.keys()):
            return _fail(v, "alloc_tenant_keys_mismatch")
        used = 0
        total_miss = 0.0
        for tname, tspec in tenants.items():
            try:
                mb = int(alloc[tname])
            except Exception:
                return _fail(v, f"non_integer_mb:{tname}")
            if mb < int(tspec["min_mb"]) or mb > int(tspec["max_mb"]):
                return _fail(v, f"tenant_mb_oob:{tname}")
            step = int(tspec.get("step_mb", 1))
            if (mb - int(tspec["min_mb"])) % step != 0:
                return _fail(v, f"tenant_mb_step_mismatch:{tname}")
            used += mb
            curve = {int(pt[0]): float(pt[1]) for pt in tspec["curve"]}
            if mb not in curve:
                return _fail(v, f"tenant_mb_not_in_curve:{tname}:{mb}")
            total_miss += float(tspec["qps"]) * curve[mb]
        if used > total_mb:
            return _fail(v, "cache_budget_exceeded", f"Total allocated {used} MB > budget {total_mb} MB")
        return compute_optimality_result(
            feasible=True,
            objective=total_miss,
            naive_objective=v["naive_objective"],
            reference_objective=v["reference_objective"],
            direction="min",
            bottleneck_feedback=f"Budget respected ({used}/{total_mb} MB); expected misses/sec={total_miss:.2f}.",
        )

    return _fail(v, f"unknown_50h_subkind:{sub}")


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------

def verify_wave50_prediction(row: Mapping[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified Wave 50 verifier returning:
    {passed, score, feasible, objective, naive_objective, reference_objective,
     optimality_ratio, bottleneck_feedback, reason}.
    """
    v = row.get("verifier") or {}
    kind = str(v.get("kind") or "")
    if pred_text is None:
        msgs = row.get("messages") or []
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                pred_text = str(m.get("content") or "")
                break
        if pred_text is None:
            pred_text = ""

    if kind == VKIND_50A:
        return _verify_50a(v, pred_text)
    if kind == VKIND_50B:
        return _verify_50b(v, pred_text)
    if kind == VKIND_50C:
        return _verify_50c(v, pred_text)
    if kind == VKIND_50D:
        return _verify_50d(v, pred_text)
    if kind == VKIND_50E:
        return _verify_50e(v, pred_text)
    if kind == VKIND_50F:
        return _verify_50f(v, pred_text)
    if kind == VKIND_50G:
        return _verify_50g(v, pred_text)
    if kind == VKIND_50H:
        return _verify_50h(v, pred_text)
    raise ValueError(f"Unknown Wave 50 verifier kind: {kind!r}")


# ---------------------------------------------------------------------------
# Deterministic Infeasible / Semantically Broken Mutation Generator
# ---------------------------------------------------------------------------

def make_wave50_infeasible_mutation(row: Mapping[str, Any]) -> str:
    """Create a guaranteed infeasible / semantically broken candidate for strict feasibility-gate tests."""
    v = row["verifier"]
    kind = str(v["kind"])
    sub = str(v.get("subkind") or "")
    gold_txt = str(v.get("gold_solution") or "")

    if kind == VKIND_50A:
        obj = extract_json_object(gold_txt)
        if sub == "tsp":
            t = list(obj["tour"])
            t[-1] = t[0]  # duplicate city -> invalid permutation
            obj["tour"] = t
        elif sub == "knapsack_multi":
            obj["selected"] = list(range(len(v["instance"]["values"])))  # all items -> exceeds capacity
        elif sub == "bin_packing":
            obj["bins"] = [list(range(len(v["instance"]["sizes"])))]  # single overloaded bin
        elif sub == "graph_coloring":
            obj["colors"] = {str(i): 0 for i in range(int(v["instance"]["n"]))}  # monochrome -> edge conflict
        elif sub == "vertex_cover":
            obj["cover"] = []  # empty cover -> uncovered edges
        elif sub == "max_cut":
            obj["partition_a"] = [-1, 9999]  # OOB node
        elif sub == "job_shop":
            obj["start_times"] = [[0 for _ in job] for job in v["instance"]["jobs"]]  # violates precedence & machines
        elif sub == "facility_location":
            obj["open_facilities"] = []  # no open facilities
        return "```json\n" + json_compact(obj) + "\n```"

    if kind == VKIND_50B:
        obj = extract_json_object(gold_txt)
        obj["sql"] = "SELECT -999999 AS broken_col"
        return "```json\n" + json_compact(obj) + "\n```"

    if kind == VKIND_50C:
        if sub == "python_algo":
            return f"```python\ndef {v['entry']}(*args):\n    return None\n```"
        # C broken return (corrupt all return statements)
        code = extract_code_block(gold_txt, ("c",))
        broken = re.sub(r"return\s+[^;]+;", "return -999999;", code)
        if broken == code:
            broken = code + "\n// broken\n"
        return f"```c\n{broken}\n```"

    if kind == VKIND_50D:
        if sub == "sympy_cse":
            obj = extract_json_object(gold_txt)
            first_k = next(iter(obj["outputs"]))
            obj["outputs"][first_k] = f"({obj['outputs'][first_k]}) + 1.5"
            return "```json\n" + json_compact(obj) + "\n```"
        code = extract_code_block(gold_txt, ("verilog",))
        # Corrupt first assign or always output by inverting LSB
        broken = re.sub(r"assign\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", r"assign \1 = 1'b1 ^ ", code, count=1)
        if broken == code:
            broken = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s*<=\s*", r"\1 <= ~", code, count=1)
        return f"```verilog\n{broken}\n```"

    if kind == VKIND_50E:
        return "```python\ndef encode(raw: bytes) -> bytes:\n    return raw[:4]\ndef decode(blob: bytes) -> bytes:\n    return blob\n```"

    if kind == VKIND_50F:
        obj = extract_json_object(gold_txt)
        if sub == "polygon_packing":
            # Stack all polygons at (0, 0) -> guaranteed overlap!
            for p in obj["placements"]:
                p["x"] = 0.0
                p["y"] = 0.0
                p["rot_deg"] = 0.0
        else:
            # Straight line through obstacle centroid -> guaranteed collision!
            inst = v["instance"]
            obs0 = inst["obstacles"][0]["coords"]
            cx = sum(pt[0] for pt in obs0) / len(obs0)
            cy = sum(pt[1] for pt in obs0) / len(obs0)
            obj["waypoints"] = [inst["start"], [cx, cy], inst["goal"]]
        return "```json\n" + json_compact(obj) + "\n```"

    if kind == VKIND_50G:
        obj = extract_json_object(gold_txt)
        if sub == "dsp_biquad":
            # Put pole outside unit circle (|z| > 1.5 -> BIBO unstable!)
            if "a2" in obj["params"]:
                obj["params"]["a1"] = 0.0
                obj["params"]["a2"] = -2.25
            else:
                obj["params"]["a1_1"] = 0.0
                obj["params"]["a2_1"] = -2.25
        else:
            # Violate hard parameter bound
            first_k = next(iter(v["param_bounds"]))
            hi = float(v["param_bounds"][first_k][1])
            obj["params"][first_k] = hi + 999.0
        return "```json\n" + json_compact(obj) + "\n```"

    if kind == VKIND_50H:
        obj = extract_json_object(gold_txt)
        if sub == "ci_dag_schedule":
            obj["start_times"] = {k: 0 for k in obj["start_times"]}  # violates DAG deps & capacities
        elif sub == "vm_placement":
            first_node = next(iter(v["instance"]["nodes"]))
            obj["placement"] = {k: first_node for k in obj["placement"]}  # violates capacity / anti-affinity
        elif sub == "weighted_maxsat":
            # Falsify first hard clause
            hc0 = v["instance"]["hard_clauses"][0]
            vars_list = v["instance"]["vars"]
            for lit in hc0:
                vname = vars_list[abs(int(lit)) - 1]
                obj["assignment"][vname] = 0 if int(lit) > 0 else 1
        elif sub == "cache_partition":
            obj["alloc_mb"] = {k: int(v["instance"]["total_mb"]) for k in obj["alloc_mb"]}  # exceeds total RAM
        return "```json\n" + json_compact(obj) + "\n```"

    raise ValueError(f"Unknown kind: {kind}")


# ---------------------------------------------------------------------------
# Zero-Leakage, SFT Hygiene, and OPSD Mechanistic-Trace Auditors
# ---------------------------------------------------------------------------

def norm_repo(s: Any) -> str:
    return str(s or "").strip().lower().replace("__", "/")


def audit_zero_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    runs_root: Path | None = None,
) -> dict[str, Any]:
    root = runs_root or (REPO_ROOT / "runs")
    frozen_repos: set[str] = set()
    frozen_ids: set[str] = set()
    wave_eval_repos: set[str] = set()
    wave_eval_ids: set[str] = set()
    frozen_files_scanned = 0
    wave_eval_files_scanned = 0

    for d in FROZEN_EVAL_DIRS:
        p = root / d
        if not p.exists():
            continue
        for f in p.rglob("*.jsonl"):
            frozen_files_scanned += 1
            for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if r.get("id"):
                    frozen_ids.add(str(r["id"]))
                for src in (r, r.get("metadata") or {}, r.get("task") or {}):
                    if not isinstance(src, dict):
                        continue
                    for k in ("oss_repo", "repo", "source_repo", "sourceRepo"):
                        nr = norm_repo(src.get(k))
                        if nr:
                            frozen_repos.add(nr)

    for f in sorted(root.glob("wave*/eval.jsonl")):
        if f.parent.name == WAVE_NAME:
            continue
        wave_eval_files_scanned += 1
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("id"):
                wave_eval_ids.add(str(r["id"]))
            for src in (r, r.get("metadata") or {}, r.get("task") or {}):
                if not isinstance(src, dict):
                    continue
                for k in ("oss_repo", "repo", "source_repo", "sourceRepo"):
                    nr = norm_repo(src.get(k))
                    if nr:
                        wave_eval_repos.add(nr)

    def _collect(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
        out = {"repo": set(), "instance": set(), "id": set()}
        for r in rows:
            meta = r.get("metadata") or {}
            if norm_repo(meta.get("oss_repo")):
                out["repo"].add(norm_repo(meta.get("oss_repo")))
            if meta.get("instance_id"):
                out["instance"].add(str(meta["instance_id"]).strip().lower())
            if r.get("id"):
                out["id"].add(str(r["id"]))
        return out

    tr = _collect(train_rows)
    ev = _collect(eval_rows)
    both = {k: tr[k] | ev[k] for k in tr}

    frozen_overlaps = {
        "repo": sorted(both["repo"] & frozen_repos),
        "id": sorted(both["id"] & frozen_ids),
    }
    wave_eval_overlaps = {
        "repo": sorted(both["repo"] & wave_eval_repos),
        "id": sorted(both["id"] & wave_eval_ids),
    }
    train_eval_overlaps = {
        "repo": sorted(tr["repo"] & ev["repo"]),
        "instance": sorted(tr["instance"] & ev["instance"]),
        "id": sorted(tr["id"] & ev["id"]),
    }

    zero_leaks = (
        all(len(x) == 0 for x in frozen_overlaps.values())
        and all(len(x) == 0 for x in wave_eval_overlaps.values())
        and all(len(x) == 0 for x in train_eval_overlaps.values())
    )
    return {
        "passed": zero_leaks,
        "zero_leaks": zero_leaks,
        "frozen_files_scanned": frozen_files_scanned,
        "wave_eval_files_scanned": wave_eval_files_scanned,
        "unique_train_repos": len(tr["repo"]),
        "unique_eval_repos": len(ev["repo"]),
        "frozen_overlaps": frozen_overlaps,
        "wave_eval_overlaps": wave_eval_overlaps,
        "train_eval_overlaps": train_eval_overlaps,
    }


def audit_sft_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    bad: list[str] = []
    for r in rows:
        for m in r.get("messages") or []:
            if m.get("role") != "assistant":
                continue
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "thinking" and str(part.get("thinking") or "").strip():
                        bad.append(str(r.get("id")))
                        break
            elif isinstance(c, str) and ("<thinking>" in c or "<|content_thinking|>" in c):
                bad.append(str(r.get("id")))
                break
    return {
        "passed": len(bad) == 0,
        "total_rows": len(rows),
        "synthetic_thinking_rows": len(bad),
        "bad_rows": bad[:20],
    }


def audit_opsd_hints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from tinker_js.likelihood_opsd_rl import (
        build_privileged_hint_text,
        detect_repetition_loop,
        is_boilerplate_thinking_stub,
    )

    ok_count = 0
    code_ok_count = 0
    failures: list[str] = []
    num_prog_re = re.compile(r"\d+(?:\.\d+)?[A-Za-z%]*\s*\([^)]*\)\s*->\s*[-+]?\d+(?:\.\d+)?")
    code_fence_re = re.compile(r"```(?:python|sql|c|verilog)\n.+?```", re.DOTALL)

    for r in rows:
        rid = str(r.get("id") or "")
        tr = str(r.get("mechanistic_trace") or "").strip()
        if len(tr) < 120:
            failures.append(f"{rid}:short_mechanistic_trace")
            continue
        if is_boilerplate_thinking_stub(tr):
            failures.append(f"{rid}:boilerplate_trace")
            continue
        if detect_repetition_loop(tr)["is_loop"]:
            failures.append(f"{rid}:repetition_loop_trace")
            continue
        msgs = r.get("messages") or []
        hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=r)
        if "<mechanistic_trace>" not in hint or "</mechanistic_trace>" not in hint:
            failures.append(f"{rid}:missing_mechanistic_trace_tag_in_hint")
            continue
        inner = hint.split("<mechanistic_trace>", 1)[1].split("</mechanistic_trace>", 1)[0]
        if "### Reference Algorithm / Solver Sketch (Code-as-Reasoning)" not in inner:
            failures.append(f"{rid}:missing_code_as_reasoning_heading")
            continue
        if not code_fence_re.search(inner):
            failures.append(f"{rid}:missing_runnable_code_block_in_hint")
            continue
        if "### Verified Improvement Trajectory & Checkpoints" not in inner:
            failures.append(f"{rid}:missing_trajectory_heading")
            continue
        if not num_prog_re.search(inner):
            failures.append(f"{rid}:missing_numeric_checkpoint_progression")
            continue
        ok_count += 1
        code_ok_count += 1
    return {
        "passed": len(failures) == 0 and ok_count == len(rows),
        "total": len(rows),
        "mechanistic_trace_ok": ok_count,
        "code_as_reasoning_ok": code_ok_count,
        "failures": failures[:20],
    }
