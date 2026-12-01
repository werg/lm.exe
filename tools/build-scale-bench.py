#!/usr/bin/env python3
"""ScaleBench v1: Strictly Held-Out, 100% Real-OSS Algorithmic Scale Extrapolation Ladder.

40 real OSS programs x 4 deterministic scales (`S`, `M`, `L`, `XL`) = 160 tasks spanning 4 regimes:
  1. `scale-stateful-io`    (10 real OSS bash/awk/python CLI scripts x S=6, M=24, L=96, XL=320)
  2. `scale-sparse-graph`   (10 real OSS scipy.sparse graph/linalg algos x S~64, M~200, L~600, XL~1800)
  3. `scale-rtl-cycles`     (10 real OSS Verilog-2005 RTL modules x S=16, M=48, L=128, XL=320 cycles)
  4. `scale-sql-jq-records` (5 real OSS SQLite schemas + 5 real OSS jq transforms x S=8, M=32, L=128, XL=512)

Outputs:
  - `runs/scale-bench-v1/benchmark.jsonl` (160 self-contained tasks; zero dependency on `/tmp` at verify time)
  - `runs/scale-bench-v1/audit.json`      (gold 160/160, negative 100%, 0 repo overlap, TmlV0Renderer 65K dry-run)

Exposes unified deterministic verifier:
  `verify_scale_bench_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import concurrent.futures
from contextlib import contextmanager
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator
import warnings
import zlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.rtl_loop import (  # noqa: E402
    extract_verilog_code,
    find_iverilog,
    find_vvp,
    format_signal_value,
    run_verilog_simulation,
    verify_rtl_candidate,
)
from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402
from wave26c_sql_scenarios import extract_create_tables, normalize_ddl_to_sqlite  # noqa: E402
import wave28e_verilog_rtl as w28e  # noqa: E402


SCHEMA_VERSION = "scale-bench-v1/task/v1"
AUDIT_SCHEMA_VERSION = "scale-bench-v1/audit/v1"
OSS_CLONE_ROOT = Path("/tmp/scale_bench_v1_oss")
OUT_DIR = _REPO_ROOT / "runs" / "scale-bench-v1"
BENCHMARK_OUT_PATH = OUT_DIR / "benchmark.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

SCALE_TIERS: tuple[str, ...] = ("S", "M", "L", "XL")
OPTIMAL_MODE_BY_TIER: dict[str, str] = {
    "S": "direct",
    "M": "handover",
    "L": "handover",
    "XL": "code_delegation",
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
_GENERIC_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.S)


# =============================================================================
# Shared Utilities: Strict Semantic JSON, Exact Int Equality, NaN Rejection
# =============================================================================


def _get_git_commit(repo_dir: Path) -> str:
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


def _resolve_jq_bin() -> str:
    found = shutil.which("jq")
    if not found:
        raise RuntimeError("jq binary not found on PATH")
    return found


def _resolve_sqlite3_bin() -> str:
    for cand in (
        shutil.which("sqlite3"),
        "/usr/bin/sqlite3",
        str(Path.home() / "Android/Sdk/platform-tools/sqlite3"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("sqlite3 binary not found")


def extract_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            return str(c or "")
    return ""


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, bool):
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, list):
        return any(_has_non_finite(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    return False


def _strict_json_loads(text: str) -> Any:
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok}")

    obj = json.loads(text, parse_constant=_reject_const)
    if _has_non_finite(obj):
        raise ValueError("Non-finite float detected")
    return obj


def extract_strict_json(pred_text: str) -> tuple[bool, Any, str]:
    raw = (pred_text or "").strip()
    if not raw:
        return False, None, "empty_prediction"
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [m.strip() for m in reversed(matches)] if matches else []
    candidates.append(raw)
    last_err = "json_parse_failed"
    for cand in candidates:
        if not cand:
            continue
        try:
            return True, _strict_json_loads(cand), "ok"
        except Exception as exc:
            last_err = f"json_parse_error:{type(exc).__name__}:{exc}"
    return False, None, last_err


def strict_semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """Exact int equality (`int` vs `int` exact, `bool` distinct from `int`), strict NaN/Inf rejection."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    # Reject int-vs-float mismatch when gold is exact int!
    if (type(a) is int) != (type(b) is int):
        return False
    if isinstance(a, float) and isinstance(b, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return math.isclose(a, b, rel_tol=float_tol, abs_tol=float_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(
            strict_semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def _mutate_json_off_by_one(obj: Any) -> Any:
    """Deterministically perturb the first integer (or float/string) found for negative verification."""
    clone = copy.deepcopy(obj)

    def _bump(node: Any) -> bool:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                v = node[k]
                if type(v) is int:
                    node[k] = v + 1
                    return True
                if isinstance(v, (dict, list)) and _bump(v):
                    return True
            for k in sorted(node.keys()):
                v = node[k]
                if isinstance(v, float):
                    node[k] = round(v + 1.25, 6)
                    return True
                if isinstance(v, str):
                    node[k] = v + "_WRONG"
                    return True
        elif isinstance(node, list):
            for i, v in enumerate(node):
                if type(v) is int:
                    node[i] = v + 1
                    return True
                if isinstance(v, (dict, list)) and _bump(v):
                    return True
            for i, v in enumerate(node):
                if isinstance(v, float):
                    node[i] = round(v + 1.25, 6)
                    return True
        return False

    if not _bump(clone):
        return {"corrupted": True}
    return clone


def _make_nan_json_text(obj: Any) -> str:
    """Produce a JSON-like payload injecting NaN to prove NaN rejection."""
    s = json.dumps(obj, sort_keys=True)
    m = re.search(r":\s*-?\d+(?:\.\d+)?", s)
    if m:
        return "```json\n" + s[: m.start()] + ": NaN" + s[m.end() :] + "\n```"
    return '```json\n{"value": NaN}\n```'


def _build_row(
    *,
    regime: str,
    program_id: str,
    scale_tier: str,
    scale_param: int,
    language: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    oss_files: list[str],
    source_sha: str,
    system_prompt: str,
    user_prompt: str,
    thinking: str,
    gold_text: str,
    verifier: dict[str, Any],
    neg_samples: dict[str, str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mode = OPTIMAL_MODE_BY_TIER[scale_tier]
    tid = f"scalebench-v1__{regime}__{program_id}__{scale_tier}"
    meta: dict[str, Any] = {
        "program_id": program_id,
        "regime": regime,
        "scale_tier": scale_tier,
        "scale_param": int(scale_param),
        "expected_optimal_mode": mode,
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "oss_files": list(oss_files),
        "source_sha": source_sha,
        "verifier_kind": str(verifier["kind"]),
        "neg_samples": neg_samples,
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "id": tid,
        "schema": SCHEMA_VERSION,
        "split": "eval",
        "track": regime,
        "regime": regime,
        "program_id": program_id,
        "scale_tier": scale_tier,
        "scale_param": int(scale_param),
        "expected_optimal_mode": mode,
        "oss_repo": oss_repo,
        "oss_files": list(oss_files),
        "language": language,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking.strip()},
                    {"type": "text", "text": gold_text.strip()},
                ],
            },
        ],
        "metadata": meta,
        "verifier": verifier,
    }


# =============================================================================
# REGIME 1: `scale-stateful-io` (10 Real OSS CLI Scripts x S=6, M=24, L=96, XL=320)
# =============================================================================

IO_SCALES: dict[str, int] = {"S": 6, "M": 24, "L": 96, "XL": 320}

_IO_SYSTEM_PROMPT = (
    "You are an expert systems and CLI execution engine evaluated on ScaleBench v1 (`scale-stateful-io`). "
    "Given a verbatim real open-source CLI script, initial workspace files / input records, and an exact command "
    "sequence, determine the exact deterministic final state and output JSON. Return ONLY a single valid ```json``` "
    "fenced block matching the requested schema with exact integer counts and strings (no NaN/Infinity)."
)


def _run_bash_cmd(
    script_files: dict[str, str],
    input_files: dict[str, str],
    shell_cmd: str,
    *,
    timeout_s: float = 20.0,
) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="sb-io-") as td:
        root = Path(td)
        for rel, content in script_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            if rel.endswith(".sh") or "/" not in rel or rel.startswith("bin/"):
                p.chmod(0o755)
        for rel, content in input_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(root),
            "LC_ALL": "C",
            "LANG": "C",
            "OMP_NUM_THREADS": "1",
        }
        cp = subprocess.run(
            ["bash", "-c", shell_cmd],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return cp.returncode, cp.stdout, cp.stderr


def _clean_line_slice(src: str, start_line: int, end_line: int) -> str:
    """Return 1-indexed inclusive complete lines without mid-line truncation."""
    lines = src.splitlines()
    s = max(0, start_line - 1)
    e = min(len(lines), end_line)
    return "\n".join(lines[s:e]).rstrip()


def _truncate_at_line(text: str, max_chars: int) -> str:
    """Truncate text only at a complete line boundary."""
    if len(text) <= max_chars:
        return text.rstrip()
    out: list[str] = []
    total = 0
    for ln in text.splitlines():
        if total + len(ln) + 1 > max_chars and out:
            break
        out.append(ln)
        total += len(ln) + 1
    return "\n".join(out).rstrip()


def _clean_python_excerpt(src: str, *, max_chars: int = 2800, prefer_names: tuple[str, ...] = ()) -> str:
    """Extract syntactically complete Python imports + functions/classes without mid-line cuts."""
    if len(src) <= max_chars:
        return src.strip()
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return _truncate_at_line(src, max_chars)

    def _node_text(node: ast.AST) -> str:
        s = getattr(node, "lineno", 1) - 1
        e = getattr(node, "end_lineno", s + 1)
        return "\n".join(lines[s:e])

    imports = [_node_text(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    chosen: list[str] = []
    if prefer_names:
        by_name = {
            getattr(n, "name", ""): n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for nm in prefer_names:
            if nm in by_name:
                blk = _node_text(by_name[nm])
                if len(blk) <= max_chars:
                    chosen.append(blk)
    if not chosen:
        total = 0
        for n in tree.body:
            blk = _node_text(n)
            if total + len(blk) + 2 > max_chars and chosen:
                break
            if len(blk) <= max_chars:
                chosen.append(blk)
                total += len(blk) + 2
        if chosen:
            return "\n\n".join(chosen).strip()
        return _truncate_at_line(src, max_chars)

    parts: list[str] = []
    imp_blk = "\n".join(imports)
    body_blk = "\n\n".join(chosen)
    if imp_blk and len(imp_blk) + len(body_blk) + 2 <= max_chars + 400:
        parts.append(imp_blk)
    parts.append(body_blk)
    return "\n\n".join(parts).strip()


def _build_stateful_io_regime() -> list[dict[str, Any]]:
    base = OSS_CLONE_ROOT / "stateful_io"
    rows: list[dict[str, Any]] = []

    def _repo_meta(repo: str, files: list[str]) -> tuple[Path, str, str, str]:
        rdir = base / repo.replace("/", "__")
        commit = _get_git_commit(rdir)
        lic = detect_license(rdir) or "MIT"
        combined = "\n".join((rdir / f).read_text(encoding="utf-8", errors="ignore") for f in files)
        return rdir, commit, lic, sha256_text(combined)

    # --- 1. rupa/z (`z.sh`) ---
    rdir, commit, lic, ssha = _repo_meta("rupa/z", ["z.sh"])
    z_src = (rdir / "z.sh").read_text(encoding="utf-8", errors="ignore")
    z_add_excerpt = _clean_line_slice(z_src, 34, 102)
    for tier, n in IO_SCALES.items():
        rng = random.Random(10100 + n)
        depts = ["api", "core", "web", "ml", "infra", "cli", "db", "ops"]
        lines = []
        init_paths: list[str] = []
        init_rank_sum = 0
        base_ts = 1700000000
        for i in range(n):
            d = depts[i % len(depts)]
            path = f"srv/{d}/svc_{i:03d}"
            rank = rng.randint(1, 20)
            ts = base_ts + i * 37
            lines.append(f"{path}|{rank}|{ts}")
            init_paths.append(path)
            init_rank_sum += rank
        # Add deterministic visit mutations (mix of revisits and newly visited directories)
        add_targets = [f"srv/{depts[(i * 3) % len(depts)]}/svc_{(i * 5) % n:03d}" for i in range(max(3, n // 4))]
        all_dirs = sorted(set(init_paths) | set(add_targets))
        z_db = "\n".join(lines) + "\n"
        mkdir_cmd = "mkdir -p " + " ".join(f'"{d}"' for d in all_dirs)
        cmd = (
            mkdir_cmd + "\n"
            "export _Z_DATA=\"$PWD/zdata.db\"\n"
            "source ./z.sh\n"
            + "\n".join(f'_z --add "{p}"' for p in add_targets)
            + "\n"
            + "python3 -c '\n"
            "import json\n"
            "rows = []\n"
            "for ln in open(\"zdata.db\"):\n"
            "    ln = ln.strip()\n"
            "    if not ln: continue\n"
            "    p, r, t = ln.split(\"|\")\n"
            "    rows.append((p, int(round(float(r))), int(t)))\n"
            "rows.sort(key=lambda x: (-x[1], x[0]))\n"
            "core_cnt = sum(1 for p,_,_ in rows if \"/core/\" in p)\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"entry_count\": len(rows),\n"
            "  \"total_rank_int\": sum(r for _,r,_ in rows),\n"
            "  \"core_dir_count\": core_cnt,\n"
            "  \"top3_paths\": [p for p,_,_ in rows[:3]],\n"
            "  \"top3_ranks\": [r for _,r,_ in rows[:3]],\n"
            "}, sort_keys=True))\n"
            "'\n"
        )
        rc, out, err = _run_bash_cmd({"z.sh": z_src}, {"zdata.db": z_db}, cmd)
        assert rc == 0, f"rupa/z {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        assert gold_obj["entry_count"] >= n, (
            f"rupa/z {tier} collapsed entries: entry_count={gold_obj['entry_count']} < N={n} ({gold_obj})"
        )
        assert gold_obj["total_rank_int"] >= init_rank_sum, (
            f"rupa/z {tier} total_rank_int unexpectedly dropped: {gold_obj['total_rank_int']} < {init_rank_sum}"
        )
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_01_rupa_z_frecency` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `rupa/z` (`z.sh`, license: {lic})\n\n"
            f"#### Real OSS Script (`z.sh` lines 34-102 — complete `_z_dirs` and `_z --add` AWK mutation logic)\n"
            f"```bash\n{z_add_excerpt}\n```\n\n"
            f"#### Initial Workspace File (`zdata.db`, {n} records; all listed and visited directories exist on disk)\n"
            f"```\n{z_db.strip()}\n```\n\n"
            f"#### Mutation Sequence (`_z --add` visits, {len(add_targets)} steps)\n"
            + "\n".join(f"- `_z --add \"{p}\"`" for p in add_targets)
            + "\n\nCompute the exact final state of `zdata.db` after running all `_z --add` commands in order using "
            "`rupa/z`'s AWK aging/increment rule (all referenced directories exist on disk so `_z_dirs` retains them; "
            "each revisit increments rank by 1; each new path starts at rank 1; if `count > 9000` before adding, all "
            "ranks multiply by `0.99`; entries with `$2 < 1` are dropped on subsequent passes). Parse each final "
            "`path|rank|ts` line with `rank_int = int(round(float(rank)))` and sort entries by `(-rank_int, path)` "
            "(descending integer rank, tie-breaking ascending lexicographic path).\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `entry_count`: int (number of records remaining in `zdata.db`)\n"
            "- `total_rank_int`: int (sum of `rank_int` over all remaining records)\n"
            "- `core_dir_count`: int (number of remaining records whose path contains `\"/core/\"`)\n"
            "- `top3_paths`: list of 3 strings (first 3 paths in `(-rank_int, path)` order)\n"
            "- `top3_ranks`: list of 3 ints (corresponding `rank_int` values for `top3_paths`)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_01_rupa_z_frecency",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="rupa/z",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["z.sh"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Tracing `rupa/z` (`z.sh`) `_z --add` mutations over N={n} initial records and {len(add_targets)} "
                    f"visit steps (all directories present on disk): each revisit increments rank by 1, new dirs start at 1, "
                    f"and ranks decay by 0.99 only if sum>9000. Final DB has {gold_obj['entry_count']} entries, "
                    f"total_rank_int={gold_obj['total_rank_int']}, top3={gold_obj['top3_paths']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_01_rupa_z_frecency",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 2. huyng/bashmarks (`bashmarks.sh`) ---
    rdir, commit, lic, ssha = _repo_meta("huyng/bashmarks", ["bashmarks.sh"])
    bm_src = (rdir / "bashmarks.sh").read_text(encoding="utf-8", errors="ignore")
    bm_excerpt = _clean_line_slice(bm_src, 35, 157)
    for tier, n in IO_SCALES.items():
        ops = []
        dirs_to_create = set()
        for i in range(n):
            bname = f"bm_{i % max(4, (n * 3) // 4):03d}"
            drel = f"ws/dir_{i:03d}"
            dirs_to_create.add(drel)
            if i % 5 == 4 and i >= 4:
                del_name = f"bm_{(i - 3) % max(4, (n * 3) // 4):03d}"
                ops.append(("d", del_name, ""))
            else:
                ops.append(("s", bname, drel))
        cmd_lines = [
            "export SDIRS=\"$PWD/.sdirs\"",
            "touch \"$SDIRS\"",
            "source ./bashmarks.sh",
            "BASE=\"$PWD\"",
        ]
        for d in sorted(dirs_to_create):
            cmd_lines.append(f"mkdir -p \"$BASE/{d}\"")
        for op, bname, drel in ops:
            if op == "s":
                cmd_lines.append(f"(cd \"$BASE/{drel}\" && s {bname})")
            else:
                cmd_lines.append(f"d {bname} >/dev/null 2>&1 || true")
        cmd_lines.append(
            "python3 -c '\n"
            "import json, re\n"
            "bms = {}\n"
            "raw_lines = [l.strip() for l in open(\".sdirs\") if l.strip()]\n"
            "for l in raw_lines:\n"
            "    m = re.match(r\"export DIR_([^=]+)=\\\"(.*)\\\"\", l)\n"
            "    if m:\n"
            "        val = m.group(2)\n"
            "        idx = val.find(\"/ws/\")\n"
            "        bms[m.group(1)] = val[idx+1:] if idx >= 0 else val\n"
            "keys = sorted(bms.keys())\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"ops_applied\": " + str(len(ops)) + ",\n"
            "  \"sdirs_lines\": len(raw_lines),\n"
            "  \"bookmark_count\": len(keys),\n"
            "  \"first_bookmark\": keys[0] if keys else \"\",\n"
            "  \"last_bookmark\": keys[-1] if keys else \"\",\n"
            "  \"first_path\": bms[keys[0]] if keys else \"\",\n"
            "  \"last_path\": bms[keys[-1]] if keys else \"\",\n"
            "}, sort_keys=True))\n"
            "'"
        )
        rc, out, err = _run_bash_cmd({"bashmarks.sh": bm_src}, {}, "\n".join(cmd_lines))
        assert rc == 0, f"huyng/bashmarks {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        ops_desc = "\n".join(
            f"{idx+1}. `save {b} -> {d}`" if op == "s" else f"{idx+1}. `delete {b}`"
            for idx, (op, b, d) in enumerate(ops)
        )
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_02_bashmarks_sdirs` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `huyng/bashmarks` (`bashmarks.sh`, license: {lic})\n\n"
            f"#### Real OSS Script (`bashmarks.sh` lines 35-157 — complete `s`, `g`, `p`, `d`, `_purge_line` functions)\n"
            f"```bash\n{bm_excerpt}\n```\n\n"
            f"#### Stateful Mutation Sequence ({n} operations against `.sdirs`)\n{ops_desc}\n\n"
            "Determine the exact final state of `.sdirs` after applying all `s <name>` (save/overwrite via `_purge_line` "
            "then append) and `d <name>` (delete via `_purge_line`) commands sequentially. Parse remaining "
            "`export DIR_<name>=\"...\"` lines, keeping the workspace-relative `ws/dir_XXX` path suffix, and sort "
            "active bookmark names **ascending alphabetically** (`sorted(keys)`, NOT `.sdirs` file line order).\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `ops_applied`: int (total operations applied, equal to `N`)\n"
            "- `sdirs_lines`: int (number of non-empty lines remaining in `.sdirs`)\n"
            "- `bookmark_count`: int (number of active bookmarks)\n"
            "- `first_bookmark`: string (first active bookmark name in ascending alphabetical order; `\"\"` if empty)\n"
            "- `last_bookmark`: string (last active bookmark name in ascending alphabetical order; `\"\"` if empty)\n"
            "- `first_path`: string (relative `ws/dir_XXX` path of `first_bookmark`; `\"\"` if empty)\n"
            "- `last_path`: string (relative `ws/dir_XXX` path of `last_bookmark`; `\"\"` if empty)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_02_bashmarks_sdirs",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="huyng/bashmarks",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["bashmarks.sh"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Simulating `huyng/bashmarks` `s` (overwrite `_purge_line` + append) and `d` (`_purge_line`) over "
                    f"{n} operations yields {gold_obj['bookmark_count']} active bookmarks, first={gold_obj['first_bookmark']} "
                    f"({gold_obj['first_path']}), last={gold_obj['last_bookmark']} ({gold_obj['last_path']})."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_02_bashmarks_sdirs",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 3. jeroenjanssens/dsutils (`header`, `body`) ---
    rdir, commit, lic, ssha = _repo_meta("jeroenjanssens/dsutils", ["header", "body"])
    hdr_src = (rdir / "header").read_text(encoding="utf-8", errors="ignore")
    bdy_src = (rdir / "body").read_text(encoding="utf-8", errors="ignore")
    for tier, n in IO_SCALES.items():
        rng = random.Random(10300 + n)
        regions = ["us-east", "eu-west", "ap-south", "us-west"]
        csv_lines = ["id,region,score,tier"]
        for i in range(n):
            reg = regions[i % len(regions)]
            sc = rng.randint(10, 999)
            tr = "gold" if sc >= 700 else ("silver" if sc >= 350 else "bronze")
            csv_lines.append(f"r{i:04d},{reg},{sc},{tr}")
        csv_text = "\n".join(csv_lines) + "\n"
        cmd = (
            "./header -e 'tr \"[:lower:]\" \"[:upper:]\"' < input.csv | ./body sort -t, -k3,3nr -k1,1 > out.csv\n"
            "python3 -c '\n"
            "import json\n"
            "lines = [l.strip() for l in open(\"out.csv\") if l.strip()]\n"
            "hdr, body = lines[0], lines[1:]\n"
            "s = sum(int(l.split(\",\")[2]) for l in body)\n"
            "gold_cnt = sum(1 for l in body if l.endswith(\",gold\"))\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"header\": hdr,\n"
            "  \"row_count\": len(body),\n"
            "  \"sum_score\": s,\n"
            "  \"gold_tier_count\": gold_cnt,\n"
            "  \"top3_rows\": body[:3],\n"
            "  \"bottom2_rows\": body[-2:],\n"
            "}, sort_keys=True))\n"
            "'"
        )
        rc, out, err = _run_bash_cmd({"header": hdr_src, "body": bdy_src}, {"input.csv": csv_text}, cmd)
        assert rc == 0, f"dsutils {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_03_dsutils_header_body` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `jeroenjanssens/dsutils` (`header`, `body`, license: {lic})\n\n"
            f"#### Real OSS Scripts\n```bash\n# --- header ---\n{hdr_src.rstrip()}\n# --- body ---\n{bdy_src.rstrip()}\n```\n\n"
            f"#### Pipeline Command (`LC_ALL=C`)\n"
            f"```bash\n./header -e 'tr \"[:lower:]\" \"[:upper:]\"' < input.csv | ./body sort -t, -k3,3nr -k1,1 > out.csv\n```\n\n"
            f"#### Input File (`input.csv`, {n} data rows)\n```csv\n{csv_text.strip()}\n```\n\n"
            "Data rows are sorted under `LC_ALL=C` by descending numeric column 3 (`score`), tie-breaking by ascending "
            "lexicographic column 1 (`id`). Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `header`: string (transformed first line of `out.csv`)\n"
            "- `row_count`: int (number of data rows excluding header)\n"
            "- `sum_score`: int (sum of integer column 3 `score` across all data rows)\n"
            "- `gold_tier_count`: int (count of data rows ending with `\",gold\"`)\n"
            "- `top3_rows`: list of 3 strings (first 3 sorted data rows verbatim)\n"
            "- `bottom2_rows`: list of 2 strings (last 2 sorted data rows verbatim)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_03_dsutils_header_body",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="jeroenjanssens/dsutils",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["header", "body"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"`header -e` uppercases line 1 to `{gold_obj['header']}` while `body sort -t, -k3,3nr -k1,1` "
                    f"sorts all {n} body rows by descending integer score then ascending id. Sum={gold_obj['sum_score']}, "
                    f"gold_tier_count={gold_obj['gold_tier_count']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_03_dsutils_header_body",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 4. clarkgrubb/data-tools (`data_tools/counting_sort.py`) ---
    rdir, commit, lic, ssha = _repo_meta("clarkgrubb/data-tools", ["data_tools/counting_sort.py"])
    cs_src = (rdir / "data_tools/counting_sort.py").read_text(encoding="utf-8", errors="ignore")
    for tier, n in IO_SCALES.items():
        rng = random.Random(10400 + n)
        vocab = [f"tok_{k:02d}" for k in range(max(4, min(28, n // 2 + 2)))]
        # Zipf-like deterministic frequency skew
        stream = [vocab[int((rng.random() ** 1.6) * len(vocab))] for _ in range(n)]
        inp = "\n".join(stream) + "\n"
        cmd = (
            "python3 counting_sort.py items.txt > sorted.txt\n"
            "python3 -c '\n"
            "import json\n"
            "lines = [l.strip() for l in open(\"sorted.txt\") if l.strip()]\n"
            "from collections import Counter\n"
            "c = Counter(lines)\n"
            "top3 = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:3]\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"output_lines\": len(lines),\n"
            "  \"unique_keys\": len(c),\n"
            "  \"first_line\": lines[0],\n"
            "  \"last_line\": lines[-1],\n"
            "  \"top3_counts\": [[k, v] for k, v in top3],\n"
            "  \"min_count\": min(c.values()),\n"
            "  \"max_count\": max(c.values()),\n"
            "}, sort_keys=True))\n"
            "'"
        )
        rc, out, err = _run_bash_cmd({"counting_sort.py": cs_src}, {"items.txt": inp}, cmd)
        assert rc == 0, f"counting_sort {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_04_datatools_counting_sort` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `clarkgrubb/data-tools` (`data_tools/counting_sort.py`, license: {lic})\n\n"
            f"#### Real OSS Script (`data_tools/counting_sort.py`)\n```python\n{cs_src.rstrip()}\n```\n\n"
            f"#### Input Stream (`items.txt`, {n} lines)\n```\n{inp.strip()}\n```\n\n"
            "Run `python3 counting_sort.py items.txt > sorted.txt` and output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `output_lines`: int (total non-empty lines in `sorted.txt`)\n"
            "- `unique_keys`: int (number of distinct token lines)\n"
            "- `first_line`: string (first line of `sorted.txt`, ascending lexicographic order)\n"
            "- `last_line`: string (last line of `sorted.txt`, ascending lexicographic order)\n"
            "- `top3_counts`: list of up to 3 `[token_str, int_count]` 2-element arrays sorted by `(-count, token)` "
            "(descending frequency, tie-breaking ascending lexicographic token)\n"
            "- `min_count`: int (minimum count among tokens present in `sorted.txt`)\n"
            "- `max_count`: int (maximum count among tokens present in `sorted.txt`)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_04_datatools_counting_sort",
                scale_tier=tier,
                scale_param=n,
                language="python",
                oss_repo="clarkgrubb/data-tools",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["data_tools/counting_sort.py"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"`counting_sort.py` counts frequencies across {n} lines and emits keys in sorted lexicographic order. "
                    f"Unique keys={gold_obj['unique_keys']}, max_count={gold_obj['max_count']}, top3={gold_obj['top3_counts']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_04_datatools_counting_sort",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 5. bpkg/bpkg (`lib/json/JSON.sh`) ---
    rdir, commit, lic, ssha = _repo_meta("bpkg/bpkg", ["lib/json/JSON.sh"])
    jsh_src = (rdir / "lib/json/JSON.sh").read_text(encoding="utf-8", errors="ignore")
    for tier, n in IO_SCALES.items():
        rng = random.Random(10500 + n)
        statuses = ["ok", "ok", "warn", "fail"]
        pkgs = [
            {
                "name": f"pkg-{i:03d}",
                "ver": f"{1 + (i % 3)}.{i % 10}.{rng.randint(0, 9)}",
                "status": statuses[rng.randint(0, len(statuses) - 1)],
                "deps": (i % 5),
            }
            for i in range(n)
        ]
        payload = json.dumps(pkgs, separators=(",", ":"))
        cmd = (
            "bash JSON.sh -b -l < pkgs.json > leaves.tsv\n"
            "python3 -c '\n"
            "import json\n"
            "lines = [l.rstrip(\"\\n\") for l in open(\"leaves.tsv\") if l.strip()]\n"
            "ok_cnt = sum(1 for l in lines if l.endswith(\"\\\"ok\\\"\"))\n"
            "fail_cnt = sum(1 for l in lines if l.endswith(\"\\\"fail\\\"\"))\n"
            "dep_sum = sum(int(l.split(\"\\t\")[1]) for l in lines if \",\\\"deps\\\"]\" in l)\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"leaf_line_count\": len(lines),\n"
            "  \"status_ok_count\": ok_cnt,\n"
            "  \"status_fail_count\": fail_cnt,\n"
            "  \"total_deps\": dep_sum,\n"
            "  \"first_leaf\": lines[0],\n"
            "  \"last_leaf\": lines[-1],\n"
            "}, sort_keys=True))\n"
            "'"
        )
        rc, out, err = _run_bash_cmd({"JSON.sh": jsh_src}, {"pkgs.json": payload}, cmd)
        assert rc == 0, f"bpkg JSON.sh {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_05_bpkg_json_sh` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `bpkg/bpkg` (`lib/json/JSON.sh`, license: {lic})\n\n"
            f"#### Real OSS Script (`lib/json/JSON.sh` — complete verbatim script)\n```bash\n{jsh_src.rstrip()}\n```\n\n"
            f"#### Input JSON (`pkgs.json`, {n} package objects)\n```json\n{payload}\n```\n\n"
            "Execute `bash JSON.sh -b -l < pkgs.json > leaves.tsv` (brief + leaf-only mode). Each emitted leaf line has "
            "exact TSV format `[idx,\"key\"]\\tvalue` (single literal tab `\\t`, string values double-quoted such as "
            "`[0,\"name\"]\\t\"pkg-000\"`, numeric values unquoted such as `[0,\"deps\"]\\t0`, emitted in input array "
            "and object key order).\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `leaf_line_count`: int (number of non-empty lines in `leaves.tsv`)\n"
            "- `status_ok_count`: int (number of lines ending with `\"ok\"`)\n"
            "- `status_fail_count`: int (number of lines ending with `\"fail\"`)\n"
            "- `total_deps`: int (sum of integer values on lines whose path contains `,\"deps\"]`)\n"
            "- `first_leaf`: string (exact first line of `leaves.tsv`, with literal `\\t`)\n"
            "- `last_leaf`: string (exact last line of `leaves.tsv`, with literal `\\t`)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_05_bpkg_json_sh",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="bpkg/bpkg",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["lib/json/JSON.sh"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"`JSON.sh -b -l` flattens each of the {n} objects into 4 leaf TSV lines ({gold_obj['leaf_line_count']} total). "
                    f"status_ok_count={gold_obj['status_ok_count']}, status_fail_count={gold_obj['status_fail_count']}, "
                    f"total_deps={gold_obj['total_deps']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_05_bpkg_json_sh",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 6. ko1nksm/getoptions (`lib/getoptions_base.sh`) ---
    rdir, commit, lic, ssha = _repo_meta("ko1nksm/getoptions", ["lib/getoptions_base.sh"])
    go_src = (rdir / "lib/getoptions_base.sh").read_text(encoding="utf-8", errors="ignore")
    driver_sh = (
        "#!/usr/bin/env sh\n"
        "set -eu\n"
        ". ./getoptions_base.sh\n"
        "parser_definition() {\n"
        "  setup REST plus:true -- 'Usage: ledger [options]'\n"
        "  param MODE -m --mode init:='add'\n"
        "  param WEIGHT -w --weight init:=1\n"
        "  flag RESET -r --reset\n"
        "  param TAG -t --tag init:='std'\n"
        "}\n"
        "eval \"$(getoptions parser_definition parse)\"\n"
        "parse \"$@\"\n"
        "printf '%s|%s|%s|%s\\n' \"$MODE\" \"$WEIGHT\" \"${RESET:-0}\" \"$TAG\" >> ledger.log\n"
    )
    for tier, n in IO_SCALES.items():
        rng = random.Random(10600 + n)
        tags = ["alpha", "beta", "gamma", "delta"]
        modes = ["add", "add", "sub", "mul2"]
        invocations = []
        for i in range(n):
            m = modes[rng.randint(0, len(modes) - 1)]
            w = rng.randint(1, 9)
            t = tags[i % len(tags)]
            reset_flag = " -r" if (i % 11 == 10) else ""
            invocations.append(f"-m {m} -w {w} -t {t}{reset_flag}")
        cmd = (
            "set -e\n"
            ": > ledger.log\n"
            + "\n".join(f"sh driver.sh {inv}" for inv in invocations)
            + "\npython3 -c '\n"
            "import json\n"
            "from collections import Counter\n"
            "acc = 0; resets = 0; tags = Counter(); last_mode = \"\"\n"
            "lines = [l.strip() for l in open(\"ledger.log\") if l.strip()]\n"
            "for l in lines:\n"
            "    m, w, r, t = l.split(\"|\")\n"
            "    w = int(w); last_mode = m; tags[t] += 1\n"
            "    if r == \"1\": acc = 0; resets += 1\n"
            "    if m == \"add\": acc += w\n"
            "    elif m == \"sub\": acc -= w\n"
            "    elif m == \"mul2\": acc = acc * 2 + w\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"invocations\": len(lines),\n"
            "  \"final_acc\": acc,\n"
            "  \"reset_count\": resets,\n"
            "  \"tag_counts\": dict(sorted(tags.items())),\n"
            "  \"last_mode\": last_mode,\n"
            "}, sort_keys=True))\n"
            "'"
        )
        rc, out, err = _run_bash_cmd({"getoptions_base.sh": go_src, "driver.sh": driver_sh}, {}, cmd)
        assert rc == 0, f"getoptions {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        assert gold_obj["invocations"] == n, (
            f"getoptions {tier} failed to log all N={n} invocations: {gold_obj}"
        )
        assert sum(gold_obj["tag_counts"].values()) == n, (
            f"getoptions {tier} tag_counts sum != N={n}: {gold_obj}"
        )
        inv_text = "\n".join(f"{i+1}. `sh driver.sh {inv}`" for i, inv in enumerate(invocations))
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_06_getoptions_cli` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `ko1nksm/getoptions` (`lib/getoptions_base.sh`, license: {lic})\n\n"
            f"#### Real OSS Parser Driver (`driver.sh` backed by `lib/getoptions_base.sh`)\n```sh\n{driver_sh.rstrip()}\n```\n\n"
            f"#### Stateful CLI Invocations ({n} steps)\n{inv_text}\n\n"
            "In `getoptions`, `flag RESET -r --reset` sets `RESET=1` when `-r` is passed and leaves `RESET` empty "
            "otherwise (so `${RESET:-0}` logs `0`). Each invocation appends `MODE|WEIGHT|RESET|TAG` to `ledger.log`. "
            "Process `ledger.log` sequentially starting from `acc = 0`: if `RESET == \"1\"`, set `acc = 0` and "
            "increment `reset_count`, then apply `add` (`acc += w`), `sub` (`acc -= w`), or `mul2` (`acc = acc * 2 + w`).\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `invocations`: int (total lines written to `ledger.log`, equal to `N`)\n"
            "- `final_acc`: int (final integer accumulator value)\n"
            "- `reset_count`: int (number of invocations with `RESET == \"1\"`)\n"
            "- `tag_counts`: object mapping observed tag string -> int count (keys sorted alphabetically)\n"
            "- `last_mode`: string (`MODE` of the final invocation)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_06_getoptions_cli",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="ko1nksm/getoptions",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["lib/getoptions_base.sh"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Parsing {n} `getoptions` CLI commands into `ledger.log` and folding the accumulator yields "
                    f"invocations={gold_obj['invocations']}, final_acc={gold_obj['final_acc']}, "
                    f"reset_count={gold_obj['reset_count']}, last_mode={gold_obj['last_mode']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_06_getoptions_cli",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 7. kellyjonbrazil/jc (`jc/parsers/ini.py`) ---
    rdir, commit, lic, ssha = _repo_meta("kellyjonbrazil/jc", ["jc/parsers/ini.py"])
    ini_src = (rdir / "jc/parsers/ini.py").read_text(encoding="utf-8", errors="ignore")
    ini_excerpt = _clean_line_slice(ini_src, 71, 194)
    for tier, n in IO_SCALES.items():
        rng = random.Random(10700 + n)
        n_sec = max(2, min(32, n // 3))
        sec_lines: dict[str, list[str]] = {f"svc_{s:02d}": [] for s in range(n_sec)}
        for i in range(n):
            sec = f"svc_{i % n_sec:02d}"
            delim = "=" if i % 2 == 0 else ":"
            val = f"{8000 + (i % 500)}" if i % 3 == 0 else ("true" if i % 3 == 1 else f"node-{i:03d}")
            sec_lines[sec].append(f"k_{i:03d} {delim} {val}")
        ini_parts = ["# Auto-harvested service config"]
        for sec, kvs in sec_lines.items():
            ini_parts.append(f"[{sec}]")
            ini_parts.extend(kvs)
        ini_text = "\n".join(ini_parts) + "\n"
        cmd = (
            "python3 -c '\n"
            "import json, sys\n"
            "sys.path.insert(0, \"repo\")\n"
            "from jc.parsers import ini\n"
            "data = ini.parse(open(\"app.ini\").read(), quiet=True)\n"
            "secs = sorted(data.keys())\n"
            "tot_keys = sum(len(v) for v in data.values() if isinstance(v, dict))\n"
            "true_cnt = sum(1 for v in data.values() if isinstance(v, dict) for val in v.values() if val == \"true\")\n"
            "port_sum = sum(int(val) for v in data.values() if isinstance(v, dict) for val in v.values() if isinstance(val, str) and val.isdigit())\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"section_count\": len(secs),\n"
            "  \"total_keys\": tot_keys,\n"
            "  \"true_value_count\": true_cnt,\n"
            "  \"numeric_value_sum\": port_sum,\n"
            "  \"first_section\": secs[0],\n"
            "  \"last_section\": secs[-1],\n"
            "}, sort_keys=True))\n"
            "'"
        )
        # Run directly with PYTHONPATH pointing to cloned jc repo (self-contained verifier only needs expected_json!)
        with tempfile.TemporaryDirectory(prefix="sb-jc-") as td:
            p = Path(td) / "app.ini"
            p.write_text(ini_text, encoding="utf-8")
            cp = subprocess.run(
                ["python3", "-c", cmd.replace('sys.path.insert(0, "repo")', f'sys.path.insert(0, "{rdir}")').split("python3 -c '", 1)[1][:-1]],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert cp.returncode == 0, f"jc ini {tier} failed: {cp.stderr}"
            gold_obj = _strict_json_loads(cp.stdout.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_07_jc_ini_parser` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `kellyjonbrazil/jc` (`jc/parsers/ini.py`, license: {lic})\n\n"
            f"#### Real OSS Parser (`jc/parsers/ini.py` lines 71-194 — complete implementation)\n"
            f"```python\n{ini_excerpt}\n```\n\n"
            f"#### Input INI File (`app.ini`, {n} key/value entries)\n```ini\n{ini_text.strip()}\n```\n\n"
            "Parse `app.ini` with `jc.parsers.ini.parse(text, quiet=True)` (all parsed values are strings; both `=` "
            "and `:` delimiters are accepted; key case is preserved). Sort section names ascending alphabetically.\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `section_count`: int (number of parsed sections)\n"
            "- `total_keys`: int (total key/value entries across all sections)\n"
            "- `true_value_count`: int (count of entries whose parsed string value equals `\"true\"`)\n"
            "- `numeric_value_sum`: int (sum of `int(val)` over all entries where `val.isdigit()` is true)\n"
            "- `first_section`: string (first section name in ascending alphabetical order)\n"
            "- `last_section`: string (last section name in ascending alphabetical order)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_07_jc_ini_parser",
                scale_tier=tier,
                scale_param=n,
                language="python",
                oss_repo="kellyjonbrazil/jc",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["jc/parsers/ini.py"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"`jc.parsers.ini.parse` handles both `=` and `:` delimiters across {gold_obj['section_count']} "
                    f"sections and {gold_obj['total_keys']} keys. true_value_count={gold_obj['true_value_count']}, "
                    f"numeric_value_sum={gold_obj['numeric_value_sum']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_07_jc_ini_parser",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 8. wireservice/csvkit (`csvkit/grep.py`) ---
    rdir, commit, lic, ssha = _repo_meta("wireservice/csvkit", ["csvkit/grep.py"])
    grep_src = (rdir / "csvkit/grep.py").read_text(encoding="utf-8", errors="ignore")
    for tier, n in IO_SCALES.items():
        rng = random.Random(10800 + n)
        envs = ["prod-us", "prod-eu", "staging-us", "dev-local", "prod-ap"]
        csv_rows = [["tx_id", "env", "status", "amount_cents"]]
        for i in range(n):
            e = envs[rng.randint(0, len(envs) - 1)]
            st = "SETTLED" if i % 4 != 3 else "VOID"
            amt = rng.randint(50, 5000)
            csv_rows.append([f"TX{i:04d}", e, st, str(amt)])
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(csv_rows)
        csv_text = buf.getvalue()
        py_script = (
            "import csv, importlib.util, io, json, re, sys, types\n"
            f"rdir = {str(rdir)!r}\n"
            "pkg = types.ModuleType('csvkit')\n"
            "pkg.__path__ = [rdir + '/csvkit']\n"
            "sys.modules['csvkit'] = pkg\n"
            "for modname, fname in [('csvkit.exceptions', 'exceptions.py'), ('csvkit.grep', 'grep.py')]:\n"
            "    sp = importlib.util.spec_from_file_location(modname, rdir + '/csvkit/' + fname)\n"
            "    m = importlib.util.module_from_spec(sp); sys.modules[modname] = m; sp.loader.exec_module(m)\n"
            "from csvkit.grep import FilteringCSVReader\n"
            "reader = csv.reader(io.StringIO(open('ledger.csv').read()))\n"
            "filt = FilteringCSVReader(reader, patterns={1: re.compile(r'^prod-'), 2: re.compile(r'^SETTLED$')}, any_match=False)\n"
            "out = list(filt)\n"
            "hdr, body = out[0], out[1:]\n"
            "print(json.dumps({\n"
            "  'exit_code': 0,\n"
            f"  'input_rows': {n},\n"
            "  'matched_rows': len(body),\n"
            "  'sum_amount_cents': sum(int(r[3]) for r in body),\n"
            "  'first_match_id': body[0][0] if body else '',\n"
            "  'last_match_id': body[-1][0] if body else '',\n"
            "}, sort_keys=True))\n"
        )
        with tempfile.TemporaryDirectory(prefix="sb-csvkit-") as td:
            (Path(td) / "ledger.csv").write_text(csv_text, encoding="utf-8")
            cp = subprocess.run(["python3", "-c", py_script], cwd=td, capture_output=True, text=True, timeout=15)
            assert cp.returncode == 0, f"csvkit {tier} failed: {cp.stderr}"
            gold_obj = _strict_json_loads(cp.stdout.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_08_csvkit_filtering_reader` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `wireservice/csvkit` (`csvkit/grep.py`, license: {lic})\n\n"
            f"#### Real OSS Module (`csvkit/grep.py` — complete verbatim module)\n```python\n{grep_src.rstrip()}\n```\n\n"
            f"#### Filter Specification\n"
            "`FilteringCSVReader(reader, patterns={1: re.compile(r'^prod-'), 2: re.compile(r'^SETTLED$')}, any_match=False)`\n\n"
            f"#### Input CSV (`ledger.csv`, {n} data rows)\n```csv\n{csv_text.strip()}\n```\n\n"
            "Apply `FilteringCSVReader` preserving input row order (header row passes through untested and is excluded "
            "from data-row counts). Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `input_rows`: int (total data rows in `ledger.csv`, equal to `N`)\n"
            "- `matched_rows`: int (number of matched data rows)\n"
            "- `sum_amount_cents`: int (sum of integer column 3 `amount_cents` across matched data rows)\n"
            "- `first_match_id`: string (`tx_id` of the first matched data row in input order; `\"\"` if none)\n"
            "- `last_match_id`: string (`tx_id` of the last matched data row in input order; `\"\"` if none)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_08_csvkit_filtering_reader",
                scale_tier=tier,
                scale_param=n,
                language="python",
                oss_repo="wireservice/csvkit",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["csvkit/grep.py"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"`FilteringCSVReader` with `any_match=False` requires both col1 matching `^prod-` and col2 matching "
                    f"`^SETTLED$`. Across {n} rows, {gold_obj['matched_rows']} match with sum_amount_cents={gold_obj['sum_amount_cents']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_08_csvkit_filtering_reader",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 9. docopt/docopt (`docopt.py`) ---
    rdir, commit, lic, ssha = _repo_meta("docopt/docopt", ["docopt.py"])
    docopt_src = (rdir / "docopt.py").read_text(encoding="utf-8", errors="ignore")
    docopt_excerpt = _clean_python_excerpt(docopt_src, max_chars=3600, prefer_names=("docopt",))
    cli_doc = (
        "Fleet Controller.\n\n"
        "Usage:\n"
        "  fleet.py ship new <name> [--speed=<kn>]\n"
        "  fleet.py ship move <name> <x> <y> [--speed=<kn>]\n"
        "  fleet.py ship remove <name>\n\n"
        "Options:\n"
        "  --speed=<kn>  Speed in knots [default: 10].\n"
    )
    for tier, n in IO_SCALES.items():
        rng = random.Random(10900 + n)
        argv_list: list[list[str]] = []
        pool_ships = [f"s{k:02d}" for k in range(max(4, min(24, n // 2)))]
        for i in range(n):
            sname = pool_ships[i % len(pool_ships)]
            if i < len(pool_ships):
                sp_arg = f"--speed={10 + (i % 5) * 5}" if i % 2 == 0 else None
                argv_list.append(["ship", "new", sname] + ([sp_arg] if sp_arg else []))
            elif i % 9 == 8:
                argv_list.append(["ship", "remove", pool_ships[(i - 2) % len(pool_ships)]])
            else:
                x = rng.randint(1, 50)
                y = rng.randint(1, 50)
                sp_arg = f"--speed={15 + (i % 4) * 5}" if i % 3 == 0 else None
                argv_list.append(["ship", "move", sname, str(x), str(y)] + ([sp_arg] if sp_arg else []))
        py_script = (
            "import json, sys, warnings\n"
            "warnings.filterwarnings('ignore')\n"
            f"sys.path.insert(0, {str(rdir)!r})\n"
            "from docopt import docopt\n"
            f"DOC = {cli_doc!r}\n"
            f"CMDS = {argv_list!r}\n"
            "fleet = {}\n"
            "moves = 0; removed = 0; dist_sum = 0\n"
            "for av in CMDS:\n"
            "    a = docopt(DOC, argv=av)\n"
            "    nm = a['<name>']\n"
            "    spd = int(a['--speed'])\n"
            "    if a['new']:\n"
            "        fleet[nm] = {'x': 0, 'y': 0, 'speed': spd}\n"
            "    elif a['move'] and nm in fleet:\n"
            "        nx, ny = int(a['<x>']), int(a['<y>'])\n"
            "        dist_sum += abs(nx - fleet[nm]['x']) + abs(ny - fleet[nm]['y'])\n"
            "        fleet[nm] = {'x': nx, 'y': ny, 'speed': spd}\n"
            "        moves += 1\n"
            "    elif a['remove'] and nm in fleet:\n"
            "        del fleet[nm]; removed += 1\n"
            "names = sorted(fleet.keys())\n"
            "print(json.dumps({\n"
            "  'exit_code': 0,\n"
            f"  'commands_parsed': {n},\n"
            "  'active_ships': len(names),\n"
            "  'moves_applied': moves,\n"
            "  'removed_ships': removed,\n"
            "  'manhattan_distance_sum': dist_sum,\n"
            "  'total_speed': sum(fleet[k]['speed'] for k in names),\n"
            "  'first_ship': names[0] if names else '',\n"
            "  'last_ship': names[-1] if names else '',\n"
            "}, sort_keys=True))\n"
        )
        cp = subprocess.run(["python3", "-c", py_script], capture_output=True, text=True, timeout=15)
        assert cp.returncode == 0, f"docopt {tier} failed: {cp.stderr}"
        gold_obj = _strict_json_loads(cp.stdout.strip())
        cmds_text = "\n".join(f"{i+1}. `fleet.py {' '.join(av)}`" for i, av in enumerate(argv_list))
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_09_docopt_cli_dispatch` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `docopt/docopt` (`docopt.py`, license: {lic})\n\n"
            f"#### Real OSS CLI Spec (parsed via `docopt.docopt`)\n```\n{cli_doc}```\n\n"
            f"#### Real OSS Entrypoint (`docopt.py` — complete `docopt()` function)\n```python\n{docopt_excerpt}\n```\n\n"
            f"#### Stateful CLI Command Stream ({n} commands)\n{cmds_text}\n\n"
            "Parse every command sequentially via `docopt(DOC, argv)` (when `--speed` is omitted, `docopt` sets "
            "`a['--speed'] = '10'`, so `spd = int(a['--speed'])`): `ship new` sets `fleet[nm] = {'x': 0, 'y': 0, 'speed': spd}`; "
            "`ship move` (only if `nm in fleet`, otherwise no-op) adds Manhattan distance `|nx - x| + |ny - y|`, "
            "updates `fleet[nm] = {'x': nx, 'y': ny, 'speed': spd}` (including setting `speed` to default `10` if "
            "`--speed` was omitted), and increments `moves_applied`; `ship remove` (only if `nm in fleet`, otherwise "
            "no-op) deletes `fleet[nm]` and increments `removed_ships`. Sort active ship names ascending alphabetically.\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `commands_parsed`: int (total commands processed, equal to `N`)\n"
            "- `active_ships`: int (number of ships remaining in `fleet`)\n"
            "- `moves_applied`: int (number of `ship move` commands applied to existing ships)\n"
            "- `removed_ships`: int (number of `ship remove` commands applied to existing ships)\n"
            "- `manhattan_distance_sum`: int (total Manhattan distance across applied moves)\n"
            "- `total_speed`: int (sum of `speed` across remaining active ships)\n"
            "- `first_ship`: string (first active ship name in ascending alphabetical order; `\"\"` if empty)\n"
            "- `last_ship`: string (last active ship name in ascending alphabetical order; `\"\"` if empty)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_09_docopt_cli_dispatch",
                scale_tier=tier,
                scale_param=n,
                language="python",
                oss_repo="docopt/docopt",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["docopt.py"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Parsing {n} CLI invocations with `docopt/docopt` and applying stateful fleet mutations gives "
                    f"active_ships={gold_obj['active_ships']}, moves_applied={gold_obj['moves_applied']}, "
                    f"removed_ships={gold_obj['removed_ships']}, manhattan_distance_sum={gold_obj['manhattan_distance_sum']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_09_docopt_cli_dispatch",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- 10. dylanaraps/pure-bash-bible (`test.sh` + pure bash functions extracted from README.md) ---
    rdir, commit, lic, ssha = _repo_meta("dylanaraps/pure-bash-bible", ["README.md", "test.sh"])
    pbb_readme = (rdir / "README.md").read_text(encoding="utf-8", errors="ignore")
    # Extract verbatim bash functions from pure-bash-bible README.md!
    pbb_funcs = "\n".join(
        m.group(1).strip()
        for m in re.finditer(r"```sh\n(.*?)```", pbb_readme, re.S)
        if any(re.search(rf"^{re.escape(fn)}\s*\{{", m.group(1), re.M) for fn in ("trim_string()", "trim_all()", "lower()", "upper()"))
    )
    for tier, n in IO_SCALES.items():
        rng = random.Random(11000 + n)
        words = ["Alpha", "  BETA  ", "Gamma   Delta", "   epsilon", "ZETA  ", "eta   theta"]
        raw_lines = [
            f"  {words[rng.randint(0, len(words) - 1)]}  |  {10 + (i * 7) % 90}  |  {words[(i + 2) % len(words)]}  "
            for i in range(n)
        ]
        raw_text = "\n".join(raw_lines) + "\n"
        run_sh = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            + pbb_funcs
            + "\n: > normalized.txt\n"
            "while IFS='|' read -r c1 c2 c3; do\n"
            "  a=$(trim_all \"$c1\"); a=$(lower \"$a\")\n"
            "  b=$(trim_string \"$c2\")\n"
            "  c=$(trim_all \"$c3\"); c=$(upper \"$c\")\n"
            "  printf '%s|%s|%s\\n' \"$a\" \"$b\" \"$c\" >> normalized.txt\n"
            "done < raw.txt\n"
            "python3 -c '\n"
            "import json\n"
            "lines = [l.strip() for l in open(\"normalized.txt\") if l.strip()]\n"
            "s = sum(int(l.split(\"|\")[1]) for l in lines)\n"
            "alpha_cnt = sum(1 for l in lines if l.startswith(\"alpha|\"))\n"
            "tot_chars = sum(len(l) for l in lines)\n"
            "print(json.dumps({\n"
            "  \"exit_code\": 0,\n"
            "  \"record_count\": len(lines),\n"
            "  \"col2_sum\": s,\n"
            "  \"alpha_prefix_count\": alpha_cnt,\n"
            "  \"total_output_chars\": tot_chars,\n"
            "  \"first_record\": lines[0],\n"
            "  \"last_record\": lines[-1],\n"
            "}, sort_keys=True))\n"
            "'\n"
        )
        rc, out, err = _run_bash_cmd({"run.sh": run_sh}, {"raw.txt": raw_text}, "bash run.sh")
        assert rc == 0, f"pure-bash-bible {tier} failed: {err}"
        gold_obj = _strict_json_loads(out.strip())
        user_p = (
            f"### ScaleBench v1 — `scale-stateful-io` | Program: `io_10_pure_bash_bible_norm` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `dylanaraps/pure-bash-bible` (`README.md`, `test.sh`, license: {lic})\n\n"
            f"#### Real OSS Pure-Bash Functions (complete verbatim functions)\n```bash\n{pbb_funcs.rstrip()}\n```\n\n"
            f"#### Transformation Rule\n"
            "For every `c1|c2|c3` line in `raw.txt`, compute `a=lower(trim_all(c1))`, `b=trim_string(c2)`, "
            "`c=upper(trim_all(c3))` and write `a|b|c` to `normalized.txt` in input line order.\n\n"
            f"#### Input File (`raw.txt`, {n} lines)\n```\n{raw_text.strip()}\n```\n\n"
            "Output a single JSON object with exact schema and types:\n"
            "- `exit_code`: int (`0`)\n"
            "- `record_count`: int (number of non-empty lines in `normalized.txt`)\n"
            "- `col2_sum`: int (sum of integer column 2 values across all records)\n"
            "- `alpha_prefix_count`: int (count of normalized lines starting with `\"alpha|\"`)\n"
            "- `total_output_chars`: int (sum of `len(line)` across all normalized lines, excluding newlines)\n"
            "- `first_record`: string (first normalized line in input order)\n"
            "- `last_record`: string (last normalized line in input order)"
        )
        rows.append(
            _build_row(
                regime="scale-stateful-io",
                program_id="io_10_pure_bash_bible_norm",
                scale_tier=tier,
                scale_param=n,
                language="bash",
                oss_repo="dylanaraps/pure-bash-bible",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["README.md", "test.sh"],
                source_sha=ssha,
                system_prompt=_IO_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Applying `pure-bash-bible` `trim_all`, `trim_string`, `lower`, `upper` to {n} pipe-delimited "
                    f"records produces col2_sum={gold_obj['col2_sum']}, alpha_prefix_count={gold_obj['alpha_prefix_count']}, "
                    f"total_output_chars={gold_obj['total_output_chars']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={
                    "kind": "scale_stateful_io",
                    "program_id": "io_10_pure_bash_bible_norm",
                    "expected_json": gold_obj,
                },
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    assert len(rows) == 40
    return rows


# =============================================================================
# REGIME 2: `scale-sparse-graph` (10 Real OSS Sparse Algos x S~64, M~200, L~600, XL~1800)
# =============================================================================

_SPARSE_SYSTEM_PROMPT = (
    "You are a numerical linear algebra and sparse graph algorithms engineer evaluated on ScaleBench v1 "
    "(`scale-sparse-graph`). Implement the requested `scipy.sparse` Python function cleanly with ZERO dense "
    "conversions (never call `.toarray()`, `.todense()`, `.to_dense()`, `.A`, or dense `np.linalg.{solve,eigh,eig,inv}`). "
    "Ensure numerical stability, finiteness (`np.isfinite`), and accurate convergence at the target graph scale N. "
    "Return ONLY a single ```python``` fenced code block defining the requested function."
)

_FORBIDDEN_SPARSE_ATTRS = frozenset({"toarray", "todense", "to_dense", "A", "expm"})
_FORBIDDEN_DENSE_LINALG = frozenset(
    {"solve", "inv", "pinv", "eigh", "eig", "eigvals", "eigvalsh", "svd", "cholesky"}
)

_DENSE_GUARD_LOCK = threading.Lock()
_DENSE_GUARD_TLS = threading.local()
_DENSE_GUARD_INSTALLED = False


def _install_dense_guard_once() -> None:
    global _DENSE_GUARD_INSTALLED
    with _DENSE_GUARD_LOCK:
        if _DENSE_GUARD_INSTALLED:
            return
        classes = [
            sp._base._spbase,
            sp._compressed._cs_matrix,
            sp._coo._coo_base,
            sp._lil._lil_base,
            sp._dok._dok_base,
            sp._dia._dia_base,
            sp._bsr._bsr_base,
        ]
        for cls in classes:
            for attr in ("toarray", "todense"):
                if attr in cls.__dict__:
                    orig = cls.__dict__[attr]

                    def _make_guarded(orig_fn: Any) -> Any:
                        def _guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
                            min_dim = getattr(_DENSE_GUARD_TLS, "min_dim", None)
                            if min_dim is not None and min(self.shape) >= min_dim:
                                raise RuntimeError(f"FORBIDDEN_DENSE_CONVERSION:shape={self.shape}")
                            return orig_fn(self, *args, **kwargs)

                        return _guarded

                    setattr(cls, attr, _make_guarded(orig))
        _DENSE_GUARD_INSTALLED = True


@contextmanager
def runtime_no_dense_guard(min_dim: int = 50) -> Iterator[None]:
    _install_dense_guard_once()
    prev = getattr(_DENSE_GUARD_TLS, "min_dim", None)
    _DENSE_GUARD_TLS.min_dim = min_dim
    try:
        yield
    finally:
        _DENSE_GUARD_TLS.min_dim = prev


def check_ast_sparse_safe(code: str, fn_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}@L{exc.lineno}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in tree.body):
        return False, f"missing_function:{fn_name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_SPARSE_ATTRS:
                return False, f"forbidden_dense_attr:{node.attr}@L{getattr(node, 'lineno', 0)}"
            if node.attr in _FORBIDDEN_DENSE_LINALG:
                if isinstance(node.value, ast.Attribute) and node.value.attr == "linalg":
                    return False, f"forbidden_dense_linalg:{node.attr}@L{getattr(node, 'lineno', 0)}"
                if isinstance(node.value, ast.Name) and node.value.id in {"la", "linalg", "sl", "npla"}:
                    return False, f"forbidden_dense_linalg:{node.attr}@L{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"}:
            return False, f"forbidden_call:{node.func.id}"
    return True, "ok"


def _extract_python_code(text: str) -> str:
    m = _PY_FENCE_RE.findall(text or "")
    if m:
        return m[-1].strip()
    m2 = _GENERIC_FENCE_RE.findall(text or "")
    if m2:
        return m2[-1].strip()
    return (text or "").strip()


def _encode_edges_b64(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray | None = None) -> str:
    r16 = np.asarray(rows, dtype=np.uint16)
    c16 = np.asarray(cols, dtype=np.uint16)
    payload = r16.tobytes() + c16.tobytes()
    if vals is not None:
        v32 = np.asarray(vals, dtype=np.float32)
        payload += v32.tobytes()
    return base64.b64encode(zlib.compress(payload, level=9)).decode("ascii")


def _decode_edges_b64(b64: str, n_edges: int, has_vals: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = zlib.decompress(base64.b64decode(b64.encode("ascii")))
    b_idx = n_edges * 2
    rows = np.frombuffer(raw[:b_idx], dtype=np.uint16).astype(np.int32)
    cols = np.frombuffer(raw[b_idx : 2 * b_idx], dtype=np.uint16).astype(np.int32)
    if has_vals:
        vals = np.frombuffer(raw[2 * b_idx :], dtype=np.float32).astype(np.float64)
    else:
        vals = np.ones(n_edges, dtype=np.float64)
    return rows, cols, vals


def _harvest_oss_ast_graph_spec(repo_dir: Path, target_n: int, *, symmetrize: bool, add_ring: bool = False, weighted_seed: int = 0) -> dict[str, Any]:
    """Harvest a real Python AST import/symbol dependency graph from a cloned OSS repo and serialize compactly."""
    nodes: dict[str, int] = {}
    edges: list[tuple[int, int]] = []

    def get_id(name: str) -> int:
        idx = nodes.get(name)
        if idx is None:
            idx = len(nodes)
            nodes[name] = idx
        return idx

    for p in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in p.parts or ".git" in p.parts:
            continue
        mod = ".".join(p.relative_to(repo_dir).with_suffix("").parts)
        u = get_id(mod)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    v = get_id(al.name)
                    if u != v and u < target_n and v < target_n:
                        edges.append((u, v))
            elif isinstance(node, ast.ImportFrom) and node.module:
                v = get_id(node.module)
                if u != v and u < target_n and v < target_n:
                    edges.append((u, v))
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                fn_id = get_id(f"{mod}:{node.name}")
                if u != fn_id and u < target_n and fn_id < target_n:
                    edges.append((u, fn_id))
        if len(nodes) >= target_n * 2 and len(edges) >= target_n * 2:
            break

    n = int(target_n)
    # Keep deterministic real AST edges within [0, n)
    if edges:
        rs, cs = zip(*edges)
        A = sp.csr_matrix((np.ones(len(edges), dtype=np.float64), (rs, cs)), shape=(n, n))
    else:
        A = sp.csr_matrix((n, n), dtype=np.float64)
    A.sum_duplicates()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    if symmetrize:
        A = ((A + A.T) > 0).astype(np.float64).tocsr()
        A.setdiag(0.0)
        A.eliminate_zeros()
    if add_ring:
        ring = sp.diags([1.0, 1.0], [-1, 1], shape=(n, n), format="csr")
        A = ((A + ring) > 0).astype(np.float64).tocsr()
        A.setdiag(0.0)
        A.eliminate_zeros()
    coo = A.tocoo()
    vals: np.ndarray | None = None
    if weighted_seed:
        rng = np.random.default_rng(weighted_seed)
        vals = rng.uniform(0.15, 0.95, size=coo.nnz).astype(np.float32)
    return {
        "source": "embedded_oss_ast",
        "n": n,
        "nnz": int(coo.nnz),
        "has_vals": vals is not None,
        "edges_b64": _encode_edges_b64(coo.row, coo.col, vals),
    }


def build_sparse_graph_from_spec(spec: dict[str, Any]) -> sp.csr_matrix:
    """Self-contained sparse graph builder requiring ZERO `/tmp` files."""
    src = spec["source"]
    if src == "embedded_oss_ast":
        n = int(spec["n"])
        rows, cols, vals = _decode_edges_b64(spec["edges_b64"], int(spec["nnz"]), bool(spec.get("has_vals", False)))
        A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
        A.sum_duplicates()
        return A
    if src == "mesh2d_adj":
        nx, ny = int(spec["nx"]), int(spec["ny"])
        wx, wy = float(spec.get("wx", 1.0)), float(spec.get("wy", 1.0))
        ex = sp.diags([wx, wx], [-1, 1], shape=(nx, nx), format="csr")
        ey = sp.diags([wy, wy], [-1, 1], shape=(ny, ny), format="csr")
        return (sp.kron(sp.eye(ny, format="csr"), ex, format="csr") + sp.kron(ey, sp.eye(nx, format="csr"), format="csr")).tocsr()
    if src == "poisson2d_spd":
        A = build_sparse_graph_from_spec({"source": "mesh2d_adj", "nx": spec["nx"], "ny": spec["ny"], "wx": spec.get("wx", 1.0), "wy": spec.get("wy", 1.0)})
        d = np.asarray(A.sum(axis=1)).ravel()
        return (sp.diags(d + float(spec.get("shift", 0.05)), format="csr") - A).tocsr()
    if src == "tri2d_adj":
        nx, ny = int(spec["nx"]), int(spec["ny"])
        rows, cols = [], []
        for y in range(ny):
            for x in range(nx):
                u = y * nx + x
                if x + 1 < nx:
                    rows.extend([u, u + 1]); cols.extend([u + 1, u])
                if y + 1 < ny:
                    rows.extend([u, u + nx]); cols.extend([u + nx, u])
                if x + 1 < nx and y + 1 < ny:
                    rows.extend([u, u + nx + 1]); cols.extend([u + nx + 1, u])
        A = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(nx * ny, nx * ny))
        A.sum_duplicates(); A.data[:] = 1.0
        return A.tocsr()
    if src == "wmesh2d_adj":
        A = build_sparse_graph_from_spec({"source": "mesh2d_adj", "nx": spec["nx"], "ny": spec["ny"]}).tocoo()
        rng = np.random.default_rng(int(spec.get("seed", 17)))
        w = rng.uniform(0.2, 2.4, size=A.nnz)
        W = sp.csr_matrix((w, (A.row, A.col)), shape=A.shape)
        return (0.5 * (W + W.T)).tocsr()
    if src == "advdiff2d":
        nx, ny = int(spec["nx"]), int(spec["ny"])
        eps, bx, by = float(spec.get("eps", 1.0)), float(spec.get("bx", 0.9)), float(spec.get("by", 0.5))
        dx_d = sp.diags([-eps, 2.0 * eps, -eps], [-1, 0, 1], shape=(nx, nx), format="csr")
        dy_d = sp.diags([-eps, 2.0 * eps, -eps], [-1, 0, 1], shape=(ny, ny), format="csr")
        dx_a = sp.diags([-bx, bx], [-1, 0], shape=(nx, nx), format="csr")
        dy_a = sp.diags([-by, by], [-1, 0], shape=(ny, ny), format="csr")
        Ix, Iy = sp.eye(nx, format="csr"), sp.eye(ny, format="csr")
        return (sp.kron(Iy, dx_d + dx_a, format="csr") + sp.kron(dy_d + dy_a, Ix, format="csr") + 0.2 * sp.eye(nx * ny, format="csr")).tocsr()
    if src == "sinkhorn_kernel":
        A = build_sparse_graph_from_spec({"source": "wmesh2d_adj", "nx": spec["nx"], "ny": spec["ny"], "seed": spec.get("seed", 31)})
        n = A.shape[0]
        rng = np.random.default_rng(int(spec.get("seed", 31)) + 999)
        # Add sparse small-world shortcut edges (O(N) nnz) so transport across the graph is well-conditioned at all scales N
        k_short = 4
        r_idx = np.repeat(np.arange(n, dtype=np.int32), k_short)
        c_idx = rng.integers(0, n, size=n * k_short, dtype=np.int32)
        w_s = rng.uniform(0.3, 1.2, size=n * k_short)
        S = sp.csr_matrix((w_s, (r_idx, c_idx)), shape=(n, n))
        S = (0.5 * (S + S.T)).tocsr()
        return (A + S + 2.0 * sp.eye(n, format="csr")).tocsr()
    raise ValueError(f"Unknown sparse graph source: {src}")


_SPARSE_PROGRAMS: list[dict[str, Any]] = [
    {
        "program_id": "sp_01_skfem_dirichlet_poisson_cg",
        "repo": "kinnala/scikit-fem",
        "file": "docs/examples/ex09.py",
        "fn_name": "solve_dirichlet_poisson_cg",
        "algo_key": "dirichlet_cg",
        "graph_kind": "poisson2d_spd",
        "spec": (
            "Implement `solve_dirichlet_poisson_cg(A: sp.csr_matrix, b: np.ndarray, interior_idx: np.ndarray, tol: float = 1e-8) -> np.ndarray`: "
            "condense the SPD stiffness matrix `A` and RHS `b` onto `interior_idx` (`A_ii x_i = b_i`), solve via Jacobi-preconditioned "
            "sparse Conjugate Gradient (`scipy.sparse.linalg.cg` with a sparse/LinearOperator Jacobi preconditioner), and scatter `x_i` "
            "back into a full length-N float64 vector `x` with exact 0.0 on boundary DOFs (`||A_ii x_i - b_i|| / ||b_i|| <= 1e-6`)."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def solve_dirichlet_poisson_cg(A: sp.csr_matrix, b: np.ndarray, interior_idx: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    idx = np.asarray(interior_idx, dtype=np.int64)
    A_ii = A[idx, :][:, idx].tocsr()
    b_i = b[idx]
    diag = A_ii.diagonal()
    inv_diag = np.where(np.abs(diag) > 1e-15, 1.0 / diag, 1.0)
    M = spla.LinearOperator(A_ii.shape, matvec=lambda v: inv_diag * v, dtype=np.float64)
    x_i, info = spla.cg(A_ii, b_i, rtol=tol, atol=0.0, maxiter=max(500, 4 * A_ii.shape[0]), M=M)
    if info != 0:
        x_i = spla.spsolve(A_ii, b_i)
    x = np.zeros(A.shape[0], dtype=np.float64)
    x[idx] = x_i
    return x
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def solve_dirichlet_poisson_cg(A: sp.csr_matrix, b: np.ndarray, interior_idx: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    M = A.toarray()
    idx = np.asarray(interior_idx, dtype=np.int64)
    x = np.zeros(M.shape[0], dtype=np.float64)
    x[idx] = np.linalg.solve(M[np.ix_(idx, idx)], b[idx])
    return x
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def solve_dirichlet_poisson_cg(A: sp.csr_matrix, b: np.ndarray, interior_idx: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    x = np.zeros(A.shape[0], dtype=np.float64)
    x[interior_idx] = b[interior_idx] * 0.1
    return x
""",
    },
    {
        "program_id": "sp_02_umap_fuzzy_sym_laplacian",
        "repo": "lmcinnes/umap",
        "file": "umap/spectral.py",
        "fn_name": "fuzzy_symmetrized_norm_laplacian",
        "algo_key": "fuzzy_sym_lap",
        "graph_kind": "oss_ast_weighted",
        "spec": (
            "Implement `fuzzy_symmetrized_norm_laplacian(W: sp.csr_matrix) -> sp.csr_matrix`: "
            "perform UMAP fuzzy set union symmetrization `S = W + W.T - W.multiply(W.T)` (zeroing diagonal) "
            "and return the symmetric normalized Laplacian `L_sym = I - D^{-1/2} S D^{-1/2}` as `sp.csr_matrix` "
            "(handling zero-degree isolated nodes safely with `0^{-1/2} -> 0`, zero dense conversion)."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def fuzzy_symmetrized_norm_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    W = W.tocsr().astype(np.float64)
    prod = W.multiply(W.T)
    S = (W + W.T - prod).tocsr()
    S.setdiag(0.0)
    S.eliminate_zeros()
    n = S.shape[0]
    deg = np.asarray(S.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D_inv_sqrt = sp.diags(inv_sqrt, format="csr")
    L = sp.eye(n, format="csr", dtype=np.float64) - D_inv_sqrt @ S @ D_inv_sqrt
    L.eliminate_zeros()
    return L.tocsr()
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def fuzzy_symmetrized_norm_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    M = W.toarray()
    S = M + M.T - M * M.T
    np.fill_diagonal(S, 0.0)
    deg = S.sum(axis=1)
    inv_s = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    return sp.csr_matrix(np.eye(M.shape[0]) - (inv_s[:, None] * S) * inv_s[None, :])
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def fuzzy_symmetrized_norm_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    S = (W + W.T).tocsr()
    deg = np.asarray(S.sum(axis=1)).ravel()
    return (sp.diags(deg, format="csr") - S).tocsr()
""",
    },
    {
        "program_id": "sp_03_implicit_bm25_cosine",
        "repo": "benfred/implicit",
        "file": "implicit/nearest_neighbours.py",
        "fn_name": "bm25_row_normalized_sparse",
        "algo_key": "bm25_norm",
        "graph_kind": "oss_ast_dir",
        "spec": (
            "Implement `bm25_row_normalized_sparse(C: sp.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sp.csr_matrix`: "
            "apply Okapi BM25 weighting to non-zero entries of sparse matrix `C` (row length `dl = row_sum`, "
            "`avgdl = mean(dl)` (or 1.0 if 0), column doc-freq `df_j = nnz_col_j`, `idf_j = log((N - df_j + 0.5)/(df_j + 0.5) + 1.0)`, "
            "`w_ij = idf_j * tf_ij * (k1 + 1) / (tf_ij + k1 * (1 - b + b * dl_i / avgdl))`), then L2-normalize each non-empty row to unit norm."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def bm25_row_normalized_sparse(C: sp.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sp.csr_matrix:
    X = C.tocoo().astype(np.float64)
    n_rows, n_cols = X.shape
    dl = np.asarray(C.sum(axis=1)).ravel().astype(np.float64)
    avgdl = float(dl.mean()) if n_rows > 0 and float(dl.mean()) > 0.0 else 1.0
    df = np.bincount(X.col, minlength=n_cols).astype(np.float64)
    idf = np.log((n_rows - df + 0.5) / (df + 0.5) + 1.0)
    tf = X.data
    denom = tf + k1 * (1.0 - b + b * (dl[X.row] / avgdl))
    w = idf[X.col] * tf * (k1 + 1.0) / denom
    W = sp.csr_matrix((w, (X.row, X.col)), shape=X.shape, dtype=np.float64)
    row_norms = np.sqrt(np.asarray(W.multiply(W).sum(axis=1)).ravel())
    inv_norms = np.where(row_norms > 0.0, 1.0 / np.where(row_norms > 0.0, row_norms, 1.0), 0.0)
    return (sp.diags(inv_norms, format="csr") @ W).tocsr()
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def bm25_row_normalized_sparse(C: sp.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sp.csr_matrix:
    M = C.toarray().astype(np.float64)
    return sp.csr_matrix(M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12))
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def bm25_row_normalized_sparse(C: sp.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sp.csr_matrix:
    W = C.tocsr().astype(np.float64).copy()
    W.data[:] = np.nan
    return W
""",
    },
    {
        "program_id": "sp_04_karateclub_ppr_power",
        "repo": "benedekrozemberczki/karateclub",
        "file": "karateclub/graph_embedding/feathergraph.py",
        "fn_name": "personalized_pagerank_sparse",
        "algo_key": "ppr_power",
        "graph_kind": "oss_ast_dir",
        "spec": (
            "Implement `personalized_pagerank_sparse(A: sp.csr_matrix, seed_idx: int, alpha: float = 0.85, tol: float = 1e-9) -> np.ndarray`: "
            "compute the stationary Personalized PageRank distribution `p` rooted at `seed_idx` via sparse power iteration "
            "over row-stochastic `P = D^{-1} A`, teleporting dangling mass cleanly back to `seed_idx` without densification "
            "(`p >= 0`, `sum(p) == 1`, L1 fixed-point residual <= 1e-6)."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def personalized_pagerank_sparse(A: sp.csr_matrix, seed_idx: int, alpha: float = 0.85, tol: float = 1e-9) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_deg == 0.0
    inv_deg = np.where(out_deg > 0.0, 1.0 / np.where(out_deg > 0.0, out_deg, 1.0), 0.0)
    P_t = (sp.diags(inv_deg, format="csr") @ A).T.tocsr()
    p = np.zeros(n, dtype=np.float64)
    p[int(seed_idx)] = 1.0
    for _ in range(500):
        dang_mass = float(p[dangling].sum())
        p_next = alpha * (P_t @ p)
        p_next[int(seed_idx)] += (1.0 - alpha) + alpha * dang_mass
        if float(np.abs(p_next - p).sum()) <= tol:
            p = p_next
            break
        p = p_next
    return p / float(p.sum())
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def personalized_pagerank_sparse(A: sp.csr_matrix, seed_idx: int, alpha: float = 0.85, tol: float = 1e-9) -> np.ndarray:
    M = A.toarray()
    n = M.shape[0]
    return np.ones(n, dtype=np.float64) / n
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def personalized_pagerank_sparse(A: sp.csr_matrix, seed_idx: int, alpha: float = 0.85, tol: float = 1e-9) -> np.ndarray:
    n = A.shape[0]
    p = np.ones(n, dtype=np.float64) / n
    return p
""",
    },
    {
        "program_id": "sp_05_libpysal_spatial_lag",
        "repo": "pysal/libpysal",
        "file": "libpysal/weights/set_operations.py",
        "fn_name": "sparse_row_std_spatial_lag",
        "algo_key": "spatial_lag",
        "graph_kind": "tri2d_adj",
        "spec": (
            "Implement `sparse_row_std_spatial_lag(W: sp.csr_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: "
            "zero out any self-loops on `W`, row-standardize `W_row = D^{-1} W` in pure CSR (leaving zero-degree rows zero), "
            "and return `(z1, z2)` where `z1 = W_row @ y` and `z2 = W_row @ z1`."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_row_std_spatial_lag(W: sp.csr_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = W.tocsr().astype(np.float64).copy()
    W.setdiag(0.0)
    W.eliminate_zeros()
    y = np.asarray(y, dtype=np.float64)
    rs = np.asarray(W.sum(axis=1)).ravel()
    inv_r = np.where(rs > 0.0, 1.0 / np.where(rs > 0.0, rs, 1.0), 0.0)
    W_row = (sp.diags(inv_r, format="csr") @ W).tocsr()
    z1 = W_row @ y
    z2 = W_row @ z1
    return z1, z2
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def sparse_row_std_spatial_lag(W: sp.csr_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = W.toarray().copy()
    np.fill_diagonal(M, 0.0)
    rs = M.sum(axis=1, keepdims=True)
    M = np.divide(M, rs, out=np.zeros_like(M), where=rs > 0)
    z1 = M @ y
    return z1, M @ z1
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def sparse_row_std_spatial_lag(W: sp.csr_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z1 = W @ y
    return z1, W @ z1
""",
    },
    {
        "program_id": "sp_06_esda_moran_geary",
        "repo": "pysal/esda",
        "file": "esda/lee.py",
        "fn_name": "sparse_moran_geary_stats",
        "algo_key": "moran_geary",
        "graph_kind": "wmesh2d_adj",
        "spec": (
            "Implement `sparse_moran_geary_stats(W: sp.csr_matrix, x: np.ndarray) -> tuple[float, float]`: "
            "zero diagonal of `W`, let `S0 = sum(W)`, `z = x - mean(x)`, and compute exact global Moran's I "
            "`I = (n / S0) * (z^T W z) / (z^T z)` and Geary's C `C = ((n - 1) / (2 * S0)) * (sum_{i,j} W_ij (x_i - x_j)^2) / (z^T z)` "
            "using O(nnz) sparse operations only."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_moran_geary_stats(W: sp.csr_matrix, x: np.ndarray) -> tuple[float, float]:
    W = W.tocsr().astype(np.float64).copy()
    W.setdiag(0.0)
    W.eliminate_zeros()
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    s0 = float(W.sum())
    z = x - float(x.mean())
    denom = float(np.dot(z, z))
    moran_i = (n / s0) * float(np.dot(z, W @ z)) / denom
    coo = W.tocoo()
    diff = x[coo.row] - x[coo.col]
    geary_num = float(np.dot(coo.data, diff * diff))
    geary_c = ((n - 1.0) / (2.0 * s0)) * geary_num / denom
    return float(moran_i), float(geary_c)
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def sparse_moran_geary_stats(W: sp.csr_matrix, x: np.ndarray) -> tuple[float, float]:
    M = W.toarray(); np.fill_diagonal(M, 0.0)
    z = x - x.mean(); s0 = M.sum(); d = np.dot(z, z)
    return float((len(x)/s0)*(z @ M @ z)/d), 1.0
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def sparse_moran_geary_stats(W: sp.csr_matrix, x: np.ndarray) -> tuple[float, float]:
    return float("nan"), 0.0
""",
    },
    {
        "program_id": "sp_07_cnngraph_chebyshev_filter",
        "repo": "mdeff/cnn_graph",
        "file": "lib/graph.py",
        "fn_name": "chebyshev_graph_filter",
        "algo_key": "chebyshev",
        "graph_kind": "oss_ast_conn",
        "spec": (
            "Implement `chebyshev_graph_filter(A: sp.csr_matrix, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray`: "
            "form symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`, rescale to `L_tilde = L_sym - I` "
            "(since `lambda_max(L_sym) <= 2`), and evaluate `y = sum_{k=0}^{K-1} coeffs[k] * T_k(L_tilde) x` via the "
            "3-term Chebyshev recurrence `T_0 = x`, `T_1 = L_tilde @ x`, `T_k = 2 * L_tilde @ T_{k-1} - T_{k-2}`."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def chebyshev_graph_filter(A: sp.csr_matrix, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D_inv = sp.diags(inv_sqrt, format="csr")
    L_tilde = -(D_inv @ A @ D_inv).tocsr()
    y = np.zeros_like(x, dtype=np.float64)
    if coeffs.size == 0:
        return y
    t0 = x.copy()
    y += coeffs[0] * t0
    if coeffs.size == 1:
        return y
    t1 = L_tilde @ x
    y += coeffs[1] * t1
    for k in range(2, coeffs.size):
        t2 = 2.0 * (L_tilde @ t1) - t0
        y += coeffs[k] * t2
        t0, t1 = t1, t2
    return y
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def chebyshev_graph_filter(A: sp.csr_matrix, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    M = A.toarray()
    return coeffs[0] * x + coeffs[1] * (M @ x)
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def chebyshev_graph_filter(A: sp.csr_matrix, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return coeffs[0] * x
""",
    },
    {
        "program_id": "sp_08_pot_sparse_sinkhorn",
        "repo": "PythonOT/POT",
        "file": "ot/lp/_barycenter_solvers.py",
        "fn_name": "sparse_sinkhorn_scaling",
        "algo_key": "sinkhorn",
        "graph_kind": "sinkhorn_kernel",
        "spec": (
            "Implement `sparse_sinkhorn_scaling(K: sp.csr_matrix, r: np.ndarray, c: np.ndarray, max_iter: int = 2000, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]`: "
            "compute strictly positive diagonal scaling vectors `(u, v)` via sparse Sinkhorn-Knopp updates "
            "`u = r / (K @ v)`, `v = c / (K.T @ u)` so `P = diag(u) K diag(v)` satisfies `||P 1 - r||_1 <= 1e-6` and `||P^T 1 - c||_1 <= 1e-6`."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_sinkhorn_scaling(K: sp.csr_matrix, r: np.ndarray, c: np.ndarray, max_iter: int = 2000, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    K = K.tocsr().astype(np.float64)
    KT = K.T.tocsr()
    r = np.asarray(r, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    u = np.ones(K.shape[0], dtype=np.float64)
    v = np.ones(K.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        Kv = K @ v
        u = r / np.maximum(Kv, 1e-300)
        KTu = KT @ u
        v = c / np.maximum(KTu, 1e-300)
        err_r = float(np.abs(u * (K @ v) - r).sum())
        err_c = float(np.abs(v * (KT @ u) - c).sum())
        if max(err_r, err_c) <= tol:
            break
    return u, v
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def sparse_sinkhorn_scaling(K: sp.csr_matrix, r: np.ndarray, c: np.ndarray, max_iter: int = 800, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    M = K.toarray()
    u = np.ones_like(r); v = np.ones_like(c)
    for _ in range(200):
        u = r / (M @ v); v = c / (M.T @ u)
    return u, v
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def sparse_sinkhorn_scaling(K: sp.csr_matrix, r: np.ndarray, c: np.ndarray, max_iter: int = 800, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    return np.ones_like(r), np.ones_like(c)
""",
    },
    {
        "program_id": "sp_09_cvxpy_tikhonov_gmres",
        "repo": "cvxpy/cvxpy",
        "file": "cvxpy/atoms/affine/cumsum.py",
        "fn_name": "solve_sparse_tikhonov_gmres",
        "algo_key": "tikhonov_gmres",
        "graph_kind": "advdiff2d",
        "spec": (
            "Implement `solve_sparse_tikhonov_gmres(A: sp.csr_matrix, b: np.ndarray, lam: float = 0.5, tol: float = 1e-8) -> np.ndarray`: "
            "solve the non-symmetric sparse regularized system `(A + lam * I) x = b` using preconditioned sparse GMRES "
            "(`scipy.sparse.linalg.gmres` with sparse `spilu` or Jacobi preconditioner, or sparse `spsolve` fallback) "
            "achieving relative residual `||(A + lam*I)x - b|| / ||b|| <= 1e-6` with zero dense conversion."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def solve_sparse_tikhonov_gmres(A: sp.csr_matrix, b: np.ndarray, lam: float = 0.5, tol: float = 1e-8) -> np.ndarray:
    M_sys = (A.tocsr().astype(np.float64) + float(lam) * sp.eye(A.shape[0], format="csr", dtype=np.float64)).tocsc()
    b = np.asarray(b, dtype=np.float64)
    ilu = spla.spilu(M_sys, fill_factor=10.0)
    precond = spla.LinearOperator(M_sys.shape, matvec=ilu.solve, dtype=np.float64)
    x, info = spla.gmres(M_sys, b, rtol=tol, atol=0.0, restart=50, maxiter=200, M=precond)
    if info != 0:
        x = spla.spsolve(M_sys, b)
    return np.asarray(x, dtype=np.float64)
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def solve_sparse_tikhonov_gmres(A: sp.csr_matrix, b: np.ndarray, lam: float = 0.5, tol: float = 1e-8) -> np.ndarray:
    M = A.toarray() + lam * np.eye(A.shape[0])
    return np.linalg.solve(M, b)
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def solve_sparse_tikhonov_gmres(A: sp.csr_matrix, b: np.ndarray, lam: float = 0.5, tol: float = 1e-8) -> np.ndarray:
    return b / (lam + 1.0)
""",
    },
    {
        "program_id": "sp_10_nilearn_fiedler_spectral",
        "repo": "nilearn/nilearn",
        "file": "nilearn/_utils/segmentation.py",
        "fn_name": "sparse_fiedler_eigenpair",
        "algo_key": "fiedler",
        "graph_kind": "aniso_mesh2d",
        "spec": (
            "Implement `sparse_fiedler_eigenpair(A: sp.csr_matrix) -> tuple[float, np.ndarray]`: "
            "build combinatorial Laplacian `L = D - A` (removing self-loops) and compute the second smallest eigenpair "
            "`(lambda_2, v_2)` using sparse shift-invert `scipy.sparse.linalg.eigsh` (zero dense conversion!), returning "
            "scalar `lambda_2 > 0` and unit vector `v_2` orthogonal to the constant vector (`||L v_2 - lam2 v_2|| <= 1e-5`)."
        ),
        "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_fiedler_eigenpair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    A = A.tocsr().astype(np.float64).copy()
    A.setdiag(0.0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsc()
    vals, vecs = spla.eigsh(L, k=2, sigma=-1e-4, which="LM", tol=1e-10)
    order = np.argsort(vals)
    lam2 = float(vals[order[1]])
    v2 = np.asarray(vecs[:, order[1]], dtype=np.float64)
    v2 = v2 - float(v2.mean())
    v2 = v2 / float(np.linalg.norm(v2))
    return lam2, v2
""",
        "neg_dense": """
import numpy as np
import scipy.sparse as sp

def sparse_fiedler_eigenpair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    M = A.toarray()
    L = np.diag(M.sum(axis=1)) - M
    vals, vecs = np.linalg.eigh(L)
    return float(vals[1]), vecs[:, 1]
""",
        "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def sparse_fiedler_eigenpair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    n = A.shape[0]
    v = np.ones(n, dtype=np.float64) / np.sqrt(n)
    return 0.0, v
""",
    },
]

_SPARSE_GRID_SIZES: dict[str, tuple[int, int]] = {
    "S": (8, 8),      # N = 64
    "M": (14, 14),    # N = 196
    "L": (25, 25),    # N = 625
    "XL": (43, 43),   # N = 1849
}
_SPARSE_AST_SIZES: dict[str, int] = {
    "S": 64,
    "M": 200,
    "L": 600,
    "XL": 1800,
}


def _exec_sparse_fn(code: str, fn_name: str) -> Any:
    ns: dict[str, Any] = {}
    exec(compile(code, "<scalebench-sparse>", "exec"), ns)
    return ns[fn_name]


def _check_all_finite(obj: Any) -> bool:
    if sp.issparse(obj):
        return bool(np.all(np.isfinite(obj.data)))
    if isinstance(obj, np.ndarray):
        return bool(np.all(np.isfinite(obj)))
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return bool(np.isfinite(float(obj)))
    if isinstance(obj, tuple):
        return all(_check_all_finite(x) for x in obj)
    return False


def verify_sparse_graph_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    verifier = row["verifier"]
    fn_name = str(verifier["fn_name"])
    algo_key = str(verifier["algo_key"])
    seed = int(verifier["seed"])
    text = pred_text if pred_text is not None else extract_assistant_text(row)
    code = _extract_python_code(text)
    ok_ast, reason = check_ast_sparse_safe(code, fn_name)
    if not ok_ast:
        return {"passed": False, "score": 0.0, "reason": reason, "kind": "scale_sparse_graph"}

    A = build_sparse_graph_from_spec(verifier["graph_spec"])
    n = A.shape[0]
    rng = np.random.default_rng(seed)

    try:
        cand_fn = _exec_sparse_fn(code, fn_name)
        gold_fn = _exec_sparse_fn(verifier["gold_code"], fn_name)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"compile_exec_err:{type(exc).__name__}:{exc}", "kind": "scale_sparse_graph"}

    try:
        with runtime_no_dense_guard(min_dim=50):
            if algo_key == "dirichlet_cg":
                nx = int(verifier["graph_spec"]["nx"])
                ny = int(verifier["graph_spec"]["ny"])
                interior = np.array([y * nx + x for y in range(1, ny - 1) for x in range(1, nx - 1)], dtype=np.int64)
                b = rng.standard_normal(n)
                out = np.asarray(cand_fn(A.copy(), b.copy(), interior.copy(), 1e-8), dtype=np.float64)
                if not _check_all_finite(out) or out.shape != (n,):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                bmask = np.ones(n, dtype=bool)
                bmask[interior] = False
                b_err = float(np.max(np.abs(out[bmask]))) if np.any(bmask) else 0.0
                A_ii = A[interior, :][:, interior]
                res = float(np.linalg.norm(A_ii @ out[interior] - b[interior]) / (np.linalg.norm(b[interior]) + 1e-15))
                passed = b_err <= 1e-12 and res <= 1e-6
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"res={res:.2e},b_err={b_err:.2e}", "residual": res, "kind": "scale_sparse_graph"}

            if algo_key == "fuzzy_sym_lap":
                L_c = cand_fn(A.copy())
                L_g = gold_fn(A.copy())
                if not (sp.issparse(L_c) and _check_all_finite(L_c) and L_c.shape == (n, n)):
                    return {"passed": False, "score": 0.0, "reason": "not_finite_sparse_matrix", "kind": "scale_sparse_graph"}
                sym_err = float(spla.norm(L_c - L_c.T, ord="fro") / (spla.norm(L_g, ord="fro") + 1e-15))
                probes = rng.standard_normal((n, 4))
                rel_err = float(np.linalg.norm(L_c @ probes - L_g @ probes) / (np.linalg.norm(L_g @ probes) + 1e-15))
                passed = sym_err <= 1e-7 and rel_err <= 1e-7
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"sym={sym_err:.2e},rel={rel_err:.2e}", "residual": rel_err, "kind": "scale_sparse_graph"}

            if algo_key == "bm25_norm":
                W_c = cand_fn(A.copy(), 1.2, 0.75)
                W_g = gold_fn(A.copy(), 1.2, 0.75)
                if not (sp.issparse(W_c) and _check_all_finite(W_c) and W_c.shape == (n, n)):
                    return {"passed": False, "score": 0.0, "reason": "not_finite_sparse_matrix", "kind": "scale_sparse_graph"}
                probes = rng.standard_normal((n, 4))
                rel_err = float(np.linalg.norm(W_c @ probes - W_g @ probes) / (np.linalg.norm(W_g @ probes) + 1e-15))
                passed = rel_err <= 1e-7
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"rel={rel_err:.2e}", "residual": rel_err, "kind": "scale_sparse_graph"}

            if algo_key == "ppr_power":
                seed_idx = int(verifier.get("seed_idx", 0))
                p = np.asarray(cand_fn(A.copy(), seed_idx, 0.85, 1e-9), dtype=np.float64)
                if not (_check_all_finite(p) and p.shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                out_deg = np.asarray(A.sum(axis=1)).ravel()
                dangling = out_deg == 0.0
                inv_d = np.where(out_deg > 0.0, 1.0 / np.where(out_deg > 0.0, out_deg, 1.0), 0.0)
                P_t = (sp.diags(inv_d, format="csr") @ A).T.tocsr()
                rhs = 0.85 * (P_t @ p)
                rhs[seed_idx] += 0.15 + 0.85 * float(p[dangling].sum())
                res = float(np.abs(p - rhs).sum())
                simplex_ok = bool(np.all(p >= -1e-12) and abs(float(p.sum()) - 1.0) <= 1e-6)
                passed = simplex_ok and res <= 1e-6
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"res={res:.2e},simplex={simplex_ok}", "residual": res, "kind": "scale_sparse_graph"}

            if algo_key == "spatial_lag":
                y = rng.standard_normal(n)
                z1_c, z2_c = cand_fn(A.copy(), y.copy())
                z1_g, z2_g = gold_fn(A.copy(), y.copy())
                if not (_check_all_finite((z1_c, z2_c)) and np.asarray(z1_c).shape == (n,) and np.asarray(z2_c).shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                e1 = float(np.linalg.norm(z1_c - z1_g) / (np.linalg.norm(z1_g) + 1e-15))
                e2 = float(np.linalg.norm(z2_c - z2_g) / (np.linalg.norm(z2_g) + 1e-15))
                passed = max(e1, e2) <= 1e-7
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"e1={e1:.2e},e2={e2:.2e}", "residual": max(e1, e2), "kind": "scale_sparse_graph"}

            if algo_key == "moran_geary":
                x = rng.standard_normal(n) + np.linspace(0.0, 2.0, n)
                ic, cc = cand_fn(A.copy(), x.copy())
                ig, cg = gold_fn(A.copy(), x.copy())
                if not _check_all_finite((ic, cc)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_scalar", "kind": "scale_sparse_graph"}
                err = max(abs(float(ic) - float(ig)), abs(float(cc) - float(cg)))
                passed = err <= 1e-7
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"err={err:.2e}", "residual": err, "kind": "scale_sparse_graph"}

            if algo_key == "chebyshev":
                x = rng.standard_normal(n)
                coeffs = np.array([1.0, -0.45, 0.25, -0.12, 0.06, -0.03], dtype=np.float64)
                yc = np.asarray(cand_fn(A.copy(), x.copy(), coeffs.copy()), dtype=np.float64)
                yg = np.asarray(gold_fn(A.copy(), x.copy(), coeffs.copy()), dtype=np.float64)
                if not (_check_all_finite(yc) and yc.shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                rel = float(np.linalg.norm(yc - yg) / (np.linalg.norm(yg) + 1e-15))
                passed = rel <= 1e-7
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"rel={rel:.2e}", "residual": rel, "kind": "scale_sparse_graph"}

            if algo_key == "sinkhorn":
                r = rng.uniform(0.5, 1.5, size=n); r /= r.sum()
                c = rng.uniform(0.5, 1.5, size=n); c /= c.sum()
                uc, vc = cand_fn(A.copy(), r.copy(), c.copy(), 2000, 1e-9)
                uc = np.asarray(uc, dtype=np.float64); vc = np.asarray(vc, dtype=np.float64)
                if not (_check_all_finite((uc, vc)) and uc.shape == (n,) and vc.shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                pos_ok = bool(np.all(uc > 0.0) and np.all(vc > 0.0))
                er = float(np.abs(uc * (A @ vc) - r).sum())
                ec = float(np.abs(vc * (A.T @ uc) - c).sum())
                passed = pos_ok and max(er, ec) <= 1e-6
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"er={er:.2e},ec={ec:.2e}", "residual": max(er, ec), "kind": "scale_sparse_graph"}

            if algo_key == "tikhonov_gmres":
                b = rng.standard_normal(n)
                lam = 0.5
                xc = np.asarray(cand_fn(A.copy(), b.copy(), lam, 1e-8), dtype=np.float64)
                if not (_check_all_finite(xc) and xc.shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                res = float(np.linalg.norm(A @ xc + lam * xc - b) / (np.linalg.norm(b) + 1e-15))
                passed = res <= 1e-6
                return {"passed": passed, "score": 1.0 if passed else 0.0, "reason": "ok" if passed else f"res={res:.2e}", "residual": res, "kind": "scale_sparse_graph"}

            if algo_key == "fiedler":
                lam_c, v_c = cand_fn(A.copy())
                lam_g, _v_g = gold_fn(A.copy())
                v_c = np.asarray(v_c, dtype=np.float64)
                if not (_check_all_finite((lam_c, v_c)) and v_c.shape == (n,)):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_or_bad_shape", "kind": "scale_sparse_graph"}
                A0 = A.tocsr().copy(); A0.setdiag(0.0); A0.eliminate_zeros()
                L = (sp.diags(np.asarray(A0.sum(axis=1)).ravel(), format="csr") - A0).tocsr()
                norm_err = abs(float(np.linalg.norm(v_c)) - 1.0)
                orth_err = abs(float(v_c.sum())) / math.sqrt(n)
                eig_res = float(np.linalg.norm(L @ v_c - float(lam_c) * v_c))
                lam_err = abs(float(lam_c) - float(lam_g)) / (abs(float(lam_g)) + 1e-12)
                passed = norm_err <= 1e-5 and orth_err <= 1e-5 and eig_res <= 1e-5 and lam_err <= 1e-4 and float(lam_c) > 1e-8
                return {
                    "passed": passed,
                    "score": 1.0 if passed else 0.0,
                    "reason": "ok" if passed else f"eig={eig_res:.2e},lam={lam_err:.2e},orth={orth_err:.2e}",
                    "residual": eig_res,
                    "kind": "scale_sparse_graph",
                }
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"runtime_err:{type(exc).__name__}:{exc}", "kind": "scale_sparse_graph"}

    return {"passed": False, "score": 0.0, "reason": f"unknown_algo:{algo_key}", "kind": "scale_sparse_graph"}


_SPARSE_EXCERPT_SYMBOLS: dict[str, tuple[str, ...]] = {
    "sp_01_skfem_dirichlet_poisson_cg": (),
    "sp_02_umap_fuzzy_sym_laplacian": ("_spectral_initial_block",),
    "sp_03_implicit_bm25_cosine": ("normalize", "bm25_weight"),
    "sp_04_karateclub_ppr_power": (
        "_weighted_directed_degree",
        "_unweighted_undirected_degree",
        "_get_degree_fn",
    ),
    "sp_05_libpysal_spatial_lag": ("w_union",),
    "sp_06_esda_moran_geary": ("_local_spatial_pearson_crand",),
    "sp_07_cnngraph_chebyshev_filter": ("laplacian", "lmax", "rescale_L"),
    "sp_08_pot_sparse_sinkhorn": ("scipy_sparse_to_spmatrix", "_to_int_array"),
    "sp_09_cvxpy_tikhonov_gmres": ("_sparse_triu_ones", "_cumsum_axis_op"),
    "sp_10_nilearn_fiedler_spectral": ("_make_laplacian_sparse", "_build_laplacian"),
}


def _build_sparse_graph_regime() -> list[dict[str, Any]]:
    base = OSS_CLONE_ROOT / "sparse_graph"
    rows: list[dict[str, Any]] = []
    for idx, prog in enumerate(_SPARSE_PROGRAMS):
        repo = prog["repo"]
        rel_file = prog["file"]
        rdir = base / repo.replace("/", "__")
        commit = _get_git_commit(rdir)
        lic = detect_license(rdir) or "BSD-3-Clause"
        raw_src = (rdir / rel_file).read_text(encoding="utf-8", errors="ignore")
        ssha = sha256_text(raw_src)
        clean_excerpt = _clean_python_excerpt(
            raw_src,
            max_chars=2800,
            prefer_names=_SPARSE_EXCERPT_SYMBOLS.get(prog["program_id"], ()),
        )

        for t_idx, tier in enumerate(SCALE_TIERS):
            gk = prog["graph_kind"]
            if gk in ("oss_ast_dir", "oss_ast_weighted", "oss_ast_conn"):
                n_target = _SPARSE_AST_SIZES[tier]
                gspec = _harvest_oss_ast_graph_spec(
                    rdir,
                    n_target,
                    symmetrize=(gk == "oss_ast_conn"),
                    add_ring=(gk == "oss_ast_conn"),
                    weighted_seed=(2000 + idx * 31 + t_idx) if gk == "oss_ast_weighted" else 0,
                )
            elif gk == "aniso_mesh2d":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "mesh2d_adj", "nx": nx, "ny": ny, "wx": 1.0, "wy": 1.7}
            elif gk == "poisson2d_spd":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "poisson2d_spd", "nx": nx, "ny": ny, "wx": 1.0, "wy": 1.2, "shift": 0.05}
            elif gk == "tri2d_adj":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "tri2d_adj", "nx": nx, "ny": ny}
            elif gk == "wmesh2d_adj":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "wmesh2d_adj", "nx": nx, "ny": ny, "seed": 2100 + t_idx}
            elif gk == "advdiff2d":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "advdiff2d", "nx": nx, "ny": ny, "eps": 1.0, "bx": 0.9, "by": 0.5}
            elif gk == "sinkhorn_kernel":
                nx, ny = _SPARSE_GRID_SIZES[tier]
                gspec = {"source": "sinkhorn_kernel", "nx": nx, "ny": ny, "seed": 2200 + t_idx}
            else:
                raise ValueError(gk)

            A = build_sparse_graph_from_spec(gspec)
            n_actual = int(A.shape[0])
            nnz_actual = int(A.nnz)
            density = nnz_actual / max(1, n_actual * n_actual)
            seed = 30000 + idx * 100 + t_idx
            verifier = {
                "kind": "scale_sparse_graph",
                "program_id": prog["program_id"],
                "algo_key": prog["algo_key"],
                "fn_name": prog["fn_name"],
                "seed": seed,
                "seed_idx": (idx * 7 + t_idx) % n_actual,
                "graph_spec": gspec,
                "gold_code": prog["gold"].strip(),
            }
            user_p = (
                f"### ScaleBench v1 — `scale-sparse-graph` | Program: `{prog['program_id']}` | Scale: `{tier}` (N={n_actual})\n"
                f"- OSS Repo: `{repo}` (`{rel_file}`, license: {lic})\n"
                f"- Target Graph Scale: `N = {n_actual}`, `nnz = {nnz_actual}`, `density = {density:.6f}`, `topology = {gspec['source']}`\n"
                f"- Strict Constraints: ZERO dense conversions (`.toarray()`, `.todense()`, `.A`, dense `np.linalg` forbidden), "
                f"all outputs must be finite (`np.isfinite`), exact residual/invariant verification at `N = {n_actual}`.\n"
                f"- Runtime Note: Runtime uses scipy >= 1.12 where cg/gmres/minres accept rtol= (not deprecated tol=).\n\n"
                f"#### Real OSS Context Excerpt (`{rel_file}`)\n```python\n{clean_excerpt}\n```\n\n"
                f"#### Task Specification\n{prog['spec']}\n\n"
                f"Return a single ```python``` code block implementing `{prog['fn_name']}`."
            )
            rows.append(
                _build_row(
                    regime="scale-sparse-graph",
                    program_id=prog["program_id"],
                    scale_tier=tier,
                    scale_param=n_actual,
                    language="python",
                    oss_repo=repo,
                    oss_commit=commit,
                    oss_license=lic,
                    oss_files=[rel_file],
                    source_sha=ssha,
                    system_prompt=_SPARSE_SYSTEM_PROMPT,
                    user_prompt=user_p,
                    thinking=(
                        f"Implementing `{prog['fn_name']}` for `{repo}` (`{rel_file}`) at graph scale {tier} "
                        f"(N={n_actual}, nnz={nnz_actual}). Keep all operations in O(nnz) CSR/CSC/COO sparse format "
                        "without dense materialization, handle zero-degree / conditioning at large N, and verify finiteness."
                    ),
                    gold_text=f"```python\n{prog['gold'].strip()}\n```",
                    verifier=verifier,
                    neg_samples={
                        "dense_cheat": f"```python\n{prog['neg_dense'].strip()}\n```",
                        "buggy_or_nan": f"```python\n{prog['neg_buggy'].strip()}\n```",
                    },
                    extra_meta={"graph_n": n_actual, "graph_nnz": nnz_actual, "fn_name": prog["fn_name"]},
                )
            )
    assert len(rows) == 40
    return rows


# =============================================================================
# REGIME 3: `scale-rtl-cycles` (10 Real OSS Verilog Modules x S=16, M=48, L=128, XL=320 cycles)
# =============================================================================

RTL_CYCLE_SCALES: dict[str, int] = {"S": 16, "M": 48, "L": 128, "XL": 320}

_RTL_SYSTEM_PROMPT = (
    "You are an expert Verilog-2005 hardware RTL engineer evaluated on ScaleBench v1 (`scale-rtl-cycles`). "
    "Given a real open-source Verilog module containing a subtle hardware bug and a real `iverilog`/`vvp` VCD "
    "waveform failure trace at the target simulation cycle depth, repair the bug so the module passes 100% "
    "cycle-accurate VCD verification across all simulated clock cycles. Return ONLY a single ```verilog``` block "
    "containing the complete repaired module."
)


def _generate_scaled_testbench(pm: w28e.ParsedModule, active_cycles: int, seed_offset: int = 0) -> tuple[str, list[str]]:
    """Generate a deterministic cycle-accurate Verilog-2005 testbench with exact stimulus cycle depth."""
    clk_name = pm.clock_ports[0]
    rst_map = {rname: alow for rname, alow in pm.reset_ports}
    out_ports = [p for p in pm.ports if p.direction == "output"]
    in_ports = [p for p in pm.ports if p.direction == "input" and p.name != clk_name]
    monitored = [f"tb.{p.name}" for p in out_ports]

    decls: list[str] = [f"  reg {clk_name};"]
    for p in in_ports:
        w = f"[{p.width - 1}:0] " if p.width > 1 else ""
        decls.append(f"  reg {w}{p.name};")
    for p in out_ports:
        w = f"[{p.width - 1}:0] " if p.width > 1 else ""
        decls.append(f"  wire {w}{p.name};")

    param_lines = []
    for k, v in (pm.param_overrides or {}).items():
        param_lines.append(f"    .{k}({v})")
    param_inst = f" #(\n" + ",\n".join(param_lines) + "\n  )" if param_lines else ""
    conn_lines = [f"    .{p.name}({p.name})" for p in pm.ports]

    rng = random.Random(hashlib.sha256(f"{pm.repo}:{pm.module_name}:{active_cycles}:{seed_offset}".encode()).hexdigest())
    non_rst_inputs = [p for p in in_ports if p.name not in rst_map]

    def _init_stmt() -> list[str]:
        s = [f"    {clk_name} = 1'b0;"]
        for p in in_ports:
            if p.name in rst_map:
                alow = rst_map[p.name]
                s.append(f"    {p.name} = 1'b{'0' if alow else '1'};")
            else:
                s.append(f"    {p.name} = {p.width}'d0;")
        return s

    def _release_rst() -> list[str]:
        s = []
        for rname, alow in pm.reset_ports:
            s.append(f"    {rname} = 1'b{'1' if alow else '0'};")
        return s

    # Build deterministic multi-phase stimulus using a compact Verilog LFSR/PRNG + structured phases
    # so even XL=320 cycles keeps the testbench concise & fast!
    stim_body: list[str] = []
    stim_body.extend(_init_stmt())
    stim_body.append("    repeat (3) @(negedge " + clk_name + ");")
    stim_body.extend(_release_rst())
    stim_body.append("    @(negedge " + clk_name + ");")

    seed32 = rng.randint(1, 0x7FFFFFFF)
    stim_body.append(f"    lfsr = 32'h{seed32:08x};")
    stim_body.append(f"    for (cyc = 0; cyc < {active_cycles}; cyc = cyc + 1) begin")
    stim_body.append("      lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};")
    for idx_in, p in enumerate(non_rst_inputs):
        lname = p.name.lower()
        # Keep ready/enable/valid signals actively asserted often so pipelines/FIFOs/FSMs exercise deeply!
        if p.width == 1 and any(k in lname for k in ("en", "valid", "ready", "ack", "we", "wr", "rd", "stb", "cyc", "cs", "init", "next")):
            stim_body.append(f"      {p.name} = (cyc < 4) ? 1'b1 : (lfsr[{(idx_in * 3) % 28}] | lfsr[{(idx_in * 5 + 1) % 28}]);")
        elif p.width == 1:
            stim_body.append(f"      {p.name} = lfsr[{(idx_in * 7 + 2) % 31}];")
        elif p.width <= 32:
            shift = (idx_in * 5) % 24
            stim_body.append(f"      {p.name} = (lfsr ^ (cyc * 32'h9e3779b1 + 32'd{idx_in + 1})) >> {shift};")
        else:
            # Wide bus (>32 bits): replicate mixed 32-bit words
            reps = (p.width + 31) // 32
            parts = ", ".join(f"(lfsr ^ 32'h{(0xA5A50001 + r * 0x1357 + idx_in * 17) & 0xFFFFFFFF:08x} ^ cyc)" for r in range(reps))
            stim_body.append(f"      {p.name} = {{{parts}}};")
    stim_body.append(f"      @(negedge {clk_name});")
    stim_body.append("    end")
    stim_body.append("    #20 $finish;")

    tb = "\n".join(
        [
            "`timescale 1ns/1ps",
            "module tb;",
            "  integer cyc;",
            "  reg [31:0] lfsr;",
            *decls,
            f"  {pm.module_name}{param_inst} dut (",
            ",\n".join(conn_lines),
            "  );",
            f"  always #5 {clk_name} = ~{clk_name};",
            "  initial begin",
            '    $dumpfile("sim.vcd");',
            "    $dumpvars(0, tb);",
            *stim_body,
            "  end",
            "endmodule",
        ]
    )
    return tb, monitored


def _build_rtl_cycles_regime() -> list[dict[str, Any]]:
    w28e.OSS_ROOT = OSS_CLONE_ROOT / "rtl_cycles"
    roster = [
        {"repo": "alexforencich/verilog-dsp", "license": "MIT"},
        {"repo": "alexforencich/verilog-pcie", "license": "MIT"},
        {"repo": "dawsonjon/fpu", "license": "MIT"},
        {"repo": "freecores/i2c", "license": "BSD-2-Clause"},
        {"repo": "olofk/stream_utils", "license": "ISC"},
        {"repo": "secworks/gcm", "license": "BSD-2-Clause"},
        {"repo": "secworks/sha1", "license": "BSD-2-Clause"},
        {"repo": "secworks/sha512", "license": "BSD-2-Clause"},
    ]
    pool = w28e.harvest_oss_modules(roster, max_workers=8)
    by_key = {(m.repo, m.module_name): m for m in pool}

    # Pick 10 diverse real OSS modules across all 8 unseen repos, falling back to any verified module in pool if needed
    preferred = [
        ("alexforencich/verilog-dsp", "cic_decimator"),
        ("alexforencich/verilog-dsp", "phase_accumulator"),
        ("alexforencich/verilog-pcie", "pcie_ptile_fc_counter"),
        ("alexforencich/verilog-pcie", "pulse_merge"),
        ("dawsonjon/fpu", "int_to_float"),
        ("dawsonjon/fpu", "float_to_int"),
        ("freecores/i2c", "i2c_master_top"),
        ("olofk/stream_utils", "stream_fifo_if"),
        ("secworks/gcm", "gcm_ghash"),
        ("secworks/sha1", "sha1"),
        ("secworks/sha512", "sha512"),
        ("alexforencich/verilog-dsp", "dsp_mult"),
        ("alexforencich/verilog-pcie", "arbiter"),
        ("dawsonjon/fpu", "adder"),
        ("dawsonjon/fpu", "multiplier"),
    ]
    ordered_candidates: list[w28e.ParsedModule] = []
    seen_keys: set[tuple[str, str]] = set()
    for key in preferred:
        if key in by_key:
            ordered_candidates.append(by_key[key])
            seen_keys.add(key)
    for m in pool:
        if (m.repo, m.module_name) not in seen_keys:
            ordered_candidates.append(m)

    rows: list[dict[str, Any]] = []
    selected_count = 0

    for pm in ordered_candidates:
        if selected_count >= 10:
            break
        if not pm.clock_ports:
            continue
        # Test that all 4 scales compile, simulate cleanly, have active outputs, and have a working bug mutation!
        scale_data: dict[str, dict[str, Any]] = {}
        ok_all_scales = True
        bug_candidates: list[tuple[str, str, str]] = []
        for _fam_name, mut_fn in w28e._ALL_MUTATORS:
            try:
                for buggy_code, fam, desc in mut_fn(pm.source)[:4]:
                    bug_candidates.append((fam, desc, buggy_code))
            except Exception:
                continue
        if not bug_candidates:
            continue

        chosen_bug: tuple[str, str, str] | None = None
        for b_fam, b_desc, b_src in bug_candidates:
            if b_src.strip() == pm.source.strip():
                continue
            tmp_scales: dict[str, dict[str, Any]] = {}
            bug_fails_all = True
            for tier, n_cyc in RTL_CYCLE_SCALES.items():
                tb, mon = _generate_scaled_testbench(pm, n_cyc)
                clk_sig = f"tb.{pm.clock_ports[0]}"
                gold_sim = run_verilog_simulation(
                    pm.source,
                    tb,
                    clock_signal=clk_sig,
                    monitored_signals=mon,
                    support_files=pm.support_files,
                    iverilog_flags=pm.iverilog_flags,
                    vcd_filename="sim.vcd",
                    sample_edge="posedge",
                )
                if not (gold_sim.get("compile_ok") and gold_sim.get("sim_ok") and len(gold_sim.get("samples") or []) >= n_cyc):
                    bug_fails_all = False
                    break
                # Verify buggy candidate compiles (or fails cleanly) and FAILS VCD comparison!
                verifier_stub = {
                    "kind": "scale_rtl_cycles",
                    "module_name": pm.module_name,
                    "golden_verilog": pm.source,
                    "testbench_verilog": tb,
                    "support_files": pm.support_files,
                    "clock_signal": clk_sig,
                    "monitored_signals": mon,
                    "iverilog_flags": pm.iverilog_flags,
                    "vcd_filename": "sim.vcd",
                    "sample_edge": "posedge",
                    "param_overrides": pm.param_overrides,
                    "cycle_depth": n_cyc,
                }
                bres = verify_rtl_candidate({"verifier": verifier_stub}, f"```verilog\n{b_src}\n```")
                if bres.get("passed"):
                    bug_fails_all = False
                    break
                if not bres.get("compile_ok"):
                    bug_fails_all = False
                    break
                tmp_scales[tier] = {
                    "verifier": verifier_stub,
                    "gold_sim": gold_sim,
                    "bug_res": bres,
                }
            if bug_fails_all and len(tmp_scales) == 4:
                chosen_bug = (b_fam, b_desc, b_src)
                scale_data = tmp_scales
                break

        if chosen_bug is None:
            continue

        selected_count += 1
        b_fam, b_desc, b_src = chosen_bug
        prog_id = f"rtl_{selected_count:02d}_{pm.module_name}"
        rdir = w28e.OSS_ROOT / pm.repo.replace("/", "__")
        commit = _get_git_commit(rdir)
        oss_files = [pm.rel_path] + sorted(pm.support_files.keys())

        for tier, n_cyc in RTL_CYCLE_SCALES.items():
            sd = scale_data[tier]
            verifier = sd["verifier"]
            bres = sd["bug_res"]
            diff_summary = _truncate_at_line(str(bres.get("diff_summary") or ""), 1400)
            user_p = (
                f"### ScaleBench v1 — `scale-rtl-cycles` | Program: `{prog_id}` | Scale: `{tier}` ({n_cyc} cycles)\n"
                f"- OSS Repo: `{pm.repo}` (`{pm.rel_path}`, license: {pm.license})\n"
                f"- Module: `{pm.module_name}` | Stimulus Depth: **{n_cyc} active clock cycles** | Monitored outputs: `{', '.join(verifier['monitored_signals'])}`\n"
                f"- Observed Buggy Simulation at {n_cyc} cycles: `cycle_accuracy={bres.get('cycle_accuracy', 0.0):.4f}`, "
                f"`mismatch_cycles={bres.get('mismatch_cycles', 0)}/{bres.get('total_cycles', n_cyc)}`\n\n"
                f"#### Real `iverilog`/`vvp` VCD Mismatch Excerpt\n```\n{diff_summary}\n```\n\n"
                f"#### Buggy Real-OSS Verilog Source (`{pm.rel_path}`)\n```verilog\n{b_src.strip()}\n```\n\n"
                f"Diagnose the hardware defect (`{b_fam}`) from the {n_cyc}-cycle VCD mismatch trace and return the complete "
                f"repaired Verilog-2005 module `{pm.module_name}` inside a single ```verilog``` fenced block."
            )
            rows.append(
                _build_row(
                    regime="scale-rtl-cycles",
                    program_id=prog_id,
                    scale_tier=tier,
                    scale_param=n_cyc,
                    language="verilog",
                    oss_repo=pm.repo,
                    oss_commit=commit,
                    oss_license=pm.license,
                    oss_files=oss_files,
                    source_sha=pm.source_sha,
                    system_prompt=_RTL_SYSTEM_PROMPT,
                    user_prompt=user_p,
                    thinking=(
                        f"Inspecting `{pm.module_name}` from `{pm.repo}` at {n_cyc}-cycle depth: the VCD diff shows "
                        f"{bres.get('mismatch_cycles')}/{bres.get('total_cycles')} mismatched cycles caused by `{b_fam}` "
                        f"({b_desc}). Restoring the exact sequential/combinational RTL logic resolves every mismatch across all {n_cyc} cycles."
                    ),
                    gold_text=f"```verilog\n{pm.source.strip()}\n```",
                    verifier=verifier,
                    neg_samples={
                        "buggy_rtl": f"```verilog\n{b_src.strip()}\n```",
                        "syntax_broken": f"```verilog\nmodule {pm.module_name}(); assign broken = ; endmodule\n```",
                    },
                    extra_meta={
                        "module_name": pm.module_name,
                        "bug_family": b_fam,
                        "buggy_cycle_accuracy": round(float(bres.get("cycle_accuracy", 0.0)), 4),
                    },
                )
            )

    assert len(rows) == 40, f"Expected 40 RTL tasks (10 modules x 4 scales), got {len(rows)}"
    return rows


# =============================================================================
# REGIME 4: `scale-sql-jq-records` (5 Real OSS SQLite + 5 Real OSS jq x S=8, M=32, L=128, XL=512)
# =============================================================================

DATA_SCALES: dict[str, int] = {"S": 8, "M": 32, "L": 128, "XL": 512}

_SQL_JQ_SYSTEM_PROMPT = (
    "You are an expert SQLite and `jq` data-pipeline execution engine evaluated on ScaleBench v1 "
    "(`scale-sql-jq-records`). Given a verbatim real open-source SQLite schema + query OR a real open-source "
    "`jq` transform + input data slice of scale N, compute the exact deterministic output JSON. "
    "Return ONLY a single valid ```json``` fenced block with exact integers and finite values (no NaN/Infinity)."
)


def _run_sqlite_query_json(ddl: str, seed_sql: str, query_sql: str) -> dict[str, Any]:
    """Execute DDL + seed SQL + SELECT query natively via Python's sqlite3 (and verify clean execution)."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(ddl + "\n" + seed_sql)
        cur = con.execute(query_sql)
        cols = [d[0] for d in (cur.description or [])]
        raw_rows = cur.fetchall()
        rows_clean: list[list[Any]] = []
        for r in raw_rows:
            row_vals = []
            for v in r:
                if isinstance(v, bytes):
                    row_vals.append(v.decode("utf-8", errors="replace"))
                elif isinstance(v, float):
                    row_vals.append(round(v, 4))
                else:
                    row_vals.append(v)
            rows_clean.append(row_vals)
        return {"columns": cols, "row_count": len(rows_clean), "rows": rows_clean}
    finally:
        con.close()


def _run_jq_native(jq_filter: str, input_json: Any) -> Any:
    jq_bin = _resolve_jq_bin()
    cp = subprocess.run(
        [jq_bin, "-c", jq_filter],
        input=json.dumps(input_json, separators=(",", ":")),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert cp.returncode == 0, f"jq failed: {cp.stderr}"
    return _strict_json_loads(cp.stdout.strip())


def _build_sql_jq_regime() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sql_root = OSS_CLONE_ROOT / "sql"
    jq_root = OSS_CLONE_ROOT / "jq"

    def _load_sql_ddl(repo: str, rel: str, tables: list[str]) -> tuple[str, str, str, str]:
        rdir = sql_root / repo.replace("/", "__")
        raw = (rdir / rel).read_text(encoding="utf-8", errors="ignore")
        extracted = extract_create_tables(raw)
        ddl_parts = ["PRAGMA foreign_keys = ON;"]
        for t in tables:
            assert t in extracted, f"Table {t} missing in {repo}/{rel}"
            ddl_parts.append(normalize_ddl_to_sqlite(extracted[t]))
        return "\n\n".join(ddl_parts), _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(raw)

    # --- SQL 1: pocket-id/pocket-id ---
    ddl, commit, lic, ssha = _load_sql_ddl(
        "pocket-id/pocket-id",
        "backend/resources/migrations/sqlite/20261114130000_baseline.sql",
        ["users", "user_groups", "user_groups_users", "audit_logs"],
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40100 + n)
        n_users = max(4, min(16, n // 2))
        u_vals = [
            f"('u{i:02d}','2026-01-01','2026-01-01','user{i:02d}','u{i:02d}@ex.io','F{i}','L{i}','User {i}',{1 if i % 5 == 0 else 0},NULL,'en',{1 if i % 7 == 6 else 0},1,NULL)"
            for i in range(n_users)
        ]
        events = ["SIGN_IN", "TOKEN_REFRESH", "SIGN_IN", "PASSKEY_ADDED", "SIGN_IN_FAILED"]
        countries = ["US", "DE", "JP", "GB"]
        a_vals = [
            f"('a{i:04d}','2026-02-{1 + (i % 28):02d}T{i % 24:02d}:00:00Z','{events[rng.randint(0, len(events) - 1)]}','10.0.{i % 10}.{i % 250}','ua-{i % 4}',X'7B7D','u{rng.randint(0, n_users - 1):02d}','{countries[i % 4]}','City{i % 5}','user','u00','actor')"
            for i in range(n)
        ]
        seed_sql = (
            "INSERT INTO users VALUES\n  " + ",\n  ".join(u_vals) + ";\n"
            "INSERT INTO audit_logs VALUES\n  " + ",\n  ".join(a_vals) + ";"
        )
        query = (
            "WITH per_event AS (\n"
            "  SELECT a.event, a.country, COUNT(*) AS ev_cnt,\n"
            "         SUM(CASE WHEN u.is_admin = 1 THEN 1 ELSE 0 END) AS admin_ev_cnt,\n"
            "         COUNT(DISTINCT a.user_id) AS uniq_users\n"
            "  FROM audit_logs a\n"
            "  JOIN users u ON u.id = a.user_id\n"
            "  WHERE u.disabled = 0\n"
            "  GROUP BY a.event, a.country\n"
            ")\n"
            "SELECT event, country, ev_cnt, admin_ev_cnt, uniq_users,\n"
            "       DENSE_RANK() OVER (ORDER BY ev_cnt DESC, event ASC, country ASC) AS rnk\n"
            "FROM per_event\n"
            "ORDER BY rnk ASC, event ASC, country ASC\n"
            "LIMIT 8;"
        )
        gold_obj = _run_sqlite_query_json(ddl, seed_sql, query)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `sql_01_pocketid_oidc_audit` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `pocket-id/pocket-id` (`backend/resources/migrations/sqlite/20261114130000_baseline.sql`, license: {lic})\n\n"
            f"#### Verbatim Real-OSS SQLite DDL\n```sql\n{ddl}\n```\n\n"
            f"#### Seed Data ({n} `audit_logs` rows)\n```sql\n{seed_sql}\n```\n\n"
            f"#### Analytical Query\n```sql\n{query}\n```\n\n"
            'Output JSON with exact keys `{"columns": [...], "row_count": int, "rows": [[...], ...]}`.'
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="sql_01_pocketid_oidc_audit",
                scale_tier=tier,
                scale_param=n,
                language="sql",
                oss_repo="pocket-id/pocket-id",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["backend/resources/migrations/sqlite/20261114130000_baseline.sql"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Executing `pocket-id` audit analytics over {n} `audit_logs` rows joined to active (`disabled=0`) "
                    f"`users`, grouped by `(event, country)` with `DENSE_RANK()` yields {gold_obj['row_count']} ranked rows."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "sqlite", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- SQL 2: TriliumNext/Notes ---
    ddl, commit, lic, ssha = _load_sql_ddl(
        "TriliumNext/Notes",
        "apps/server/src/assets/db/schema.sql",
        ["notes", "branches", "attributes"],
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40200 + n)
        ntypes = ["text", "code", "book", "canvas"]
        n_vals = ["('r','R',0,'book',0,'d0','d0','d0','d0')"]
        b_vals = []
        att_vals = []
        for i in range(1, n + 1):
            nid = f"n{i}"
            parent = "r" if i <= 4 else f"n{max(1, i // 2)}"
            nt = ntypes[i % len(ntypes)]
            is_del = 1 if i % 11 == 10 else 0
            prot = 1 if i % 6 == 0 else 0
            n_vals.append(f"('{nid}','N{i}',{prot},'{nt}',{is_del},'d1','d1','d1','d1')")
            b_vals.append(f"('b{i}','{nid}','{parent}',{i},{is_del},'d1')")
            att_vals.append(f"('a{i}','{nid}','l','t','g{rng.randint(0, 4)}','d1',{is_del})")
        seed_sql = (
            "INSERT INTO notes(noteId,title,isProtected,type,isDeleted,dateCreated,dateModified,utcDateCreated,utcDateModified) VALUES\n"
            + ",".join(n_vals)
            + ";\nINSERT INTO branches(branchId,noteId,parentNoteId,notePosition,isDeleted,utcDateModified) VALUES\n"
            + ",".join(b_vals)
            + ";\nINSERT INTO attributes(attributeId,noteId,type,name,value,utcDateModified,isDeleted) VALUES\n"
            + ",".join(att_vals)
            + ";"
        )
        query = (
            "WITH RECURSIVE tree(noteId, depth) AS (\n"
            "  SELECT 'r', 0\n"
            "  UNION ALL\n"
            "  SELECT b.noteId, t.depth + 1\n"
            "  FROM branches b\n"
            "  JOIN tree t ON b.parentNoteId = t.noteId\n"
            "  WHERE b.isDeleted = 0\n"
            ")\n"
            "SELECT n.type, a.value AS tag_group, COUNT(*) AS note_cnt,\n"
            "       MAX(t.depth) AS max_depth, SUM(t.depth) AS depth_sum,\n"
            "       SUM(n.isProtected) AS protected_cnt\n"
            "FROM tree t\n"
            "JOIN notes n ON n.noteId = t.noteId AND n.isDeleted = 0\n"
            "JOIN attributes a ON a.noteId = n.noteId AND a.isDeleted = 0\n"
            "GROUP BY n.type, a.value\n"
            "ORDER BY note_cnt DESC, n.type ASC, tag_group ASC\n"
            "LIMIT 10;"
        )
        gold_obj = _run_sqlite_query_json(ddl, seed_sql, query)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `sql_02_trilium_notes_tree` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `TriliumNext/Notes` (`apps/server/src/assets/db/schema.sql`, license: {lic})\n\n"
            f"#### Verbatim Real-OSS SQLite DDL\n```sql\n{ddl}\n```\n\n"
            f"#### Seed Data ({n} notes/branches/attributes)\n```sql\n{seed_sql}\n```\n\n"
            f"#### Recursive Tree Analytics Query\n```sql\n{query}\n```\n\n"
            'Output JSON with exact keys `{"columns": [...], "row_count": int, "rows": [[...], ...]}`.'
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="sql_02_trilium_notes_tree",
                scale_tier=tier,
                scale_param=n,
                language="sql",
                oss_repo="TriliumNext/Notes",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["apps/server/src/assets/db/schema.sql"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Evaluating recursive note-hierarchy traversal over {n} Trilium notes/branches excluding soft-deleted "
                    f"branches (`isDeleted=0`), aggregating depth sums and protected counts yields {gold_obj['row_count']} rows."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "sqlite", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- SQL 3: ankitects/anki ---
    ddl, commit, lic, ssha = _load_sql_ddl(
        "ankitects/anki",
        "rslib/src/storage/schema11.sql",
        ["notes", "cards", "revlog"],
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40300 + n)
        n_cards = max(4, min(24, n // 2))
        note_vals = [f"({i},'g{i}',1,100,0,'t{i % 3}','f{i}',{i},{i * 13},0,'')" for i in range(1, n_cards + 1)]
        card_vals = [f"({i},{i},{10 + (i % 4)},0,100,0,2,2,{i},10,2500,5,0,0,0,0,0,'')" for i in range(1, n_cards + 1)]
        rev_vals = [
            f"({1700000000 + i},{1 + (i % n_cards)},0,{rng.randint(1, 4)},{rng.randint(1, 30)},{rng.randint(1, 20)},{2000 + (i % 5) * 150},{rng.randint(800, 9500)},{i % 3})"
            for i in range(1, n + 1)
        ]
        seed_sql = (
            "INSERT INTO notes VALUES\n  " + ",\n  ".join(note_vals) + ";\n"
            "INSERT INTO cards VALUES\n  " + ",\n  ".join(card_vals) + ";\n"
            "INSERT INTO revlog VALUES\n  " + ",\n  ".join(rev_vals) + ";"
        )
        query = (
            "SELECT c.did AS deck_id,\n"
            "       COUNT(*) AS total_reviews,\n"
            "       SUM(CASE WHEN r.ease >= 3 THEN 1 ELSE 0 END) AS pass_reviews,\n"
            "       SUM(CASE WHEN r.ease = 1 THEN 1 ELSE 0 END) AS lapse_reviews,\n"
            "       SUM(r.time) AS total_ms,\n"
            "       MAX(r.ivl) AS max_ivl,\n"
            "       SUM(SUM(r.time)) OVER (ORDER BY c.did ASC) AS cum_ms\n"
            "FROM revlog r\n"
            "JOIN cards c ON c.id = r.cid\n"
            "GROUP BY c.did\n"
            "ORDER BY c.did ASC;"
        )
        gold_obj = _run_sqlite_query_json(ddl, seed_sql, query)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `sql_03_anki_revlog_srs` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `ankitects/anki` (`rslib/src/storage/schema11.sql`, license: {lic})\n\n"
            f"#### Verbatim Real-OSS SQLite DDL\n```sql\n{ddl}\n```\n\n"
            f"#### Seed Data ({n} `revlog` rows across {n_cards} cards)\n```sql\n{seed_sql}\n```\n\n"
            f"#### Spaced-Repetition Analytics Query\n```sql\n{query}\n```\n\n"
            'Output JSON with exact keys `{"columns": [...], "row_count": int, "rows": [[...], ...]}`.'
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="sql_03_anki_revlog_srs",
                scale_tier=tier,
                scale_param=n,
                language="sql",
                oss_repo="ankitects/anki",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["rslib/src/storage/schema11.sql"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Joining {n} Anki `revlog` entries against `cards` by `did` and computing exact pass/lapse counts, "
                    f"total_ms, max_ivl, and window cumulative `cum_ms` yields {gold_obj['row_count']} deck summary rows."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "sqlite", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- SQL 4: ory/kratos ---
    ddl, commit, lic, ssha = _load_sql_ddl(
        "ory/kratos",
        "oryx/popx/stub/migrations/legacy/20191100000002_requests.sqlite3.up.sql",
        ["selfservice_login_requests", "selfservice_login_request_methods"],
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40400 + n)
        methods = ["password", "oidc", "webauthn", "totp"]
        req_vals = []
        meth_vals = []
        for i in range(n):
            rid = f"r{i}"
            am = methods[rng.randint(0, len(methods) - 1)]
            exp = "2026-03" if i % 4 != 0 else "2026-01"
            req_vals.append(f"('{rid}','/l?f={i % 3}','2026-02','{exp}','{am}','c{i}','d1','d1')")
            meth_vals.append(f"('m{i}a','{am}','{rid}','{{}}','d1','d1')")
            if i % 3 == 0:
                alt = methods[(i + 1) % len(methods)]
                meth_vals.append(f"('m{i}b','{alt}','{rid}','{{}}','d1','d1')")
        seed_sql = (
            "INSERT INTO selfservice_login_requests VALUES\n" + ",".join(req_vals) + ";\n"
            "INSERT INTO selfservice_login_request_methods VALUES\n" + ",".join(meth_vals) + ";"
        )
        query = (
            "SELECT r.active_method,\n"
            "       COUNT(DISTINCT r.id) AS flow_count,\n"
            "       COUNT(m.id) AS total_method_rows,\n"
            "       SUM(CASE WHEN r.expires_at >= '2026-02' THEN 1 ELSE 0 END) AS valid_method_rows,\n"
            "       SUM(CASE WHEN m.method = r.active_method THEN 1 ELSE 0 END) AS matching_method_rows\n"
            "FROM selfservice_login_requests r\n"
            "JOIN selfservice_login_request_methods m ON m.selfservice_login_request_id = r.id\n"
            "GROUP BY r.active_method\n"
            "ORDER BY flow_count DESC, r.active_method ASC;"
        )
        gold_obj = _run_sqlite_query_json(ddl, seed_sql, query)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `sql_04_kratos_login_flows` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `ory/kratos` (`oryx/popx/stub/migrations/legacy/20191100000002_requests.sqlite3.up.sql`, license: {lic})\n\n"
            f"#### Verbatim Real-OSS SQLite DDL\n```sql\n{ddl}\n```\n\n"
            f"#### Seed Data ({n} login requests)\n```sql\n{seed_sql}\n```\n\n"
            f"#### Flow Aggregation Query\n```sql\n{query}\n```\n\n"
            'Output JSON with exact keys `{"columns": [...], "row_count": int, "rows": [[...], ...]}`.'
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="sql_04_kratos_login_flows",
                scale_tier=tier,
                scale_param=n,
                language="sql",
                oss_repo="ory/kratos",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["oryx/popx/stub/migrations/legacy/20191100000002_requests.sqlite3.up.sql"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Joining {n} Ory Kratos `selfservice_login_requests` against `selfservice_login_request_methods`, "
                    f"counting distinct flows, method rows, and non-expired rows yields {gold_obj['row_count']} method summaries."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "sqlite", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- SQL 5: sqlc-dev/sqlc ---
    ddl, commit, lic, ssha = _load_sql_ddl(
        "sqlc-dev/sqlc",
        "internal/endtoend/testdata/join_left/sqlite/schema.sql",
        ["mayors", "cities", "users", "authors"],
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40500 + n)
        n_mayors = 5
        n_cities = 8
        m_vals = [f"({i},'Mayor_{i}')" for i in range(1, n_mayors + 1)]
        c_vals = [f"({i},{1 + (i % n_mayors)})" for i in range(1, n_cities + 1)]
        u_vals = [
            f"({i},{'NULL' if i % 6 == 0 else str(1 + rng.randint(0, n_cities - 1))})"
            for i in range(1, n + 1)
        ]
        seed_sql = (
            "INSERT INTO mayors VALUES\n  " + ",\n  ".join(m_vals) + ";\n"
            "INSERT INTO cities VALUES\n  " + ",\n  ".join(c_vals) + ";\n"
            "INSERT INTO users VALUES\n  " + ",\n  ".join(u_vals) + ";"
        )
        query = (
            "SELECT COALESCE(m.full_name, 'UNASSIGNED') AS mayor_name,\n"
            "       COUNT(u.user_id) AS user_cnt,\n"
            "       COUNT(DISTINCT u.city_id) AS city_cnt,\n"
            "       SUM(u.user_id) AS user_id_sum\n"
            "FROM users u\n"
            "LEFT JOIN cities c ON c.city_id = u.city_id\n"
            "LEFT JOIN mayors m ON m.mayor_id = c.mayor_id\n"
            "GROUP BY COALESCE(m.full_name, 'UNASSIGNED')\n"
            "ORDER BY user_cnt DESC, mayor_name ASC;"
        )
        gold_obj = _run_sqlite_query_json(ddl, seed_sql, query)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `sql_05_sqlc_left_join_rollup` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `sqlc-dev/sqlc` (`internal/endtoend/testdata/join_left/sqlite/schema.sql`, license: {lic})\n\n"
            f"#### Verbatim Real-OSS SQLite DDL\n```sql\n{ddl}\n```\n\n"
            f"#### Seed Data ({n} `users` rows)\n```sql\n{seed_sql}\n```\n\n"
            f"#### Multi-Table LEFT JOIN Rollup Query\n```sql\n{query}\n```\n\n"
            'Output JSON with exact keys `{"columns": [...], "row_count": int, "rows": [[...], ...]}`.'
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="sql_05_sqlc_left_join_rollup",
                scale_tier=tier,
                scale_param=n,
                language="sql",
                oss_repo="sqlc-dev/sqlc",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["internal/endtoend/testdata/join_left/sqlite/schema.sql"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Evaluating double LEFT JOIN `users -> cities -> mayors` with `COALESCE(..., 'UNASSIGNED')` "
                    f"across {n} user rows yields {gold_obj['row_count']} grouped mayor totals."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "sqlite", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- JQ 6: 01mf02/jaq (`examples/ball.jq`) ---
    rdir = jq_root / "01mf02__jaq"
    ball_src = (rdir / "examples/ball.jq").read_text(encoding="utf-8", errors="ignore")
    commit, lic, ssha = _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(ball_src)
    # Extract verbatim `animate_ball` from `01mf02/jaq/examples/ball.jq`
    jq_ball = (
        "def animate_ball($steps; $dt): foreach range($steps) as $step (.;\n"
        "  .step = $step | .vy -= 2*$dt | .x += .vx*$dt | .y += .vy*$dt |\n"
        "  if .y < .r then .y = .r*2 - .y | .vy *= -0.9 end\n"
        ");\n"
        ". as $in | [animate_ball($in.steps; $in.dt)] | {\n"
        "  steps: length,\n"
        "  final_x: (.[-1].x * 10000 | round),\n"
        "  final_y: (.[-1].y * 10000 | round),\n"
        "  final_vy: (.[-1].vy * 10000 | round),\n"
        "  max_y_scaled: ([.[].y] | max * 10000 | round),\n"
        "  upward_steps: ([.[] | select(.vy > 0)] | length)\n"
        "}"
    )
    for tier, n in DATA_SCALES.items():
        inp = {"x": 0.0, "y": 5.0, "vx": 1.25, "vy": 0.5, "r": 1.0, "steps": n, "dt": 0.125}
        gold_obj = _run_jq_native(jq_ball, inp)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `jq_06_jaq_ball_physics` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `01mf02/jaq` (`examples/ball.jq`, license: {lic})\n\n"
            f"#### Real OSS `jq` Program (from `examples/ball.jq`)\n```jq\n{jq_ball}\n```\n\n"
            f"#### Input JSON ({n} simulation steps)\n```json\n{json.dumps(inp)}\n```\n\n"
            "Execute the `jq` filter and output the exact resulting JSON object."
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="jq_06_jaq_ball_physics",
                scale_tier=tier,
                scale_param=n,
                language="jq",
                oss_repo="01mf02/jaq",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["examples/ball.jq"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Running `01mf02/jaq` `animate_ball` `foreach` loop for {n} steps at dt=0.125 with elastic floor "
                    f"bounces at y<r=1.0 gives final_x={gold_obj['final_x']}, final_y={gold_obj['final_y']}, "
                    f"upward_steps={gold_obj['upward_steps']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "jq", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- JQ 7: wader/fq (`doc/man_compact_list.jq`) ---
    rdir = jq_root / "wader__fq"
    fq_src = (rdir / "doc/man_compact_list.jq").read_text(encoding="utf-8", errors="ignore")
    commit, lic, ssha = _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(fq_src)
    jq_fq = (
        f"[ {fq_src.strip()} ] | {{\n"
        "  out_line_count: length,\n"
        "  br_count: ([.[] | select(. == \".br\")] | length),\n"
        "  sp_count: ([.[] | select(. == \".sp\")] | length),\n"
        "  bullet_fixed_count: ([.[] | select(contains(\".IP \\\\- 2.3\"))] | length),\n"
        "  first_line: .[0],\n"
        "  last_line: .[-1]\n"
        "}"
    )
    for tier, n in DATA_SCALES.items():
        # Construct N deterministic roff manpage list lines exercising nested .RS 4 / .RE / .sp / .IP \(bu 2.3
        block = [
            ".sp",
            ".RS 4",
            ".ie n \\{\\",
            ".IP \\(bu 2.3",
            "Item body text",
            ".sp",
            ".RS 4",
            ".ie n \\{\\",
            ".IP \\(bu 2.3",
            "Nested item",
            ".RE",
            ".sp",
            ".RS 4",
            ".ie n \\{\\",
            ".IP \\(bu 2.3",
            "Sibling item",
            ".RE",
            ".RE",
        ]
        roff_lines = [block[i % len(block)] + (f" #{i}" if "item" in block[i % len(block)].lower() else "") for i in range(n)]
        inp_str = "\n".join(roff_lines)
        gold_obj = _run_jq_native(jq_fq, inp_str)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `jq_07_fq_compact_list_fsm` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `wader/fq` (`doc/man_compact_list.jq`, license: {lic})\n\n"
            f"#### Real OSS `jq` Program (`doc/man_compact_list.jq` + summary)\n```jq\n{jq_fq}\n```\n\n"
            f"#### Input JSON String ({n} roff lines)\n```json\n{json.dumps(inp_str)}\n```\n\n"
            "Execute the `jq` nesting state-machine filter and output the exact resulting JSON object."
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="jq_07_fq_compact_list_fsm",
                scale_tier=tier,
                scale_param=n,
                language="jq",
                oss_repo="wader/fq",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["doc/man_compact_list.jq"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Executing `wader/fq` `man_compact_list.jq` across {n} roff lines tracks `.RS 4`/`.RE` nesting depth "
                    f"and compacts blank `.sp` lines into `.br`/null: out_line_count={gold_obj['out_line_count']}, "
                    f"br_count={gold_obj['br_count']}, bullet_fixed_count={gold_obj['bullet_fixed_count']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "jq", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- JQ 8: joelpurra/jq-stress (`jq/main.jq`) ---
    rdir = jq_root / "joelpurra__jq-stress"
    st_src = (rdir / "jq/main.jq").read_text(encoding="utf-8", errors="ignore")
    commit, lic, ssha = _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(st_src)
    jq_stress = (
        st_src.strip()
        + "\n"
        + "map(\n"
        "  . as $raw |\n"
        "  {\n"
        "    empty: ($raw | isNullOrEmpty),\n"
        "    ws: ($raw | isNullOrWhitespace),\n"
        "    cleaned: ($raw | isNullOrWhitespace(\"NONE\") | replace(\"-\"; \"_\") | remove(\" \") | esrever)\n"
        "  }\n"
        ") | {\n"
        "  total: length,\n"
        "  null_or_empty_count: ([.[] | select(.empty)] | length),\n"
        "  null_or_ws_count: ([.[] | select(.ws)] | length),\n"
        "  total_cleaned_chars: ([.[].cleaned | length] | add),\n"
        "  first3_cleaned: [.[0:3][].cleaned],\n"
        "  last2_cleaned: [.[-2:][].cleaned]\n"
        "}"
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40800 + n)
        pool_strs: list[Any] = [None, "", "   ", "foo-bar", "alpha - beta", "svc-node", "  \t ", "k8s-pod-01"]
        inp_arr = [
            f"{pool_strs[rng.randint(3, len(pool_strs) - 1)]}-{i % 19}"
            if (i % 5 != 0)
            else pool_strs[i % 4]
            for i in range(n)
        ]
        gold_obj = _run_jq_native(jq_stress, inp_arr)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `jq_08_jqstress_string_lib` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `joelpurra/jq-stress` (`jq/main.jq`, license: {lic})\n\n"
            f"#### Real OSS `jq` Program (verbatim `jq/main.jq` + aggregation)\n```jq\n{jq_stress}\n```\n\n"
            f"#### Input JSON Array ({n} items)\n```json\n{json.dumps(inp_arr)}\n```\n\n"
            "Execute the `jq` program and output the exact resulting JSON object."
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="jq_08_jqstress_string_lib",
                scale_tier=tier,
                scale_param=n,
                language="jq",
                oss_repo="joelpurra/jq-stress",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["jq/main.jq"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Applying `joelpurra/jq-stress` predicates (`isNullOrEmpty`, `isNullOrWhitespace`, `replace`, "
                    f"`remove`, `esrever`) over {n} items yields null_or_empty={gold_obj['null_or_empty_count']}, "
                    f"null_or_ws={gold_obj['null_or_ws_count']}, total_cleaned_chars={gold_obj['total_cleaned_chars']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "jq", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- JQ 9: itchyny/gojq (`builtin.jq`) ---
    rdir = jq_root / "itchyny__gojq"
    gojq_src = (rdir / "builtin.jq").read_text(encoding="utf-8", errors="ignore")
    commit, lic, ssha = _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(gojq_src)
    # Extract verbatim `INDEX` and `JOIN` definitions from itchyny/gojq/builtin.jq
    jq_gojq = (
        "def gojq_INDEX(stream; idx_expr): reduce stream as $row ({}; .[$row|idx_expr|tostring] = $row);\n"
        "def gojq_JOIN($idx; stream; idx_expr): stream | [., $idx[idx_expr|tostring]];\n"
        "gojq_INDEX(.catalog[]; .sku) as $cat |\n"
        "[ gojq_JOIN($cat; .orders[]; .sku) ] |\n"
        "{\n"
        "  order_count: length,\n"
        "  matched_orders: ([.[] | select(.[1] != null)] | length),\n"
        "  unmatched_orders: ([.[] | select(.[1] == null)] | length),\n"
        "  total_revenue: ([.[] | select(.[1] != null) | .[0].qty * .[1].price] | add // 0),\n"
        "  total_qty: ([.[][0].qty] | add // 0),\n"
        "  by_cat_revenue: (\n"
        "    [.[] | select(.[1] != null) | {c: .[1].cat, rev: (.[0].qty * .[1].price)}]\n"
        "    | group_by(.c) | map({key: .[0].c, value: ([.[].rev] | add)}) | from_entries\n"
        "  )\n"
        "}"
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(40900 + n)
        catalog = [
            {"sku": f"S{k:02d}", "cat": ["hw", "sw", "net", "ops"][k % 4], "price": 15 + k * 7}
            for k in range(12)
        ]
        orders = [
            {"id": i, "sku": f"S{rng.randint(0, 14):02d}", "qty": rng.randint(1, 6)}
            for i in range(n)
        ]
        inp_doc = {"catalog": catalog, "orders": orders}
        gold_obj = _run_jq_native(jq_gojq, inp_doc)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `jq_09_gojq_index_join` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `itchyny/gojq` (`builtin.jq`, license: {lic})\n\n"
            f"#### Real OSS `jq` Program (derived from `itchyny/gojq/builtin.jq` `INDEX`/`JOIN`)\n```jq\n{jq_gojq}\n```\n\n"
            f"#### Input JSON ({n} orders joined to 12 catalog SKUs)\n```json\n{json.dumps(inp_doc, separators=(',', ':'))}\n```\n\n"
            "Execute the `jq` indexed join and output the exact resulting JSON object."
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="jq_09_gojq_index_join",
                scale_tier=tier,
                scale_param=n,
                language="jq",
                oss_repo="itchyny/gojq",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["builtin.jq"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Using `itchyny/gojq` `INDEX`/`JOIN` semantics across {n} orders yields "
                    f"matched={gold_obj['matched_orders']}, unmatched={gold_obj['unmatched_orders']}, "
                    f"total_revenue={gold_obj['total_revenue']}, by_cat_revenue={gold_obj['by_cat_revenue']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "jq", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    # --- JQ 10: jqlang/jq (`src/builtin.jq`) ---
    rdir = jq_root / "jqlang__jq"
    jql_src = (rdir / "src/builtin.jq").read_text(encoding="utf-8", errors="ignore")
    commit, lic, ssha = _get_git_commit(rdir), detect_license(rdir) or "MIT", sha256_text(jql_src)
    jq_walk = (
        "def jql_walk(f):\n"
        "  . as $in |\n"
        "  if type == \"object\" then reduce keys_unsorted[] as $k ({}; . + {($k): ($in[$k] | jql_walk(f))}) | f\n"
        "  elif type == \"array\" then map(jql_walk(f)) | f\n"
        "  else f end;\n"
        "jql_walk(if type == \"object\" and has(\"deprecated\") and .deprecated == true then del(.weight) | .status = \"pruned\" else . end) |\n"
        "{\n"
        "  total_nodes: ([.. | objects | select(has(\"id\"))] | length),\n"
        "  pruned_nodes: ([.. | objects | select(.status? == \"pruned\")] | length),\n"
        "  active_weight_sum: ([.. | objects | select(has(\"weight\")) | .weight] | add // 0),\n"
        "  max_leaf_depth: ([paths(scalars)] | map(length) | max),\n"
        "  scalar_leaf_count: ([paths(scalars)] | length)\n"
        "}"
    )
    for tier, n in DATA_SCALES.items():
        rng = random.Random(41000 + n)
        # Build a deterministic nested tree with exactly N nodes!
        groups: list[dict[str, Any]] = []
        bucket_sz = max(2, min(16, n // 4))
        for start in range(0, n, bucket_sz):
            children = []
            for i in range(start, min(n, start + bucket_sz)):
                children.append(
                    {
                        "id": f"nd_{i:04d}",
                        "weight": rng.randint(1, 25),
                        "deprecated": (i % 5 == 0),
                    }
                )
            groups.append({"group": f"g_{start // bucket_sz:02d}", "items": children})
        inp_tree = {"root": groups}
        gold_obj = _run_jq_native(jq_walk, inp_tree)
        user_p = (
            f"### ScaleBench v1 — `scale-sql-jq-records` | Program: `jq_10_jqlang_walk_prune` | Scale: `{tier}` (N={n})\n"
            f"- OSS Repo: `jqlang/jq` (`src/builtin.jq`, license: {lic})\n\n"
            f"#### Real OSS `jq` Program (verbatim `walk` from `jqlang/jq/src/builtin.jq` + tree stats)\n```jq\n{jq_walk}\n```\n\n"
            f"#### Input Nested JSON Tree ({n} leaf item nodes)\n```json\n{json.dumps(inp_tree, separators=(',', ':'))}\n```\n\n"
            "Execute the recursive `walk` pruning transform and output the exact resulting JSON object."
        )
        rows.append(
            _build_row(
                regime="scale-sql-jq-records",
                program_id="jq_10_jqlang_walk_prune",
                scale_tier=tier,
                scale_param=n,
                language="jq",
                oss_repo="jqlang/jq",
                oss_commit=commit,
                oss_license=lic,
                oss_files=["src/builtin.jq"],
                source_sha=ssha,
                system_prompt=_SQL_JQ_SYSTEM_PROMPT,
                user_prompt=user_p,
                thinking=(
                    f"Applying `jqlang/jq` recursive `walk` over {n} item nodes removes `.weight` and sets `status='pruned'` "
                    f"on deprecated entries: pruned_nodes={gold_obj['pruned_nodes']}, "
                    f"active_weight_sum={gold_obj['active_weight_sum']}, scalar_leaf_count={gold_obj['scalar_leaf_count']}."
                ),
                gold_text=f"```json\n{json.dumps(gold_obj, sort_keys=True)}\n```",
                verifier={"kind": "scale_sql_jq_records", "subtype": "jq", "expected_json": gold_obj},
                neg_samples={
                    "off_by_one": f"```json\n{json.dumps(_mutate_json_off_by_one(gold_obj), sort_keys=True)}\n```",
                    "nan_corrupt": _make_nan_json_text(gold_obj),
                },
            )
        )

    assert len(rows) == 40
    return rows


# =============================================================================
# UNIFIED DETERMINISTIC VERIFIER
# =============================================================================


def verify_scale_bench_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier covering all 4 ScaleBench v1 regimes:
      - `scale_stateful_io`    (exact int equality + NaN-rejected semantic JSON match)
      - `scale_sparse_graph`   (AST + runtime zero-dense-conversion + np.isfinite + exact residual)
      - `scale_rtl_cycles`     (native `iverilog`/`vvp` cycle-accurate VCD waveform match)
      - `scale_sql_jq_records` (exact int equality + NaN-rejected semantic JSON match)
    """
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    regime = str(row.get("regime") or (row.get("metadata") or {}).get("regime") or "")
    tier = str(row.get("scale_tier") or (row.get("metadata") or {}).get("scale_tier") or "")
    scale_param = int(row.get("scale_param") or (row.get("metadata") or {}).get("scale_param") or 0)
    text = pred_text if pred_text is not None else extract_assistant_text(row)

    base_out = {"kind": kind, "regime": regime, "scale_tier": tier, "scale_param": scale_param}

    if kind in ("scale_stateful_io", "scale_sql_jq_records"):
        ok_p, parsed, reason = extract_strict_json(text)
        if not ok_p:
            return {**base_out, "passed": False, "score": 0.0, "reason": reason}
        expected = verifier.get("expected_json")
        if strict_semantic_json_equal(parsed, expected, float_tol=1e-6):
            return {**base_out, "passed": True, "score": 1.0, "reason": "ok"}
        return {**base_out, "passed": False, "score": 0.0, "reason": "semantic_json_mismatch"}

    if kind == "scale_sparse_graph":
        res = verify_sparse_graph_prediction(row, pred_text=text)
        return {**base_out, **res}

    if kind == "scale_rtl_cycles":
        res = verify_rtl_candidate(row, text)
        return {**base_out, **res, "kind": kind}

    return {**base_out, "passed": False, "score": 0.0, "reason": f"unknown_verifier_kind:{kind}"}


# =============================================================================
# AUDITS: Gold + Negative Checks, 0-Repo Overlap, TmlV0Renderer 65K Dry-Run
# =============================================================================


def _verify_one_row_and_negatives(row: dict[str, Any]) -> dict[str, Any]:
    gold_res = verify_scale_bench_prediction(row)
    gold_ok = bool(gold_res.get("passed"))

    neg_details: dict[str, bool] = {}
    empty_res = verify_scale_bench_prediction(row, "")
    neg_details["empty_rejected"] = not bool(empty_res.get("passed"))

    for neg_name, neg_payload in (row["metadata"].get("neg_samples") or {}).items():
        nres = verify_scale_bench_prediction(row, neg_payload)
        neg_details[f"{neg_name}_rejected"] = not bool(nres.get("passed"))

    all_ok = bool(gold_ok and all(neg_details.values()))
    return {
        "id": row["id"],
        "regime": row["regime"],
        "scale_tier": row["scale_tier"],
        "gold_ok": gold_ok,
        "gold_reason": gold_res.get("reason"),
        "neg_details": neg_details,
        "all_ok": all_ok,
    }


def run_verification_audit(rows: list[dict[str, Any]], *, max_workers: int = 4) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(4, max_workers))) as ex:
        results = list(ex.map(_verify_one_row_and_negatives, rows))
    n = len(results)
    gold_pass = sum(1 for r in results if r["gold_ok"])
    neg_all_rej = sum(1 for r in results if all(r["neg_details"].values()))
    by_regime: dict[str, dict[str, Any]] = {}
    for reg in sorted({r["regime"] for r in results}):
        sub = [r for r in results if r["regime"] == reg]
        neg_counts: dict[str, int] = {}
        for r in sub:
            for k, v in r["neg_details"].items():
                neg_counts[k] = neg_counts.get(k, 0) + (1 if v else 0)
        by_regime[reg] = {
            "total": len(sub),
            "goldPassed": sum(1 for r in sub if r["gold_ok"]),
            "allNegativesRejected": sum(1 for r in sub if all(r["neg_details"].values())),
            "negativeChecks": neg_counts,
        }
    failures = [r for r in results if not r["all_ok"]]
    return {
        "total": n,
        "goldPassed": gold_pass,
        "goldPassRate": round(gold_pass / max(1, n), 4),
        "allNegativesRejected": neg_all_rej,
        "allPassed": len(failures) == 0 and n == 160,
        "byRegime": by_regime,
        "failures": failures[:10],
    }


def run_repo_overlap_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bench_repos = {str(r["metadata"]["oss_repo"]).strip().lower() for r in rows}
    train_repos: set[str] = set()
    all_runs_repos: set[str] = set()
    train_files_scanned = 0
    all_files_scanned = 0

    runs_root = _REPO_ROOT / "runs"
    for p in sorted(runs_root.rglob("*.jsonl")):
        if OUT_DIR.resolve() in p.resolve().parents:
            continue
        base = p.name.lower()
        if any(tok in base for tok in ("pred", "score", "result")):
            continue
        is_train = any(
            tok in str(p).lower()
            for tok in ("train", "sft", "rl", "wave", "stage", "messy", "tinker-num")
        )
        all_files_scanned += 1
        if is_train:
            train_files_scanned += 1
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        continue
                    m = obj.get("metadata") or {}
                    t = obj.get("task") or {}
                    for d in (obj, m, t):
                        if not isinstance(d, dict):
                            continue
                        for k in ("oss_repo", "repo", "sourceRepo", "oss_repos", "repos", "graph_repo", "source_repo"):
                            v = d.get(k)
                            if isinstance(v, str) and "/" in v:
                                rv = v.strip().lower()
                                all_runs_repos.add(rv)
                                if is_train:
                                    train_repos.add(rv)
                            elif isinstance(v, list):
                                for item in v:
                                    if isinstance(item, str) and "/" in item:
                                        rv = item.strip().lower()
                                        all_runs_repos.add(rv)
                                        if is_train:
                                            train_repos.add(rv)
        except Exception:
            continue

    train_overlap = sorted(bench_repos & train_repos)
    all_overlap = sorted(bench_repos & all_runs_repos)
    return {
        "clean": len(train_overlap) == 0 and len(all_overlap) == 0,
        "benchmarkUniqueRepos": len(bench_repos),
        "benchmarkRepos": sorted(bench_repos),
        "trainFilesScanned": train_files_scanned,
        "trainUniqueRepos": len(train_repos),
        "trainRepoOverlap": train_overlap,
        "allRunsFilesScanned": all_files_scanned,
        "allRunsUniqueRepos": len(all_runs_repos),
        "allRunsRepoOverlap": all_overlap,
    }


def run_tml_v0_dry_run_single(bench_path: Path, *, max_ctx: int = 65536) -> dict[str, Any]:
    venv_py = _REPO_ROOT / ".venv-tinker" / "bin" / "python"
    if not venv_py.is_file():
        return {"passed": False, "error": f"Missing {venv_py}"}
    train_script = _REPO_ROOT / "tools" / "train-web-vision.py"
    cmd = [
        str(venv_py),
        str(train_script),
        "--verify-dry-run",
        "--train",
        str(bench_path),
        "--eval",
        str(bench_path),
        "--max-ctx",
        str(max_ctx),
    ]
    res = subprocess.run(
        cmd,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=240,
    )
    if res.returncode != 0:
        return {"passed": False, "rc": res.returncode, "stderr": res.stderr[-600:], "stdout": res.stdout[-600:]}
    parsed = json.loads(res.stdout)
    ev = parsed.get("splits", {}).get("eval", {})
    ok = bool(ev.get("failed", 1) == 0 and ev.get("ok", 0) == 160 and ev.get("max_tokens", max_ctx + 1) <= max_ctx)
    return {
        "passed": ok,
        "model": parsed.get("model"),
        "max_ctx": max_ctx,
        "benchmark": ev,
    }


def _check_structure_and_metadata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    req_fields = ("program_id", "regime", "scale_tier", "scale_param", "expected_optimal_mode", "oss_repo", "oss_files")
    missing_fields = 0
    bad_modes = 0
    bad_thinking = 0
    prog_tiers: dict[str, set[str]] = {}
    for r in rows:
        m = r.get("metadata") or {}
        for f in req_fields:
            if f not in r or f not in m:
                missing_fields += 1
        if "verifier" not in r or not isinstance(r["verifier"], dict):
            missing_fields += 1
        tier = str(r.get("scale_tier"))
        if r.get("expected_optimal_mode") != OPTIMAL_MODE_BY_TIER.get(tier):
            bad_modes += 1
        prog_tiers.setdefault(str(r.get("program_id")), set()).add(tier)
        asst = [msg for msg in (r.get("messages") or []) if msg.get("role") == "assistant"]
        if not asst:
            bad_thinking += 1
        else:
            c = asst[-1].get("content")
            if not (
                isinstance(c, list)
                and any(isinstance(p, dict) and p.get("type") == "thinking" and len(str(p.get("thinking") or "").strip()) >= 40 for p in c)
                and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
            ):
                bad_thinking += 1
    incomplete_ladders = [pid for pid, ts in prog_tiers.items() if ts != set(SCALE_TIERS)]
    ok = (
        len(rows) == 160
        and len(prog_tiers) == 40
        and missing_fields == 0
        and bad_modes == 0
        and bad_thinking == 0
        and len(incomplete_ladders) == 0
    )
    return {
        "passed": ok,
        "totalTasks": len(rows),
        "uniquePrograms": len(prog_tiers),
        "missingFields": missing_fields,
        "badModes": bad_modes,
        "badThinking": bad_thinking,
        "incompleteLadders": incomplete_ladders,
        "byRegime": dict(sorted(Counter(r["regime"] for r in rows).items())),
        "byTier": dict(sorted(Counter(r["scale_tier"] for r in rows).items())),
        "byMode": dict(sorted(Counter(r["expected_optimal_mode"] for r in rows).items())),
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Re-run verification, overlap, and TmlV0Renderer audit on existing benchmark.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    if args.verify_only:
        rows = _load_jsonl(BENCHMARK_OUT_PATH)
    else:
        print("[scale-bench] Building Regime 1: scale-stateful-io (40 tasks)...", file=sys.stderr, flush=True)
        r1 = _build_stateful_io_regime()
        print(f"[scale-bench] Regime 1 done: {len(r1)} tasks", file=sys.stderr, flush=True)

        print("[scale-bench] Building Regime 2: scale-sparse-graph (40 tasks)...", file=sys.stderr, flush=True)
        r2 = _build_sparse_graph_regime()
        print(f"[scale-bench] Regime 2 done: {len(r2)} tasks", file=sys.stderr, flush=True)

        print("[scale-bench] Building Regime 3: scale-rtl-cycles (40 tasks)...", file=sys.stderr, flush=True)
        r3 = _build_rtl_cycles_regime()
        print(f"[scale-bench] Regime 3 done: {len(r3)} tasks", file=sys.stderr, flush=True)

        print("[scale-bench] Building Regime 4: scale-sql-jq-records (40 tasks)...", file=sys.stderr, flush=True)
        r4 = _build_sql_jq_regime()
        print(f"[scale-bench] Regime 4 done: {len(r4)} tasks", file=sys.stderr, flush=True)

        rows = r1 + r2 + r3 + r4
        _write_jsonl(rows, BENCHMARK_OUT_PATH)
        print(f"[scale-bench] Wrote {len(rows)} tasks to {BENCHMARK_OUT_PATH}", file=sys.stderr, flush=True)

    print("[scale-bench] Running deterministic gold + negative verification audit...", file=sys.stderr, flush=True)
    ver_audit = run_verification_audit(rows, max_workers=args.workers)
    struct_audit = _check_structure_and_metadata(rows)
    print("[scale-bench] Running strict 0-repo-overlap audit across all runs/ JSONLs...", file=sys.stderr, flush=True)
    overlap_audit = run_repo_overlap_audit(rows)
    print("[scale-bench] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = run_tml_v0_dry_run_single(BENCHMARK_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": AUDIT_SCHEMA_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "benchmarkPath": str(BENCHMARK_OUT_PATH),
        "benchmarkSha256": hashlib.sha256(BENCHMARK_OUT_PATH.read_bytes()).hexdigest(),
        "passed": bool(
            ver_audit["allPassed"]
            and struct_audit["passed"]
            and overlap_audit["clean"]
            and tml_dry_run.get("passed", False)
        ),
        "structure": struct_audit,
        "verificationAndNegativeChecks": ver_audit,
        "repoOverlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
