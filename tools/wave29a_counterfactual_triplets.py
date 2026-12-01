#!/usr/bin/env python3
"""Wave 29A: Counterfactual Cross-Representation Triplets (`Source` <-> `Natural Spec` <-> `Compiled -O2 x86-64 Asm`).

100% real OSS programs harvested from strictly disjoint Train (25 repos) and Eval (17 repos)
open-source repositories with zero overlap against ALL existing eval benchmarks under `runs/`.

Produces:
  - `runs/wave29a-counterfactual-triplets/train.jsonl` (224 rows = 112 counterfactual pairs)
  - `runs/wave29a-counterfactual-triplets/eval.jsonl`  (80 rows = 40 counterfactual pairs)
  - `runs/wave29a-counterfactual-triplets/audit.json`

Tracks:
  1. `cf-source-vs-spec-pairs`: Matched `(Source_A, Source_B)` and `(NaturalSpec_A, NaturalSpec_B)`
  2. `cf-source-vs-asm-o2-pairs`: Real OSS C functions compiled via `gcc -O2 -S` + `gdb` paired across
     `(CSource_A, CSource_B)` and `(AsmO2_A, AsmO2_B)`
  3. `cf-stateful-prefix-branch-flip`: Real OSS stateful programs (Python/Bash/SQLite/jq/JS) sharing an
     identical read prefix up to one differing file/DB row that flips the downstream side effect.

Unified deterministic verifier entrypoint:
  `verify_wave29a_prediction(row, pred_text=None) -> dict[str, Any]`
with exact integer equality (`type(a) is int and type(b) is int -> a == b`, NO `isclose` on ints!)
and strict `NaN`/`Infinity` rejection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave22c_formal_native as w22c  # noqa: E402

OUT_DIR = _REPO_ROOT / "runs" / "wave29a-counterfactual-triplets"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"
OSS_ROOT = Path("/tmp/wave29a_oss_repos")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)

ALL_REQUIRED_REPOS: list[str] = [
    # Train C (10)
    "DaveGamble/cJSON",
    "benhoyt/inih",
    "akheron/jansson",
    "tidwall/match.c",
    "attractivechaos/klib",
    "B-Con/crypto-algorithms",
    "rxi/ini",
    "skeeto/optparse",
    "cesanta/mjson",
    "lammertb/libcrc",
    # Train Python (6)
    "hukkin/tomli",
    "python-semver/python-semver",
    "pallets/itsdangerous",
    "theskumar/python-dotenv",
    "mahmoud/boltons",
    "keleshev/schema",
    # Train JS (4)
    "npm/node-semver",
    "motdotla/dotenv",
    "lukeed/mri",
    "lukeed/dset",
    # Train Rust (2)
    "dtolnay/semver",
    "seanmonstar/httparse",
    # Train jq (1)
    "wader/jqjq",
    # Train SQL (1)
    "lerocha/chinook-database",
    # Train Bash (2)
    "xwmx/bash-boilerplate",
    "pyenv/pyenv",
    # Eval C (5)
    "nanopb/nanopb",
    "nayuki/QR-Code-generator",
    "nemequ/portable-snippets",
    "jedisct1/libhydrogen",
    "lloyd/yajl",
    # Eval Python (4)
    "pypa/packaging",
    "jmespath/jmespath.py",
    "alecthomas/voluptuous",
    "uiri/toml",
    # Eval JS (3)
    "pillarjs/parseurl",
    "minimistjs/minimist",
    "browserify/path-browserify",
    # Eval Rust (2)
    "KokaKiwi/rust-hex",
    "mgeisler/textwrap",
    # Eval jq (1)
    "satisfice/jq_cookbook",
    # Eval SQL (1)
    "jpwhite3/northwind-SQLite3",
    # Eval Bash (2)
    "rbenv/rbenv",
    "bats-core/bats-core",
]


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def ensure_oss_repos_cloned() -> None:
    """Shallow-clone any missing OSS repos into `/tmp/wave29a_oss_repos`."""
    OSS_ROOT.mkdir(parents=True, exist_ok=True)
    missing = [r for r in ALL_REQUIRED_REPOS if not (OSS_ROOT / r.replace("/", "__")).exists()]
    if not missing:
        return

    def _clone(repo: str) -> tuple[str, bool, str]:
        dst = OSS_ROOT / repo.replace("/", "__")
        cp = subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", f"https://github.com/{repo}.git", str(dst)],
            capture_output=True, text=True, timeout=120,
        )
        return repo, cp.returncode == 0, cp.stderr.strip()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for repo, ok, err in ex.map(_clone, missing):
            if not ok:
                raise RuntimeError(f"Failed to clone OSS repo {repo}: {err}")


# ---------------------------------------------------------------------------
# Strict JSON Extraction & Exact Integer / Strict-NaN Equality
# ---------------------------------------------------------------------------

def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def has_nonfinite_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, list):
        return any(has_nonfinite_float(x) for x in obj)
    if isinstance(obj, dict):
        return any(has_nonfinite_float(v) for v in obj.values())
    return False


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
            parsed = json.loads(cand, parse_constant=_reject_nonfinite)
            if has_nonfinite_float(parsed):
                return False, None, "Non-finite float (NaN/Inf) rejected."
            return True, parsed, ""
        except Exception:
            continue
    return False, None, "Could not parse valid strict JSON (or non-finite NaN/Inf encountered)."


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """Strict semantic JSON equality:
      - Booleans match ONLY booleans.
      - Integers use EXACT equality (`type(a) is int and type(b) is int -> a == b`), NEVER `isclose`.
      - Floats reject NaN/Infinity strictly and never silently match ints.
      - Lists and dicts compare recursively with exact key sets.
    """
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, float) and isinstance(b, float)):
            return False
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            return False
        return math.isclose(a, b, rel_tol=float_tol, abs_tol=float_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def _norm_hex_val(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    if s.startswith("0x"):
        try:
            return hex(int(s, 16))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier Entrypoint
# ---------------------------------------------------------------------------

def verify_wave29a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier for all 3 Wave 29A tracks:
      - `cf_source_vs_spec`
      - `cf_source_vs_asm_o2`
      - `cf_stateful_prefix_flip`
    Enforces exact integer equality (NO `isclose` on ints) and strict `NaN`/`Inf` rejection.
    """
    text = extract_assistant_text(row) if pred_text is None else str(pred_text)
    kind = str((row.get("verifier") or {}).get("kind") or "")
    task = row.get("task") or {}

    if kind not in ("cf_source_vs_spec", "cf_source_vs_asm_o2", "cf_stateful_prefix_flip"):
        return {"passed": False, "kind": kind, "error": f"Unknown Wave 29A verifier kind: {kind!r}"}

    ok_j, payload, err = extract_json_payload(text)
    if not ok_j or not isinstance(payload, dict):
        return {"passed": False, "kind": kind, "error": err or "Expected JSON object."}

    if has_nonfinite_float(payload):
        return {"passed": False, "kind": kind, "error": "Non-finite float (NaN/Inf) rejected."}

    expected = task.get("expectedJson")
    if not isinstance(expected, dict):
        return {"passed": False, "kind": kind, "error": "Missing expectedJson object in task."}

    if set(payload.keys()) != set(expected.keys()):
        return {
            "passed": False,
            "kind": kind,
            "error": f"Key mismatch: expected {sorted(expected.keys())}, got {sorted(payload.keys())}",
        }

    if kind == "cf_source_vs_asm_o2":
        for k, exp_v in expected.items():
            got_v = payload.get(k)
            if k == "return_hex":
                gn, en = _norm_hex_val(got_v), _norm_hex_val(exp_v)
                if gn is None or gn != en:
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `{k}`: expected {exp_v!r}, got {got_v!r}"}
            elif k == "out_hex":
                if not isinstance(got_v, str) or got_v.strip().lower() != str(exp_v).strip().lower():
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `out_hex`: expected {exp_v!r}, got {got_v!r}"}
            else:
                if not semantic_json_equal(got_v, exp_v):
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `{k}`: expected {exp_v!r}, got {got_v!r}"}
        return {"passed": True, "kind": kind, "error": ""}

    # Track 1 (`cf_source_vs_spec`) & Track 3 (`cf_stateful_prefix_flip`)
    if not semantic_json_equal(payload, expected):
        for k in sorted(expected.keys()):
            if not semantic_json_equal(payload.get(k), expected.get(k)):
                return {
                    "passed": False,
                    "kind": kind,
                    "error": f"Mismatch on `{k}`: expected {expected.get(k)!r}, got {payload.get(k)!r}",
                }
        return {"passed": False, "kind": kind, "error": "Payload does not match expectedJson."}

    return {"passed": True, "kind": kind, "error": ""}


# ---------------------------------------------------------------------------
# Verifier Precision Unit Tests & Negative Audit
# ---------------------------------------------------------------------------

def run_verifier_precision_unit_tests() -> dict[str, Any]:
    """Verify exact integer equality (no float `isclose` on ints) and strict NaN/Inf rejection."""
    dummy_row = {
        "verifier": {"kind": "cf_source_vs_spec"},
        "task": {"expectedJson": {"big_int": (1 << 53), "val": 42}},
    }
    cases = {
        "exact_big_int_equal": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {1 << 53}, "val": 42}}\n```'
        )["passed"] is True,
        "exact_big_int_plus_one_rejected": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {(1 << 53) + 1}, "val": 42}}\n```'
        )["passed"] is False,
        "exact_int_off_by_one_rejected": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {1 << 53}, "val": 43}}\n```'
        )["passed"] is False,
        "int_vs_float_rejected": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {1 << 53}, "val": 42.0}}\n```'
        )["passed"] is False,
        "nan_json_literal_rejected": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {1 << 53}, "val": NaN}}\n```'
        )["passed"] is False,
        "inf_json_literal_rejected": verify_wave29a_prediction(
            dummy_row, f'```json\n{{"big_int": {1 << 53}, "val": Infinity}}\n```'
        )["passed"] is False,
        "nan_semantic_equal_rejected": semantic_json_equal(float("nan"), float("nan")) is False,
        "bool_vs_int_rejected": semantic_json_equal(1, True) is False,
    }
    return {"allPassed": all(cases.values()), "cases": cases}


def _corrupt_json_value(obj: Any) -> Any:
    """Deterministically mutate one scalar value inside a JSON object/list."""
    c = copy.deepcopy(obj)
    if isinstance(c, dict):
        for k in sorted(c.keys()):
            v = c[k]
            if type(v) is int:
                c[k] = v + 1
                return c
            if type(v) is bool:
                c[k] = not v
                return c
            if isinstance(v, str) and v:
                c[k] = v + "_CORRUPTED"
                return c
            if isinstance(v, (dict, list)) and v:
                c[k] = _corrupt_json_value(v)
                return c
        c["__corrupted__"] = 1
        return c
    if isinstance(c, list) and c:
        c[0] = _corrupt_json_value(c[0])
        return c
    if type(c) is int:
        return c + 1
    if type(c) is bool:
        return not c
    if isinstance(c, str):
        return c + "_CORRUPTED"
    return "__CORRUPTED__"


def run_verification_and_counterfactual_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Run 100% gold pass, 100% partner-swap rejection, 100% cross-rep invariance, and negative checks."""
    by_id = {r["id"]: r for r in rows}

    gold_passed = 0
    partner_swap_checked = 0
    partner_swap_rejected = 0
    cross_rep_checked = 0
    cross_rep_passed = 0
    neg_checked = 0
    neg_rejected = 0
    by_track: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for r in rows:
        rid = r["id"]
        tr = r["track"]
        bt = by_track.setdefault(tr, {
            "total": 0,
            "goldPassed": 0,
            "partnerSwapChecked": 0,
            "partnerSwapRejected": 0,
            "crossRepChecked": 0,
            "crossRepPassed": 0,
            "negChecked": 0,
            "negRejected": 0,
        })
        bt["total"] += 1

        # 1. Gold verification
        g = verify_wave29a_prediction(r)
        if g["passed"]:
            gold_passed += 1
            bt["goldPassed"] += 1
        else:
            failures.append({"id": rid, "check": "gold", "detail": g})

        # 2. Counterfactual partner-swap rejection (MUST be 100% rejected!)
        cf_id = r.get("counterfactualPartnerId")
        partner = by_id.get(cf_id) if cf_id else None
        partner_swap_checked += 1
        bt["partnerSwapChecked"] += 1
        if partner is None:
            failures.append({"id": rid, "check": "partner_missing", "detail": f"Missing partner {cf_id}"})
        else:
            # Verify symmetric link & matching pairId
            if partner.get("counterfactualPartnerId") != rid or partner.get("pairId") != r.get("pairId"):
                failures.append({"id": rid, "check": "partner_link_mismatch", "detail": f"Asymmetric partner link with {cf_id}"})
            swap_res = verify_wave29a_prediction(r, extract_assistant_text(partner))
            if not swap_res["passed"]:
                partner_swap_rejected += 1
                bt["partnerSwapRejected"] += 1
            else:
                failures.append({"id": rid, "check": "partner_swap_accepted", "detail": f"Partner {cf_id} answer wrongly passed on {rid}!"})

        # 3. Cross-representation invariance (Track 1 source<->spec & Track 2 c_source<->asm_o2)
        rep_id = r.get("representationPartnerId")
        if rep_id:
            rep_partner = by_id.get(rep_id)
            cross_rep_checked += 1
            bt["crossRepChecked"] += 1
            if rep_partner is None:
                failures.append({"id": rid, "check": "rep_partner_missing", "detail": f"Missing rep partner {rep_id}"})
            else:
                rep_res = verify_wave29a_prediction(r, extract_assistant_text(rep_partner))
                if rep_res["passed"]:
                    cross_rep_passed += 1
                    bt["crossRepPassed"] += 1
                else:
                    failures.append({"id": rid, "check": "cross_rep_mismatch", "detail": f"{rep_id} failed on {rid}: {rep_res}"})

        # 4. Negative check A: corrupted scalar field (+1 / flipped bool / mutated string)
        bad_obj = _corrupt_json_value(r["task"]["expectedJson"])
        res_bad = verify_wave29a_prediction(r, f"```json\n{_json_compact(bad_obj)}\n```")
        neg_checked += 1
        bt["negChecked"] += 1
        if not res_bad["passed"]:
            neg_rejected += 1
            bt["negRejected"] += 1
        else:
            failures.append({"id": rid, "check": "neg_corrupt_accepted", "detail": str(bad_obj)})

        # 5. Negative check B: NaN injection
        first_key = sorted(r["task"]["expectedJson"].keys())[0]
        nan_obj = copy.deepcopy(r["task"]["expectedJson"])
        nan_obj[first_key] = "__NAN_PLACEHOLDER__"
        nan_json = _json_compact(nan_obj).replace('"__NAN_PLACEHOLDER__"', "NaN")
        res_nan = verify_wave29a_prediction(r, f"```json\n{nan_json}\n```")
        neg_checked += 1
        bt["negChecked"] += 1
        if not res_nan["passed"]:
            neg_rejected += 1
            bt["negRejected"] += 1
        else:
            failures.append({"id": rid, "check": "neg_nan_accepted", "detail": nan_json})

    all_passed = (
        gold_passed == len(rows)
        and partner_swap_rejected == partner_swap_checked
        and cross_rep_passed == cross_rep_checked
        and neg_rejected == neg_checked
        and not failures
    )
    return {
        "label": label,
        "total": len(rows),
        "goldPassed": gold_passed,
        "partnerSwapChecked": partner_swap_checked,
        "partnerSwapRejected": partner_swap_rejected,
        "partnerSwapRejectionRate": round(partner_swap_rejected / max(1, partner_swap_checked), 6),
        "crossRepChecked": cross_rep_checked,
        "crossRepPassed": cross_rep_passed,
        "negChecked": neg_checked,
        "negRejected": neg_rejected,
        "byTrack": by_track,
        "allPassed": all_passed,
        "failures": failures[:15],
    }


def load_all_existing_eval_repos() -> set[str]:
    """Scan ALL existing benchmark and eval JSONLs under `runs/` (excluding Wave 29A itself)."""
    repos: set[str] = set()
    eval_files = sorted(set(
        glob.glob(str(_REPO_ROOT / "runs" / "**" / "*bench*" / "*.jsonl"), recursive=True)
        + glob.glob(str(_REPO_ROOT / "runs" / "**" / "*eval*.jsonl"), recursive=True)
        + glob.glob(str(_REPO_ROOT / "runs" / "*bench*" / "*.jsonl"))
        + glob.glob(str(_REPO_ROOT / "runs" / "*" / "eval.jsonl"))
    ))
    for p in eval_files:
        if "wave29a-counterfactual-triplets" in p:
            continue
        base = os.path.basename(p).lower()
        if any(tok in base for tok in ("pred", "score", "result", "smoke", "log")):
            continue
        try:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    r = json.loads(s)
                    m = r.get("metadata") or {}
                    for k in ("oss_repo", "repo", "sourceRepo", "githubRepo"):
                        v = m.get(k) or r.get(k)
                        if isinstance(v, str) and "/" in v:
                            repos.add(v.strip().lower())
        except Exception:
            continue
    return repos


def run_overlap_and_leakage_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_eval_repos: set[str],
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "pairId": {str(r["pairId"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_existing = sorted(tr["oss_repo"] & existing_eval_repos)
    eval_vs_existing = sorted(ev["oss_repo"] & existing_eval_repos)

    # Check prompt leakage on `asm_o2` and `natural_spec` prompts
    prompt_leaks: list[str] = []
    for r in train_rows + eval_rows:
        rep = r.get("representation")
        uprompt = str((r.get("messages") or [])[1].get("content") or "")
        repo = str(r["metadata"].get("oss_repo") or "")
        orig_sym = str(r["metadata"].get("orig_symbol") or "")
        if rep == "asm_o2":
            if orig_sym and len(orig_sym) >= 6 and orig_sym in uprompt:
                prompt_leaks.append(f"{r['id']}: asm_o2 leaked orig_symbol `{orig_sym}`")
            if repo and repo.lower() in uprompt.lower():
                prompt_leaks.append(f"{r['id']}: asm_o2 leaked repo `{repo}`")
        elif rep == "natural_spec":
            if repo and repo.lower() in uprompt.lower():
                prompt_leaks.append(f"{r['id']}: natural_spec leaked repo `{repo}`")

    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_existing)
        + len(eval_vs_existing)
        + len(prompt_leaks)
    )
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
        "promptLeakage": prompt_leaks[:15],
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification & audit on existing JSONLs without cloning")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    existing_eval_repos = load_all_existing_eval_repos()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        ensure_oss_repos_cloned()
        import wave29a_track1_specs as t1  # noqa: E402
        import wave29a_track2_c_asm as t2  # noqa: E402
        import wave29a_track3_stateful as t3  # noqa: E402

        print("[wave29a] Building Track 1 (cf-source-vs-spec-pairs)...", file=sys.stderr, flush=True)
        t1_tr = t1.build_track1_rows("train")
        t1_ev = t1.build_track1_rows("eval")
        print(f"[wave29a] Track 1 done: train={len(t1_tr)}, eval={len(t1_ev)}", file=sys.stderr, flush=True)

        print("[wave29a] Building Track 2 (cf-source-vs-asm-o2-pairs)...", file=sys.stderr, flush=True)
        t2_tr = t2.build_track2_rows("train")
        t2_ev = t2.build_track2_rows("eval")
        print(f"[wave29a] Track 2 done: train={len(t2_tr)}, eval={len(t2_ev)}", file=sys.stderr, flush=True)

        print("[wave29a] Building Track 3 (cf-stateful-prefix-branch-flip)...", file=sys.stderr, flush=True)
        t3_tr = t3.build_track3_rows("train")
        t3_ev = t3.build_track3_rows("eval")
        print(f"[wave29a] Track 3 done: train={len(t3_tr)}, eval={len(t3_ev)}", file=sys.stderr, flush=True)

        train_rows = t1_tr + t2_tr + t3_tr
        eval_rows = t1_ev + t2_ev + t3_ev
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave29a] Running verifier precision tests + gold/partner-swap/negative audits...", file=sys.stderr, flush=True)
    prec_tests = run_verifier_precision_unit_tests()
    train_ver = run_verification_and_counterfactual_audit(train_rows, "train")
    eval_ver = run_verification_and_counterfactual_audit(eval_rows, "eval")
    overlap_audit = run_overlap_and_leakage_audit(train_rows, eval_rows, existing_eval_repos)

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)

    print("[wave29a] Running TmlV0Renderer 65K dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    asm_insts_tr = [r["metadata"]["instruction_count"] for r in train_rows if r.get("representation") == "asm_o2"]
    asm_insts_ev = [r["metadata"]["instruction_count"] for r in eval_rows if r.get("representation") == "asm_o2"]
    train_pairs = len({r["pairId"] for r in train_rows})
    eval_pairs = len({r["pairId"] for r in eval_rows})

    volume_ok = (
        len(train_rows) >= 180
        and train_pairs >= 90
        and overlap_audit["trainUniqueOssRepos"] >= 15
        and len(eval_rows) >= 48
        and eval_pairs >= 24
        and overlap_audit["evalUniqueOssRepos"] >= 8
    )

    audit = {
        "schema": "wave29a-counterfactual-triplets-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            volume_ok
            and prec_tests["allPassed"]
            and train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainCounterfactualPairs": train_pairs,
            "trainUniqueFamilies": len({r["family"] for r in train_rows}),
            "trainUniqueOssRepos": overlap_audit["trainUniqueOssRepos"],
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainByRepresentation": dict(sorted(Counter(r["representation"] for r in train_rows).items())),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalCounterfactualPairs": eval_pairs,
            "evalUniqueFamilies": len({r["family"] for r in eval_rows}),
            "evalUniqueOssRepos": overlap_audit["evalUniqueOssRepos"],
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalByRepresentation": dict(sorted(Counter(r["representation"] for r in eval_rows).items())),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
        },
        "volumeTargetsMet": volume_ok,
        "asmO2Metrics": {
            "trainInstructionCount": {
                "min": min(asm_insts_tr) if asm_insts_tr else 0,
                "median": statistics.median(asm_insts_tr) if asm_insts_tr else 0,
                "max": max(asm_insts_tr) if asm_insts_tr else 0,
            },
            "evalInstructionCount": {
                "min": min(asm_insts_ev) if asm_insts_ev else 0,
                "median": statistics.median(asm_insts_ev) if asm_insts_ev else 0,
                "max": max(asm_insts_ev) if asm_insts_ev else 0,
            },
            "gdbVerifiedTrainAsmRows": sum(1 for r in train_rows if r.get("representation") == "asm_o2" and r["metadata"].get("gdb_verified")),
            "gdbVerifiedEvalAsmRows": sum(1 for r in eval_rows if r.get("representation") == "asm_o2" and r["metadata"].get("gdb_verified")),
        },
        "structuredThinkingAllRows": thinking_ok,
        "verifierPrecisionUnitTests": prec_tests,
        "verificationAndCounterfactualAudit": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAndLeakageAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
