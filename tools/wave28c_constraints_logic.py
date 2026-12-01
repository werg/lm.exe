#!/usr/bin/env python3
"""Wave 28C: Constraint Solving & Logic (`Z3` / `SMT-LIB2` + `Clingo` ASP) + Live Multi-Turn `SolverLoopEnv`.

100% real MIT/BSD/Apache OSS sources with strictly repo-disjoint train vs eval splits:
  - Track 1 (`smt2-verification-witness`): 80 train / 20 eval
      (a) Real OSS SMT-LIB2 `sat` witness model & minimal `unsat_core` analysis (48 train / 12 eval)
      (b) Real OSS SMT-LIB2 encoding repair verified by Z3 status + property probes (32 train / 8 eval)
  - Track 2 (`clingo-asp-modeling`): 70 train / 18 eval
      Real OSS Answer Set Programming (`.lp`) rule / integrity-constraint / choice / optimization
      repair & modeling, verified natively by Clingo across multi-instance grids.
  - Track 3 (`solver-loop-multiturn-repair`): 70 train / 16 eval
      Genuine 2-to-3-turn live `SolverLoopEnv` trajectories (35 SMT2 + 35 ASP train;
      8 SMT2 + 8 ASP eval) recording authentic Z3 `unsat_core` / counterexample models and
      Clingo answer-set violations / optimal costs / grounding diagnostics.

Outputs:
  - `runs/wave28c-constraints-logic/train.jsonl` (220 rows)
  - `runs/wave28c-constraints-logic/eval.jsonl`  (54 strictly repo-disjoint rows)
  - `runs/wave28c-constraints-logic/audit.json`
  - Unified deterministic verifier `verify_wave28c_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from tinker_multimodal.solver_loop import (  # noqa: E402
    SolverLoopEnv,
    _split_sexpr_children,
    evaluate_asp_encoding,
    evaluate_smt2_repair,
    extract_fenced_code,
    extract_json_object,
    extract_smt2_structure,
    format_solver_tool_contract,
    format_tool_call,
    run_clingo_asp,
    run_z3_smt2,
    verify_smt2_witness_or_core,
)
import wave22c_formal_native as w22c  # noqa: E402


OSS_ROOT = Path("/tmp/wave28c_oss_solvers")
OUT_DIR = _REPO_ROOT / "runs" / "wave28c-constraints-logic"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

SCHEMA_VERSION = "wave28c-constraints-logic/v1"

# Strictly disjoint permissive (MIT / BSD-3 / Apache-2.0) OSS repo rosters!
TRAIN_SMT2_REPOS: dict[str, str] = {
    "cvc5/cvc5": "BSD-3",
    "bitwuzla/bitwuzla": "MIT",
    "Boolector/boolector": "MIT",
    "Z3Prover/z3test": "MIT",
}
EVAL_SMT2_REPOS: dict[str, str] = {
    "SRI-CSL/yices2": "BSD-3",
    "stp/stp": "MIT",
    "pysmt/pysmt": "Apache-2.0",
    "dreal/dreal4": "Apache-2.0",
}

TRAIN_ASP_REPOS: dict[str, str] = {
    "potassco/clingo": "MIT",
    "potassco/metasp": "MIT",
    "potassco/clingraph": "MIT",
    "potassco/teaspoon": "MIT",
    "potassco/asprilo": "MIT",
    "potassco/plasp": "MIT",
    "potassco/clorm": "MIT",
    "potassco/aspcud": "MIT",
}
EVAL_ASP_REPOS: dict[str, str] = {
    "potassco/clinguin": "MIT",
    "uwdata/draco": "BSD-3",
    "potassco/anthem": "MIT",
    "spack/spack": "Apache-2.0",
    "potassco/clingo-dl": "MIT",
}

TARGETS = {
    "train": {
        "smt2_witness_sat": 24,
        "smt2_unsat_core": 24,
        "smt2_repair": 32,
        "asp_modeling": 70,
        "loop_smt2": 35,
        "loop_asp": 35,
    },
    "eval": {
        "smt2_witness_sat": 6,
        "smt2_unsat_core": 6,
        "smt2_repair": 8,
        "asp_modeling": 18,
        "loop_smt2": 8,
        "loop_asp": 8,
    },
}

SYSTEM_PROMPT_SMT2 = (
    "You are an expert formal-verification and SMT-LIB2 constraint-solving engineer using Z3. "
    "Analyze bitvector, linear/nonlinear arithmetic, boolean, and uninterpreted-function formulas "
    "precisely and verify every variable assignment, minimal UNSAT core, and constraint repair."
)

SYSTEM_PROMPT_ASP = (
    "You are an expert Answer Set Programming (ASP) and Clingo modeling engineer. "
    "Write clean, safe, idiomatic Clingo logic programs with exact choice rules, integrity "
    "constraints, aggregates, and optimization directives."
)

SYSTEM_PROMPT_LOOP = (
    "You are an interactive constraint-solving and logic-repair agent equipped with a live native "
    "Z3 / Clingo solver tool (`check_smt2` or `check_asp`). Use the tool to inspect exact Z3 "
    "`unsat_core` subsets, counterexample `model` assignments, Clingo `answer_set` atoms, "
    "`optimal_cost`, and constraint-violation diagnostics, refine until verification passes, "
    "and then submit ONLY the final verified encoding."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _repo_dir(kind: str, repo: str) -> Path:
    return OSS_ROOT / kind / repo.replace("/", "__")


def _assistant_msg(thinking: str, text: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking.strip()},
            {"type": "text", "text": text.strip()},
        ],
    }


def _extract_final_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


# ===========================================================================
# Unified Deterministic Verifier
# ===========================================================================

def verify_wave28c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically verify any Wave 28C prediction natively via Z3 or Clingo."""
    text = _extract_final_assistant_text(row) if pred_text is None else str(pred_text or "")
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")

    if kind == "smt2_witness_or_core":
        payload = extract_json_object(text)
        if payload is None:
            return {"passed": False, "score": 0.0, "reason": "no_valid_json_block"}
        res = verify_smt2_witness_or_core(
            str(verifier["smt2_code"]),
            payload,
            required_vars=verifier.get("required_vars"),
            timeout_ms=3000,
        )
        return {**res, "score": 1.0 if res.get("passed") else 0.0}

    if kind in ("smt2_encoding_repair", "solver_loop_smt2_repair"):
        code = extract_fenced_code(text, "smt2")
        res = evaluate_smt2_repair(code, verifier, timeout_ms=3000)
        return {
            **res,
            "score": 1.0 if res.get("passed") else 0.0,
            "reason": "verified_smt2_repair" if res.get("passed") else str(res.get("diagnostic") or "failed"),
        }

    if kind in ("clingo_asp_modeling", "solver_loop_asp_repair"):
        code = extract_fenced_code(text, "asp")
        res = evaluate_asp_encoding(code, verifier, timeout_s=3.0)
        return {
            **res,
            "score": 1.0 if res.get("passed") else 0.0,
            "reason": "verified_asp_encoding" if res.get("passed") else "; ".join(res.get("violations") or ["failed"])[:300],
        }

    return {"passed": False, "score": 0.0, "reason": f"unknown_verifier_kind:{kind}"}


# ===========================================================================
# Part 1: SMT-LIB2 OSS Harvester & Canonicalizer
# ===========================================================================

_SMT_BAD_PATH_TOKENS = ("fuzz", "crash", "issue", "bug", "timeout", "slow", "mcsat")
_SMT_BAD_CONTENT_TOKENS = (
    "(push",
    "(pop",
    "(reset",
    "FloatingPoint",
    "Float64",
    "Float32",
    "Float16",
    "String",
    "str.",
    "seq.",
    "re.",
    "interpolant",
    "forall",
    "exists",
    "define-funs-rec",
    "declare-datatypes",
    "declare-datatype",
    "sin ",
    "cos ",
    "exp ",
    "pow ",
    "^",
    "fp.",
    "to_fp",
    "bvudiv",
    "bvurem",
    "bvsdiv",
    "bvsrem",
    "bvmul",
    "bvsmod",
    "get-proof",
    "check-sat-assuming",
)


def _flatten_top_and(expr: str) -> list[str]:
    """Flatten top-level `(and e1 e2 ...)` into conjuncts for granular `:named` tracking."""
    ch = _split_sexpr_children(expr.strip())
    if len(ch) >= 3 and ch[0] == "and":
        out: list[str] = []
        for sub in ch[1:]:
            out.extend(_flatten_top_and(sub))
        return out
    return [expr.strip()]


def canonicalize_smt2_with_names(smt2_code: str) -> tuple[str, dict[str, Any]] | None:
    """Canonicalize an OSS `.smt2` into a clean named-assertion script (`a0`, `a1`, ...)."""
    st = extract_smt2_structure(smt2_code)
    if not st["assertions"] or not st["declared_consts"]:
        return None
    # Expand top-level `(and ...)` only if total assertions is small so we expose individual conjuncts
    named_pairs: list[tuple[str, str]] = []
    used: set[str] = set()
    auto_idx = 0
    for a in st["assertions"]:
        if a["explicit_name"]:
            name = a["explicit_name"]
            if name in used:
                while f"a{auto_idx}" in used:
                    auto_idx += 1
                name = f"a{auto_idx}"
                auto_idx += 1
            used.add(name)
            named_pairs.append((name, a["expr"]))
        else:
            pieces = _flatten_top_and(a["expr"])
            if len(pieces) > 12:
                pieces = [a["expr"]]
            for piece in pieces:
                while f"a{auto_idx}" in used:
                    auto_idx += 1
                name = f"a{auto_idx}"
                auto_idx += 1
                used.add(name)
                named_pairs.append((name, piece))

    if len(named_pairs) < 2 or len(named_pairs) > 22:
        return None

    lines = list(st["declarations"])
    for name, expr in named_pairs:
        lines.append(f"(assert (! {expr} :named {name}))")
    lines.append("(check-sat)")
    canonical = "\n".join(lines) + "\n"
    return canonical, {
        "logic": st["logic"] or "ALL",
        "declared_consts": st["declared_consts"],
        "declarations": st["declarations"],
        "named_pairs": named_pairs,
    }


def _screen_smt2_repo_subprocess(repo: str, license_name: str, max_sat: int, max_unsat: int) -> list[dict[str, Any]]:
    """Screen real OSS `.smt2` files in chunked isolated subprocesses so crash-repro/slow files never affect the parent."""
    rdir = _repo_dir("smt2", repo)
    if not rdir.is_dir():
        return []

    worker_code = r"""
import json, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from tinker_multimodal.solver_loop import run_z3_smt2, extract_smt2_structure
import wave28c_constraints_logic as w

repo_dir = pathlib.Path(sys.argv[3])
repo = sys.argv[4]
lic = sys.argv[5]
max_sat = int(sys.argv[6])
max_unsat = int(sys.argv[7])
rel_paths = json.loads(sys.argv[8])

out = []
sat_n = 0
unsat_n = 0
t0 = time.monotonic()

for rel in rel_paths:
    if sat_n >= max_sat and unsat_n >= max_unsat:
        break
    if time.monotonic() - t0 > 6.5:
        break
    p = repo_dir / rel
    try:
        sz = p.stat().st_size
    except Exception:
        continue
    if sz < 70 or sz > 3400:
        continue
    txt = p.read_text(encoding='utf-8', errors='ignore')
    if any(tok in txt for tok in w._SMT_BAD_CONTENT_TOKENS):
        continue
    st = extract_smt2_structure(txt)
    if not st['declared_consts'] or len(st['declared_consts']) > 12:
        continue
    if not all(any(k in sort for k in ('Bool', 'Int', 'Real', 'BitVec')) and 'Array' not in sort for sort in st['declared_consts'].values()):
        continue
    canon = w.canonicalize_smt2_with_names(txt)
    if canon is None:
        continue
    canon_code, meta = canon
    res = run_z3_smt2(canon_code, timeout_ms=120, minimize_core=False)
    if not res['ok'] or res['status'] not in ('sat', 'unsat'):
        continue
    if res['status'] == 'sat':
        if sat_n >= max_sat or not res['model']:
            continue
        if not all(v in res['model'] for v in meta['declared_consts']):
            continue
        if not all((not val.startswith('(') or val.startswith('(- ') or val.startswith('(/ ') or val.startswith('(_ bv')) for val in res['model'].values()):
            continue
        sat_n += 1
        print(json.dumps({
            'repo': repo,
            'license': lic,
            'oss_path': rel,
            'logic': meta['logic'],
            'status': 'sat',
            'smt2_code': canon_code,
            'model': res['model'],
            'unsat_core': [],
            'declared_consts': meta['declared_consts'],
            'declarations': meta['declarations'],
            'named_pairs': meta['named_pairs'],
        }), flush=True)
    elif res['status'] == 'unsat':
        if unsat_n >= max_unsat:
            continue
        raw_core = res['unsat_core']
        if len(raw_core) < 2 or len(raw_core) > 10:
            continue
        # Minimize core only on accepted fast UNSAT hits!
        res_min = run_z3_smt2(canon_code, timeout_ms=400, minimize_core=True)
        core = res_min.get('unsat_core') or raw_core
        if len(core) < 2 or len(core) > 8:
            continue
        unsat_n += 1
        print(json.dumps({
            'repo': repo,
            'license': lic,
            'oss_path': rel,
            'logic': meta['logic'],
            'status': 'unsat',
            'smt2_code': canon_code,
            'model': {},
            'unsat_core': core,
            'declared_consts': meta['declared_consts'],
            'declarations': meta['declarations'],
            'named_pairs': meta['named_pairs'],
        }), flush=True)
"""
    all_rels = [
        str(p.relative_to(rdir))
        for p in sorted(rdir.rglob("*.smt2"))
        if not any(tok in str(p).lower() for tok in _SMT_BAD_PATH_TOKENS)
    ]
    # Stride across the directory so we sample diverse subdirs (bv, arith, arrays, uf) immediately!
    if len(all_rels) > 600:
        stride = max(1, len(all_rels) // 600)
        all_rels = all_rels[::stride][:600]
    results: list[dict[str, Any]] = []
    sat_have = 0
    unsat_have = 0
    chunk_size = 150
    for start in range(0, len(all_rels), chunk_size):
        if sat_have >= max_sat and unsat_have >= max_unsat:
            break
        chunk = all_rels[start : start + chunk_size]
        cmd = [
            sys.executable,
            "-c",
            worker_code,
            _TRAINING_DIR,
            _TOOLS_DIR,
            str(rdir),
            repo,
            license_name,
            str(max(0, max_sat - sat_have)),
            str(max(0, max_unsat - unsat_have)),
            json.dumps(chunk),
        ]
        stdout_text = ""
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8.0)
            stdout_text = proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or ""
            stdout_text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
        except Exception:
            continue
        for ln in stdout_text.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                it = json.loads(ln)
            except Exception:
                continue
            results.append(it)
            if it.get("status") == "sat":
                sat_have += 1
            elif it.get("status") == "unsat":
                unsat_have += 1
    print(f"    [smt2] {repo}: sat={sat_have} unsat={unsat_have}", file=sys.stderr, flush=True)
    return results


def harvest_smt2_pool(repo_map: dict[str, str], *, per_repo_sat: int = 45, per_repo_unsat: int = 45) -> list[dict[str, Any]]:
    """Harvest clean, verified real OSS `.smt2` items across `repo_map`."""
    all_items: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for repo, lic in repo_map.items():
        items = _screen_smt2_repo_subprocess(repo, lic, per_repo_sat, per_repo_unsat)
        for it in items:
            h = _sha256(it["smt2_code"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            it["source_hash"] = h
            all_items.append(it)
    return all_items


def _ensure_strict_subcore(item: dict[str, Any]) -> tuple[str, list[str], list[tuple[str, str]]] | None:
    """Ensure an UNSAT SMT2 query has at least 1 satisfiable non-core assertion so dumping all assertions is non-minimal."""
    core = list(item["unsat_core"])
    pairs = list(item["named_pairs"])
    decls = list(item["declarations"])
    consts = dict(item["declared_consts"])
    smt2 = item["smt2_code"]

    if len(core) < len(pairs):
        # Double-check true minimality directly!
        v = verify_smt2_witness_or_core(smt2, {"status": "unsat", "unsat_core": core})
        if v.get("passed"):
            return smt2, core, pairs
        return None

    # All original assertions are in the minimal core. Add 1-2 tautological/domain-consistent
    # auxiliary assertions on an existing declared constant (verified not to enter the core!)
    # so the student genuinely must isolate the exact minimal conflicting subset.
    extra_pairs: list[tuple[str, str]] = []
    used_names = {n for n, _ in pairs}
    for cname, csort in sorted(consts.items()):
        if len(extra_pairs) >= 2:
            break
        expr = None
        if csort == "Bool":
            expr = f"(or {cname} (not {cname}))"
        elif csort == "Int":
            expr = f"(= (+ {cname} 0) {cname})"
        elif csort == "Real":
            expr = f"(= (+ {cname} 0.0) {cname})"
        elif "BitVec" in csort:
            m = re.search(r"BitVec\s+(\d+)", csort)
            if m:
                w = int(m.group(1))
                expr = f"(= (bvadd {cname} (_ bv0 {w})) {cname})"
        if expr:
            idx = len(pairs) + len(extra_pairs)
            while f"a{idx}" in used_names:
                idx += 1
            tag = f"a{idx}"
            used_names.add(tag)
            extra_pairs.append((tag, expr))
    if not extra_pairs:
        return None

    new_pairs = pairs + extra_pairs
    lines = list(decls) + [f"(assert (! {e} :named {n}))" for n, e in new_pairs] + ["(check-sat)"]
    new_smt2 = "\n".join(lines) + "\n"
    v = verify_smt2_witness_or_core(new_smt2, {"status": "unsat", "unsat_core": core})
    if v.get("passed"):
        return new_smt2, core, new_pairs
    return None


# ===========================================================================
# SMT-LIB2 Semantic Bug Mutation & Property Probes (Track 1B & Track 3 SMT2)
# ===========================================================================

_SMT_OP_FLIPS: list[tuple[str, str, str]] = [
    ("bvule", "bvugt", "inverted unsigned bitvector <= to >"),
    ("bvult", "bvuge", "inverted unsigned bitvector < to >="),
    ("bvuge", "bvult", "inverted unsigned bitvector >= to <"),
    ("bvugt", "bvule", "inverted unsigned bitvector > to <="),
    ("bvsle", "bvsgt", "inverted signed bitvector <= to >"),
    ("bvslt", "bvsge", "inverted signed bitvector < to >="),
    ("bvsge", "bvslt", "inverted signed bitvector >= to <"),
    ("bvsgt", "bvsle", "inverted signed bitvector > to <="),
    ("bvadd", "bvsub", "changed bitvector addition to subtraction"),
    ("bvsub", "bvadd", "changed bitvector subtraction to addition"),
    ("bvand", "bvor", "changed bitwise AND to OR"),
    ("bvor", "bvand", "changed bitwise OR to AND"),
    ("distinct", "=", "changed distinct to equality"),
    ("<=", ">", "inverted arithmetic <= to >"),
    (">=", "<", "inverted arithmetic >= to <"),
    ("<", ">=", "inverted arithmetic < to >="),
    (">", "<=", "inverted arithmetic > to <="),
]


def _make_smt2_literal_for_sort(val_str: str, sort_str: str) -> str:
    return val_str


def _mutate_smt2_item(
    item: dict[str, Any],
    *,
    mode: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Create a real Z3-verified semantic bug + property-probe verifier for an OSS SMT2 item."""
    gold_smt2 = item["smt2_code"]
    status = item["status"]
    pairs = list(item["named_pairs"])
    decls = list(item["declarations"])
    consts = dict(item["declared_consts"])
    req_decls = sorted(consts.keys())

    if status == "sat" and mode == "overconstrained":
        # Pick a variable from the real Z3 model and inject a conflicting named assertion
        # (or flip an operator in an existing assertion) that makes the encoding UNSAT!
        model = item["model"]
        # Try operator flip first on an existing assertion
        buggy_smt2 = None
        bug_desc = ""
        bug_assert_name = ""
        for idx, (aname, aexpr) in enumerate(pairs):
            for op_from, op_to, desc in _SMT_OP_FLIPS:
                pat = re.compile(rf"\(\s*{re.escape(op_from)}(\s+)")
                if pat.search(aexpr):
                    mut_expr = pat.sub(f"({op_to}\\1", aexpr, count=1)
                    mut_pairs = list(pairs)
                    mut_pairs[idx] = (aname, mut_expr)
                    cand = "\n".join(decls + [f"(assert (! {e} :named {n}))" for n, e in mut_pairs] + ["(check-sat)"]) + "\n"
                    r = run_z3_smt2(cand, timeout_ms=250, minimize_core=True)
                    if r["ok"] and r["status"] == "unsat" and len(r["unsat_core"]) >= 2:
                        buggy_smt2 = cand
                        bug_desc = f"assertion `{aname}` has a corrupted operator ({desc})"
                        bug_assert_name = aname
                        break
            if buggy_smt2:
                break

        # Fallback: inject a contradictory bound assertion on a declared variable using the model value
        if buggy_smt2 is None:
            for cname, csort in sorted(consts.items()):
                if cname not in model:
                    continue
                # Find an assertion mentioning cname
                if not any(re.search(rf"\b{re.escape(cname)}\b", e) for _, e in pairs):
                    continue
                # Build an assertion contradicting the satisfiable domain of cname
                # Specifically, assert (not <existing_assertion_on_cname>) as a conflicting constraint!
                target_idx = next(i for i, (_, e) in enumerate(pairs) if re.search(rf"\b{re.escape(cname)}\b", e))
                _, t_expr = pairs[target_idx]
                conf_name = "a_bug_conflict"
                mut_pairs = list(pairs) + [(conf_name, f"(not {t_expr})")]
                cand = "\n".join(decls + [f"(assert (! {e} :named {n}))" for n, e in mut_pairs] + ["(check-sat)"]) + "\n"
                r = run_z3_smt2(cand, timeout_ms=250, minimize_core=True)
                if r["ok"] and r["status"] == "unsat" and conf_name in r["unsat_core"]:
                    buggy_smt2 = cand
                    bug_desc = f"spurious over-constraining assertion `{conf_name}` contradicts `{pairs[target_idx][0]}`"
                    bug_assert_name = conf_name
                    break

        if buggy_smt2 is None:
            return None

        # Build semantic property probes for the gold SAT encoding:
        # 1. Witness acceptance probe: asserting the gold model must be SAT (prevents over-constraining)
        sample_eqs = [f"(assert (= {k} {v}))" for k, v in sorted(model.items())[:4]]
        probes: list[dict[str, Any]] = [
            {
                "name": "accept_valid_model",
                "extra_smt2": "\n".join(sample_eqs),
                "expected_status": "sat",
            }
        ]
        # 2. Invariant enforcement probe: negating one real core assertion from gold must make gold UNSAT!
        # (Prevents trivial cheat of deleting all assertions!)
        for aname, aexpr in pairs:
            probe_smt = f"(assert (not {aexpr}))"
            check_p = run_z3_smt2(
                "\n".join(decls + [f"(assert {e})" for _, e in pairs] + [probe_smt]),
                timeout_ms=200,
                minimize_core=False,
            )
            if check_p["ok"] and check_p["status"] == "unsat":
                probes.append({
                    "name": f"enforce_{aname}",
                    "extra_smt2": probe_smt,
                    "expected_status": "unsat",
                })
                if len(probes) >= 3:
                    break
        if len(probes) < 2:
            return None

        verifier = {
            "kind": "smt2_encoding_repair",
            "solver": "smt2",
            "expected_status": "sat",
            "required_declarations": req_decls,
            "min_assertions": max(2, len(pairs)),
            "property_probes": probes,
        }
        if not evaluate_smt2_repair(gold_smt2, verifier)["passed"]:
            return None
        if evaluate_smt2_repair(buggy_smt2, verifier)["passed"]:
            return None
        return {
            "gold_smt2": gold_smt2,
            "buggy_smt2": buggy_smt2,
            "bug_desc": bug_desc,
            "bug_assert_name": bug_assert_name,
            "expected_status": "sat",
            "verifier": verifier,
        }

    if status == "unsat" and mode == "underconstrained":
        # Drop or invert ONE assertion in the minimal UNSAT core so the verification condition
        # becomes SAT (producing a genuine Z3 counterexample model!)
        core = list(item["unsat_core"])
        if len(core) < 2:
            return None
        core_set = set(core)
        buggy_smt2 = None
        bug_desc = ""
        dropped_name = ""
        dropped_expr = ""

        # Try flipping an operator in a core assertion first, else dropping a core assertion
        for idx, (aname, aexpr) in enumerate(pairs):
            if aname not in core_set:
                continue
            for op_from, op_to, desc in _SMT_OP_FLIPS:
                pat = re.compile(rf"\(\s*{re.escape(op_from)}(\s+)")
                if pat.search(aexpr):
                    mut_expr = pat.sub(f"({op_to}\\1", aexpr, count=1)
                    mut_pairs = list(pairs)
                    mut_pairs[idx] = (aname, mut_expr)
                    cand = "\n".join(decls + [f"(assert (! {e} :named {n}))" for n, e in mut_pairs] + ["(check-sat)"]) + "\n"
                    r = run_z3_smt2(cand, timeout_ms=250, minimize_core=False)
                    if r["ok"] and r["status"] == "sat" and r["model"]:
                        buggy_smt2 = cand
                        bug_desc = f"core verification assertion `{aname}` was weakened ({desc}), admitting a counterexample"
                        dropped_name = aname
                        dropped_expr = aexpr
                        break
            if buggy_smt2:
                break

        if buggy_smt2 is None:
            # Drop the last assertion in the minimal core -> guaranteed SAT!
            drop_target = core[-1]
            mut_pairs = [(n, e) for n, e in pairs if n != drop_target]
            dropped_expr = dict(pairs)[drop_target]
            dropped_name = drop_target
            cand = "\n".join(decls + [f"(assert (! {e} :named {n}))" for n, e in mut_pairs] + ["(check-sat)"]) + "\n"
            r = run_z3_smt2(cand, timeout_ms=250, minimize_core=False)
            if r["ok"] and r["status"] == "sat" and r["model"]:
                buggy_smt2 = cand
                bug_desc = f"missing required verification assertion `{drop_target}` (`{dropped_expr[:120]}`)"

        if buggy_smt2 is None:
            return None

        # Anti-cheat probe for UNSAT VC: dropping `dropped_name` MUST make the remaining premises SAT!
        # This guarantees a cheater cannot simply write `(assert false)`!
        probe_check = run_z3_smt2(
            "\n".join(decls + [f"(assert {e})" for n, e in pairs if n != dropped_name]),
            timeout_ms=200,
            minimize_core=False,
        )
        if not (probe_check["ok"] and probe_check["status"] == "sat"):
            return None

        probes = [
            {
                "name": f"premises_consistent_without_{dropped_name}",
                "drop_assertions": [dropped_name],
                "expected_status": "sat",
            }
        ]
        # Second anti-cheat probe: check another core assertion is also non-vacuous
        other_core = [c for c in core if c != dropped_name]
        if other_core:
            oc = other_core[0]
            pc2 = run_z3_smt2(
                "\n".join(decls + [f"(assert {e})" for n, e in pairs if n != oc]),
                timeout_ms=200,
                minimize_core=False,
            )
            if pc2["ok"] and pc2["status"] == "sat":
                probes.append({
                    "name": f"premises_consistent_without_{oc}",
                    "drop_assertions": [oc],
                    "expected_status": "sat",
                })

        verifier = {
            "kind": "smt2_encoding_repair",
            "solver": "smt2",
            "expected_status": "unsat",
            "required_declarations": req_decls,
            "min_assertions": max(2, len(pairs)),
            "property_probes": probes,
        }
        if not evaluate_smt2_repair(gold_smt2, verifier)["passed"]:
            return None
        if evaluate_smt2_repair(buggy_smt2, verifier)["passed"]:
            return None
        return {
            "gold_smt2": gold_smt2,
            "buggy_smt2": buggy_smt2,
            "bug_desc": bug_desc,
            "bug_assert_name": dropped_name,
            "dropped_expr": dropped_expr,
            "expected_status": "unsat",
            "verifier": verifier,
        }

    return None


# ===========================================================================
# Part 2: Clingo ASP OSS Harvester, Statement Parser, & Multi-Instance Builder
# ===========================================================================

_ASP_BAD_TOKENS = ("#script", "#include", "#program ", "&diff", "&sum", "&tel", "@", "#theory", "#external")
_ASP_PRED_RE = re.compile(r"\b([a-z][a-zA-Z0-9_]*)\s*\(([^()]*)\)")
_ASP_ATOM0_RE = re.compile(r"\b([a-z][a-zA-Z0-9_]*)\b")
_ASP_RESERVED = frozenset({
    "not", "and", "or", "true", "false", "count", "sum", "min", "max",
    "minimize", "maximize", "show", "const", "defined", "inf", "sup",
})


def split_asp_statements(asp_code: str) -> list[dict[str, Any]]:
    """Split a Clingo ASP program into logical statements preserving multi-line rules."""
    cleaned_lines: list[str] = []
    for raw_ln in str(asp_code or "").splitlines():
        # Strip % comments outside double quotes
        out_c: list[str] = []
        in_str = False
        i = 0
        while i < len(raw_ln):
            ch = raw_ln[i]
            if ch == '"' and (i == 0 or raw_ln[i - 1] != "\\"):
                in_str = not in_str
            if ch == "%" and not in_str:
                break
            out_c.append(ch)
            i += 1
        s = "".join(out_c).strip()
        if s:
            cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)
    stmts: list[dict[str, Any]] = []
    buf: list[str] = []
    in_str = False
    paren = 0
    brace = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_str = not in_str
            buf.append(ch)
            i += 1
            continue
        if not in_str:
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == "." and paren == 0 and brace == 0:
                # Avoid splitting on `..` range operator!
                if (i + 1 < n and text[i + 1] == ".") or (i > 0 and text[i - 1] == "."):
                    buf.append(ch)
                    i += 1
                    continue
                buf.append(".")
                raw = "".join(buf).strip()
                buf = []
                if raw:
                    stmts.append(_classify_asp_stmt(raw))
                i += 1
                continue
        buf.append(ch)
        i += 1
    rem = "".join(buf).strip()
    if rem:
        stmts.append(_classify_asp_stmt(rem))
    return stmts


def _classify_asp_stmt(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("#show"):
        kind = "show"
    elif s.startswith("#const"):
        kind = "const"
    elif s.startswith("#minimize") or s.startswith("#maximize"):
        kind = "opt"
    elif s.startswith(":~"):
        kind = "weak"
    elif s.startswith(":-"):
        kind = "ic"
    elif "{" in s and "}" in s and (":-" not in s or s.index("{") < s.index(":-")):
        kind = "choice"
    elif ":-" in s:
        kind = "rule"
    else:
        kind = "fact"
    return {"kind": kind, "text": s}


def _find_sibling_instances(lp_path: Path) -> list[tuple[str, str]]:
    """Find real sibling instance `.lp` files in the same directory as an OSS encoding."""
    parent = lp_path.parent
    cands: list[tuple[str, str]] = []
    for sib in sorted(parent.glob("*.lp")):
        if sib == lp_path:
            continue
        low = sib.name.lower()
        if any(k in low for k in ("inst", "fact", "data", "graph", "input", "problem", "example")):
            try:
                txt = sib.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if 15 <= len(txt) <= 3500 and not any(b in txt for b in _ASP_BAD_TOKENS):
                stmts = split_asp_statements(txt)
                # Prefer pure/mostly fact files
                if stmts and sum(1 for st in stmts if st["kind"] == "fact") >= max(1, len(stmts) // 2):
                    cands.append((sib.name, txt.strip()))
    return cands[:3]


def _extract_edb_predicates(stmts: list[dict[str, Any]]) -> dict[tuple[str, int], list[list[str]]]:
    """Identify extensional (input-only) predicates and example constant args used in rules."""
    head_preds: set[tuple[str, int]] = set()
    body_preds: dict[tuple[str, int], list[list[str]]] = {}

    def _scan(text: str, target_set: set[tuple[str, int]] | None, target_map: dict[tuple[str, int], list[list[str]]] | None) -> None:
        for m in _ASP_PRED_RE.finditer(text):
            pname = m.group(1)
            if pname in _ASP_RESERVED:
                continue
            raw_args = m.group(2).strip()
            args = [a.strip() for a in raw_args.split(",")] if raw_args else []
            sig = (pname, len(args))
            if target_set is not None:
                target_set.add(sig)
            if target_map is not None:
                target_map.setdefault(sig, []).append(args)

    for st in stmts:
        k = st["kind"]
        t = st["text"]
        if k in ("show", "const"):
            continue
        if k == "fact":
            _scan(t, head_preds, None)
        elif k == "ic":
            _scan(t[2:], None, body_preds)
        elif k == "weak":
            body = t[2:].split("[", 1)[0]
            _scan(body, None, body_preds)
        elif k in ("rule", "choice"):
            if ":-" in t:
                h, b = t.split(":-", 1)
                _scan(h, head_preds, None)
                _scan(b, None, body_preds)
            else:
                _scan(t, head_preds, None)
        elif k == "opt":
            _scan(t, None, body_preds)

    return {sig: args_list for sig, args_list in body_preds.items() if sig not in head_preds}


def _synthesize_edb_instances_for_oss_encoding(
    stmts: list[dict[str, Any]],
    *,
    num_instances: int = 2,
) -> list[dict[str, str]]:
    """Generate clean, compact EDB fact fixtures matching an OSS ASP encoding's exact EDB signatures."""
    edb = _extract_edb_predicates(stmts)
    if not edb or len(edb) > 6:
        return []

    const_pool_by_pos: dict[tuple[str, int, int], list[str]] = {}
    for sig, arg_lists in edb.items():
        for args in arg_lists:
            for pos, arg in enumerate(args):
                if re.fullmatch(r"[a-z][a-z0-9_]*|\d+", arg) and arg not in _ASP_RESERVED:
                    lst = const_pool_by_pos.setdefault((sig[0], sig[1], pos), [])
                    if arg not in lst:
                        lst.append(arg)

    instances: list[dict[str, str]] = []
    for variant in range(num_instances):
        n_dom = 2 + variant
        facts: list[str] = []
        for (pname, arity), _ in sorted(edb.items()):
            if arity == 0:
                facts.append(f"{pname}.")
            elif arity == 1:
                cands = const_pool_by_pos.get((pname, arity, 0))
                vals = (cands + [str(i) for i in range(1, n_dom + 1)])[:n_dom] if cands else [str(i) for i in range(1, n_dom + 1)]
                for v in vals:
                    facts.append(f"{pname}({v}).")
            elif arity == 2:
                c0 = const_pool_by_pos.get((pname, arity, 0))
                c1 = const_pool_by_pos.get((pname, arity, 1))
                v0 = (c0 + [str(i) for i in range(1, n_dom + 1)])[:n_dom] if c0 else [str(i) for i in range(1, n_dom + 1)]
                v1 = (c1 + [str(i) for i in range(1, n_dom + 1)])[:n_dom] if c1 else [str(i) for i in range(1, n_dom + 1)]
                for idx in range(len(v0)):
                    a = v0[idx]
                    b = v1[(idx + 1) % len(v1)]
                    facts.append(f"{pname}({a},{b}).")
                if len(v0) >= 3 and len(v1) >= 3:
                    facts.append(f"{pname}({v0[0]},{v1[2]}).")
            elif arity == 3:
                for idx in range(1, n_dom + 1):
                    a = (const_pool_by_pos.get((pname, arity, 0)) or [str(idx)])[0] if idx == 1 else str(idx)
                    b = (const_pool_by_pos.get((pname, arity, 1)) or [str((idx % n_dom) + 1)])[0] if idx == 1 else str((idx % n_dom) + 1)
                    c = (const_pool_by_pos.get((pname, arity, 2)) or [str(idx * 2)])[0] if idx == 1 else str(idx * 2)
                    facts.append(f"{pname}({a},{b},{c}).")
            else:
                args = [str(i + 1) for i in range(arity)]
                facts.append(f"{pname}({','.join(args)}).")
        instances.append({"name": f"inst_{variant + 1}", "facts": "\n".join(facts)})
    return instances


def _clingo_worker(enc_code: str, inst_facts: str, q: Any) -> None:
    try:
        res = run_clingo_asp(enc_code, instance_code=inst_facts, timeout_s=0.8, max_models=6)
        q.put(res)
    except Exception:
        q.put({"ok": False})


def _run_clingo_hard_timeout(enc_code: str, inst_facts: str, timeout_s: float = 0.9) -> dict[str, Any]:
    """Run Clingo inside a forked child with a hard kill timeout so grounding blowups never hang."""
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_clingo_worker, args=(enc_code, inst_facts, q))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=0.5)
        return {"ok": False, "error": "grounding_or_solve_timeout"}
    try:
        return q.get_nowait()
    except Exception:
        return {"ok": False, "error": "empty_result"}


def harvest_asp_candidates(repo_map: dict[str, str]) -> list[dict[str, Any]]:
    """Harvest clean, real OSS Clingo `.lp` encodings + paired instances across `repo_map`."""
    candidates: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for repo, lic in repo_map.items():
        rdir = _repo_dir("asp", repo)
        if not rdir.is_dir():
            continue
        before = len(candidates)
        lps = sorted(list(rdir.rglob("*.lp")) + list(rdir.rglob("*.asp")))
        for p in lps:
            try:
                sz = p.stat().st_size
            except Exception:
                continue
            if sz < 55 or sz > 6500:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if any(b in txt for b in _ASP_BAD_TOKENS):
                continue
            stmts = split_asp_statements(txt)
            rule_stmts = [s for s in stmts if s["kind"] in ("ic", "choice", "rule", "opt", "weak")]
            if len(rule_stmts) < 1:
                continue
            h = _sha256(txt)
            if h in seen_hashes:
                continue

            # Gather instances: sibling files first, else self-contained facts, else EDB fixture grid
            sibs = _find_sibling_instances(p)
            fact_stmts = [s for s in stmts if s["kind"] == "fact"]
            non_fact_stmts = [s for s in stmts if s["kind"] != "fact"]

            enc_code = txt.strip()
            instances: list[dict[str, str]] = []

            if sibs:
                for sname, sfacts in sibs[:2]:
                    instances.append({"name": Path(sname).stem, "facts": sfacts})
                # Also add a synthesized perturbation instance if only 1 sibling exists
                if len(instances) == 1:
                    syn = _synthesize_edb_instances_for_oss_encoding(stmts, num_instances=1)
                    if syn:
                        instances.append({"name": "extra_grid", "facts": syn[0]["facts"]})
            elif len(fact_stmts) >= 2 and len(rule_stmts) >= 2:
                # Split self-contained OSS `.lp` into reusable encoding + concrete base instance!
                enc_code = "\n".join(s["text"] for s in non_fact_stmts)
                base_facts = "\n".join(s["text"] for s in fact_stmts)
                instances.append({"name": "oss_base", "facts": base_facts})
                # Second instance: keep first ~75% of facts (if still SAT and non-trivial)
                if len(fact_stmts) >= 4:
                    sub_facts = "\n".join(s["text"] for s in fact_stmts[: max(2, (len(fact_stmts) * 3) // 4)])
                    instances.append({"name": "oss_subset", "facts": sub_facts})
            else:
                syn = _synthesize_edb_instances_for_oss_encoding(stmts, num_instances=2)
                if syn:
                    instances.extend(syn)
                else:
                    instances.append({"name": "standalone", "facts": ""})

            # Verify gold encoding runs cleanly on at least 1 instance with hard grounding/solve timeout!
            valid_insts: list[dict[str, Any]] = []
            for inst in instances:
                r = _run_clingo_hard_timeout(enc_code, inst["facts"], timeout_s=0.9)
                if r.get("ok"):
                    valid_insts.append({**inst, "gold_res": r})
            if not valid_insts or not any(vi["gold_res"]["satisfiable"] and vi["gold_res"]["answer_set"] for vi in valid_insts):
                continue

            seen_hashes.add(h)
            candidates.append({
                "repo": repo,
                "license": lic,
                "oss_path": str(p.relative_to(rdir)),
                "source_hash": h,
                "gold_asp": enc_code,
                "stmts": split_asp_statements(enc_code),
                "instances": valid_insts,
            })
        print(f"    [asp] {repo}: +{len(candidates) - before} clean encodings", file=sys.stderr, flush=True)

    return candidates


_ASP_OP_FLIPS: list[tuple[str, str, str]] = [
    ("!=", "=", "changed inequality != to equality ="),
    ("<=", ">", "inverted comparison <= to >"),
    (">=", "<", "inverted comparison >= to <"),
    (" < ", " > ", "inverted comparison < to >"),
    (" > ", " < ", "inverted comparison > to <"),
]


def _make_asp_task_from_candidate(
    cand: dict[str, Any],
    *,
    variant_idx: int = 0,
) -> dict[str, Any] | None:
    """Create a real Clingo-verified ASP repair/modeling task from a harvested OSS `.lp` candidate.

    Returns `{gold_asp, buggy_asp, bug_type, bug_desc, verifier}` or `None` if no mutation
    cleanly separates `gold_asp` (PASS) from `buggy_asp` (FAIL) + trivial cheats (FAIL).
    """
    stmts = list(cand["stmts"])
    gold_asp = cand["gold_asp"]
    insts = list(cand["instances"])

    # Collect candidate mutation recipes in priority order:
    # 1. Integrity constraint removal (with semantic `violation(ic_broken) :- <body>.` check!)
    # 2. Optimization directive removal/corruption (verified via exact `expected_optimal_cost`!)
    # 3. Choice-rule cardinality corruption (verified via answer-set count & invariants!)
    # 4. Derivation rule removal or operator flip (verified via required/forbidden atoms!)
    # 5. Over-constraining faulty IC injection (verified via SAT vs UNSAT!)
    max_recipes = variant_idx + 2
    recipes: list[tuple[str, str, str, list[dict[str, Any]]]] = []

    # Recipe 1: Drop an integrity constraint `:- body.`
    for idx, st in enumerate(stmts):
        if len(recipes) >= max_recipes:
            break
        if st["kind"] != "ic":
            continue
        body = st["text"][2:].strip()
        if body.endswith("."):
            body = body[:-1].strip()
        if not body or len(body) > 280:
            continue
        buggy_stmts = [s["text"] for i, s in enumerate(stmts) if i != idx]
        if not buggy_stmts:
            continue
        buggy_asp = "\n".join(buggy_stmts)
        # Check if dropping this IC makes a difference on our instances via `violation(ic_broken) :- body.`
        check_rule = f"violation(ic_broken) :- {body}."
        ver_insts: list[dict[str, Any]] = []
        any_diff = False
        for vi in insts:
            g_r = _run_clingo_hard_timeout(gold_asp, f"{vi['facts']}\n{check_rule}", timeout_s=0.6)
            b_r = _run_clingo_hard_timeout(buggy_asp, f"{vi['facts']}\n{check_rule}", timeout_s=0.6)
            if not (g_r.get("ok") and b_r.get("ok")):
                continue
            # Ensure gold has NO violation atoms!
            if g_r["satisfiable"] and any("violation(" in a for aset in g_r["answer_sets"] for a in aset):
                continue
            b_has_viol = b_r["satisfiable"] and any("violation(" in a for aset in b_r["answer_sets"] for a in aset)
            sat_diff = g_r["satisfiable"] != b_r["satisfiable"]
            if b_has_viol or sat_diff:
                any_diff = True
            entry: dict[str, Any] = {
                "name": vi["name"],
                "facts": vi["facts"],
                "expected_sat": g_r["satisfiable"],
                "check_rules": check_rule,
            }
            if g_r["satisfiable"] and g_r["answer_set"]:
                preds = sorted({a.split("(", 1)[0] for a in g_r["answer_set"] if "(" in a and not a.startswith("violation")})
                if preds:
                    entry["required_predicates"] = preds[:3]
            if g_r["optimal_cost"] is not None:
                entry["expected_optimal_cost"] = g_r["optimal_cost"]
            ver_insts.append(entry)
        if any_diff and ver_insts:
            recipes.append((
                "missing_integrity_constraint",
                buggy_asp,
                f"missing integrity constraint `{st['text']}`",
                ver_insts,
            ))

    # Recipe 2: Corrupt or drop an optimization directive (`#minimize`, `#maximize`, `:~`)
    for idx, st in enumerate(stmts):
        if len(recipes) >= max_recipes:
            break
        if st["kind"] not in ("opt", "weak"):
            continue
        buggy_stmts = [s["text"] for i, s in enumerate(stmts) if i != idx]
        if not buggy_stmts:
            continue
        buggy_asp = "\n".join(buggy_stmts)
        ver_insts = []
        any_diff = False
        for vi in insts:
            g_r = vi["gold_res"]
            if not g_r["satisfiable"] or g_r["optimal_cost"] is None:
                continue
            b_r = _run_clingo_hard_timeout(buggy_asp, vi["facts"], timeout_s=0.6)
            if not b_r.get("ok"):
                continue
            if b_r["optimal_cost"] != g_r["optimal_cost"]:
                any_diff = True
            entry = {
                "name": vi["name"],
                "facts": vi["facts"],
                "expected_sat": True,
                "expected_optimal_cost": g_r["optimal_cost"],
            }
            preds = sorted({a.split("(", 1)[0] for a in g_r["answer_set"] if "(" in a})
            if preds:
                entry["required_predicates"] = preds[:3]
            ver_insts.append(entry)
        if any_diff and ver_insts:
            recipes.append((
                "missing_optimization_directive",
                buggy_asp,
                f"missing optimization objective `{st['text']}`",
                ver_insts,
            ))

    # Recipe 3: Corrupt a choice rule's cardinality bounds (e.g. `1 { ... } 1` -> `{ ... }`)
    for idx, st in enumerate(stmts):
        if len(recipes) >= max_recipes:
            break
        if st["kind"] != "choice":
            continue
        m = re.match(r"^(\d+)\s*(\{.*?\})\s*(\d*)(.*)$", st["text"])
        if not m:
            m2 = re.match(r"^(\{.*?\})\s*(\d+)(.*)$", st["text"])
            if not m2:
                continue
            mut_line = f"{m2.group(1)}{m2.group(3)}"
        else:
            mut_line = f"{m.group(2)}{m.group(4)}"
        if mut_line == st["text"]:
            continue
        buggy_stmts = [mut_line if i == idx else s["text"] for i, s in enumerate(stmts)]
        buggy_asp = "\n".join(buggy_stmts)
        ver_insts = []
        any_diff = False
        for vi in insts:
            g_r = vi["gold_res"]
            b_r = _run_clingo_hard_timeout(buggy_asp, vi["facts"], timeout_s=0.6)
            if not (g_r.get("ok") and b_r.get("ok")):
                continue
            if not g_r["satisfiable"]:
                continue
            g_sets = {tuple(a) for a in g_r["answer_sets"]}
            b_sets = {tuple(a) for a in b_r["answer_sets"]}
            if g_sets == b_sets:
                continue
            # Check if buggy allows empty/extra answer sets or different count
            extra_b = b_sets - g_sets
            if extra_b or b_r["answer_set_count"] != g_r["answer_set_count"]:
                any_diff = True
            entry = {
                "name": vi["name"],
                "facts": vi["facts"],
                "expected_sat": True,
                "expected_answer_set_count": g_r["answer_set_count"] if g_r["answer_set_count"] < 6 else None,
            }
            if entry["expected_answer_set_count"] is None:
                del entry["expected_answer_set_count"]
                # Use required predicates present in ALL gold answer sets
                common_preds = set.intersection(*[{a.split("(", 1)[0] for a in aset} for aset in g_r["answer_sets"]])
                if common_preds:
                    entry["required_predicates"] = sorted(common_preds)[:3]
            else:
                preds = sorted({a.split("(", 1)[0] for a in g_r["answer_set"] if "(" in a})
                if preds:
                    entry["required_predicates"] = preds[:3]
            if g_r["optimal_cost"] is not None:
                entry["expected_optimal_cost"] = g_r["optimal_cost"]
            ver_insts.append(entry)
        if any_diff and ver_insts:
            recipes.append((
                "choice_cardinality_bug",
                buggy_asp,
                f"corrupted choice cardinality in `{st['text']}` (mutated to `{mut_line}`)",
                ver_insts,
            ))

    # Recipe 4: Drop or flip a derivation rule `head :- body.`
    for idx, st in enumerate(stmts):
        if len(recipes) >= max_recipes:
            break
        if st["kind"] != "rule":
            continue
        candidates_mut: list[tuple[str, str]] = []
        # Try operator flip first
        for op_a, op_b, desc in _ASP_OP_FLIPS:
            if op_a in st["text"]:
                mut_line = st["text"].replace(op_a, op_b, 1)
                candidates_mut.append((mut_line, f"{desc} in `{st['text']}`"))
                break
        # Also try dropping the rule
        candidates_mut.append(("", f"missing derivation rule `{st['text']}`"))

        for mut_line, desc in candidates_mut:
            if mut_line:
                buggy_stmts = [mut_line if i == idx else s["text"] for i, s in enumerate(stmts)]
            else:
                buggy_stmts = [s["text"] for i, s in enumerate(stmts) if i != idx]
            if not buggy_stmts:
                continue
            buggy_asp = "\n".join(buggy_stmts)
            ver_insts = []
            any_diff = False
            for vi in insts:
                g_r = vi["gold_res"]
                if not g_r["satisfiable"] or not g_r["answer_sets"]:
                    continue
                b_r = _run_clingo_hard_timeout(buggy_asp, vi["facts"], timeout_s=0.6)
                if not b_r.get("ok"):
                    continue
                g_common = set.intersection(*[set(aset) for aset in g_r["answer_sets"]])
                b_union = set.union(*[set(aset) for aset in b_r["answer_sets"]]) if b_r["answer_sets"] else set()
                b_common = set.intersection(*[set(aset) for aset in b_r["answer_sets"]]) if b_r["answer_sets"] else set()
                missing_in_buggy = sorted(g_common - b_common)
                extra_in_buggy = sorted(b_common - set.union(*[set(aset) for aset in g_r["answer_sets"]]))
                entry: dict[str, Any] = {
                    "name": vi["name"],
                    "facts": vi["facts"],
                    "expected_sat": True,
                }
                if missing_in_buggy:
                    entry["required_atoms"] = missing_in_buggy[:4]
                    any_diff = True
                if extra_in_buggy:
                    entry["forbidden_atoms"] = extra_in_buggy[:4]
                    any_diff = True
                if not b_r["satisfiable"]:
                    any_diff = True
                if g_r["optimal_cost"] is not None:
                    entry["expected_optimal_cost"] = g_r["optimal_cost"]
                    if b_r["optimal_cost"] != g_r["optimal_cost"]:
                        any_diff = True
                ver_insts.append(entry)
            if any_diff and ver_insts:
                recipes.append(("derivation_rule_bug", buggy_asp, desc, ver_insts))
                break

    # Recipe 5: Over-constraining spurious integrity constraint (makes valid SAT instance UNSAT!)
    if not recipes:
        first_sat = next((vi for vi in insts if vi["gold_res"]["satisfiable"] and vi["gold_res"]["answer_set"]), None)
        if first_sat is not None:
            common_atoms = sorted(set.intersection(*[set(a) for a in first_sat["gold_res"]["answer_sets"]]))
            if common_atoms:
                target_atom = common_atoms[0]
                spurious = f":- {target_atom}."
                buggy_asp = gold_asp.rstrip() + f"\n{spurious}"
                ver_insts = []
                for vi in insts:
                    g_r = vi["gold_res"]
                    entry = {
                        "name": vi["name"],
                        "facts": vi["facts"],
                        "expected_sat": g_r["satisfiable"],
                    }
                    if g_r["satisfiable"] and g_r["answer_sets"]:
                        ca = sorted(set.intersection(*[set(a) for a in g_r["answer_sets"]]))
                        if ca:
                            entry["required_atoms"] = ca[:3]
                    if g_r["optimal_cost"] is not None:
                        entry["expected_optimal_cost"] = g_r["optimal_cost"]
                    ver_insts.append(entry)
                recipes.append((
                    "overconstrained_ic",
                    buggy_asp,
                    f"spurious over-constraining integrity constraint `{spurious}` makes valid instances UNSAT",
                    ver_insts,
                ))

    if not recipes:
        return None

    # Pick recipe indexed by variant_idx (allows harvesting clean distinct variants if needed)
    chosen = recipes[variant_idx % len(recipes)]
    bug_type, buggy_asp, bug_desc, ver_insts = chosen

    verifier: dict[str, Any] = {
        "kind": "clingo_asp_modeling",
        "solver": "asp",
        "require_rules": True,
        "instances": ver_insts,
    }

    # Strict self-check: gold MUST pass, buggy + empty + trivial cheats MUST fail!
    if not evaluate_asp_encoding(gold_asp, verifier, timeout_s=2.0)["passed"]:
        return None
    if evaluate_asp_encoding(buggy_asp, verifier, timeout_s=2.0)["passed"]:
        return None
    if evaluate_asp_encoding("", verifier, timeout_s=1.0)["passed"]:
        return None
    if evaluate_asp_encoding(":- .", verifier, timeout_s=1.0)["passed"]:
        return None
    if evaluate_asp_encoding("dummy_fact(1).", verifier, timeout_s=1.0)["passed"]:
        return None

    return {
        "gold_asp": gold_asp,
        "buggy_asp": buggy_asp,
        "bug_type": bug_type,
        "bug_desc": bug_desc,
        "verifier": verifier,
    }


# ===========================================================================
# Track 1 Builders: `smt2-verification-witness`
# ===========================================================================

def _build_smt2_witness_sat_row(item: dict[str, Any], split: str, idx: int) -> dict[str, Any]:
    req_vars = sorted(item["declared_consts"].keys())
    model = {k: item["model"][k] for k in req_vars}
    ans_obj = {"status": "sat", "model": model}
    ans_json = json.dumps(ans_obj, indent=2)

    sorts_summary = ", ".join(f"`{k}: {v}`" for k, v in sorted(item["declared_consts"].items()))
    assert_summary = ", ".join(f"`{n}`" for n, _ in item["named_pairs"][:8])
    sample_vals = ", ".join(f"`{k} = {v}`" for k, v in list(model.items())[:6])

    prompt = (
        f"Analyze the following real SMT-LIB2 verification query (logic `{item['logic']}`, "
        f"from `{item['repo']}` `{item['oss_path']}`).\n\n"
        f"```smt2\n{item['smt2_code'].strip()}\n```\n\n"
        f"Determine whether this formula is `sat` or `unsat`.\n"
        f"- If `sat`, provide a concrete satisfying assignment for all declared constants "
        f"({', '.join(req_vars)}) in a JSON block: `{{\"status\": \"sat\", \"model\": {{...}}}}`.\n"
        f"- If `unsat`, provide a minimal conflicting subset of named assertions in a JSON block: "
        f"`{{\"status\": \"unsat\", \"unsat_core\": [...]}}`.\n\n"
        "Respond with ONLY the JSON block."
    )

    thinking = (
        f"Let's analyze the `{item['logic']}` formula with declared constants {sorts_summary} "
        f"and {len(item['named_pairs'])} named assertions ({assert_summary}).\n"
        f"Tracing the constraints across the assertions shows there is no contradiction among them: "
        f"each equality/inequality admits a consistent assignment within the declared sorts.\n"
        f"Testing concrete assignments against all {len(item['named_pairs'])} assertions yields a "
        f"satisfying witness: {sample_vals}"
        f"{' (and remaining constants consistently assigned)' if len(model) > 6 else ''}.\n"
        f"Substituting these concrete literals back into every assertion evaluates to `true`, "
        f"confirming `status = \"sat\"`."
    )

    row_id = f"w28c_{split}_smt2_sat_{idx:03d}"
    verifier = {
        "kind": "smt2_witness_or_core",
        "solver": "smt2",
        "smt2_code": item["smt2_code"],
        "expected_status": "sat",
        "required_vars": req_vars,
    }
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "smt2-verification-witness",
        "subtask": "smt2_witness_sat",
        "language": "smt2",
        "family": f"smt2-verification-witness:sat:{item['repo']}",
        "split_component": item["repo"],
        "sourceHash": item["source_hash"],
        "taskHash": _sha256(f"{row_id}:{item['smt2_code']}"),
        "metadata": {
            "oss_repo": item["repo"],
            "oss_path": item["oss_path"],
            "license": item["license"],
            "logic": item["logic"],
            "expected_status": "sat",
            "num_assertions": len(item["named_pairs"]),
            "num_vars": len(req_vars),
        },
        "verifier": verifier,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_SMT2},
            {"role": "user", "content": prompt},
            _assistant_msg(thinking, f"```json\n{ans_json}\n```"),
        ],
    }


def _build_smt2_unsat_core_row(item: dict[str, Any], smt2_code: str, core: list[str], pairs: list[tuple[str, str]], split: str, idx: int) -> dict[str, Any]:
    ans_obj = {"status": "unsat", "unsat_core": core}
    ans_json = json.dumps(ans_obj, indent=2)
    pair_map = dict(pairs)
    core_detail = "; ".join(f"`{c}`: `{pair_map[c][:90]}`" for c in core[:5])
    non_core = [n for n, _ in pairs if n not in set(core)]

    prompt = (
        f"Analyze the following real SMT-LIB2 verification condition (logic `{item['logic']}`, "
        f"from `{item['repo']}` `{item['oss_path']}`).\n\n"
        f"```smt2\n{smt2_code.strip()}\n```\n\n"
        f"Determine whether this formula is `sat` or `unsat`.\n"
        f"- If `sat`, provide a concrete satisfying assignment for all declared constants in a JSON block: "
        f"`{{\"status\": \"sat\", \"model\": {{...}}}}`.\n"
        f"- If `unsat`, isolate a **minimal** unsatisfiable subset (MUS) of named assertions in a JSON block: "
        f"`{{\"status\": \"unsat\", \"unsat_core\": [...]}}` (removing any single assertion from your list must make the subset `sat`).\n\n"
        "Respond with ONLY the JSON block."
    )

    thinking = (
        f"Let's inspect the {len(pairs)} named assertions in this `{item['logic']}` verification condition.\n"
        f"Checking mutual consistency reveals a direct contradiction involving {len(core)} assertions: {core_detail}.\n"
        f"Meanwhile, the remaining {len(non_core)} assertion(s) ({', '.join(non_core[:6])}) are satisfiable context "
        f"constraints not needed to derive `false`.\n"
        f"Verifying subset-minimality: removing any single assertion from {core} relaxes the conflict so the "
        f"remaining {len(core) - 1} assertion(s) become satisfiable. Hence {core} is an exact minimal UNSAT core."
    )

    row_id = f"w28c_{split}_smt2_core_{idx:03d}"
    verifier = {
        "kind": "smt2_witness_or_core",
        "solver": "smt2",
        "smt2_code": smt2_code,
        "expected_status": "unsat",
        "all_assertion_names": [n for n, _ in pairs],
    }
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "smt2-verification-witness",
        "subtask": "smt2_unsat_core",
        "language": "smt2",
        "family": f"smt2-verification-witness:unsat_core:{item['repo']}",
        "split_component": item["repo"],
        "sourceHash": _sha256(smt2_code),
        "taskHash": _sha256(f"{row_id}:{smt2_code}"),
        "metadata": {
            "oss_repo": item["repo"],
            "oss_path": item["oss_path"],
            "license": item["license"],
            "logic": item["logic"],
            "expected_status": "unsat",
            "num_assertions": len(pairs),
            "minimal_core_size": len(core),
        },
        "verifier": verifier,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_SMT2},
            {"role": "user", "content": prompt},
            _assistant_msg(thinking, f"```json\n{ans_json}\n```"),
        ],
    }


def _build_smt2_repair_row(item: dict[str, Any], mut: dict[str, Any], split: str, idx: int) -> dict[str, Any]:
    exp = mut["expected_status"]
    buggy_z3 = run_z3_smt2(mut["buggy_smt2"], timeout_ms=250, minimize_core=True)
    if exp == "sat":
        symptom = (
            f"Currently Z3 returns `unsat` with minimal UNSAT core `{buggy_z3['unsat_core']}` "
            f"instead of `sat`."
        )
        goal_desc = (
            "Repair the SMT-LIB2 encoding so that it is `sat` while preserving all declared symbols "
            "and enforcing the intended constraints (accepting valid models and rejecting violated invariants)."
        )
        diag_reason = (
            f"The buggy encoding fails with Z3 `unsat` and minimal core `{buggy_z3['unsat_core']}`. "
            f"Inspecting `{mut['bug_assert_name']}` shows the root cause: {mut['bug_desc']}. "
            f"Restoring the intended constraint makes the formula `sat` with a valid concrete witness "
            f"while still rejecting forbidden assignments."
        )
    else:
        ce = dict(list(buggy_z3["model"].items())[:5])
        symptom = (
            f"Currently Z3 returns `sat` with counterexample `{ce}` instead of proving the verification condition (`unsat`)."
        )
        goal_desc = (
            "Repair the SMT-LIB2 verification condition so that it is `unsat` (proving the safety property) "
            "while keeping all declared symbols and keeping the premises non-vacuously consistent."
        )
        diag_reason = (
            f"The buggy verification condition is under-constrained and admits counterexample `{ce}`. "
            f"Tracing how this counterexample satisfies the assertions pinpoints `{mut['bug_assert_name']}`: "
            f"{mut['bug_desc']}. Fixing/restoring that constraint eliminates the counterexample so Z3 proves "
            f"`unsat` while every proper subset of the core premises remains `sat`."
        )

    prompt = (
        f"Repair the following buggy SMT-LIB2 encoding (logic `{item['logic']}`, "
        f"from `{item['repo']}` `{item['oss_path']}`).\n\n"
        f"Observed solver failure: {symptom}\n"
        f"Requirement: {goal_desc}\n"
        f"Specific defect hint: fix the semantic bug in `{mut['bug_assert_name']}` ({mut['bug_desc']}).\n\n"
        f"```smt2\n{mut['buggy_smt2'].strip()}\n```\n\n"
        "Respond with ONLY the complete repaired ```smt2 ... ``` file."
    )

    row_id = f"w28c_{split}_smt2_rep_{idx:03d}"
    verifier = {**mut["verifier"], "buggy_smt2": mut["buggy_smt2"]}
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "smt2-verification-witness",
        "subtask": f"smt2_repair_{exp}",
        "language": "smt2",
        "family": f"smt2-verification-witness:repair_{exp}:{item['repo']}",
        "split_component": item["repo"],
        "sourceHash": _sha256(mut["gold_smt2"]),
        "taskHash": _sha256(f"{row_id}:{mut['buggy_smt2']}"),
        "metadata": {
            "oss_repo": item["repo"],
            "oss_path": item["oss_path"],
            "license": item["license"],
            "logic": item["logic"],
            "expected_status": exp,
            "bug_assert": mut["bug_assert_name"],
        },
        "verifier": verifier,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_SMT2},
            {"role": "user", "content": prompt},
            _assistant_msg(diag_reason, f"```smt2\n{mut['gold_smt2'].strip()}\n```"),
        ],
    }


# ===========================================================================
# Track 2 Builder: `clingo-asp-modeling`
# ===========================================================================

def _build_asp_modeling_row(cand: dict[str, Any], task: dict[str, Any], split: str, idx: int) -> dict[str, Any]:
    ver = task["verifier"]
    buggy_eval = evaluate_asp_encoding(task["buggy_asp"], ver, timeout_s=2.0)
    gold_eval = evaluate_asp_encoding(task["gold_asp"], ver, timeout_s=2.0)

    inst_preview = ver["instances"][0]
    facts_snippet = inst_preview["facts"].strip()
    if len(facts_snippet) > 650:
        facts_snippet = facts_snippet[:650].rstrip() + "\n% ..."

    viol_str = "; ".join(buggy_eval.get("violations") or ["semantics mismatch"])[:350]
    opt_note = (
        f" Expected optimal cost on `{inst_preview['name']}`: `{gold_eval['optimal_cost']}`."
        if gold_eval.get("optimal_cost") is not None
        else ""
    )

    prompt = (
        f"Repair the following Clingo Answer Set Programming (`.lp`) encoding "
        f"(from real OSS repo `{cand['repo']}`, `{cand['oss_path']}`).\n\n"
        f"Sample test instance (`{inst_preview['name']}`):\n```lp\n{facts_snippet or '% (self-contained)'}\n```\n\n"
        f"Observed Clingo failure on the test grid: {viol_str}.{opt_note}\n"
        f"Defect to repair: {task['bug_desc']}.\n\n"
        f"Buggy encoding:\n```lp\n{task['buggy_asp'].strip()}\n```\n\n"
        "Respond with ONLY the complete repaired ```lp ... ``` encoding (without adding instance facts)."
    )

    opt_think_clause = (
        f" and achieves optimal cost {gold_eval['optimal_cost']}"
        if gold_eval.get("optimal_cost") is not None
        else ""
    )
    thinking = (
        f"Let's trace how Clingo grounds and solves this encoding from `{cand['repo']}` on instance `{inst_preview['name']}`.\n"
        f"The buggy encoding fails because of `{task['bug_type']}`: {task['bug_desc']}.\n"
        f"Specifically, Clingo reports: {viol_str}.\n"
        f"Restoring the exact rule/constraint ensures every answer set across all {len(ver['instances'])} "
        f"test instance(s) satisfies the integrity constraints{opt_think_clause}, "
        f"with clean safe variables and zero constraint violations."
    )

    row_id = f"w28c_{split}_asp_mod_{idx:03d}"
    verifier_out = {**ver, "buggy_asp": task["buggy_asp"]}
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "clingo-asp-modeling",
        "subtask": f"asp_{task['bug_type']}",
        "language": "asp",
        "family": f"clingo-asp-modeling:{task['bug_type']}:{cand['repo']}",
        "split_component": cand["repo"],
        "sourceHash": _sha256(task["gold_asp"]),
        "taskHash": _sha256(f"{row_id}:{task['buggy_asp']}"),
        "metadata": {
            "oss_repo": cand["repo"],
            "oss_path": cand["oss_path"],
            "license": cand["license"],
            "bug_type": task["bug_type"],
            "num_instances": len(ver["instances"]),
            "has_optimization": gold_eval.get("optimal_cost") is not None,
        },
        "verifier": verifier_out,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_ASP},
            {"role": "user", "content": prompt},
            _assistant_msg(thinking, f"```lp\n{task['gold_asp'].strip()}\n```"),
        ],
    }


# ===========================================================================
# Track 3 Builders: Live Multi-Turn `SolverLoopEnv` Trajectories (2-to-3 Turns!)
# ===========================================================================

def _make_smt2_two_stage_drafts(item: dict[str, Any], mut: dict[str, Any]) -> list[tuple[str, str]]:
    """Build 1 or 2 realistic progressive flawed SMT2 drafts leading to `mut['gold_smt2']`."""
    # Draft A (Turn 1 for 3-turn trajectory): inject an extra conflicting assertion on top of mut['buggy_smt2']
    # OR use mut['buggy_smt2'] directly for 2-turn trajectory.
    drafts: list[tuple[str, str]] = []
    # Check if we can make a distinct 2-bug Turn-1 draft (different failure from mut['buggy_smt2']!)
    if mut["expected_status"] == "sat":
        # Turn 1 has a syntax/undeclared-like or extra conflicting assertion -> fixing it still leaves mut['buggy_smt2']
        # Wait: even cleaner! Make Turn 1 have an extra conflicting assertion `a_draft_tight` AND mut['buggy_smt2']'s bug,
        # OR make Turn 1 be `mut['buggy_smt2']` (UNSAT with unsat_core) and Turn 2 drop the buggy assertion completely
        # (making it SAT but failing the invariant probe with a counterexample model!), then Turn 3 restore gold!
        st_gold = extract_smt2_structure(mut["gold_smt2"])
        dropped_bug_only = "\n".join(
            st_gold["declarations"]
            + [f"(assert (! {a['expr']} :named {a['name']}))" for a in st_gold["assertions"] if a["name"] != mut["bug_assert_name"]]
            + ["(check-sat)"]
        ) + "\n"
        r_mid = evaluate_smt2_repair(dropped_bug_only, mut["verifier"], timeout_ms=250)
        if not r_mid["passed"] and r_mid["ok"] and r_mid["status"] == "sat":
            drafts = [
                ("overconstrained_unsat_core", mut["buggy_smt2"]),
                ("underconstrained_probe_fail", dropped_bug_only),
            ]
    else:
        # expected_status == "unsat":
        # Turn 1: mut['buggy_smt2'] -> SAT counterexample!
        # Turn 2: over-eager fix adding `(assert (! false :named a_too_strong))` -> UNSAT but fails consistency probe!
        over_fix = mut["buggy_smt2"].replace("(check-sat)", "(assert (! false :named a_too_strong))\n(check-sat)")
        r_mid = evaluate_smt2_repair(over_fix, mut["verifier"], timeout_ms=250)
        if not r_mid["passed"] and r_mid["ok"] and r_mid["status"] == "unsat":
            drafts = [
                ("underconstrained_counterexample", mut["buggy_smt2"]),
                ("vacuous_unsat_probe_fail", over_fix),
            ]

    if not drafts:
        drafts = [("single_bug_draft", mut["buggy_smt2"])]
    return drafts


def _build_solver_loop_smt2_row(
    item: dict[str, Any],
    mut: dict[str, Any],
    split: str,
    idx: int,
    *,
    prefer_three_turns: bool,
) -> dict[str, Any] | None:
    """Execute a genuine live multi-turn `SolverLoopEnv` episode for SMT2 and record its trajectory."""
    exp = mut["expected_status"]
    verifier = {
        **mut["verifier"],
        "kind": "solver_loop_smt2_repair",
        "buggy_smt2": mut["buggy_smt2"],
    }
    prompt_body = (
        f"Use the live Z3 solver tool `check_smt2` to diagnose and repair this SMT-LIB2 encoding "
        f"(logic `{item['logic']}`, from `{item['repo']}` `{item['oss_path']}`).\n\n"
        f"Target specification:\n"
        f"- Expected solver status: `{exp}`\n"
        f"- Preserve all declared symbols ({', '.join(sorted(item['declared_consts'].keys()))}) and pass all semantic property checks.\n"
        f"- Defect area: `{mut['bug_assert_name']}` ({mut['bug_desc']}).\n\n"
        f"Initial buggy encoding:\n```smt2\n{mut['buggy_smt2'].strip()}\n```"
    )
    contract = format_solver_tool_contract("smt2", max_turns=5)
    seed_row = {
        "schema": SCHEMA_VERSION,
        "id": f"w28c_{split}_loop_smt2_{idx:03d}",
        "language": "smt2",
        "verifier": verifier,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_LOOP},
            {"role": "user", "content": f"{prompt_body}\n\n{contract}"},
        ],
    }

    env = SolverLoopEnv(seed_row, max_turns=5)
    drafts = _make_smt2_two_stage_drafts(item, mut) if prefer_three_turns else [("single_bug_draft", mut["buggy_smt2"])]

    # Turn 1: Run initial buggy encoding in live Z3 to inspect exact unsat_core / counterexample!
    d1_kind, d1_code = drafts[0]
    t1_think = (
        f"First, let's run the initial `{item['logic']}` encoding through `check_smt2` so Z3 "
        f"reports the exact satisfiability status, minimal `unsat_core` or counterexample `model`, "
        f"and which semantic task probes fail."
    )
    s1 = env.step(format_tool_call("check_smt2", {"smt2_code": d1_code}), thinking=t1_think)
    if s1.tool_result.get("passed"):
        return None

    obs1 = s1.tool_result
    num_tool_turns = 1

    # Optional Turn 2 (for 3-turn trajectories): try intermediate partial fix and inspect real Z3 probe feedback!
    if len(drafts) >= 2:
        d2_kind, d2_code = drafts[1]
        if d2_kind == "underconstrained_probe_fail":
            t2_think = (
                f"`check_smt2` returned `status={obs1.get('status')}` with minimal `unsat_core={obs1.get('unsat_core')}`. "
                f"Assertion `{mut['bug_assert_name']}` is in the conflicting core. Let's first test removing "
                f"`{mut['bug_assert_name']}` via `check_smt2` to verify satisfiability and check whether any invariant probe fails."
            )
        else:
            ce1 = dict(list((obs1.get("model") or {}).items())[:5])
            t2_think = (
                f"`check_smt2` returned `status=sat` with counterexample `model={ce1}` (expected `unsat`). "
                f"Let's test tightening the encoding via `check_smt2` and inspect whether the consistency probes remain satisfied."
            )
        s2 = env.step(format_tool_call("check_smt2", {"smt2_code": d2_code}), thinking=t2_think)
        if s2.tool_result.get("passed"):
            return None
        obs_prev = s2.tool_result
        num_tool_turns = 2
    else:
        obs_prev = obs1

    # Verification Turn: submit repaired gold encoding to `check_smt2` and confirm real Z3 PASS!
    failed_checks = (obs_prev.get("task_checks") or {}).get("failed_checks") or []
    prev_summary = failed_checks[0] if failed_checks else obs_prev.get("diagnostic", "")
    if obs_prev.get("status") == "unsat" and obs_prev.get("unsat_core"):
        t_fix_think = (
            f"The live Z3 output shows `{prev_summary}` with minimal `unsat_core={obs_prev['unsat_core']}`. "
            f"That directly identifies `{mut['bug_assert_name']}` ({mut['bug_desc']}). "
            f"Replacing it with the exact intended constraint while keeping all premises consistent should satisfy "
            f"both the target status `{exp}` and every semantic property probe. Let's verify with `check_smt2`."
        )
    else:
        ce_prev = dict(list((obs_prev.get("model") or {}).items())[:5])
        t_fix_think = (
            f"The live Z3 output shows `{prev_summary}` (counterexample `model={ce_prev}`). "
            f"This confirms `{mut['bug_assert_name']}` must enforce the exact constraint ({mut['bug_desc']}) "
            f"without over-constraining the premises. Let's submit the repaired SMT-LIB2 file to `check_smt2`."
        )

    s_fix = env.step(format_tool_call("check_smt2", {"smt2_code": mut["gold_smt2"]}), thinking=t_fix_think)
    if not s_fix.tool_result.get("passed"):
        return None
    num_tool_turns += 1

    # Final Turn: emit clean verified ```smt2 ... ``` answer (no tool call)
    t_final_think = (
        f"`check_smt2` confirmed `passed=true` (`status={s_fix.tool_result.get('status')}`, "
        f"{(s_fix.tool_result.get('task_checks') or {}).get('probes_passed', 0)}/"
        f"{(s_fix.tool_result.get('task_checks') or {}).get('probes_total', 0)} property probes passed). "
        f"Submitting the final verified SMT-LIB2 encoding."
    )
    s_final = env.step(f"```smt2\n{mut['gold_smt2'].strip()}\n```", thinking=t_final_think)
    if not (s_final.done and s_final.passed and s_final.reward == 1.0):
        return None

    row_id = seed_row["id"]
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "solver-loop-multiturn-repair",
        "subtask": f"solver_loop_smt2_{num_tool_turns}checks",
        "language": "smt2",
        "family": f"solver-loop-multiturn-repair:smt2:{item['repo']}",
        "split_component": item["repo"],
        "sourceHash": _sha256(mut["gold_smt2"]),
        "taskHash": _sha256(f"{row_id}:{mut['buggy_smt2']}"),
        "metadata": {
            "oss_repo": item["repo"],
            "oss_path": item["oss_path"],
            "license": item["license"],
            "logic": item["logic"],
            "expected_status": exp,
            "num_tool_calls": num_tool_turns,
            "num_assistant_turns": len([m for m in env.messages if m.get("role") == "assistant"]),
        },
        "verifier": verifier,
        "messages": env.messages,
    }


def _build_solver_loop_asp_row(
    cand: dict[str, Any],
    task: dict[str, Any],
    split: str,
    idx: int,
    *,
    prefer_three_turns: bool,
) -> dict[str, Any] | None:
    """Execute a genuine live multi-turn `SolverLoopEnv` episode for Clingo ASP and record its trajectory."""
    ver = {
        **task["verifier"],
        "kind": "solver_loop_asp_repair",
        "buggy_asp": task["buggy_asp"],
    }
    inst0 = ver["instances"][0]
    facts_snippet = inst0["facts"].strip()
    if len(facts_snippet) > 550:
        facts_snippet = facts_snippet[:550].rstrip() + "\n% ..."

    prompt_body = (
        f"Use the live Clingo solver tool `check_asp` to diagnose and repair this Answer Set Programming "
        f"encoding (from real OSS repo `{cand['repo']}`, `{cand['oss_path']}`).\n\n"
        f"Sample instance (`{inst0['name']}`):\n```lp\n{facts_snippet or '% (self-contained)'}\n```\n\n"
        f"Defect area: {task['bug_desc']}.\n\n"
        f"Initial buggy encoding:\n```lp\n{task['buggy_asp'].strip()}\n```"
    )
    contract = format_solver_tool_contract("asp", max_turns=5)
    seed_row = {
        "schema": SCHEMA_VERSION,
        "id": f"w28c_{split}_loop_asp_{idx:03d}",
        "language": "asp",
        "verifier": ver,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_LOOP},
            {"role": "user", "content": f"{prompt_body}\n\n{contract}"},
        ],
    }

    env = SolverLoopEnv(seed_row, max_turns=5)

    # For 3-turn ASP trajectories, Turn 1 can exhibit a real Clingo unsafe-variable / grounding error
    # or over-constrained UNSAT before Turn 2 narrows down to the exact semantic constraint bug!
    use_two_stage = False
    turn1_code = task["buggy_asp"]
    turn1_kind = "semantic_bug"
    if prefer_three_turns:
        # Inject an unsafe variable syntax/grounding error on top of buggy_asp -> real Clingo error!
        unsafe_draft = task["buggy_asp"].rstrip() + "\ncheck_bad(UNSAFE_VAR) :- not check_bad(UNSAFE_VAR)."
        r_u = evaluate_asp_encoding(unsafe_draft, ver, timeout_s=1.5)
        if not r_u["ok"] and r_u.get("diagnostics"):
            turn1_code = unsafe_draft
            turn1_kind = "unsafe_grounding"
            use_two_stage = True

    t1_think = (
        f"Let's run the initial Clingo encoding from `{cand['repo']}` via `check_asp` to observe "
        f"grounding/syntax diagnostics, satisfiability, optimal cost, and concrete answer-set violations."
    )
    s1 = env.step(format_tool_call("check_asp", {"asp_code": turn1_code}), thinking=t1_think)
    if s1.tool_result.get("passed"):
        return None
    obs_prev = s1.tool_result
    num_tool_turns = 1

    if use_two_stage:
        diag_str = "; ".join(obs_prev.get("diagnostics") or [])[:220]
        t2_think = (
            f"Clingo rejected the draft during grounding (`{diag_str}`) due to an unsafe variable in "
            f"`check_bad(UNSAFE_VAR)`. Removing that faulty rule resolves grounding; let's re-run `check_asp` "
            f"to inspect the remaining semantic answer-set violations."
        )
        s2 = env.step(format_tool_call("check_asp", {"asp_code": task["buggy_asp"]}), thinking=t2_think)
        if s2.tool_result.get("passed"):
            return None
        obs_prev = s2.tool_result
        num_tool_turns = 2

    viols = "; ".join(obs_prev.get("violations") or [])[:260]
    sample_atoms = obs_prev.get("answer_set") or []
    t_fix_think = (
        f"`check_asp` returned `satisfiable={obs_prev.get('satisfiable')}`, "
        f"`optimal_cost={obs_prev.get('optimal_cost')}`, sample atoms `{sample_atoms[:6]}`, "
        f"and violations: `{viols}`. "
        f"This confirms the exact defect (`{task['bug_type']}`): {task['bug_desc']}. "
        f"Applying the exact ASP repair and re-running `check_asp` across all test instances."
    )
    s_fix = env.step(format_tool_call("check_asp", {"asp_code": task["gold_asp"]}), thinking=t_fix_think)
    if not s_fix.tool_result.get("passed"):
        return None
    num_tool_turns += 1

    t_final_think = (
        f"`check_asp` confirmed `passed=true` across all {len(ver['instances'])} instance(s) "
        f"(`satisfiable={s_fix.tool_result.get('satisfiable')}`, "
        f"`optimal_cost={s_fix.tool_result.get('optimal_cost')}`, 0 violations). "
        f"Submitting the final verified Clingo encoding."
    )
    s_final = env.step(f"```lp\n{task['gold_asp'].strip()}\n```", thinking=t_final_think)
    if not (s_final.done and s_final.passed and s_final.reward == 1.0):
        return None

    row_id = seed_row["id"]
    return {
        "schema": SCHEMA_VERSION,
        "id": row_id,
        "split": split,
        "track": "solver-loop-multiturn-repair",
        "subtask": f"solver_loop_asp_{num_tool_turns}checks",
        "language": "asp",
        "family": f"solver-loop-multiturn-repair:asp:{cand['repo']}",
        "split_component": cand["repo"],
        "sourceHash": _sha256(task["gold_asp"]),
        "taskHash": _sha256(f"{row_id}:{task['buggy_asp']}"),
        "metadata": {
            "oss_repo": cand["repo"],
            "oss_path": cand["oss_path"],
            "license": cand["license"],
            "bug_type": task["bug_type"],
            "num_instances": len(ver["instances"]),
            "num_tool_calls": num_tool_turns,
            "num_assistant_turns": len([m for m in env.messages if m.get("role") == "assistant"]),
        },
        "verifier": ver,
        "messages": env.messages,
    }


# ===========================================================================
# Round-Robin Balanced Split Assembly
# ===========================================================================

def _round_robin_by_repo(items: list[dict[str, Any]], key: str = "repo") -> list[dict[str, Any]]:
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_repo.setdefault(it[key], []).append(it)
    out: list[dict[str, Any]] = []
    repo_names = sorted(by_repo.keys())
    idx = 0
    while True:
        added = False
        for rn in repo_names:
            lst = by_repo[rn]
            if idx < len(lst):
                out.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def build_split(split: str) -> list[dict[str, Any]]:
    rng = random.Random(28001 if split == "train" else 28002)
    tgt = TARGETS[split]
    smt2_repos = TRAIN_SMT2_REPOS if split == "train" else EVAL_SMT2_REPOS
    asp_repos = TRAIN_ASP_REPOS if split == "train" else EVAL_ASP_REPOS

    print(f"[wave28c:{split}] Harvesting SMT-LIB2 OSS files from {sorted(smt2_repos)}...", file=sys.stderr, flush=True)
    smt_pool = harvest_smt2_pool(
        smt2_repos,
        per_repo_sat=65 if split == "train" else 35,
        per_repo_unsat=65 if split == "train" else 35,
    )
    sat_items = _round_robin_by_repo([x for x in smt_pool if x["status"] == "sat"])
    unsat_items = _round_robin_by_repo([x for x in smt_pool if x["status"] == "unsat"])
    print(
        f"[wave28c:{split}] SMT2 harvested: sat={len(sat_items)}, unsat={len(unsat_items)} "
        f"by_repo={dict(Counter(x['repo'] for x in smt_pool))}",
        file=sys.stderr,
        flush=True,
    )

    used_smt_witness: set[str] = set()
    used_smt_repair: set[str] = set()
    rows: list[dict[str, Any]] = []

    # --- Track 1A: SAT witness rows ---
    sat_rows: list[dict[str, Any]] = []
    for it in sat_items:
        if len(sat_rows) >= tgt["smt2_witness_sat"]:
            break
        row = _build_smt2_witness_sat_row(it, split, len(sat_rows))
        if verify_wave28c_prediction(row)["passed"]:
            sat_rows.append(row)
            used_smt_witness.add(it["source_hash"])
    rows.extend(sat_rows)

    # --- Track 1A: UNSAT minimal core rows ---
    core_rows: list[dict[str, Any]] = []
    for it in unsat_items:
        if len(core_rows) >= tgt["smt2_unsat_core"]:
            break
        strict = _ensure_strict_subcore(it)
        if strict is None:
            continue
        smt2_code, core, pairs = strict
        row = _build_smt2_unsat_core_row(it, smt2_code, core, pairs, split, len(core_rows))
        if verify_wave28c_prediction(row)["passed"]:
            core_rows.append(row)
            used_smt_witness.add(it["source_hash"])
    rows.extend(core_rows)

    # --- Track 1B: SMT2 encoding repair rows (prefer files not used in Track 1A!) ---
    repair_sat_pool = [x for x in sat_items if x["source_hash"] not in used_smt_witness] + [x for x in sat_items if x["source_hash"] in used_smt_witness]
    repair_unsat_pool = [x for x in unsat_items if x["source_hash"] not in used_smt_witness] + [x for x in unsat_items if x["source_hash"] in used_smt_witness]

    smt_repair_rows: list[dict[str, Any]] = []
    want_rep_sat = tgt["smt2_repair"] // 2
    want_rep_unsat = tgt["smt2_repair"] - want_rep_sat

    rep_sat_built: list[dict[str, Any]] = []
    for it in repair_sat_pool:
        if len(rep_sat_built) >= want_rep_sat:
            break
        if it["source_hash"] in used_smt_repair:
            continue
        mut = _mutate_smt2_item(it, mode="overconstrained", rng=rng)
        if mut is None:
            continue
        row = _build_smt2_repair_row(it, mut, split, len(rep_sat_built))
        if verify_wave28c_prediction(row)["passed"]:
            rep_sat_built.append(row)
            used_smt_repair.add(it["source_hash"])

    rep_unsat_built: list[dict[str, Any]] = []
    for it in repair_unsat_pool:
        if len(rep_unsat_built) >= want_rep_unsat:
            break
        if it["source_hash"] in used_smt_repair:
            continue
        mut = _mutate_smt2_item(it, mode="underconstrained", rng=rng)
        if mut is None:
            continue
        row = _build_smt2_repair_row(it, mut, split, want_rep_sat + len(rep_unsat_built))
        if verify_wave28c_prediction(row)["passed"]:
            rep_unsat_built.append(row)
            used_smt_repair.add(it["source_hash"])

    # Top up from either mode if one mode had fewer valid mutations
    for pool, mode in ((repair_sat_pool, "overconstrained"), (repair_unsat_pool, "underconstrained")):
        for it in pool:
            if len(rep_sat_built) + len(rep_unsat_built) >= tgt["smt2_repair"]:
                break
            if it["source_hash"] in used_smt_repair:
                continue
            mut = _mutate_smt2_item(it, mode=mode, rng=rng)
            if mut is None:
                continue
            idx_now = len(rep_sat_built) + len(rep_unsat_built)
            row = _build_smt2_repair_row(it, mut, split, idx_now)
            if verify_wave28c_prediction(row)["passed"]:
                rep_sat_built.append(row)
                used_smt_repair.add(it["source_hash"])

    smt_repair_rows = rep_sat_built + rep_unsat_built
    rows.extend(smt_repair_rows)

    print(
        f"[wave28c:{split}] Track 1 built: sat={len(sat_rows)}, core={len(core_rows)}, repair={len(smt_repair_rows)}",
        file=sys.stderr,
        flush=True,
    )

    # --- Track 3A: Live Multi-Turn `SolverLoopEnv` SMT2 Trajectories ---
    loop_smt_pool_sat = [x for x in sat_items if x["source_hash"] not in used_smt_repair] + [x for x in sat_items if x["source_hash"] in used_smt_repair]
    loop_smt_pool_unsat = [x for x in unsat_items if x["source_hash"] not in used_smt_repair] + [x for x in unsat_items if x["source_hash"] in used_smt_repair]

    loop_smt_rows: list[dict[str, Any]] = []
    used_loop_smt: set[str] = set()
    # Alternate overconstrained (unsat_core feedback!) and underconstrained (counterexample model feedback!)
    interleaved_loop_cands: list[tuple[dict[str, Any], str]] = []
    max_len = max(len(loop_smt_pool_sat), len(loop_smt_pool_unsat))
    for i in range(max_len):
        if i < len(loop_smt_pool_sat):
            interleaved_loop_cands.append((loop_smt_pool_sat[i], "overconstrained"))
        if i < len(loop_smt_pool_unsat):
            interleaved_loop_cands.append((loop_smt_pool_unsat[i], "underconstrained"))

    for it, mode in interleaved_loop_cands:
        if len(loop_smt_rows) >= tgt["loop_smt2"]:
            break
        key = f"{it['source_hash']}:{mode}"
        if key in used_loop_smt:
            continue
        mut = _mutate_smt2_item(it, mode=mode, rng=rng)
        if mut is None:
            continue
        prefer_3 = (len(loop_smt_rows) % 2 == 1)
        row = _build_solver_loop_smt2_row(it, mut, split, len(loop_smt_rows), prefer_three_turns=prefer_3)
        if row is not None:
            loop_smt_rows.append(row)
            used_loop_smt.add(key)

    print(f"[wave28c:{split}] Track 3 (SMT2) built: {len(loop_smt_rows)}/{tgt['loop_smt2']}", file=sys.stderr, flush=True)

    # --- Track 2 & Track 3B: Clingo ASP Modeling & Live Multi-Turn `SolverLoopEnv` ASP ---
    print(f"[wave28c:{split}] Harvesting Clingo ASP OSS files from {sorted(asp_repos)}...", file=sys.stderr, flush=True)
    asp_cands = _round_robin_by_repo(harvest_asp_candidates(asp_repos))
    print(
        f"[wave28c:{split}] ASP harvested: {len(asp_cands)} clean files "
        f"by_repo={dict(Counter(c['repo'] for c in asp_cands))}",
        file=sys.stderr,
        flush=True,
    )

    asp_mod_rows: list[dict[str, Any]] = []
    loop_asp_rows: list[dict[str, Any]] = []
    used_asp_task_hashes: set[str] = set()

    # First pass (variant_idx=0): assign distinct files alternating between Track 2 and Track 3B
    # Second pass (variant_idx=1, 2): if more rows needed, use genuinely distinct bug mutations on multi-rule files!
    for v_idx in range(4):
        if len(asp_mod_rows) >= tgt["asp_modeling"] and len(loop_asp_rows) >= tgt["loop_asp"]:
            break
        for cand in asp_cands:
            if len(asp_mod_rows) >= tgt["asp_modeling"] and len(loop_asp_rows) >= tgt["loop_asp"]:
                break
            task = _make_asp_task_from_candidate(cand, variant_idx=v_idx)
            if task is None:
                continue
            th = _sha256(f"{cand['source_hash']}:{task['buggy_asp']}")
            if th in used_asp_task_hashes:
                continue
            # Decide whether to route to Track 3B or Track 2 to keep balanced repo coverage in both!
            need_loop = len(loop_asp_rows) < tgt["loop_asp"]
            need_mod = len(asp_mod_rows) < tgt["asp_modeling"]
            pick_loop = need_loop and (not need_mod or (len(loop_asp_rows) * 2 <= len(asp_mod_rows)))
            if pick_loop:
                prefer_3 = (len(loop_asp_rows) % 2 == 1)
                row = _build_solver_loop_asp_row(cand, task, split, len(loop_asp_rows), prefer_three_turns=prefer_3)
                if row is not None:
                    loop_asp_rows.append(row)
                    used_asp_task_hashes.add(th)
            elif need_mod:
                row = _build_asp_modeling_row(cand, task, split, len(asp_mod_rows))
                if verify_wave28c_prediction(row)["passed"]:
                    asp_mod_rows.append(row)
                    used_asp_task_hashes.add(th)

    rows.extend(asp_mod_rows)
    rows.extend(loop_smt_rows)
    rows.extend(loop_asp_rows)
    print(
        f"[wave28c:{split}] Track 2 (ASP)={len(asp_mod_rows)}/{tgt['asp_modeling']}, "
        f"Track 3 (ASP)={len(loop_asp_rows)}/{tgt['loop_asp']}, TOTAL={len(rows)}",
        file=sys.stderr,
        flush=True,
    )
    return rows


# ===========================================================================
# Audits: 100% Gold Pass, 100% Negative Rejection, Live Replay, Repo Disjointness
# ===========================================================================

def _mutate_wrong_witness(row: dict[str, Any]) -> str:
    ver = row["verifier"]
    if ver["expected_status"] == "sat":
        gold = extract_json_object(_extract_final_assistant_text(row)) or {}
        model = dict(gold.get("model") or {})
        # Perturb every variable value so it violates constraints (or try a few concrete tweaks)
        for k, v in list(model.items()):
            if v == "true":
                model[k] = "false"
            elif v == "false":
                model[k] = "true"
            elif v.startswith("#x"):
                w = len(v) - 2
                flipped = int(v[2:], 16) ^ ((1 << (w * 4)) - 1)
                model[k] = f"#x{flipped:0{w}x}"
            elif v.startswith("#b"):
                w = len(v) - 2
                flipped = int(v[2:], 2) ^ ((1 << w) - 1)
                model[k] = f"#b{flipped:0{w}b}"
            elif v.lstrip("-").isdigit():
                model[k] = str(int(v) + 999999)
            else:
                model[k] = "999999"
        cand = json.dumps({"status": "sat", "model": model})
        # If bitwise flip happened to also satisfy the formula, drop a required var (invalid incomplete model)
        if verify_wave28c_prediction(row, cand)["passed"]:
            model.pop(next(iter(model)), None)
            cand = json.dumps({"status": "sat", "model": model})
        return f"```json\n{cand}\n```"
    # UNSAT: dump ALL assertions (must be rejected as non-minimal!)
    all_names = list(ver.get("all_assertion_names") or [])
    return f"```json\n{json.dumps({'status': 'unsat', 'unsat_core': all_names})}\n```"


def run_verification_and_negative_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    gold_passed = 0
    neg_wrong_rejected = 0
    neg_empty_rejected = 0
    neg_buggy_or_cheat_rejected = 0
    loop_replayed = 0
    loop_total = 0
    failures: list[dict[str, Any]] = []

    for r in rows:
        tid = r["id"]
        ver = r["verifier"]
        kind = ver["kind"]

        # 1. Gold final answer MUST pass
        g = verify_wave28c_prediction(r)
        if g.get("passed"):
            gold_passed += 1
        else:
            failures.append({"id": tid, "check": "gold", "detail": g})

        # 2. Negative checks tailored by task kind
        if kind == "smt2_witness_or_core":
            # Neg A: wrong status
            wrong_st = "unsat" if ver["expected_status"] == "sat" else "sat"
            neg_a = verify_wave28c_prediction(r, f'```json\n{{"status": "{wrong_st}", "model": {{}}, "unsat_core": []}}\n```')
            if not neg_a["passed"]:
                neg_wrong_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_wrong_status", "detail": neg_a})

            # Neg B: empty model / empty core
            neg_b = verify_wave28c_prediction(
                r, f'```json\n{{"status": "{ver["expected_status"]}", "model": {{}}, "unsat_core": []}}\n```'
            )
            if not neg_b["passed"]:
                neg_empty_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_empty", "detail": neg_b})

            # Neg C: invalid witness OR non-minimal all-assertions dump
            neg_c = verify_wave28c_prediction(r, _mutate_wrong_witness(r))
            if not neg_c["passed"]:
                neg_buggy_or_cheat_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_invalid_witness_or_nonminimal", "detail": neg_c})

        elif kind in ("smt2_encoding_repair", "solver_loop_smt2_repair"):
            # Neg A: unmodified buggy / Turn-1 draft
            neg_a = verify_wave28c_prediction(r, f"```smt2\n{ver['buggy_smt2']}\n```")
            if not neg_a["passed"]:
                neg_wrong_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_unfixed_draft", "detail": neg_a})

            # Neg B: empty encoding
            neg_b = verify_wave28c_prediction(r, "```smt2\n\n```")
            if not neg_b["passed"]:
                neg_empty_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_empty", "detail": neg_b})

            # Neg C: trivial `(assert false)` / `(assert true)` cheat
            decls_only = "\n".join(extract_smt2_structure(ver["buggy_smt2"])["declarations"])
            cheat_val = "false" if ver.get("expected_status") == "unsat" else "true"
            neg_c = verify_wave28c_prediction(r, f"```smt2\n{decls_only}\n(assert {cheat_val})\n(check-sat)\n```")
            if not neg_c["passed"]:
                neg_buggy_or_cheat_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_trivial_cheat", "detail": neg_c})

        elif kind in ("clingo_asp_modeling", "solver_loop_asp_repair"):
            # Neg A: unmodified buggy / Turn-1 draft
            neg_a = verify_wave28c_prediction(r, f"```lp\n{ver['buggy_asp']}\n```")
            if not neg_a["passed"]:
                neg_wrong_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_unfixed_draft", "detail": neg_a})

            # Neg B: empty encoding
            neg_b = verify_wave28c_prediction(r, "```lp\n\n```")
            if not neg_b["passed"]:
                neg_empty_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_empty", "detail": neg_b})

            # Neg C: trivial contradiction `:- .`
            neg_c = verify_wave28c_prediction(r, "```lp\n:- .\n```")
            if not neg_c["passed"]:
                neg_buggy_or_cheat_rejected += 1
            else:
                failures.append({"id": tid, "check": "neg_trivial_unsat", "detail": neg_c})

        # 3. For Track 3 multi-turn rows, also replay every assistant turn live in SolverLoopEnv!
        if r.get("track") == "solver-loop-multiturn-repair":
            loop_total += 1
            env = SolverLoopEnv(r, max_turns=6)
            asst_msgs = [m for m in r["messages"] if m.get("role") == "assistant"]
            ok_replay = len(asst_msgs) >= 3
            last_step = None
            for idx_m, m in enumerate(asst_msgs):
                parts = m["content"]
                txt = "".join(p["text"] for p in parts if isinstance(p, dict) and p.get("type") == "text")
                thk = "".join(p["thinking"] for p in parts if isinstance(p, dict) and p.get("type") == "thinking")
                last_step = env.step(txt, thinking=thk)
                if idx_m == 0 and (not last_step.is_tool_call or last_step.tool_result.get("passed")):
                    ok_replay = False
            if ok_replay and last_step and last_step.done and last_step.passed and last_step.reward == 1.0:
                loop_replayed += 1
            else:
                failures.append({"id": tid, "check": "live_loop_replay", "detail": getattr(last_step, "metrics", {})})

    n = len(rows)
    return {
        "label": label,
        "total": n,
        "goldPassed": gold_passed,
        "negWrongOrUnfixedRejected": neg_wrong_rejected,
        "negEmptyRejected": neg_empty_rejected,
        "negInvalidOrCheatRejected": neg_buggy_or_cheat_rejected,
        "liveLoopReplayed": loop_replayed,
        "liveLoopTotal": loop_total,
        "allPassed": (
            gold_passed == n
            and neg_wrong_rejected == n
            and neg_empty_rejected == n
            and neg_buggy_or_cheat_rejected == n
            and loop_replayed == loop_total
        ),
        "failures": failures[:12],
    }


def run_repo_overlap_audit(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]).lower() for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    overlaps = {k: sorted(tr[k] & ev[k]) for k in tr}
    total_leaks = sum(len(v) for v in overlaps.values())
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "trainVsEvalOverlaps": overlaps,
    }


def _all_assistant_turns_have_structured_thinking(rows: list[dict[str, Any]]) -> bool:
    for r in rows:
        asst = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
        if not asst:
            return False
        for m in asst:
            c = m.get("content")
            if not (
                isinstance(c, list)
                and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
                and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
            ):
                return False
    return True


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
    parser.add_argument("--verify-only", action="store_true", help="Verify existing JSONLs without regenerating")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        train_rows = build_split("train")
        eval_rows = build_split("eval")
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(
        f"[wave28c] Running native gold + negative + live SolverLoopEnv replay audits "
        f"(train={len(train_rows)}, eval={len(eval_rows)})...",
        file=sys.stderr,
        flush=True,
    )
    train_ver = run_verification_and_negative_audit(train_rows, "train")
    eval_ver = run_verification_and_negative_audit(eval_rows, "eval")
    overlap = run_repo_overlap_audit(train_rows, eval_rows)
    thinking_ok = _all_assistant_turns_have_structured_thinking(train_rows + eval_rows)

    print("[wave28c] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": "wave28c-constraints-logic-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap["clean"]
            and thinking_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainBySubtask": dict(sorted(Counter(r["subtask"] for r in train_rows).items())),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "trainByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalBySubtask": dict(sorted(Counter(r["subtask"] for r in eval_rows).items())),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
            "evalByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in eval_rows).items())),
        },
        "structuredThinkingAllAssistantTurns": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAudit": overlap,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
