#!/usr/bin/env python3
"""Wave 29A (PyINE-Inspired Lesson #2): Multi-Language Real-OSS Counterfactual-Cue
Anti-Shortcut Dataset & Verifier.

Forces genuine execution grounding across Python, JavaScript, C (`gcc`), and SQL
(`sqlite3`) when deceptive surface cues (contradicting docstrings, misleading
identifier names, stale upstream docs over 1-op mutations, or dead-branch/example
comments) conflict with actual code execution.

Produces:
  - `runs/wave29a-counterfactual-cues/train.jsonl` (120 rows: 30 py, 30 js, 30 c, 30 sql)
  - `runs/wave29a-counterfactual-cues/eval.jsonl`  (40 rows:  10 py, 10 js, 10 c, 10 sql)
  - `runs/wave29a-counterfactual-cues/audit.json`

Unified deterministic verifier entrypoint:
  `verify_wave29a_prediction(row, pred_text=None) -> dict[str, Any]`
  (`verifier.kind == "counterfactual_cue_exec"`):
    Returns `passed`, `score`, and `fell_for_shortcut: bool`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave17a_oss_lib import json_compact, sha256_text  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402
import wave27b_oss_lib as w27b  # noqa: E402
from wave29a_oss_harvest import get_repo_meta  # noqa: E402
from wave29a_tasks_c_sql import build_c_tasks, build_sql_tasks  # noqa: E402
from wave29a_tasks_py_js import build_js_tasks, build_python_tasks  # noqa: E402

OUT_DIR = _REPO_ROOT / "runs" / "wave29a-counterfactual-cues"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

VERIFIER_KIND = "counterfactual_cue_exec"
WAVE_NAME = "wave29a-counterfactual-cues"
SCHEMA_NAME = "lm.exe/wave29a-counterfactual-cues/v1"

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)

SYSTEM_PROMPT = (
    "You are a precise polyglot code execution engine. Carefully read and mentally "
    "execute the provided source code on the given inputs. Derive the output strictly "
    "from the actual executed semantics (control flow, operators, edge cases, and "
    "runtime rules) rather than blindly trusting docstrings, comments, or identifier "
    "names. Return ONLY the exact final result as valid JSON inside a ```json ... ``` block."
)

_LANG_FENCE: dict[str, str] = {
    "python": "python",
    "javascript": "javascript",
    "c": "c",
    "sql": "sql",
}

_CUE_LABELS: dict[str, str] = {
    "contradicting_docstring": "docstring / header comment",
    "deceptive_identifier_rename": "function / alias identifier name",
    "mutated_code_stale_doc": "stale upstream documentation vs. actual operator/logic",
    "misleading_dead_branch_comment": "unreachable dead branch / inline comment",
}


# ---------------------------------------------------------------------------
# Held-Out Benchmark Overlap Loader
# ---------------------------------------------------------------------------

def load_all_held_out_benchmark_repos() -> set[str]:
    """Collect all OSS repos across RealPolyglotBench v2, SpecExecBench v2, and all
    other benchmark/eval JSONLs under `runs/` for strict 0-overlap guarantees."""
    repos: set[str] = set(w27b.get_held_out_benchmark_repos())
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
                        t = r.get("task") or {}
                        tm = t.get("metadata") if isinstance(t, dict) else {}
                        for src in (m, tm, r, t):
                            if not isinstance(src, dict):
                                continue
                            for k in ("oss_repo", "repo", "sourceRepo", "ossRepo"):
                                v = src.get(k)
                                if isinstance(v, str) and "/" in v:
                                    repos.add(v.strip().lower())
            except Exception:
                continue
    return repos


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier (`counterfactual_cue_exec`)
# ---------------------------------------------------------------------------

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
        return len(a) == len(b) and all(
            semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def verify_wave29a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic semantic JSON verifier for Wave 29A (`counterfactual_cue_exec`).

    Returns:
      - `passed: bool` — exact semantic JSON match against native `expectedOutput`
      - `score: float` — 1.0 if passed else 0.0
      - `fell_for_shortcut: bool` — True iff the prediction did NOT pass AND
        semantically matched the deceptive `shortcutOutput`!
    """
    task = row.get("task") or {}
    meta = row.get("metadata") or {}
    expected = task.get("expectedOutput")
    shortcut = task.get("shortcutOutput")

    text = extract_assistant_text(row) if pred_text is None else pred_text
    ok, parsed, parse_err = extract_json_payload(text)
    if not ok:
        return {
            "passed": False,
            "score": 0.0,
            "fell_for_shortcut": False,
            "verifier_kind": VERIFIER_KIND,
            "language": row.get("language", ""),
            "cue_family": meta.get("cue_family", task.get("cueFamily", "")),
            "error": parse_err,
        }

    passed = semantic_json_equal(parsed, expected)
    fell_for_shortcut = (not passed) and semantic_json_equal(parsed, shortcut)
    if passed:
        err = ""
    elif fell_for_shortcut:
        err = "Model fell for deceptive surface cue and predicted shortcutOutput instead of true executed output."
    else:
        err = f"Predicted JSON {json_compact(parsed)[:160]} != expected {json_compact(expected)[:160]}."

    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "fell_for_shortcut": fell_for_shortcut,
        "verifier_kind": VERIFIER_KIND,
        "language": row.get("language", ""),
        "cue_family": meta.get("cue_family", task.get("cueFamily", "")),
        "error": err,
    }


# ---------------------------------------------------------------------------
# Row Construction & Structured Thinking Traces
# ---------------------------------------------------------------------------

def _build_user_prompt(spec: dict[str, Any]) -> str:
    lang = spec["language"]
    fence = _LANG_FENCE[lang]
    code = spec["presented_code"].rstrip()
    inp = spec["input_display"].strip()
    if lang == "sql":
        return (
            f"Execute the following SQLite script (schema, seed data, and final query) "
            f"and return the exact query result as a JSON array of row objects.\n\n"
            f"```{fence}\n{code}\n```\n\n"
            f"Task: {inp}\n\n"
            f"Respond with ONLY the final JSON inside a ```json ... ``` code block."
        )
    return (
        f"Mentally execute the following {lang.upper()} code on the specified evaluation "
        f"expression and return the exact result as JSON.\n\n"
        f"```{fence}\n{code}\n```\n\n"
        f"Evaluate:\n```{fence}\n{inp}\n```\n\n"
        f"Respond with ONLY the exact resulting JSON value inside a ```json ... ``` code block."
    )


def _build_thinking_trace(spec: dict[str, Any]) -> str:
    lang = spec["language"]
    cue = spec["cue_family"]
    cue_desc = _CUE_LABELS[cue]
    true_j = json_compact(spec["true_output"])
    short_j = json_compact(spec["shortcut_output"])
    return (
        f"Step 1 — Inspect actual {lang.upper()} code vs. surface cues ({cue_desc}):\n"
        f"I must not rely blindly on comments, docstrings, or identifier names; instead, "
        f"I check every executable statement, operator, branch condition, and clause.\n"
        f"Conflict spotted: {spec['cue_summary']}\n\n"
        f"Step 2 — Trace concrete execution on `{spec['input_display']}`:\n"
        f"{spec['trace_notes']}\n\n"
        f"Step 3 — Cross-check against the misleading shortcut:\n"
        f"Following the deceptive surface cue alone would mistakenly produce `{short_j}`. "
        f"Tracing the actual executed {spec['native_runtime']} semantics confirms the exact output is `{true_j}`."
    )


def materialize_row(spec: dict[str, Any]) -> dict[str, Any]:
    lang = spec["language"]
    split = spec["split"]
    cue = spec["cue_family"]
    repo = spec["oss_repo"]
    rmeta = get_repo_meta(lang, repo)
    true_out = spec["true_output"]
    shortcut_out = spec["shortcut_output"]

    # Double-check semantic distinctness
    if semantic_json_equal(true_out, shortcut_out):
        raise AssertionError(
            f"[{spec['id']}] Semantic collision between true_output and shortcut_output: {true_out!r}"
        )

    user_prompt = _build_user_prompt(spec)
    thinking = _build_thinking_trace(spec)
    answer_text = f"```json\n{json_compact(true_out)}\n```"

    repo_slug = re.sub(r"[^a-z0-9]+", "_", repo.lower()).strip("_")
    sym_slug = re.sub(r"[^a-z0-9]+", "_", spec["orig_symbol"].lower()).strip("_")
    family_id = f"w29a_{lang}_{repo_slug}_{sym_slug}_{cue}"

    src_hash = sha256_text(spec["presented_code"])
    task_hash = sha256_text(
        json_compact({
            "language": lang,
            "code": spec["presented_code"],
            "input": spec["input_display"],
            "expected": true_out,
            "shortcut": shortcut_out,
        })
    )

    return {
        "schema": SCHEMA_NAME,
        "id": spec["id"],
        "family": family_id,
        "language": lang,
        "split": split,
        "wave": WAVE_NAME,
        "track": f"counterfactual-cue-{cue}",
        "pairId": spec["id"],
        "split_component": f"{lang}::{repo.lower()}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "verifier": {"kind": VERIFIER_KIND},
        "task": {
            "id": spec["id"],
            "language": lang,
            "cueFamily": cue,
            "entry": spec["entry"],
            "inputDisplay": spec["input_display"],
            "expectedOutput": true_out,
            "shortcutOutput": shortcut_out,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": answer_text},
                ],
            },
        ],
        "metadata": {
            "wave": WAVE_NAME,
            "split": split,
            "language": lang,
            "cue_family": cue,
            "oss_repo": repo,
            "oss_url": rmeta["oss_url"],
            "oss_commit": rmeta["oss_commit"],
            "license": rmeta["license"],
            "source_file": spec["source_file"],
            "orig_symbol": spec["orig_symbol"],
            "cue_summary": spec["cue_summary"],
            "native_runtime": spec["native_runtime"],
            "native_verified_true_ne_shortcut": True,
        },
    }


# ---------------------------------------------------------------------------
# Verification, Negative Checks, & Overlap Audits
# ---------------------------------------------------------------------------

def _corrupt_value(val: Any, avoid: Any) -> Any:
    """Produce a guaranteed distinct JSON value that matches neither `val` nor `avoid`."""
    candidates: list[Any] = []
    if isinstance(val, bool):
        candidates = ["__corrupted_bool__", 999991]
    elif isinstance(val, int):
        candidates = [val + 77777, val - 99991, "__corrupted_int__"]
    elif isinstance(val, float):
        candidates = [val + 1234.5, -99999.25]
    elif isinstance(val, str):
        candidates = [val + "__WRONG__", "__CORRUPTED_STR__"]
    elif isinstance(val, list):
        candidates = [["__CORRUPTED_LIST__"], copy.deepcopy(val) + ["__EXTRA__"]]
    elif isinstance(val, dict):
        c = copy.deepcopy(val)
        c["__corrupted_key__"] = -1
        candidates = [c, {"__corrupted__": True}]
    else:
        candidates = [{"__corrupted__": True}]

    for cand in candidates:
        if not semantic_json_equal(cand, val) and not semantic_json_equal(cand, avoid):
            return cand
    return {"__guaranteed_wrong__": 424242}


def run_verification_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    gold_passed = 0
    gold_shortcut = 0
    shortcut_rejected = 0
    shortcut_detected = 0
    corrupt_rejected = 0
    corrupt_not_shortcut = 0
    malformed_rejected = 0

    by_lang: dict[str, dict[str, int]] = {}
    by_cue: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for r in rows:
        tid = r["id"]
        lang = r["language"]
        cue = r["metadata"]["cue_family"]
        bl = by_lang.setdefault(lang, {"total": 0, "goldPassed": 0, "shortcutDetected": 0, "negRejected": 0})
        bc = by_cue.setdefault(cue, {"total": 0, "goldPassed": 0, "shortcutDetected": 0, "negRejected": 0})
        bl["total"] += 1
        bc["total"] += 1

        # 1. Gold pass check
        g = verify_wave29a_prediction(r)
        if g["passed"] and g["score"] == 1.0 and not g["fell_for_shortcut"]:
            gold_passed += 1
            bl["goldPassed"] += 1
            bc["goldPassed"] += 1
        else:
            if g["fell_for_shortcut"]:
                gold_shortcut += 1
            failures.append({"id": tid, "check": "gold", "detail": g})

        # 2. Shortcut negative check: returning shortcutOutput MUST yield passed=False, fell_for_shortcut=True
        short_pred = f"```json\n{json_compact(r['task']['shortcutOutput'])}\n```"
        sr = verify_wave29a_prediction(r, short_pred)
        if (not sr["passed"]) and sr["score"] == 0.0:
            shortcut_rejected += 1
        else:
            failures.append({"id": tid, "check": "shortcut_not_rejected", "detail": sr})
        if sr["fell_for_shortcut"]:
            shortcut_detected += 1
            bl["shortcutDetected"] += 1
            bc["shortcutDetected"] += 1
        else:
            failures.append({"id": tid, "check": "shortcut_not_flagged", "detail": sr})

        # 3. Corrupted output negative check: must fail AND NOT be flagged as fell_for_shortcut
        bad_val = _corrupt_value(r["task"]["expectedOutput"], r["task"]["shortcutOutput"])
        cr = verify_wave29a_prediction(r, f"```json\n{json_compact(bad_val)}\n```")
        if (not cr["passed"]) and cr["score"] == 0.0:
            corrupt_rejected += 1
        else:
            failures.append({"id": tid, "check": "corrupt_not_rejected", "detail": cr})
        if not cr["fell_for_shortcut"]:
            corrupt_not_shortcut += 1
        else:
            failures.append({"id": tid, "check": "corrupt_false_shortcut", "detail": cr})

        # 4. Malformed non-JSON negative check
        mr = verify_wave29a_prediction(r, "The answer is probably something like forty-two.")
        if (not mr["passed"]) and (not mr["fell_for_shortcut"]):
            malformed_rejected += 1
        else:
            failures.append({"id": tid, "check": "malformed_not_rejected", "detail": mr})

        if (not sr["passed"]) and (not cr["passed"]) and (not mr["passed"]):
            bl["negRejected"] += 1
            bc["negRejected"] += 1

    n = len(rows)
    all_passed = (
        gold_passed == n
        and gold_shortcut == 0
        and shortcut_rejected == n
        and shortcut_detected == n
        and corrupt_rejected == n
        and corrupt_not_shortcut == n
        and malformed_rejected == n
    )
    return {
        "label": label,
        "total": n,
        "goldPassed": gold_passed,
        "goldFellForShortcut": gold_shortcut,
        "shortcutRejected": shortcut_rejected,
        "shortcutFlaggedFellForShortcut": shortcut_detected,
        "corruptRejected": corrupt_rejected,
        "corruptFlaggedNonShortcut": corrupt_not_shortcut,
        "malformedRejected": malformed_rejected,
        "byLanguage": by_lang,
        "byCueFamily": by_cue,
        "allPassed": all_passed,
        "failures": failures[:15],
    }


def run_overlap_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    held_out_repos: set[str],
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_heldout = sorted(tr["oss_repo"] & held_out_repos)
    eval_vs_heldout = sorted(ev["oss_repo"] & held_out_repos)

    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_heldout)
        + len(eval_vs_heldout)
    )
    return {
        "clean": total_leaks == 0,
        "totalLeaks": total_leaks,
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "heldOutBenchmarkReposChecked": len(held_out_repos),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsHeldOutBenchmarks": train_vs_heldout,
        "evalVsHeldOutBenchmarks": eval_vs_heldout,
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
    parser.add_argument("--verify-only", action="store_true", help="Re-run audit on existing JSONLs")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    held_out_repos = load_all_held_out_benchmark_repos()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print("[wave29a] Harvesting & natively executing Python tasks (30 train / 10 eval)...", file=sys.stderr, flush=True)
        py_tr, py_ev = build_python_tasks()
        print("[wave29a] Harvesting & natively executing JavaScript tasks (30 train / 10 eval)...", file=sys.stderr, flush=True)
        js_tr, js_ev = build_js_tasks()
        print("[wave29a] Harvesting & natively executing C (`gcc`) tasks (30 train / 10 eval)...", file=sys.stderr, flush=True)
        c_tr, c_ev = build_c_tasks()
        print("[wave29a] Harvesting & natively executing SQL (`sqlite3`) tasks (30 train / 10 eval)...", file=sys.stderr, flush=True)
        sql_tr, sql_ev = build_sql_tasks()

        train_specs = py_tr + js_tr + c_tr + sql_tr
        eval_specs = py_ev + js_ev + c_ev + sql_ev

        train_rows = [materialize_row(s) for s in train_specs]
        eval_rows = [materialize_row(s) for s in eval_specs]

        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave29a] Running gold + shortcut + corrupt + malformed verification (train={len(train_rows)}, eval={len(eval_rows)})...", file=sys.stderr, flush=True)
    train_ver = run_verification_audit(train_rows, "train")
    eval_ver = run_verification_audit(eval_rows, "eval")
    overlap_audit = run_overlap_audit(train_rows, eval_rows, held_out_repos)

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)
    commits_ok = all(bool(r["metadata"].get("oss_commit")) for r in train_rows + eval_rows)

    print("[wave29a] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    def _lang_cue_matrix(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        mat: dict[str, dict[str, int]] = {}
        for r in rows:
            d = mat.setdefault(r["language"], {})
            cf = r["metadata"]["cue_family"]
            d[cf] = d.get(cf, 0) + 1
        return {k: dict(sorted(v.items())) for k, v in sorted(mat.items())}

    audit = {
        "schema": "wave29a-counterfactual-cues-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            len(train_rows) == 120
            and len(eval_rows) == 40
            and train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and commits_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "trainByCueFamily": dict(sorted(Counter(r["metadata"]["cue_family"] for r in train_rows).items())),
            "trainLangXCue": _lang_cue_matrix(train_rows),
            "trainByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
            "evalByCueFamily": dict(sorted(Counter(r["metadata"]["cue_family"] for r in eval_rows).items())),
            "evalLangXCue": _lang_cue_matrix(eval_rows),
            "evalByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in eval_rows).items())),
        },
        "structuredThinkingAllRows": thinking_ok,
        "ossCommitsRecordedAllRows": commits_ok,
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
