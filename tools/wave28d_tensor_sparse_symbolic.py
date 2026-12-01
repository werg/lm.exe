#!/usr/bin/env python3
"""Wave 28D: Vectorized Tensor, Sparse Linear Algebra (`scipy.sparse` / `torch` `einsum`),
& Symbolic-Numerical Algebra (`SymPy`) — 100% Real OSS.

Tracks (210 train / 54 eval, strictly repo- & module-disjoint):
  1. `vectorized-tensor-einsum`    (70 train / 18 eval)  verifier kind: `vectorized_tensor_einsum`
  2. `sparse-linalg-graph`         (70 train / 18 eval)  verifier kind: `sparse_linalg_graph`
  3. `symbolic-to-numerical-sympy` (70 train / 18 eval)  verifier kind: `symbolic_to_numerical_sympy`

Exposes unified deterministic verifier:
  `verify_wave28d_prediction(row, pred_text=None) -> dict[str, Any]`

Outputs:
  - `runs/wave28d-tensor-sparse-symbolic/train.jsonl`
  - `runs/wave28d-tensor-sparse-symbolic/eval.jsonl`
  - `runs/wave28d-tensor-sparse-symbolic/audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave22c_formal_native as w22c  # noqa: E402
import wave28d_oss_lib as olib  # noqa: E402
import wave28d_track1_tensor as t1  # noqa: E402
import wave28d_track2_sparse as t2  # noqa: E402
import wave28d_track3_sympy as t3  # noqa: E402


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier
# ---------------------------------------------------------------------------


def verify_wave28d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier covering all 3 Wave 28D verifier kinds:
      - `vectorized_tensor_einsum`
      - `sparse_linalg_graph`
      - `symbolic_to_numerical_sympy`
    """
    olib.set_lean_thread_env()
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == "vectorized_tensor_einsum":
        return t1.verify_track1_prediction(row, pred_text=pred_text)
    if kind == "sparse_linalg_graph":
        return t2.verify_track2_prediction(row, pred_text=pred_text)
    if kind == "symbolic_to_numerical_sympy":
        return t3.verify_track3_prediction(row, pred_text=pred_text)
    return {"passed": False, "score": 0.0, "reason": f"unknown_verifier_kind:{kind}", "kind": kind}


# ---------------------------------------------------------------------------
# Verification + Negative Check Audit
# ---------------------------------------------------------------------------


def _make_nan_corrupt_code(gold_code: str, fn_name: str) -> str:
    """Wrap gold implementation and replace numeric outputs (arrays/scalars/sparse data) with NaN."""
    return (
        gold_code.replace(f"def {fn_name}(", f"def _orig_{fn_name}(", 1)
        + f"""

def _nanify_output(obj):
    import numpy as _np
    import scipy.sparse as _sp
    if _sp.issparse(obj):
        m = obj.tocsr().astype(_np.float64).copy()
        if m.nnz > 0:
            m.data[:] = _np.nan
        return m
    if isinstance(obj, tuple):
        return tuple(_nanify_output(x) for x in obj)
    if isinstance(obj, _np.ndarray):
        if _np.issubdtype(obj.dtype, _np.floating):
            return _np.full_like(obj, _np.nan, dtype=_np.float64)
        return obj
    if isinstance(obj, float):
        return float("nan")
    return obj

def {fn_name}(*args, **kwargs):
    return _nanify_output(_orig_{fn_name}(*args, **kwargs))
"""
    )


def _verify_one_row_and_negatives(row: dict[str, Any]) -> dict[str, Any]:
    kind = str(row["verifier"]["kind"])
    meta = row["metadata"]

    gold_res = verify_wave28d_prediction(row)
    gold_ok = bool(gold_res.get("passed"))

    # Universal negative: syntax error / stub
    syn_res = verify_wave28d_prediction(row, "```python\ndef broken(:\n    pass\n```")
    syn_rejected = not bool(syn_res.get("passed"))

    neg_details: dict[str, bool] = {"syntax_rejected": syn_rejected}

    if kind == "vectorized_tensor_einsum":
        nl = verify_wave28d_prediction(row, f"```python\n{meta['neg_loop_code']}\n```")
        nb = verify_wave28d_prediction(row, f"```python\n{meta['neg_buggy_code']}\n```")
        neg_details["unvectorized_loop_rejected"] = not bool(nl.get("passed"))
        neg_details["buggy_or_overflow_rejected"] = not bool(nb.get("passed"))
    elif kind == "sparse_linalg_graph":
        nd = verify_wave28d_prediction(row, f"```python\n{meta['neg_dense_code']}\n```")
        nb = verify_wave28d_prediction(row, f"```python\n{meta['neg_buggy_code']}\n```")
        nan_code = _make_nan_corrupt_code(str(row["verifier"]["gold_code"]), str(row["verifier"]["fn_name"]))
        nnan = verify_wave28d_prediction(row, f"```python\n{nan_code}\n```")
        neg_details["dense_cheat_rejected"] = not bool(nd.get("passed"))
        neg_details["buggy_or_unconverged_rejected"] = not bool(nb.get("passed"))
        neg_details["nan_output_rejected"] = not bool(nnan.get("passed"))
    elif kind == "symbolic_to_numerical_sympy":
        nn = verify_wave28d_prediction(row, f"```python\n{meta['neg_numonly_code']}\n```")
        nw = verify_wave28d_prediction(row, f"```python\n{meta['neg_wrong_sym_code']}\n```")
        nb = verify_wave28d_prediction(row, f"```python\n{meta['neg_bad_eval_code']}\n```")
        neg_details["numerical_only_rejected"] = not bool(nn.get("passed"))
        neg_details["wrong_symbolic_rejected"] = not bool(nw.get("passed"))
        neg_details["broken_evaluator_rejected"] = not bool(nb.get("passed"))

    all_ok = bool(gold_ok and all(neg_details.values()))
    return {
        "id": row["id"],
        "track": row["track"],
        "kind": kind,
        "gold_ok": gold_ok,
        "gold_reason": gold_res.get("reason"),
        "neg_details": neg_details,
        "all_ok": all_ok,
    }


def run_verification_audit(rows: list[dict[str, Any]], label: str, *, max_workers: int = 4) -> dict[str, Any]:
    workers = max(1, min(4, int(max_workers)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_verify_one_row_and_negatives, rows))
    n = len(results)
    gold_pass = sum(1 for r in results if r["gold_ok"])
    by_track: dict[str, dict[str, Any]] = {}
    for tr in sorted({r["track"] for r in results}):
        sub = [r for r in results if r["track"] == tr]
        neg_counts: dict[str, int] = {}
        for r in sub:
            for k, v in r["neg_details"].items():
                neg_counts[k] = neg_counts.get(k, 0) + (1 if v else 0)
        by_track[tr] = {
            "total": len(sub),
            "goldPassed": sum(1 for r in sub if r["gold_ok"]),
            "allPassed": sum(1 for r in sub if r["all_ok"]),
            "negativeChecksRejected": neg_counts,
        }
    failures = [r for r in results if not r["all_ok"]]
    return {
        "split": label,
        "total": n,
        "goldPassed": gold_pass,
        "goldPassRate": round(gold_pass / max(1, n), 4),
        "allNegativesRejected": sum(1 for r in results if all(r["neg_details"].values())),
        "allPassed": len(failures) == 0 and n > 0,
        "byTrack": by_track,
        "failures": failures[:10],
    }


# ---------------------------------------------------------------------------
# Strict Repo / Module / Source-SHA Overlap Audit
# ---------------------------------------------------------------------------


def run_overlap_audit(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tr_repos = {str(r["metadata"]["oss_repo"]).lower() for r in train_rows}
    ev_repos = {str(r["metadata"]["oss_repo"]).lower() for r in eval_rows}
    tr_mods = {str(r["metadata"]["module_name"]) for r in train_rows}
    ev_mods = {str(r["metadata"]["module_name"]) for r in eval_rows}
    tr_shas = {str(r["metadata"]["source_sha"]) for r in train_rows}
    ev_shas = {str(r["metadata"]["source_sha"]) for r in eval_rows}

    existing_eval_repos: set[str] = set()
    scanned = 0
    for p in sorted((REPO_ROOT / "runs").glob("*/*eval*.jsonl")):
        if p.resolve() == olib.EVAL_OUT_PATH.resolve():
            continue
        scanned += 1
        try:
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                repo = (obj.get("metadata") or {}).get("oss_repo") or obj.get("oss_repo")
                if repo:
                    existing_eval_repos.add(str(repo).lower())
        except Exception:
            continue

    repo_overlap = sorted(tr_repos & ev_repos)
    mod_overlap = sorted(tr_mods & ev_mods)
    sha_overlap = sorted(tr_shas & ev_shas)
    tr_vs_exist = sorted(tr_repos & existing_eval_repos)
    ev_vs_exist = sorted(ev_repos & existing_eval_repos)
    total_leaks = len(repo_overlap) + len(mod_overlap) + len(sha_overlap) + len(tr_vs_exist) + len(ev_vs_exist)

    return {
        "clean": total_leaks == 0,
        "totalLeaks": total_leaks,
        "trainUniqueRepos": len(tr_repos),
        "evalUniqueRepos": len(ev_repos),
        "trainRepos": sorted(tr_repos),
        "evalRepos": sorted(ev_repos),
        "trainUniqueModules": len(tr_mods),
        "evalUniqueModules": len(ev_mods),
        "trainVsEvalRepoOverlap": repo_overlap,
        "trainVsEvalModuleOverlap": mod_overlap,
        "trainVsEvalSourceShaOverlap": sha_overlap,
        "existingEvalFilesScanned": scanned,
        "trainVsExistingEvalRepos": tr_vs_exist,
        "evalVsExistingEvalRepos": ev_vs_exist,
    }


def run_gold_solution_overlap_audit(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert 0 verbatim gold solution overlap (globally & per-track) and 0 Track 2 algo_key overlap."""
    tr_gold_all: set[str] = set()
    for r in train_rows:
        g = str((r.get("verifier") or {}).get("gold_code") or "").strip()
        if g:
            tr_gold_all.add(g)
        a = olib.extract_assistant_text(r).strip()
        if a:
            tr_gold_all.add(a)

    global_overlap_ids: list[str] = []
    by_track_overlap: dict[str, dict[str, Any]] = {}
    for tr in sorted({str(r["track"]) for r in eval_rows}):
        ev_sub = [r for r in eval_rows if r["track"] == tr]
        tr_sub = [r for r in train_rows if r["track"] == tr]
        tr_sub_golds = {
            str((r.get("verifier") or {}).get("gold_code") or "").strip()
            for r in tr_sub
            if str((r.get("verifier") or {}).get("gold_code") or "").strip()
        }
        tr_sub_golds |= {olib.extract_assistant_text(r).strip() for r in tr_sub if olib.extract_assistant_text(r).strip()}
        overlap_ids: list[str] = []
        ev_unique_golds: set[str] = set()
        for r in ev_sub:
            g = str((r.get("verifier") or {}).get("gold_code") or "").strip()
            a = olib.extract_assistant_text(r).strip()
            if g:
                ev_unique_golds.add(g)
            if (g and g in tr_gold_all) or (a and a in tr_gold_all):
                global_overlap_ids.append(str(r["id"]))
            if (g and g in tr_sub_golds) or (a and a in tr_sub_golds):
                overlap_ids.append(str(r["id"]))
        by_track_overlap[tr] = {
            "evalTotal": len(ev_sub),
            "evalUniqueGoldSolutions": len(ev_unique_golds),
            "verbatimGoldOverlapCount": len(overlap_ids),
            "verbatimGoldOverlapEvalIds": overlap_ids,
        }

    tr_t2_algos = {str((r.get("verifier") or {}).get("algo_key") or "") for r in train_rows if r["track"] == "sparse-linalg-graph"}
    ev_t2_rows = [r for r in eval_rows if r["track"] == "sparse-linalg-graph"]
    ev_t2_algos = {str((r.get("verifier") or {}).get("algo_key") or "") for r in ev_t2_rows}
    ev_t2_golds = {str((r.get("verifier") or {}).get("gold_code") or "").strip() for r in ev_t2_rows}
    t2_algo_overlap = sorted(tr_t2_algos & ev_t2_algos)

    t2_clean = (
        len(t2_algo_overlap) == 0
        and len(ev_t2_algos) == len(ev_t2_rows)
        and len(ev_t2_golds) == len(ev_t2_rows)
        and by_track_overlap.get("sparse-linalg-graph", {}).get("verbatimGoldOverlapCount", 0) == 0
    )
    clean = len(global_overlap_ids) == 0 and t2_clean

    return {
        "clean": clean,
        "globalVerbatimGoldOverlapCount": len(global_overlap_ids),
        "globalVerbatimGoldOverlapEvalIds": global_overlap_ids,
        "byTrackVerbatimGoldOverlap": by_track_overlap,
        "track2TrainUniqueAlgoKeys": len(tr_t2_algos),
        "track2EvalUniqueAlgoKeys": len(ev_t2_algos),
        "track2EvalUniqueGoldSolutions": len(ev_t2_golds),
        "track2AlgoKeyOverlapCount": len(t2_algo_overlap),
        "track2AlgoKeyOverlap": t2_algo_overlap,
        "track2EvalAlgoKeys": sorted(ev_t2_algos),
    }


def _check_structured_thinking(rows: list[dict[str, Any]]) -> bool:
    for r in rows:
        asst_msgs = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
        if not asst_msgs:
            return False
        for m in asst_msgs:
            c = m.get("content")
            if not (
                isinstance(c, list)
                and any(isinstance(p, dict) and p.get("type") == "thinking" and len(str(p.get("thinking") or "").strip()) >= 120 for p in c)
                and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
            ):
                return False
    return True


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(olib.json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def build_split_rows(split: str) -> list[dict[str, Any]]:
    rows = t1.build_track1_rows(split) + t2.build_track2_rows(split) + t3.build_track3_rows(split)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification & audits on existing JSONLs")
    parser.add_argument(
        "--rebuild-eval-track2",
        action="store_true",
        help="Keep train.jsonl and Track 1/3 eval rows untouched; rebuild only Track 2 eval rows in eval.jsonl",
    )
    parser.add_argument("--workers", type=int, default=4, help="Worker threads (capped at 4 to keep RAM lean)")
    args = parser.parse_args(argv)

    olib.set_lean_thread_env()
    workers = max(1, min(4, int(args.workers)))

    if args.verify_only:
        train_rows = _load_jsonl(olib.TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(olib.EVAL_OUT_PATH)
    elif args.rebuild_eval_track2:
        print("[wave28d] Keeping TRAIN split untouched; rebuilding Track 2 EVAL rows only...", file=sys.stderr, flush=True)
        train_rows = _load_jsonl(olib.TRAIN_OUT_PATH)
        existing_eval = _load_jsonl(olib.EVAL_OUT_PATH)
        t1_eval = [r for r in existing_eval if r["track"] == "vectorized-tensor-einsum"]
        t3_eval = [r for r in existing_eval if r["track"] == "symbolic-to-numerical-sympy"]
        t2_eval = t2.build_track2_rows("eval")
        eval_rows = t1_eval + t2_eval + t3_eval
        _write_jsonl(eval_rows, olib.EVAL_OUT_PATH)
    else:
        print("[wave28d] Building TRAIN split (Track 1 + Track 2 + Track 3)...", file=sys.stderr, flush=True)
        train_rows = build_split_rows("train")
        print("[wave28d] Building EVAL split (strictly repo- & module-disjoint)...", file=sys.stderr, flush=True)
        eval_rows = build_split_rows("eval")
        _write_jsonl(train_rows, olib.TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, olib.EVAL_OUT_PATH)

    print(
        f"[wave28d] Running unified deterministic verification & negative checks "
        f"(train={len(train_rows)}, eval={len(eval_rows)}, workers={workers})...",
        file=sys.stderr,
        flush=True,
    )
    train_ver = run_verification_audit(train_rows, "train", max_workers=workers)
    eval_ver = run_verification_audit(eval_rows, "eval", max_workers=workers)
    overlap_audit = run_overlap_audit(train_rows, eval_rows)
    gold_overlap_audit = run_gold_solution_overlap_audit(train_rows, eval_rows)
    thinking_ok = _check_structured_thinking(train_rows + eval_rows)

    print("[wave28d] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(olib.TRAIN_OUT_PATH, olib.EVAL_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": "wave28d-tensor-sparse-symbolic-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and gold_overlap_audit["clean"]
            and thinking_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in eval_rows).items())),
        },
        "structuredThinkingTracesOk": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "overlapAudit": overlap_audit,
        "goldSolutionOverlap": gold_overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    olib.AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    olib.AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "passed": audit["passed"],
                "trainTotal": audit["counts"]["trainTotal"],
                "trainByTrack": audit["counts"]["trainByTrack"],
                "evalTotal": audit["counts"]["evalTotal"],
                "evalByTrack": audit["counts"]["evalByTrack"],
                "overlapClean": overlap_audit["clean"],
                "goldSolutionOverlapClean": gold_overlap_audit["clean"],
                "globalVerbatimGoldOverlapCount": gold_overlap_audit["globalVerbatimGoldOverlapCount"],
                "track2AlgoKeyOverlapCount": gold_overlap_audit["track2AlgoKeyOverlapCount"],
                "thinkingOk": thinking_ok,
                "tmlDryRunPassed": tml_dry_run.get("passed"),
                "auditPath": str(olib.AUDIT_OUT_PATH),
            },
            indent=2,
        )
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
