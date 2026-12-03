#!/usr/bin/env python3
"""Wave 50 Builder — Diverse Real-OSS End-to-End Optimality RL Suite.

Harvests, live-verifies (gold + naive baseline + infeasible mutation), audits
(zero-leakage, SFT hygiene, OPSD `<mechanistic_trace>`), and atomically publishes
120 live-verified real-OSS compact-output optimization rows (96 train + 24 eval,
12 train + 3 eval per track) across all 8 tracks:

  - Track 50A (`wave50a-combinatorial-or`)
  - Track 50B (`wave50b-sqlite-query-plan-opt`)
  - Track 50C (`wave50c-algo-code-perf-opt`)
  - Track 50D (`wave50d-expr-cse-rtl-opt`)
  - Track 50E (`wave50e-lossless-mdl-compression`)
  - Track 50F (`wave50f-2d-geom-packing-routing`)
  - Track 50G (`wave50g-compact-control-dsp-opt`)
  - Track 50H (`wave50h-maxsmt-resource-scheduling`)

Outputs:
  - runs/wave50-end-to-end-optimality-rl/train.jsonl
  - runs/wave50-end-to-end-optimality-rl/eval.jsonl
  - runs/wave50-end-to-end-optimality-rl/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave50_harvesters_ad import (  # noqa: E402
    build_track_50a,
    build_track_50b,
    build_track_50c,
    build_track_50d,
)
from wave50_harvesters_eh import (  # noqa: E402
    build_track_50e,
    build_track_50f,
    build_track_50g,
    build_track_50h,
)
from wave50_optimality_rl import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    EVAL_PATH,
    OUT_DIR,
    PERMISSIVE_LICENSES,
    SCHEMA_NAME,
    TRACK_50A,
    TRACK_50B,
    TRACK_50C,
    TRACK_50D,
    TRACK_50E,
    TRACK_50F,
    TRACK_50G,
    TRACK_50H,
    TRAIN_PATH,
    WAVE_NAME,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    make_wave50_infeasible_mutation,
    verify_wave50_prediction,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _atomic_publish(stage_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("train.jsonl", "eval.jsonl", "audit.json"):
        src = stage_dir / fname
        dst = out_dir / fname
        if src.exists():
            os.replace(src, dst)
    shutil.rmtree(stage_dir, ignore_errors=True)


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    trk = str(row["track"])
    g = verify_wave50_prediction(row, pred_text=None)
    n = verify_wave50_prediction(row, pred_text=str(row["verifier"]["naive_solution"]))
    m_txt = make_wave50_infeasible_mutation(row)
    m = verify_wave50_prediction(row, pred_text=m_txt)

    gold_ok = bool(g["passed"]) and bool(g["feasible"]) and float(g["score"]) >= 0.98
    naive_ok = bool(n["feasible"]) and (not bool(n["passed"])) and float(n["score"]) < float(g["score"])
    mut_ok = (not bool(m["passed"])) and (not bool(m["feasible"])) and float(m["score"]) == 0.0
    return {
        "id": rid,
        "track": trk,
        "split": str(row["split"]),
        "passed": gold_ok and naive_ok and mut_ok,
        "gold_ok": gold_ok,
        "naive_ok": naive_ok,
        "mut_ok": mut_ok,
        "gold_score": float(g["score"]),
        "naive_score": float(n["score"]),
        "mut_score": float(m["score"]),
        "gold_objective": g["objective"],
        "naive_objective": n["objective"],
        "direction": str(row["verifier"]["direction"]),
        "improvement_pct": float(row["metadata"]["improvement_pct"]),
        "gold_reason": g["reason"],
        "mut_reason": m["reason"],
    }


def build_and_audit(*, verify_only: bool = False, workers: int = 6) -> dict[str, Any]:
    t0 = time.monotonic()
    stage_dir: Path | None = None

    if verify_only:
        train_rows = _read_jsonl(TRAIN_PATH)
        eval_rows = _read_jsonl(EVAL_PATH)
    else:
        cache_dir = Path(tempfile.mkdtemp(prefix="wave50_oss_cache_"))
        train_rows = []
        eval_rows = []
        builders = (
            (TRACK_50A, build_track_50a),
            (TRACK_50B, build_track_50b),
            (TRACK_50C, build_track_50c),
            (TRACK_50D, build_track_50d),
            (TRACK_50E, build_track_50e),
            (TRACK_50F, build_track_50f),
            (TRACK_50G, build_track_50g),
            (TRACK_50H, build_track_50h),
        )
        try:
            for trk_name, fn in builders:
                ts = time.monotonic()
                print(f"[wave50] Harvesting {trk_name}...", flush=True)
                tr, ev = fn(cache_dir)
                train_rows.extend(tr)
                eval_rows.extend(ev)
                print(
                    f"[wave50]   {trk_name}: train={len(tr)} eval={len(ev)} ({time.monotonic() - ts:.1f}s)",
                    flush=True,
                )
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)
            print(f"[wave50] Cleaned temp OSS cache {cache_dir} (exists={cache_dir.exists()})", flush=True)

        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(stage_dir / "train.jsonl", train_rows)
        _write_jsonl(stage_dir / "eval.jsonl", eval_rows)

    all_rows = [*train_rows, *eval_rows]
    print(f"[wave50] Live-verifying {len(all_rows)} rows (gold + naive + infeasible mutation)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        live_res = list(ex.map(_verify_one_row, all_rows))

    failures = [x for x in live_res if not x["passed"]]
    overlap = audit_zero_overlap(train_rows, eval_rows)
    hygiene = audit_sft_hygiene(all_rows)
    opsd = audit_opsd_hints(all_rows)

    # Check permissive licenses & compact output sizes
    bad_licenses = [
        f"{r['id']}:{r['metadata'].get('oss_license')}"
        for r in all_rows
        if str(r.get("metadata", {}).get("oss_license") or "") not in PERMISSIVE_LICENSES
    ]
    max_output_bytes = max(int(r["metadata"]["compact_output_bytes"]) for r in all_rows)

    # Build per-track optimality improvement table
    by_track_res: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in live_res:
        by_track_res[x["track"]].append(x)

    per_track_table: dict[str, Any] = {}
    counts_by_track: dict[str, dict[str, int]] = {}
    for trk in ALL_TRACKS:
        xs = by_track_res.get(trk, [])
        tr_c = sum(1 for x in xs if x["split"] == "train")
        ev_c = sum(1 for x in xs if x["split"] == "eval")
        counts_by_track[trk] = {"train": tr_c, "eval": ev_c, "total": len(xs)}
        if xs:
            per_track_table[trk] = {
                "train": tr_c,
                "eval": ev_c,
                "gold_pass_rate": round(sum(1 for x in xs if x["gold_ok"]) / len(xs), 4),
                "naive_below_gold_rate": round(sum(1 for x in xs if x["naive_ok"]) / len(xs), 4),
                "infeasible_reject_rate": round(sum(1 for x in xs if x["mut_ok"]) / len(xs), 4),
                "mean_gold_score": round(statistics.mean(x["gold_score"] for x in xs), 4),
                "mean_naive_score": round(statistics.mean(x["naive_score"] for x in xs), 4),
                "mean_infeasible_score": round(statistics.mean(x["mut_score"] for x in xs), 4),
                "mean_naive_objective": round(statistics.mean(float(x["naive_objective"]) for x in xs), 4),
                "mean_gold_objective": round(statistics.mean(float(x["gold_objective"]) for x in xs), 4),
                "median_improvement_pct": round(statistics.median(x["improvement_pct"] for x in xs), 2),
                "mean_improvement_pct": round(statistics.mean(x["improvement_pct"] for x in xs), 2),
            }

    train_repos = sorted({str(r["metadata"]["oss_repo"]).lower() for r in train_rows})
    eval_repos = sorted({str(r["metadata"]["oss_repo"]).lower() for r in eval_rows})
    license_counts = dict(sorted(Counter(str(r["metadata"]["oss_license"]) for r in all_rows).items()))
    prompt_variants_by_track: dict[str, dict[str, dict[str, int]]] = {}
    for trk in ALL_TRACKS:
        prompt_variants_by_track[trk] = {
            "train": dict(sorted(Counter(str(r["metadata"].get("prompt_variant", "from_scratch")) for r in train_rows if r["track"] == trk).items())),
            "eval": dict(sorted(Counter(str(r["metadata"].get("prompt_variant", "from_scratch")) for r in eval_rows if r["track"] == trk).items())),
        }

    coverage_ok = all(
        counts_by_track[t]["train"] == 12 and counts_by_track[t]["eval"] == 3
        for t in ALL_TRACKS
    )
    overall_passed = (
        len(failures) == 0
        and overlap["passed"]
        and hygiene["passed"]
        and opsd["passed"]
        and len(bad_licenses) == 0
        and coverage_ok
    )

    audit = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "passed": overall_passed,
        "zero_leaks": overlap["zero_leaks"],
        "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
        "coverage_ok": coverage_ok,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "counts": {
            "total": len(all_rows),
            "train": len(train_rows),
            "eval": len(eval_rows),
            "by_track": counts_by_track,
        },
        "compact_output_max_bytes": max_output_bytes,
        "per_track_optimality_table": per_track_table,
        "provenance": {
            "total_unique_repos": len(set(train_repos) | set(eval_repos)),
            "train_unique_repos": len(train_repos),
            "eval_unique_repos": len(eval_repos),
            "train_repos": train_repos,
            "eval_repos": eval_repos,
            "licenses": license_counts,
            "bad_licenses": bad_licenses,
        },
        "live_verification": {
            "passed": len(failures) == 0,
            "total": len(live_res),
            "gold_passed": sum(1 for x in live_res if x["gold_ok"]),
            "naive_below_gold": sum(1 for x in live_res if x["naive_ok"]),
            "infeasible_rejected": sum(1 for x in live_res if x["mut_ok"]),
            "failures": failures[:20],
        },
        "overlap_audit": overlap,
        "sft_hygiene": hygiene,
        "opsd_hints": opsd,
        "prompt_variants_by_track": prompt_variants_by_track,
    }

    if stage_dir is not None:
        (stage_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        _atomic_publish(stage_dir, OUT_DIR)
    else:
        AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(
        f"[wave50] DONE passed={audit['passed']} zero_leaks={audit['zero_leaks']} "
        f"synth_thinking={audit['synthetic_thinking_rows']} total={len(all_rows)} "
        f"({len(train_rows)} train / {len(eval_rows)} eval) elapsed={audit['elapsed_sec']}s",
        flush=True,
    )
    if not overall_passed:
        print(json.dumps({
            "failures": failures[:10],
            "overlap": overlap,
            "hygiene": hygiene,
            "opsd": opsd,
            "bad_licenses": bad_licenses,
        }, indent=2), file=sys.stderr)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and live-audit Wave 50 End-to-End Optimality RL Suite.")
    ap.add_argument("--verify-only", action="store_true", help="Re-verify existing published JSONL files without rebuilding.")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    audit = build_and_audit(verify_only=args.verify_only, workers=args.workers)
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
