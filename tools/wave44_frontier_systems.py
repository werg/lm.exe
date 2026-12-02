#!/usr/bin/env python3
"""Wave 44 — Frontier Concurrency, Solvers, Multi-Session DB, Text, Compiler IR, Geo & Media Harvest.

Builds, verifies, audits, and atomically publishes 147 100%-real-OSS rows (116 train + 31 strictly
family-disjoint eval) across 6 frontier systems tracks:
  - Track 44A (`wave44a-libuv-async-lifecycle`, 20 train / 5 eval):
      Upstream `libuv/libuv` async TCP/pipe/UDP/timer/threadpool/spawn patterns compiled & run live
      against system `libuv 1.51.0` and graded via `capture_v3` + `causal_dag` (`sync_edges`, `status="cancelled"`).
  - Track 44B (`wave44b-suitesparse-miplib-solvers`, 20 train / 6 eval):
      Real SuiteSparse `.mtx` linear systems + real MIPLIB/HiGHS `.mps` MILP/LP instances inspected
      via `artifact_handles.inspect_artifact` and verified independently via `verify_sparse_linear_solution`
      and `verify_milp_solution`.
  - Track 44C (`wave44c-postgres18-isolation-replication`, 20 train / 5 eval):
      Live ephemeral PostgreSQL 18.6 multi-session isolation (`READ COMMITTED`, `REPEATABLE READ`,
      `SERIALIZABLE` SSI `40001` write-skew + retry, `40P01` deadlocks), `SIGKILL` WAL crash recovery,
      and `pg_basebackup -R` physical WAL streaming replication graded via `grade_visibility_predicates`
      and `grade_durability_episode`.
  - Track 44D (`wave44d-unicode-conformance-editing`, 18 train / 5 eval):
      Real Unicode UCD conformance (`GraphemeBreakTest.txt`, `NormalizationTest.txt`, `BidiTest.txt`)
      plus live mixed-direction & grapheme stateful editing exercised through native ICU (`ubidi`/`ubrk`/`unorm2`)
      and Python `regex`/`unicodedata`.
  - Track 44E (`wave44e-multipass-compiler-ir`, 20 train / 5 eval):
      Multi-pass compiler IR diagnosis & 4-part repair packages across QBE SSA (`qbe -d ASIR`),
      GCC 15.2 GIMPLE (`-fdump-tree-all`), and `rustc 1.93` (`--emit=mir,llvm-ir`).
  - Track 44F (`wave44f-geospatial-gstreamer-pipelines`, 18 train / 5 eval):
      Real Natural Earth / GDAL geospatial CRS reprojection, clipping, spatial join, topology repair,
      and GeoTIFF rasterization/NoData (`inspect_artifact`) + live GStreamer 1.28.2 pipelines
      (caps negotiation, PAUSED/PLAYING/EOS, probes, flushing seeks verified via `ffprobe`).

Outputs (atomically published from `OUT_DIR/.staging_<pid>` only after 100% audit pass):
  - runs/wave44-frontier-systems/train.jsonl
  - runs/wave44-frontier-systems/eval.jsonl
  - runs/wave44-frontier-systems/audit.json
  - runs/wave44-frontier-systems/artifacts/{track44b, track44f}/...
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave44_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SCHEMA_NAME,
    TRACK_44A,
    TRACK_44B,
    TRACK_44C,
    TRACK_44D,
    TRACK_44E,
    TRACK_44F,
    TRAIN_PATH,
    WAVE_NAME,
    atomic_publish_staging,
    audit_sft_hygiene,
    count_live_wave44_procs,
    dir_total_bytes,
    make_run_tmpdir,
    norm_commit,
    norm_repo,
    run_tml_v0_dry_run,
    scan_runs_repos_and_commits,
)
from wave44_track_a import (  # noqa: E402
    VERIFIER_KIND_44A,
    build_track_44a_rows,
    make_track_44a_negatives,
    verify_track_44a_prediction,
)
from wave44_track_b import (  # noqa: E402
    VERIFIER_KIND_44B_MILP,
    VERIFIER_KIND_44B_SPARSE,
    build_track_44b_rows,
    make_track_44b_negatives,
    verify_track_44b_prediction,
)
from wave44_track_c import (  # noqa: E402
    VERIFIER_KIND_44C,
    build_track_44c_rows,
    make_track_44c_negatives,
    verify_track_44c_prediction,
)
from wave44_track_d import (  # noqa: E402
    VERIFIER_KIND_44D_CONFORMANCE,
    VERIFIER_KIND_44D_EDITING,
    build_track_44d_rows,
    make_track_44d_negatives,
    verify_track_44d_prediction,
)
from wave44_track_e import (  # noqa: E402
    VERIFIER_KIND_44E_GCC,
    VERIFIER_KIND_44E_QBE,
    VERIFIER_KIND_44E_RUST,
    build_track_44e_rows,
    make_track_44e_negatives,
    verify_track_44e_prediction,
)
from wave44_track_f import (  # noqa: E402
    VERIFIER_KIND_44F_GEO,
    VERIFIER_KIND_44F_GST,
    build_track_44f_rows,
    make_track_44f_negatives,
    verify_track_44f_prediction,
)

ALL_VERIFIER_KINDS = (
    VERIFIER_KIND_44A,
    VERIFIER_KIND_44B_SPARSE,
    VERIFIER_KIND_44B_MILP,
    VERIFIER_KIND_44C,
    VERIFIER_KIND_44D_CONFORMANCE,
    VERIFIER_KIND_44D_EDITING,
    VERIFIER_KIND_44E_QBE,
    VERIFIER_KIND_44E_GCC,
    VERIFIER_KIND_44E_RUST,
    VERIFIER_KIND_44F_GEO,
    VERIFIER_KIND_44F_GST,
)


def verify_wave44_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier dispatching across all 6 Wave 44 tracks."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_44A:
        return verify_track_44a_prediction(row, pred_text)
    if kind in (VERIFIER_KIND_44B_SPARSE, VERIFIER_KIND_44B_MILP):
        return verify_track_44b_prediction(row, pred_text)
    if kind == VERIFIER_KIND_44C:
        return verify_track_44c_prediction(row, pred_text)
    if kind in (VERIFIER_KIND_44D_CONFORMANCE, VERIFIER_KIND_44D_EDITING):
        return verify_track_44d_prediction(row, pred_text)
    if kind in (VERIFIER_KIND_44E_QBE, VERIFIER_KIND_44E_GCC, VERIFIER_KIND_44E_RUST):
        return verify_track_44e_prediction(row, pred_text)
    if kind in (VERIFIER_KIND_44F_GEO, VERIFIER_KIND_44F_GST):
        return verify_track_44f_prediction(row, pred_text)
    return {"passed": False, "error": f"unknown_verifier_kind:{kind}"}


def make_wave44_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate independent domain-specific negative predictions for any Wave 44 row."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_44A:
        return make_track_44a_negatives(row)
    if kind in (VERIFIER_KIND_44B_SPARSE, VERIFIER_KIND_44B_MILP):
        return make_track_44b_negatives(row)
    if kind == VERIFIER_KIND_44C:
        return make_track_44c_negatives(row)
    if kind in (VERIFIER_KIND_44D_CONFORMANCE, VERIFIER_KIND_44D_EDITING):
        return make_track_44d_negatives(row)
    if kind in (VERIFIER_KIND_44E_QBE, VERIFIER_KIND_44E_GCC, VERIFIER_KIND_44E_RUST):
        return make_track_44e_negatives(row)
    if kind in (VERIFIER_KIND_44F_GEO, VERIFIER_KIND_44F_GST):
        return make_track_44f_negatives(row)
    raise ValueError(f"Unknown Wave 44 verifier kind: {kind}")


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    trk = str(row["track"])
    gold_res = verify_wave44_prediction(row, pred_text=None)
    negs = make_wave44_negatives(row)
    neg_results: dict[str, bool] = {}
    for neg_name, neg_txt in negs.items():
        n_res = verify_wave44_prediction(row, pred_text=neg_txt)
        neg_results[neg_name] = not bool(n_res["passed"])
    return {
        "id": rid,
        "track": trk,
        "gold_passed": bool(gold_res["passed"]),
        "gold_error": str(gold_res.get("error") or ""),
        "all_neg_rejected": len(neg_results) > 0 and all(neg_results.values()),
        "neg_details": neg_results,
    }


def collect_all_rows(
    run_tmp: Path,
    artifacts_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect all 6 tracks with fault-tolerant per-track and per-task error isolation."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders = [
        (TRACK_44A, lambda: build_track_44a_rows(run_tmp)),
        (TRACK_44B, lambda: build_track_44b_rows(run_tmp, artifacts_dir=artifacts_dir)),
        (TRACK_44C, lambda: build_track_44c_rows(run_tmp)),
        (TRACK_44D, lambda: build_track_44d_rows(run_tmp)),
        (TRACK_44E, lambda: build_track_44e_rows(run_tmp)),
        (TRACK_44F, lambda: build_track_44f_rows(run_tmp, artifacts_dir=artifacts_dir)),
    ]
    for label, fn in builders:
        t0 = time.monotonic()
        print(f"[wave44] Building {label}...", flush=True)
        try:
            tr, ev, errs = fn()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave44]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave44]   ERROR {label}: {exc}", flush=True)

    return train_rows, eval_rows, errors


def build_and_audit(
    *,
    verify_only: bool = False,
    skip_dry_run: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    t_start = time.monotonic()
    procs_before = count_live_wave44_procs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    build_errors: list[dict[str, str]] = []
    stage_dir: Path | None = None
    run_tmp: Path | None = None
    run_tmp_deleted = False

    if verify_only:
        train_p = TRAIN_PATH
        eval_p = EVAL_PATH
        target_dir = OUT_DIR
        train_rows = [json.loads(ln) for ln in train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in eval_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_artifacts = stage_dir / "artifacts"
        staged_artifacts.mkdir(parents=True, exist_ok=True)

        run_tmp = make_run_tmpdir()
        try:
            train_rows, eval_rows, build_errors = collect_all_rows(run_tmp, staged_artifacts)
        finally:
            # Delete ONLY our invocation-scoped temp dir BEFORE live verification (proving 100% self-containment!)
            shutil.rmtree(run_tmp, ignore_errors=True)
            run_tmp_deleted = not run_tmp.exists()
            print(
                f"[wave44] Deleted invocation-scoped tmpdir {run_tmp} (deleted={run_tmp_deleted}) BEFORE live audit.",
                flush=True,
            )

        train_p = stage_dir / "train.jsonl"
        eval_p = stage_dir / "eval.jsonl"
        target_dir = stage_dir
        with train_p.open("w", encoding="utf-8") as fh:
            for r in train_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with eval_p.open("w", encoding="utf-8") as fh:
            for r in eval_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # --- Family-Level Holdout & Overlap Audit ---
    train_families = {str(r.get("family") or "") for r in train_rows} - {""}
    eval_families = {str(r.get("family") or "") for r in eval_rows} - {""}
    global_family_overlap = sorted(train_families & eval_families)

    by_track_families: dict[str, dict[str, Any]] = {}
    per_track_family_overlap: list[str] = []
    for t in ALL_TRACKS:
        tf = sorted({str(r.get("family") or "") for r in train_rows if r["track"] == t} - {""})
        ef = sorted({str(r.get("family") or "") for r in eval_rows if r["track"] == t} - {""})
        ov = sorted(set(tf) & set(ef))
        by_track_families[t] = {"train_families": tf, "eval_families": ef, "overlap": ov}
        for f in ov:
            per_track_family_overlap.append(f"{t}:{f}")

    # Strict upstream subpath disjointness between train & eval
    tr_subpaths = {(norm_repo(r["metadata"].get("oss_repo")), str(r["metadata"].get("oss_subpath") or "")) for r in train_rows}
    ev_subpaths = {(norm_repo(r["metadata"].get("oss_repo")), str(r["metadata"].get("oss_subpath") or "")) for r in eval_rows}
    # Ignore Track 44D shared BidiTest.txt file where batches are strictly partitioned by isolate vs non-isolate family
    subpath_overlap = sorted(
        f"{repo}:{sp}"
        for (repo, sp) in (tr_subpaths & ev_subpaths)
        if sp and sp != "ucd/BidiTest.txt"
    )

    # External overlap scan against all frozen eval benchmarks & all existing runs/**/*.jsonl
    frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, scan_stats = scan_runs_repos_and_commits(
        exclude_run_dir=WAVE_NAME
    )
    w44_repos = {norm_repo(r["metadata"].get("oss_repo")) for r in all_rows} - {""}
    w44_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in all_rows} - {""}

    ext_frozen_repo_overlap = sorted(w44_repos & frozen_repos)
    ext_frozen_commit_overlap = sorted(w44_commits & frozen_commits)
    ext_all_repo_overlap = sorted(w44_repos & all_runs_repos)
    ext_all_commit_overlap = sorted(w44_commits & all_runs_commits)

    # AlienLangBench v1 exclusion check
    alien_hits: list[str] = []
    for r in all_rows:
        lang = str(r.get("language") or "").lower()
        repo = str(r["metadata"].get("oss_repo") or "").lower()
        tokens = set(re.split(r"[^a-z0-9]+", repo))
        for bad in BANNED_ALIEN_LANGS:
            if lang == bad or bad in tokens:
                alien_hits.append(f"{r['id']}:{lang}:{repo}")

    # 4-part repair package completeness check
    repair_ids: list[str] = []
    incomplete_repairs: list[str] = []
    for r in all_rows:
        rp = (r.get("verifier") or {}).get("repair_package")
        if rp is not None:
            repair_ids.append(r["id"])
            req_keys = ("failing_rev", "fixed_rev", "upstream_regression_test", "independent_follow_up_test")
            if not all(isinstance(rp.get(k), str) and rp.get(k).strip() for k in req_keys):
                incomplete_repairs.append(r["id"])

    # --- SFT Hygiene ---
    hygiene = audit_sft_hygiene(all_rows)

    # --- 100% Live Gold Pass + 100% Independent Negative Rejection ---
    print(f"[wave44] Live-auditing {len(all_rows)} rows (workers={workers})...", flush=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for res in pool.map(_verify_one_row, all_rows):
            results.append(res)

    gold_passed = sum(1 for r in results if r["gold_passed"])
    gold_failures = [{"id": r["id"], "track": r["track"], "error": r["gold_error"]} for r in results if not r["gold_passed"]]
    neg_rejected = sum(1 for r in results if r["all_neg_rejected"])
    neg_leaks = [{"id": r["id"], "track": r["track"], "neg_details": r["neg_details"]} for r in results if not r["all_neg_rejected"]]

    by_track_ver: dict[str, dict[str, int]] = {
        t: {"total": 0, "gold_passed": 0, "neg_rejected": 0} for t in ALL_TRACKS
    }
    for r in results:
        b = by_track_ver[r["track"]]
        b["total"] += 1
        if r["gold_passed"]:
            b["gold_passed"] += 1
        if r["all_neg_rejected"]:
            b["neg_rejected"] += 1

    # --- TmlV0Renderer 65K Dry-Run ---
    if skip_dry_run:
        dry_run: dict[str, Any] = {
            "passed": True,
            "skipped": True,
            "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
            "overall_max_tokens": 0,
        }
    else:
        print("[wave44] Running TmlV0Renderer 65K dry-run (effort=0.0)...", flush=True)
        dry_run = run_tml_v0_dry_run(train_p, eval_p)

    # --- Process & Workspace Size Hygiene ---
    procs_after = count_live_wave44_procs()
    zero_leaked_procs = (
        procs_after["postgres"] <= procs_before["postgres"]
        and procs_after["gst_launch"] <= procs_before["gst_launch"]
    )
    workspace_bytes = dir_total_bytes(target_dir)
    compact_artifacts_ok = workspace_bytes < MAX_WORKSPACE_BYTES

    by_track_split: dict[str, dict[str, int]] = {t: {"train": 0, "eval": 0} for t in ALL_TRACKS}
    by_lang_split: dict[str, dict[str, int]] = {}
    licenses: Counter[str] = Counter()
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            by_track_split[r["track"]][split_name] += 1
            by_lang_split.setdefault(r["language"], {"train": 0, "eval": 0})[split_name] += 1
            licenses[str(r["metadata"].get("oss_license") or "UNKNOWN")] += 1

    zero_leaks = not (
        global_family_overlap
        or per_track_family_overlap
        or subpath_overlap
        or ext_frozen_repo_overlap
        or ext_frozen_commit_overlap
        or ext_all_repo_overlap
        or ext_all_commit_overlap
        or alien_hits
    )

    passed = (
        100 <= len(train_rows) <= 135
        and 24 <= len(eval_rows) <= 36
        and all(by_track_split[t]["train"] >= 14 and by_track_split[t]["eval"] >= 4 for t in ALL_TRACKS)
        and gold_passed == len(all_rows)
        and neg_rejected == len(all_rows)
        and zero_leaks
        and not incomplete_repairs
        and len(repair_ids) >= 8
        and not build_errors
        and hygiene["passed"]
        and bool(dry_run.get("passed"))
        and zero_leaked_procs
        and compact_artifacts_ok
        and (verify_only or run_tmp_deleted)
    )

    audit = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "by_track": by_track_split,
            "by_language": by_lang_split,
            "four_part_repair_packages": len(repair_ids),
            "incomplete_repair_packages": incomplete_repairs,
        },
        "family_holdouts": {
            "train_family_count": len(train_families),
            "eval_family_count": len(eval_families),
            "global_train_eval_family_overlap": global_family_overlap,
            "per_track_family_overlap": per_track_family_overlap,
            "by_track": by_track_families,
        },
        "repos": {
            "total_unique_count": len(w44_repos),
            "repos": sorted(w44_repos),
            "licenses": dict(licenses),
        },
        "overlap": {
            "runs_scan": scan_stats,
            "train_eval_subpath_overlap": subpath_overlap,
            "external_frozen_eval_repo_overlap": ext_frozen_repo_overlap,
            "external_frozen_eval_commit_overlap": ext_frozen_commit_overlap,
            "external_all_runs_repo_overlap": ext_all_repo_overlap,
            "external_all_runs_commit_overlap": ext_all_commit_overlap,
            "alien_lang_bench_hits": alien_hits,
            "zero_leaks": zero_leaks,
        },
        "sft_hygiene": hygiene,
        "verification": {
            "gold_passed": gold_passed,
            "gold_total": len(all_rows),
            "gold_pass_rate": round(gold_passed / max(1, len(all_rows)), 4),
            "gold_failures": gold_failures[:15],
            "negative_rejected": neg_rejected,
            "negative_total": len(all_rows),
            "negative_rejection_rate": round(neg_rejected / max(1, len(all_rows)), 4),
            "negative_leaks": neg_leaks[:15],
            "by_track": by_track_ver,
        },
        "self_containment": {
            "invocation_tmpdir_deleted_before_audit": True if verify_only else run_tmp_deleted,
            "workspace_bytes": workspace_bytes,
            "workspace_mb": round(workspace_bytes / (1024 * 1024), 3),
            "max_workspace_mb": round(MAX_WORKSPACE_BYTES / (1024 * 1024), 1),
            "compact_artifacts_ok": compact_artifacts_ok,
        },
        "process_hygiene": {
            "before": procs_before,
            "after": procs_after,
            "zero_leaked_processes": zero_leaked_procs,
        },
        "tml_v0_dry_run": dry_run,
        "skipped_build_errors": build_errors,
    }

    if verify_only:
        tmp_audit = OUT_DIR / f".audit_{os.getpid()}.json"
        tmp_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(str(tmp_audit), str(AUDIT_PATH))
    else:
        assert stage_dir is not None
        (stage_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if passed:
            atomic_publish_staging(stage_dir, OUT_DIR)
            print(f"[wave44] Atomically published staged outputs into {OUT_DIR}", flush=True)
        else:
            print(
                f"[wave44] AUDIT FAILED — NOT publishing {stage_dir} into {OUT_DIR}. See {stage_dir / 'audit.json'}",
                flush=True,
            )

    print(
        f"[wave44] DONE passed={passed} zero_leaks={zero_leaks} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | "
        f"families={len(train_families)}tr/{len(eval_families)}ev (ov={len(global_family_overlap)}) | "
        f"gold={gold_passed}/{len(all_rows)} neg={neg_rejected}/{len(all_rows)} | "
        f"4part={len(repair_ids)} | dry_run={dry_run.get('passed')} max_tok={dry_run.get('overall_max_tokens')} | "
        f"size={round(workspace_bytes/(1024*1024), 2)}MB | procs_ok={zero_leaked_procs}",
        flush=True,
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Re-audit existing JSONLs in place without rebuilding.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel verification workers.")
    args = ap.parse_args(argv)
    audit = build_and_audit(
        verify_only=args.verify_only,
        skip_dry_run=args.skip_dry_run,
        workers=args.workers,
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
