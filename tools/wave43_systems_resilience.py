#!/usr/bin/env python3
"""Wave 43 — Real-World Systems Resilience, Incremental Builds & Cross-Interface Harvest.

Builds, verifies, and audits 144 100%-real-OSS rows (112 train + 32 disjoint eval) balanced
across 4 complementary tracks (28 train + 8 eval per track):
  - Track 43A (`wave43a-restic-resilience`):
      Real `restic` v0.18.1 backup, live `SIGKILL`/`SIGINT` mid-flight interruption, stale lock
      inspection, unlock/repair/resume, `check --read-data`, and byte/mode/symlink-exact restore
      in linked happy vs interrupted counterfactual pairs.
  - Track 43B (`wave43b-ninja-incremental-builds`):
      Real 3-phase `ninja` + `gcc`/`g++` incremental builds across 13 pinned upstream C/C++ OSS
      projects (9 train + 4 disjoint eval): cold build, real edit (leaf `.c`/`.cpp`, selective `.h`
      via `-MMD -MF` depfiles, generated headers, `restat = 1` no-cascade generator, or `build.ninja`
      flag change) + `ninja -d explain`, no-op rebuild (`ninja: no work to do.`, 0 targets), and
      upstream unit tests.
  - Track 43C (`wave43c-fossil-cross-interface-sync`):
      Real `fossil` v2.28 managing TWO local SQLite repositories (`repo_a.fossil` & `repo_b.fossil`)
      with live local HTTP `fossil server` + live headless Chrome CDP (`BrowserUiLoopEnv`) across
      both CLI -> Browser UI -> HTTP Sync and Browser UI -> HTTP Sync -> CLI workflows, graded with
      multi-DB `dbByPath` comparison and live unsynced-change rejection.
  - Track 43D (`wave43d-sqlite-crash-wal-ioerr`):
      Real SQLite rollback-journal `SIGKILL` crash, WAL `SIGKILL` crash + `wal_checkpoint(TRUNCATE)`,
      `SQLITE_FULL` / OS `chmod` `SQLITE_READONLY` I/O-error recovery, and nested `SAVEPOINT` +
      `SQLITE_CONSTRAINT` partial rollback grounded in 36 distinct upstream `sqlite/sqlite/test/*.test`
      files, graded with `PRAGMA integrity_check`, `SqliteDbHost.snapshot(include_schema=True)`
      `__schema__` DDL preservation, and live post-recovery `IntegrityError` constraint enforcement.

Outputs:
  - runs/wave43-systems-resilience-cross-interface/train.jsonl
  - runs/wave43-systems-resilience-cross-interface/eval.jsonl
  - runs/wave43-systems-resilience-cross-interface/audit.json
  - runs/wave43-systems-resilience-cross-interface/screenshots/*.png
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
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

from wave43_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    CLONE_ROOT,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    OUT_DIR,
    SCHEMA_NAME,
    SCREENSHOTS_DIR,
    TRACK_43A,
    TRACK_43B,
    TRACK_43C,
    TRACK_43D,
    TRAIN_PATH,
    WAVE_NAME,
    audit_sft_hygiene,
    cleanup_tmp_wave43,
    count_live_wave43_procs,
    norm_commit,
    norm_repo,
    run_tml_v0_dry_run,
    scan_runs_repos_and_commits,
)
from wave43_track_a import (  # noqa: E402
    VERIFIER_KIND_43A,
    build_track_43a_rows,
    make_track_43a_negatives,
    verify_track_43a_prediction,
)
from wave43_track_b import (  # noqa: E402
    VERIFIER_KIND_43B,
    build_track_43b_rows,
    make_track_43b_negatives,
    verify_track_43b_prediction,
)
from wave43_track_c import (  # noqa: E402
    VERIFIER_KIND_43C,
    build_track_43c_rows,
    make_track_43c_negatives,
    verify_track_43c_prediction,
    verify_unsynced_live_rejection,
)
from wave43_track_d import (  # noqa: E402
    VERIFIER_KIND_43D,
    build_track_43d_rows,
    make_track_43d_negatives,
    verify_track_43d_prediction,
)

ALL_VERIFIER_KINDS = (
    VERIFIER_KIND_43A,
    VERIFIER_KIND_43B,
    VERIFIER_KIND_43C,
    VERIFIER_KIND_43D,
)


def verify_wave43_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier dispatching across all 4 Wave 43 tracks."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_43A:
        return verify_track_43a_prediction(row, pred_text)
    if kind == VERIFIER_KIND_43B:
        return verify_track_43b_prediction(row, pred_text)
    if kind == VERIFIER_KIND_43C:
        return verify_track_43c_prediction(row, pred_text)
    if kind == VERIFIER_KIND_43D:
        return verify_track_43d_prediction(row, pred_text)
    return {"passed": False, "error": f"unknown_verifier_kind:{kind}"}


def make_wave43_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate independent domain-specific negative predictions for any Wave 43 row."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_43A:
        return make_track_43a_negatives(row)
    if kind == VERIFIER_KIND_43B:
        return make_track_43b_negatives(row)
    if kind == VERIFIER_KIND_43C:
        return make_track_43c_negatives(row)
    if kind == VERIFIER_KIND_43D:
        return make_track_43d_negatives(row)
    raise ValueError(f"Unknown Wave 43 verifier kind: {kind}")


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    trk = str(row["track"])
    gold_res = verify_wave43_prediction(row, pred_text=None)
    negs = make_wave43_negatives(row)
    neg_results: dict[str, bool] = {}
    for neg_name, neg_txt in negs.items():
        n_res = verify_wave43_prediction(row, pred_text=neg_txt)
        neg_results[neg_name] = not bool(n_res["passed"])

    unsynced_rejected: bool | None = None
    if trk == TRACK_43C:
        u_res = verify_unsynced_live_rejection(row)
        unsynced_rejected = bool(u_res["rejected"])

    all_neg_rejected = all(neg_results.values()) and (unsynced_rejected is not False)
    return {
        "id": rid,
        "track": trk,
        "gold_passed": bool(gold_res["passed"]),
        "gold_error": str(gold_res.get("error") or ""),
        "all_neg_rejected": all_neg_rejected,
        "neg_details": neg_results,
        "unsynced_live_rejected": unsynced_rejected,
    }


def collect_all_rows(*, workers: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect all 4 tracks with fault-tolerant per-track and per-task error isolation."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders = [
        (TRACK_43A, lambda: build_track_43a_rows(workers=workers)),
        (TRACK_43B, build_track_43b_rows),
        (TRACK_43C, build_track_43c_rows),
        (TRACK_43D, build_track_43d_rows),
    ]
    for label, fn in builders:
        print(f"[wave43] Building {label}...", flush=True)
        try:
            tr, ev, errs = fn()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave43]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave43]   ERROR {label}: {exc}", flush=True)

    return train_rows, eval_rows, errors


def build_and_audit(
    *,
    verify_only: bool = False,
    cleanup_clones: bool = False,
    skip_dry_run: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    t_start = time.monotonic()
    procs_before = count_live_wave43_procs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    build_errors: list[dict[str, str]] = []
    if verify_only:
        train_rows = [json.loads(ln) for ln in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        if SCREENSHOTS_DIR.exists():
            shutil.rmtree(SCREENSHOTS_DIR)
        SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        train_rows, eval_rows, build_errors = collect_all_rows(workers=workers)
        with TRAIN_PATH.open("w", encoding="utf-8") as fh:
            for r in train_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with EVAL_PATH.open("w", encoding="utf-8") as fh:
            for r in eval_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # Delete `/tmp/wave43*` clones BEFORE live gold/negative verification to prove 100% self-containment!
    removed_tmp: list[str] = []
    if cleanup_clones:
        removed_tmp = cleanup_tmp_wave43()
        print(f"[wave43] Cleaned {len(removed_tmp)} /tmp/wave43* entries BEFORE live audit.", flush=True)
    leftover_tmp = [str(p) for p in sorted(Path("/tmp").glob("wave43*"))]

    # --- Overlap & Disjointness Audit ---
    frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, scan_stats = scan_runs_repos_and_commits()

    # Multi-repo tracks (43A, 43B, 43C) must be strictly repo-disjoint between train & eval and across tracks.
    # Single-upstream Track 43D (`sqlite/sqlite`) must be strictly subpath-disjoint (`test/*.test`) between train & eval.
    multi_train_repos = {
        norm_repo(r["metadata"]["oss_repo"]) for r in train_rows if r["track"] != TRACK_43D
    } - {""}
    multi_eval_repos = {
        norm_repo(r["metadata"]["oss_repo"]) for r in eval_rows if r["track"] != TRACK_43D
    } - {""}
    internal_multi_repo_overlap = sorted(multi_train_repos & multi_eval_repos)

    track_repos: dict[str, set[str]] = {t: set() for t in ALL_TRACKS}
    for r in all_rows:
        nr = norm_repo(r["metadata"].get("oss_repo"))
        if nr:
            track_repos[r["track"]].add(nr)
    cross_track_overlap: list[str] = []
    for i, t1 in enumerate(ALL_TRACKS):
        for t2 in ALL_TRACKS[i + 1 :]:
            for rep in sorted(track_repos[t1] & track_repos[t2]):
                cross_track_overlap.append(f"{t1}&{t2}:{rep}")

    d_train_subpaths = {str(r["metadata"].get("oss_subpath") or "") for r in train_rows if r["track"] == TRACK_43D}
    d_eval_subpaths = {str(r["metadata"].get("oss_subpath") or "") for r in eval_rows if r["track"] == TRACK_43D}
    track_43d_subpath_overlap = sorted((d_train_subpaths & d_eval_subpaths) - {""})

    w43_all_repos = {norm_repo(r["metadata"].get("oss_repo")) for r in all_rows} - {""}
    w43_all_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in all_rows} - {""}

    ext_frozen_repo_overlap = sorted(w43_all_repos & frozen_repos)
    ext_frozen_commit_overlap = sorted(w43_all_commits & frozen_commits)
    ext_all_repo_overlap = sorted(w43_all_repos & all_runs_repos)
    ext_all_commit_overlap = sorted(w43_all_commits & all_runs_commits)

    # AlienLangBench v1 exclusion check
    alien_hits: list[str] = []
    for r in all_rows:
        lang = str(r.get("language") or "").lower()
        repo = str(r["metadata"].get("oss_repo") or "").lower()
        tokens = set(re.split(r"[^a-z0-9]+", repo))
        for bad in BANNED_ALIEN_LANGS:
            if lang == bad or bad in tokens:
                alien_hits.append(f"{r['id']}:{lang}:{repo}")

    # Track 43A counterfactual pair integrity check
    pair_variants: dict[str, set[str]] = {}
    pair_splits: dict[str, set[str]] = {}
    pair_hashes: dict[str, set[str]] = {}
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            if r["track"] == TRACK_43A:
                pid = str(r.get("pair_id") or "")
                pair_variants.setdefault(pid, set()).add(str(r.get("variant") or ""))
                pair_splits.setdefault(pid, set()).add(split_name)
                pair_hashes.setdefault(pid, set()).add(str(r["metadata"].get("restored_tree_sha256") or ""))
    incomplete_pairs = sorted(
        pid
        for pid in pair_variants
        if len(pair_variants[pid]) != 2 or len(pair_splits[pid]) != 1 or len(pair_hashes[pid]) != 1
    )

    # --- SFT Hygiene Audit ---
    hygiene = audit_sft_hygiene(all_rows)

    # --- 100% Live Gold Pass + 100% Independent Negative Rejection ---
    # Run Tracks 43A/43B/43D in parallel, and Track 43C with bounded concurrency (2 Chrome workers)
    # so headless Chrome never contends for memory/ports.
    non_browser_rows = [r for r in all_rows if r["track"] != TRACK_43C]
    browser_rows = [r for r in all_rows if r["track"] == TRACK_43C]

    print(
        f"[wave43] Live-auditing {len(all_rows)} rows "
        f"(non-browser={len(non_browser_rows)} workers={workers}; browser={len(browser_rows)} workers=2)...",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for res in pool.map(_verify_one_row, non_browser_rows):
            results.append(res)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for res in pool.map(_verify_one_row, browser_rows):
            results.append(res)

    gold_passed = sum(1 for r in results if r["gold_passed"])
    gold_failures = [{"id": r["id"], "track": r["track"], "error": r["gold_error"]} for r in results if not r["gold_passed"]]
    neg_rejected = sum(1 for r in results if r["all_neg_rejected"])
    neg_leaks = [
        {"id": r["id"], "track": r["track"], "neg_details": r["neg_details"], "unsynced": r["unsynced_live_rejected"]}
        for r in results
        if not r["all_neg_rejected"]
    ]
    by_track_ver: dict[str, dict[str, int]] = {
        t: {"total": 0, "gold_passed": 0, "neg_rejected": 0} for t in ALL_TRACKS
    }
    unsynced_43c_total = 0
    unsynced_43c_rejected = 0
    for r in results:
        b = by_track_ver[r["track"]]
        b["total"] += 1
        if r["gold_passed"]:
            b["gold_passed"] += 1
        if r["all_neg_rejected"]:
            b["neg_rejected"] += 1
        if r["track"] == TRACK_43C:
            unsynced_43c_total += 1
            if r["unsynced_live_rejected"]:
                unsynced_43c_rejected += 1

    # --- TmlV0Renderer 65K Multimodal Dry-Run ---
    if skip_dry_run:
        dry_run: dict[str, Any] = {
            "passed": True,
            "skipped": True,
            "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
            "overall_max_tokens": 0,
            "total_images_hydrated": 0,
        }
    else:
        print("[wave43] Running TmlV0Renderer 65K multimodal dry-run (effort=0.0)...", flush=True)
        dry_run = run_tml_v0_dry_run(TRAIN_PATH, EVAL_PATH)

    procs_after = count_live_wave43_procs()
    zero_leaked_procs = (
        procs_after["chrome"] <= procs_before["chrome"]
        and procs_after["fossil"] <= procs_before["fossil"]
    )

    by_track_split: dict[str, dict[str, int]] = {t: {"train": 0, "eval": 0} for t in ALL_TRACKS}
    by_lang_split: dict[str, dict[str, int]] = {}
    licenses: Counter[str] = Counter()
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            by_track_split[r["track"]][split_name] += 1
            by_lang_split.setdefault(r["language"], {"train": 0, "eval": 0})[split_name] += 1
            licenses[str(r["metadata"].get("oss_license") or "UNKNOWN")] += 1

    zero_leaks = not (
        internal_multi_repo_overlap
        or cross_track_overlap
        or track_43d_subpath_overlap
        or ext_frozen_repo_overlap
        or ext_frozen_commit_overlap
        or ext_all_repo_overlap
        or ext_all_commit_overlap
        or alien_hits
    )

    passed = (
        len(train_rows) >= 100
        and len(eval_rows) >= 24
        and all(by_track_split[t]["train"] >= 24 and by_track_split[t]["eval"] >= 6 for t in ALL_TRACKS)
        and gold_passed == len(all_rows)
        and neg_rejected == len(all_rows)
        and unsynced_43c_rejected == unsynced_43c_total
        and zero_leaks
        and not incomplete_pairs
        and not build_errors
        and hygiene["passed"]
        and bool(dry_run.get("passed"))
        and zero_leaked_procs
        and (not cleanup_clones or len(leftover_tmp) == 0)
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
            "track_43a_pairs": {
                "total_pairs": len(pair_variants),
                "train_pairs": sum(1 for s in pair_splits.values() if s == {"train"}),
                "eval_pairs": sum(1 for s in pair_splits.values() if s == {"eval"}),
                "incomplete_or_divergent_pairs": incomplete_pairs,
            },
        },
        "repos": {
            "total_unique_count": len(w43_all_repos),
            "by_track": {t: sorted(track_repos[t]) for t in ALL_TRACKS},
            "licenses": dict(licenses),
        },
        "overlap": {
            "runs_scan": scan_stats,
            "train_eval_internal_repo_overlap": internal_multi_repo_overlap,
            "cross_track_repo_overlap": cross_track_overlap,
            "track_43d_train_eval_subpath_overlap": track_43d_subpath_overlap,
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
            "track_43c_unsynced_live_rejected": unsynced_43c_rejected,
            "track_43c_unsynced_live_total": unsynced_43c_total,
            "by_track": by_track_ver,
        },
        "self_containment": {
            "cleanup_clones_ran": cleanup_clones,
            "removed_tmp_count": len(removed_tmp),
            "leftover_tmp_wave43": leftover_tmp,
        },
        "process_hygiene": {
            "before": procs_before,
            "after": procs_after,
            "zero_leaked_processes": zero_leaked_procs,
        },
        "tml_v0_dry_run": dry_run,
        "skipped_build_errors": build_errors,
    }

    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[wave43] DONE passed={passed} zero_leaks={zero_leaks} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | "
        f"gold={gold_passed}/{len(all_rows)} neg={neg_rejected}/{len(all_rows)} "
        f"43c_unsync_rej={unsynced_43c_rejected}/{unsynced_43c_total} | "
        f"dry_run={dry_run.get('passed')} max_tok={dry_run.get('overall_max_tokens')} "
        f"imgs={dry_run.get('total_images_hydrated')} | leftover_tmp={len(leftover_tmp)}",
        flush=True,
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Re-audit existing JSONLs without rebuilding.")
    ap.add_argument(
        "--cleanup-clones",
        action="store_true",
        help="Delete /tmp/wave43* BEFORE live gold & negative verification to prove 100% self-containment.",
    )
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel verification workers for non-browser tracks.")
    args = ap.parse_args(argv)
    audit = build_and_audit(
        verify_only=args.verify_only,
        cleanup_clones=args.cleanup_clones,
        skip_dry_run=args.skip_dry_run,
        workers=args.workers,
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
