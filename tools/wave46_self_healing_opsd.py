#!/usr/bin/env python3
"""Wave 46 — Real-OSS Self-Healing, Messy-State Recovery & Buggy<->Fixed Teacher-Student OPSD Corpus.

Builds, verifies, audits, and atomically publishes 142 100%-real-OSS rows (112 train + 30 eval)
across 3 complementary tracks:
  - Track 46A (`wave46a-oss-buggy-fixed-pairs`): 48 train (24 pairs) + 12 eval (6 pairs) = 60 rows
      30 genuine upstream bugfix commits across 30 disjoint OSS repos and 8 languages
      (Python, JavaScript, Go, Rust, C/C++, Ruby, PHP, Shell), 4-part live verified, emitting
      linked counterfactual pairs (`shared pair_id`):
        * Branch A (`faithful_buggy_exec`): predict exact buggy outcome without hallucinating intent
        * Branch B (`self_healing_repair`): diagnose & heal + OPSD `<clean_reference_implementation>`
  - Track 46B (`wave46b-corrupted-state-self-healing`): 36 train (7 families) + 10 eval (3 held-out families) = 46 rows
      12 real upstream OSS conformance/corruption suites with strict family-level AND repo-level
      holdouts between train and eval (JSONTestSuite, yaml-test-suite, html5lib-tests, csv-spectrum,
      CleverCSV, pypng/PngSuite, klauspost/compress, tursodatabase/libsql vs held-out toml-test,
      go-git merge conflicts, shellcheck/Makefile/dotenv-org).
  - Track 46C (`wave46c-perf-leak-self-healing`): 28 train + 8 eval = 36 rows
      Real OSS performance-fix, O(N^2)->O(N), ReDoS backtracking, SQLite N+1 & missing-index,
      unclosed FD/resource-leak, and memory-bloat fixes across Python, JS, Go, Rust, C, SQLite, PHP,
      verified live with BOTH 100% semantic equivalence AND hard resource budgets.

Outputs (published atomically from `OUT_DIR/.staging_<pid>` ONLY after 100% audit pass):
  - runs/wave46-self-healing-opsd/train.jsonl
  - runs/wave46-self-healing-opsd/eval.jsonl
  - runs/wave46-self-healing-opsd/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave46_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SCHEMA_NAME,
    SWEBENCH_VERIFIED_REPOS,
    TRACK_46A,
    TRACK_46B,
    TRACK_46C,
    TRAIN_PATH,
    WAVE_NAME,
    atomic_publish_staging,
    audit_privileged_teacher_hints,
    audit_sft_hygiene,
    dir_total_bytes,
    make_run_tmpdir,
    norm_commit,
    norm_repo,
    run_tml_v0_dry_run,
    scan_runs_repos_and_commits,
)
from wave46_track_a import (  # noqa: E402
    VERIFIER_KIND_46A_FAITHFUL,
    VERIFIER_KIND_46A_REPAIR,
    build_track_46a_rows,
    make_track_46a_negatives,
    verify_track_46a_prediction,
)
from wave46_track_b import (  # noqa: E402
    VERIFIER_KIND_46B,
    build_track_46b_rows,
    make_track_46b_negatives,
    verify_track_46b_prediction,
)
from wave46_track_c import (  # noqa: E402
    VERIFIER_KIND_46C,
    build_track_46c_rows,
    make_track_46c_negatives,
    verify_track_46c_prediction,
)

ALL_VERIFIER_KINDS = (
    VERIFIER_KIND_46A_FAITHFUL,
    VERIFIER_KIND_46A_REPAIR,
    VERIFIER_KIND_46B,
    VERIFIER_KIND_46C,
)


def verify_wave46_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier dispatching across all 3 Wave 46 tracks."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind in (VERIFIER_KIND_46A_FAITHFUL, VERIFIER_KIND_46A_REPAIR):
        return verify_track_46a_prediction(row, pred_text)
    if kind == VERIFIER_KIND_46B:
        return verify_track_46b_prediction(row, pred_text)
    if kind == VERIFIER_KIND_46C:
        return verify_track_46c_prediction(row, pred_text)
    return {"passed": False, "error": f"unknown_verifier_kind:{kind}"}


def make_wave46_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate independent domain-specific negative predictions for any Wave 46 row."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind in (VERIFIER_KIND_46A_FAITHFUL, VERIFIER_KIND_46A_REPAIR):
        return make_track_46a_negatives(row)
    if kind == VERIFIER_KIND_46B:
        return make_track_46b_negatives(row)
    if kind == VERIFIER_KIND_46C:
        return make_track_46c_negatives(row)
    raise ValueError(f"Unknown Wave 46 verifier kind: {kind}")


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    trk = str(row["track"])
    gold_res = verify_wave46_prediction(row, pred_text=None)
    negs = make_wave46_negatives(row)
    neg_results: dict[str, bool] = {}
    for neg_name, neg_txt in negs.items():
        n_res = verify_wave46_prediction(row, pred_text=neg_txt)
        neg_results[neg_name] = not bool(n_res["passed"])
    return {
        "id": rid,
        "track": trk,
        "gold_passed": bool(gold_res["passed"]),
        "gold_error": str(gold_res.get("error") or ""),
        "all_neg_rejected": all(neg_results.values()),
        "neg_details": neg_results,
    }


def collect_all_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect all 3 Wave 46 tracks with fault-tolerant error isolation."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders = [
        (TRACK_46A, lambda: build_track_46a_rows(run_tmpdir)),
        (TRACK_46B, lambda: build_track_46b_rows(run_tmpdir)),
        (TRACK_46C, lambda: build_track_46c_rows(run_tmpdir)),
    ]
    for label, fn in builders:
        print(f"[wave46] Building {label}...", flush=True)
        try:
            tr, ev, errs = fn()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave46]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave46]   ERROR {label}: {exc}", flush=True)

    return train_rows, eval_rows, errors


def _collect_row_commits(row: dict[str, Any]) -> set[str]:
    meta = row.get("metadata") or {}
    out: set[str] = set()
    for k in ("oss_commit", "fixed_commit", "buggy_commit", "poor_commit"):
        c = norm_commit(meta.get(k))
        if c:
            out.add(c)
    return out


def build_and_audit(
    *,
    verify_only: bool = False,
    skip_dry_run: bool = False,
    workers: int = 6,
) -> dict[str, Any]:
    t_start = time.monotonic()
    build_errors: list[dict[str, str]] = []
    stage_dir: Path | None = None
    run_tmpdir: Path | None = None
    run_tmpdir_deleted = True

    if verify_only:
        train_p = TRAIN_PATH
        eval_p = EVAL_PATH
        audit_target = AUDIT_PATH
        train_rows = [json.loads(ln) for ln in train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in eval_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        run_tmpdir = make_run_tmpdir()
        try:
            train_rows, eval_rows, build_errors = collect_all_rows(run_tmpdir)
        finally:
            # Delete invocation-scoped temp dir BEFORE live verification to prove 100% self-containment!
            shutil.rmtree(run_tmpdir, ignore_errors=True)
            run_tmpdir_deleted = not run_tmpdir.exists()
            print(
                f"[wave46] Deleted invocation-scoped temp dir {run_tmpdir} (deleted={run_tmpdir_deleted}) BEFORE live audit.",
                flush=True,
            )

        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        train_p = stage_dir / "train.jsonl"
        eval_p = stage_dir / "eval.jsonl"
        audit_target = stage_dir / "audit.json"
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

    # --- 1. Overlap & Contamination Audit ---
    frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, scan_stats = scan_runs_repos_and_commits()
    w46_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in all_rows} - {""}
    w46_commits = set().union(*(_collect_row_commits(r) for r in all_rows)) if all_rows else set()

    frozen_repo_overlap = sorted(w46_repos & frozen_repos)
    all_runs_repo_overlap = sorted(w46_repos & all_runs_repos)
    swebench_repo_overlap = sorted(w46_repos & SWEBENCH_VERIFIED_REPOS)
    frozen_commit_overlap = sorted(w46_commits & frozen_commits)
    all_runs_commit_overlap = sorted(w46_commits & all_runs_commits)

    # Train vs Eval repo & commit disjointness across ALL tracks
    train_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in train_rows} - {""}
    eval_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in eval_rows} - {""}
    train_eval_repo_overlap = sorted(train_repos & eval_repos)

    train_commits = set().union(*(_collect_row_commits(r) for r in train_rows)) if train_rows else set()
    eval_commits = set().union(*(_collect_row_commits(r) for r in eval_rows)) if eval_rows else set()
    train_eval_commit_overlap = sorted(train_commits & eval_commits)

    # Track 46B strict family-level holdout
    tr_46b_fams = {r["family"] for r in train_rows if r["track"] == TRACK_46B}
    ev_46b_fams = {r["family"] for r in eval_rows if r["track"] == TRACK_46B}
    track_46b_family_overlap = sorted(tr_46b_fams & ev_46b_fams)

    # Cross-track repo disjointness
    track_repos: dict[str, set[str]] = {t: set() for t in ALL_TRACKS}
    for r in all_rows:
        rp = norm_repo((r.get("metadata") or {}).get("oss_repo"))
        if rp and r["track"] in track_repos:
            track_repos[r["track"]].add(rp)
    cross_track_repo_overlap: list[str] = []
    tlist = list(ALL_TRACKS)
    for i in range(len(tlist)):
        for j in range(i + 1, len(tlist)):
            ov = sorted(track_repos[tlist[i]] & track_repos[tlist[j]])
            for repo in ov:
                cross_track_repo_overlap.append(f"{tlist[i]}<->{tlist[j]}:{repo}")

    # Zero AlienLangBench v1 languages
    alien_hits = sorted(
        {
            f"{r['id']}:{r.get('language')}"
            for r in all_rows
            if str(r.get("language") or "").lower() in BANNED_ALIEN_LANGS
        }
    )

    # Track 46A linked counterfactual pair integrity
    pairs_46a: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        if r["track"] == TRACK_46A:
            pid = str(r.get("pair_id") or "")
            pairs_46a.setdefault(pid, []).append(r)
    bad_46a_pairs: list[str] = []
    for pid, grp in sorted(pairs_46a.items()):
        variants = {g.get("variant") for g in grp}
        splits = {g.get("split") for g in grp}
        if not pid or len(grp) != 2 or variants != {"faithful_buggy_exec", "self_healing_repair"} or len(splits) != 1:
            bad_46a_pairs.append(f"{pid}:n={len(grp)}:variants={sorted(str(v) for v in variants)}:splits={sorted(str(s) for s in splits)}")

    # --- 2. Live Self-Contained Gold + Negative Verification ---
    print(f"[wave46] Running live gold + negative verification on {len(all_rows)} rows (workers={workers})...", flush=True)
    ver_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_verify_one_row, r) for r in all_rows]
        for fut in concurrent.futures.as_completed(futs):
            ver_results.append(fut.result())

    gold_failures = [v for v in ver_results if not v["gold_passed"]]
    neg_leaks = [v for v in ver_results if not v["all_neg_rejected"]]
    gold_passed = len(all_rows) - len(gold_failures)
    neg_rejected = len(all_rows) - len(neg_leaks)

    # --- 3. SFT Hygiene + OPSD Priority 0 Teacher Hint Audit ---
    sft_hygiene = audit_sft_hygiene(all_rows)
    opsd_hints = audit_privileged_teacher_hints(all_rows)

    # --- 4. TmlV0Renderer 65K Dry-Run ---
    if skip_dry_run:
        tml_dry = {"passed": True, "skipped": True, "overall_max_tokens": 0, "synthetic_thinking_rows": 0}
    else:
        print("[wave46] Running TmlV0Renderer 65K dry-run...", flush=True)
        tml_dry = run_tml_v0_dry_run(train_p, eval_p, max_ctx=MAX_CTX_TOKENS)

    # --- 5. Workspace Size Check ---
    size_dir = stage_dir if stage_dir is not None else OUT_DIR
    workspace_bytes = dir_total_bytes(size_dir)

    by_track: dict[str, dict[str, int]] = {}
    for t in ALL_TRACKS:
        by_track[t] = {
            "train": sum(1 for r in train_rows if r["track"] == t),
            "eval": sum(1 for r in eval_rows if r["track"] == t),
            "total": sum(1 for r in all_rows if r["track"] == t),
        }
    by_lang = dict(sorted(Counter(str(r.get("language") or "") for r in all_rows).items()))
    by_variant = dict(sorted(Counter(str(r.get("variant") or "") for r in all_rows).items()))

    zero_leaks = (
        len(frozen_repo_overlap) == 0
        and len(all_runs_repo_overlap) == 0
        and len(swebench_repo_overlap) == 0
        and len(frozen_commit_overlap) == 0
        and len(all_runs_commit_overlap) == 0
        and len(train_eval_repo_overlap) == 0
        and len(train_eval_commit_overlap) == 0
        and len(track_46b_family_overlap) == 0
        and len(cross_track_repo_overlap) == 0
        and len(alien_hits) == 0
    )

    passed = (
        len(train_rows) >= 100
        and len(eval_rows) >= 24
        and len(build_errors) == 0
        and run_tmpdir_deleted
        and zero_leaks
        and len(bad_46a_pairs) == 0
        and gold_passed == len(all_rows)
        and neg_rejected == len(all_rows)
        and bool(sft_hygiene["passed"])
        and int(sft_hygiene["synthetic_thinking_rows"]) == 0
        and bool(opsd_hints["passed"])
        and bool(tml_dry["passed"])
        and workspace_bytes < MAX_WORKSPACE_BYTES
    )

    audit = {
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "skipped_build_errors": build_errors,
        "synthetic_thinking_rows": int(sft_hygiene["synthetic_thinking_rows"]),
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "unique_oss_repos": len(w46_repos),
            "unique_oss_commits": len(w46_commits),
            "by_track": by_track,
            "by_language": by_lang,
            "by_variant": by_variant,
            "track_46a_pairs": {
                "total_pairs": len(pairs_46a),
                "bad_pairs": bad_46a_pairs,
            },
            "track_46b_families": {
                "train_families": sorted(tr_46b_fams),
                "eval_families": sorted(ev_46b_fams),
            },
        },
        "overlap": {
            "scan_stats": scan_stats,
            "frozen_repo_overlap": frozen_repo_overlap,
            "all_runs_repo_overlap": all_runs_repo_overlap,
            "swebench_repo_overlap": swebench_repo_overlap,
            "frozen_commit_overlap": frozen_commit_overlap,
            "all_runs_commit_overlap": all_runs_commit_overlap,
            "train_eval_repo_overlap": train_eval_repo_overlap,
            "train_eval_commit_overlap": train_eval_commit_overlap,
            "track_46b_family_overlap": track_46b_family_overlap,
            "cross_track_repo_overlap": cross_track_repo_overlap,
            "alien_lang_hits": alien_hits,
        },
        "self_containment": {
            "invocation_tmpdir_deleted_before_audit": run_tmpdir_deleted,
            "workspace_bytes": workspace_bytes,
            "workspace_mb": round(workspace_bytes / (1024 * 1024), 2),
            "max_workspace_mb": round(MAX_WORKSPACE_BYTES / (1024 * 1024), 2),
        },
        "verification": {
            "total": len(all_rows),
            "gold_passed": gold_passed,
            "gold_pass_rate": round(gold_passed / max(1, len(all_rows)), 4),
            "gold_failures": gold_failures[:15],
            "negative_rejected": neg_rejected,
            "negative_rejection_rate": round(neg_rejected / max(1, len(all_rows)), 4),
            "negative_leaks": neg_leaks[:15],
        },
        "opsd_privileged_hints": opsd_hints,
        "sft_hygiene": sft_hygiene,
        "tml_v0_dry_run": tml_dry,
    }

    audit_target.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if stage_dir is not None:
        if passed:
            atomic_publish_staging(stage_dir, OUT_DIR)
            print(f"[wave46] Atomically published validated corpus to {OUT_DIR}", flush=True)
        else:
            print(
                f"[wave46] AUDIT FAILED — keeping staging at {stage_dir} (NOT publishing over {OUT_DIR})",
                flush=True,
            )

    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, verify, and audit Wave 46 Self-Healing & OPSD corpus.")
    ap.add_argument("--verify-only", action="store_true", help="Verify & audit existing runs/wave46-self-healing-opsd/ files.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run (debug only).")
    ap.add_argument("--workers", type=int, default=6, help="Parallel verification workers.")
    args = ap.parse_args()

    audit = build_and_audit(
        verify_only=args.verify_only,
        skip_dry_run=args.skip_dry_run,
        workers=args.workers,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
