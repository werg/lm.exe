#!/usr/bin/env python3
"""Wave 49 Harvester — Real-OSS Multi-Turn Bridge Strict-vs-DWIM & Fail-Closed Self-Healing Suite.

Builds, live-verifies, audits, and atomically publishes 109 live-verified real-OSS rows
(88 train + 21 strictly repo- & family-disjoint eval) across 66 unique permissive OSS repos
and 7 languages (Python, JavaScript, Go, Rust, C, Bash, SQL):
  - Track 49A (`wave49a-bridge-strict-vs-dwim`): 34 train (17 pairs) + 8 eval (4 pairs) = 42 Multi-Turn Bridge rows
  - Track 49B (`wave49b-three-way-boundary-calibration`): 27 train (9 triplets) + 6 eval (2 triplets) = 33 rows
  - Track 49C (`wave49c-api-drift-invariant-recovery`): 27 train + 7 eval = 34 rows

Outputs:
  - runs/wave49-dwim-self-healing-bridge/train.jsonl
  - runs/wave49-dwim-self-healing-bridge/eval.jsonl
  - runs/wave49-dwim-self-healing-bridge/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave49_dwim_bridge import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    EVAL_PATH,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SCHEMA_NAME,
    TRACK_49A,
    TRACK_49B,
    TRACK_49C,
    TRAIN_PATH,
    WAVE_NAME,
    audit_counterfactual_groups,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    dir_total_bytes,
    run_tml_v0_dry_run,
    verify_all_wave49_rows_live,
)
from wave49_track_a import build_track_49a_rows  # noqa: E402
from wave49_track_b import build_track_49b_rows  # noqa: E402
from wave49_track_c import build_track_49c_rows  # noqa: E402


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


def build_and_audit(
    *,
    verify_only: bool = False,
    skip_dry_run: bool = False,
    workers: int = 6,
) -> dict[str, Any]:
    t0 = time.monotonic()
    build_errors: list[dict[str, str]] = []
    stage_dir: Path | None = None
    run_tmpdir_deleted = True

    if verify_only:
        train_rows = _read_jsonl(TRAIN_PATH)
        eval_rows = _read_jsonl(EVAL_PATH)
        audit_target = AUDIT_PATH
    else:
        run_tmpdir = Path(tempfile.mkdtemp(prefix="wave49_run_"))
        train_rows = []
        eval_rows = []
        try:
            for label, fn in (
                (TRACK_49A, lambda: build_track_49a_rows(run_tmpdir)),
                (TRACK_49B, lambda: build_track_49b_rows(run_tmpdir)),
                (TRACK_49C, lambda: build_track_49c_rows(run_tmpdir)),
            ):
                print(f"[wave49] Building {label}...", flush=True)
                tr, ev, errs = fn()
                train_rows.extend(tr)
                eval_rows.extend(ev)
                build_errors.extend(errs)
                print(f"[wave49]   {label}: train={len(tr)} eval={len(ev)} errors={len(errs)}", flush=True)
        finally:
            shutil.rmtree(run_tmpdir, ignore_errors=True)
            run_tmpdir_deleted = not run_tmpdir.exists()
            print(f"[wave49] Deleted invocation tmpdir {run_tmpdir} (deleted={run_tmpdir_deleted}) BEFORE audit.", flush=True)

        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(stage_dir / "train.jsonl", train_rows)
        _write_jsonl(stage_dir / "eval.jsonl", eval_rows)
        audit_target = stage_dir / "audit.json"

    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # 1. Counts breakdown
    by_track: dict[str, dict[str, int]] = {}
    for trk in ALL_TRACKS:
        tn = sum(1 for r in train_rows if r.get("track") == trk)
        en = sum(1 for r in eval_rows if r.get("track") == trk)
        by_track[trk] = {"train": tn, "eval": en, "total": tn + en}

    by_mode = dict(sorted(Counter(str(r.get("mode") or "") for r in all_rows).items()))
    by_lang = dict(sorted(Counter(str(r.get("language") or "") for r in all_rows).items()))
    by_license = dict(sorted(Counter(str((r.get("metadata") or {}).get("oss_license") or "") for r in all_rows).items()))

    # 2. Strict Zero-Overlap & Disjointness Audit
    print("[wave49] Running zero-overlap & frozen-benchmark contamination audit...", flush=True)
    overlap = audit_zero_overlap(train_rows, eval_rows)

    # 3. Counterfactual Pair & Triplet Integrity Audit
    cf_audit = audit_counterfactual_groups(all_rows)

    # 4. SFT Hygiene Audit (zero synthetic <thinking> stubs)
    sft_hygiene = audit_sft_hygiene(all_rows)

    # 5. Live Verification (Bridge live gold+neg for 49A; sandbox live gold+neg for 49B/49C)
    print(f"[wave49] Running 100% live verification across {len(all_rows)} rows...", flush=True)
    verification = verify_all_wave49_rows_live(all_rows, workers=workers)

    # 6. OPSD Clean-Execution Oracle Hint Audit
    print("[wave49] Running OPSD privileged_teacher_hint & mechanistic_trace audit...", flush=True)
    opsd = audit_opsd_hints(all_rows)

    # 7. TmlV0Renderer 65K Tokenization Dry-Run
    if skip_dry_run:
        dry_run = {"passed": True, "skipped": True, "synthetic_thinking_rows": 0, "overall_max_tokens": 0}
    else:
        print("[wave49] Running TmlV0Renderer 65K tokenization dry-run...", flush=True)
        dry_run = run_tml_v0_dry_run(train_rows, eval_rows)

    ws_bytes = dir_total_bytes(stage_dir if stage_dir else OUT_DIR)
    passed = bool(
        len(build_errors) == 0
        and len(train_rows) >= 72
        and len(eval_rows) >= 18
        and overlap["passed"]
        and cf_audit["passed"]
        and sft_hygiene["passed"]
        and verification["passed"]
        and opsd["passed"]
        and dry_run["passed"]
        and ws_bytes <= MAX_WORKSPACE_BYTES
    )

    audit: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": bool(overlap["zero_leaks"]),
        "synthetic_thinking_rows": int(sft_hygiene["synthetic_thinking_rows"]),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "skipped_build_errors": build_errors,
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "unique_oss_repos": int(overlap["total_unique_repos"]),
            "unique_oss_commits": int(overlap["total_unique_commits"]),
            "by_track": by_track,
            "by_mode": by_mode,
            "by_language": by_lang,
            "by_license": by_license,
            "counterfactual_groups": cf_audit,
        },
        "overlap": overlap,
        "verification": verification,
        "opsd_privileged_hints": opsd,
        "sft_hygiene": sft_hygiene,
        "tml_v0_dry_run": dry_run,
        "self_containment": {
            "invocation_tmpdir_deleted_before_audit": run_tmpdir_deleted,
            "workspace_bytes": ws_bytes,
            "workspace_mb": round(ws_bytes / (1024 * 1024), 2),
            "max_workspace_mb": round(MAX_WORKSPACE_BYTES / (1024 * 1024), 2),
        },
    }

    audit_target.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if stage_dir is not None:
        if passed:
            _atomic_publish(stage_dir, OUT_DIR)
            print(f"[wave49] Atomically published to {OUT_DIR}", flush=True)
        else:
            print(f"[wave49] AUDIT FAILED — staging retained at {stage_dir}", file=sys.stderr, flush=True)

    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, live-verify, and audit Wave 49 dataset.")
    ap.add_argument("--verify-only", action="store_true", help="Re-verify existing published files without rebuilding.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run.")
    ap.add_argument("--workers", type=int, default=6, help="Parallel verification workers.")
    args = ap.parse_args()

    audit = build_and_audit(
        verify_only=args.verify_only,
        skip_dry_run=args.skip_dry_run,
        workers=args.workers,
    )
    print(json.dumps({
        "passed": audit["passed"],
        "zero_leaks": audit["zero_leaks"],
        "synthetic_thinking_rows": audit["synthetic_thinking_rows"],
        "counts": audit["counts"],
        "verification": {
            "passed": audit["verification"]["passed"],
            "gold_passed": audit["verification"]["gold_passed"],
            "gold_pass_rate": audit["verification"]["gold_pass_rate"],
            "negative_rejection_rate": audit["verification"]["negative_rejection_rate"],
        },
        "opsd_passed": audit["opsd_privileged_hints"]["passed"],
        "dry_run_passed": audit["tml_v0_dry_run"]["passed"],
        "elapsed_seconds": audit["elapsed_seconds"],
    }, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
