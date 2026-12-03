#!/usr/bin/env python3
"""Wave 51 Builder — Comprehensive Code-as-Reasoning-Step (Self-Synthesized Computation & Problem-to-Answer) Suite.

Builds, live-verifies, audits, and atomically publishes 160 live-verified real-OSS rows
(128 train + 32 strictly disjoint held-out eval — exact 80/20 split) across 5 tracks:
  - Track 51A (`wave51a-real-data-analytics`):           28 train + 7 eval = 35 rows
  - Track 51B (`wave51b-algo-graph-combinatorics`):      28 train + 7 eval = 35 rows
  - Track 51C (`wave51c-scientific-geom-signal-calc`):   24 train + 6 eval = 30 rows
  - Track 51D (`wave51d-protocol-binary-parser-from-spec`): 24 train + 6 eval = 30 rows
  - Track 51E (`wave51e-bridge-spec-to-exec`):           24 train + 6 eval = 30 rows

Outputs:
  - runs/wave51-code-as-reasoning-step/train.jsonl
  - runs/wave51-code-as-reasoning-step/eval.jsonl
  - runs/wave51-code-as-reasoning-step/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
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

from wave51_code_as_reasoning import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    EVAL_PATH,
    OUT_DIR,
    SCHEMA_NAME,
    TRACK_51A,
    TRACK_51B,
    TRACK_51C,
    TRACK_51D,
    TRACK_51E,
    TRAIN_PATH,
    WAVE_NAME,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    run_tml_v0_dry_run,
    verify_all_wave51_rows_live,
)
from wave51_track_a import build_track_51a_rows  # noqa: E402
from wave51_track_b import build_track_51b_rows  # noqa: E402
from wave51_track_c import build_track_51c_rows  # noqa: E402
from wave51_track_d import build_track_51d_rows  # noqa: E402
from wave51_track_e import build_track_51e_rows  # noqa: E402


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
    workers: int = 4,
) -> dict[str, Any]:
    t0 = time.monotonic()
    stage_dir: Path | None = None

    if verify_only:
        train_rows = _read_jsonl(TRAIN_PATH)
        eval_rows = _read_jsonl(EVAL_PATH)
        audit_target = AUDIT_PATH
    else:
        train_rows = []
        eval_rows = []
        for label, fn in (
            (TRACK_51A, build_track_51a_rows),
            (TRACK_51B, build_track_51b_rows),
            (TRACK_51C, build_track_51c_rows),
            (TRACK_51D, build_track_51d_rows),
            (TRACK_51E, build_track_51e_rows),
        ):
            print(f"[wave51] Building {label}...", flush=True)
            tr, ev = fn()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            print(f"[wave51]   {label}: train={len(tr)} eval={len(ev)} total={len(tr) + len(ev)}", flush=True)

        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(stage_dir / "train.jsonl", train_rows)
        _write_jsonl(stage_dir / "eval.jsonl", eval_rows)
        audit_target = stage_dir / "audit.json"

    all_rows = [*train_rows, *eval_rows]
    dup_ids = sorted(k for k, v in Counter(r["id"] for r in all_rows).items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # 1. Counts & provenance breakdown
    by_track: dict[str, dict[str, int]] = {}
    for trk in ALL_TRACKS:
        tn = sum(1 for r in train_rows if r.get("track") == trk)
        en = sum(1 for r in eval_rows if r.get("track") == trk)
        by_track[trk] = {"train": tn, "eval": en, "total": tn + en}

    by_lang = dict(sorted(Counter(str(r.get("language") or "") for r in all_rows).items()))
    by_repo = dict(sorted(Counter(str((r.get("metadata") or {}).get("oss_repo") or "") for r in all_rows).items()))
    by_license = dict(sorted(Counter(str((r.get("metadata") or {}).get("oss_license") or "") for r in all_rows).items()))
    unique_sources = sorted({
        str((r.get("metadata") or {}).get("oss_source_key") or "")
        for r in all_rows
        if (r.get("metadata") or {}).get("oss_source_key")
    })

    # 2. Strict Zero-Overlap & Frozen-Eval Leakage Audit
    print("[wave51] Running zero-overlap & frozen-eval leakage audit...", flush=True)
    overlap = audit_zero_overlap(train_rows, eval_rows)

    # 3. SFT Hygiene Audit (zero synthetic <thinking> stubs)
    print("[wave51] Running SFT hygiene audit...", flush=True)
    sft_hygiene = audit_sft_hygiene(all_rows)

    # 4. 100% Live Gold + Negative Verification across all 5 tracks (including live Bridge replay!)
    print(f"[wave51] Running 100% live verification across {len(all_rows)} rows...", flush=True)
    verification = verify_all_wave51_rows_live(all_rows, workers=workers)

    # 5. OPSD `<mechanistic_trace>` & `spec_to_exec` `<source_oracle>` Audit
    print("[wave51] Running OPSD mechanistic_trace audit...", flush=True)
    opsd = audit_opsd_hints(all_rows)

    # 6. TmlV0Renderer 65K Tokenization Dry-Run
    if skip_dry_run:
        dry_run = {"passed": True, "skipped": True, "synthetic_thinking_rows": 0, "overall_max_tokens": 0}
    else:
        print("[wave51] Running TmlV0Renderer 65K tokenization dry-run...", flush=True)
        dry_run = run_tml_v0_dry_run(train_rows, eval_rows)

    passed = bool(
        len(train_rows) >= 120
        and len(eval_rows) >= 30
        and all(by_track[trk]["train"] > 0 and by_track[trk]["eval"] > 0 for trk in ALL_TRACKS)
        and overlap["passed"]
        and sft_hygiene["passed"]
        and verification["passed"]
        and opsd["passed"]
        and dry_run["passed"]
    )

    audit: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": bool(overlap["zero_leaks"]),
        "synthetic_thinking_rows": int(sft_hygiene["synthetic_thinking_rows"]),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "unique_oss_repos": len(by_repo),
            "unique_oss_sources": len(unique_sources),
            "by_track": by_track,
            "by_language": by_lang,
            "by_repo": by_repo,
            "by_license": by_license,
        },
        "source_provenance": {
            "unique_oss_sources": unique_sources,
            "unique_oss_repos": sorted(by_repo.keys()),
        },
        "overlap": overlap,
        "verification": verification,
        "opsd_privileged_hints": opsd,
        "sft_hygiene": sft_hygiene,
        "tml_v0_dry_run": dry_run,
    }

    audit_target.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if stage_dir is not None:
        if passed:
            _atomic_publish(stage_dir, OUT_DIR)
            print(f"[wave51] Atomically published to {OUT_DIR}", flush=True)
        else:
            print(f"[wave51] AUDIT FAILED — staging retained at {stage_dir}", file=sys.stderr, flush=True)

    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, live-verify, and audit Wave 51 dataset.")
    ap.add_argument("--verify-only", action="store_true", help="Re-verify published files without rebuilding.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Bridge verification workers.")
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
        "counts": {
            "train": audit["counts"]["train"],
            "eval": audit["counts"]["eval"],
            "total": audit["counts"]["total"],
            "unique_oss_repos": audit["counts"]["unique_oss_repos"],
            "unique_oss_sources": audit["counts"]["unique_oss_sources"],
            "by_track": audit["counts"]["by_track"],
        },
        "verification": {
            "passed": audit["verification"]["passed"],
            "gold_passed": audit["verification"]["gold_passed"],
            "gold_pass_rate": audit["verification"]["gold_pass_rate"],
            "negative_rejected": audit["verification"]["negative_rejected"],
            "negative_rejection_rate": audit["verification"]["negative_rejection_rate"],
        },
        "opsd_passed": audit["opsd_privileged_hints"]["passed"],
        "dry_run_passed": audit["tml_v0_dry_run"]["passed"],
        "elapsed_seconds": audit["elapsed_seconds"],
    }, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
