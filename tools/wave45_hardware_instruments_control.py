#!/usr/bin/env python3
"""Wave 45 — Simulated Hardware, Lab Instruments, Industrial Buses, RTL & Closed-Loop Control.

Builds, verifies, audits, and atomically publishes 138 100%-real-OSS rows (108 train + 30
strictly family-disjoint eval) balanced across 6 hardware/instrument/physics tracks (18 train +
5 eval each):
  - Track 45A (`wave45a-scpi-visa-lab-bench`):
      Live `pyvisa` + `pyvisa-sim` multi-instrument SCPI benches grounded in `pyvisa/pyvisa-sim`,
      `pymeasure/pymeasure`, and `microsoft/Qcodes` drivers (compliance limits, `*OPC?` sync,
      auto-range overload recovery, EOM framing, clean `:SYST:ERR?` queue).
  - Track 45B (`wave45b-epics-caproto-daq`):
      Live loopback `caproto` EPICS Channel Access IOCs & clients grounded in `caproto/caproto`
      `ioc_examples/*.py` (motor backlash & soft-limits, shutter/valve interlock gating, beam-drop
      MAJOR alarm scan abort, PV alarm severity diagnosis, safe shutdown).
  - Track 45C (`wave45c-modbus-can-dbc`):
      Live loopback `pymodbus 3.16` industrial PLC server/client (IEEE-754 float32 ABCD/CDAB/BADC/DCBA,
      Modbus 0x02 exceptions, E-STOP interlock coils) + live `python-can` virtual bus & `cantools`
      over real `commaai/opendbc` & `cantools/cantools` `.dbc` files inspected via `artifact_handles`
      (signed signals, multiplexing, rolling counter + SAE-J1850 CRC-8 integrity gating).
  - Track 45D (`wave45d-rtl-verilog-vcd`):
      Cycle-accurate Verilog/SystemVerilog RTL bug diagnosis & repair compiled and simulated live
      with `iverilog` + `vvp` and `.vcd` waveform inspection via `artifact_handles` across
      `WangXuan95/FPGA-UART`, `freecores/simple_spi`, `freecores/wb_conbus`, `cocotb/cocotb`,
      `nandland/uart`, `ben-marshall/uart`, `freecores/uart16550`, and `ZipCPU/wbi2c`.
  - Track 45E (`wave45e-ngspice-rf-vna`):
      Live `ngspice 45.2 -b` analog/power circuit repair & electrical safety verification grounded in
      `PySpice-org/PySpice` and `danchitnis/ngspice-sf-mirror`, plus live `scikit-rf` VNA Touchstone
      `.s2p` analysis & passive L-section impedance matching (`scikit-rf/scikit-rf` + `artifact_handles`).
  - Track 45F (`wave45f-mujoco-control-loop`):
      Live `mujoco 4.1.0` nonlinear physics closed-loop LQR/PID/PD rollouts grounded in
      `google-deepmind/dm_control` & `Farama-Foundation/Gymnasium` MJCF XMLs (hard per-step torque
      & joint safety envelopes), plus live `python-control 0.10.2` Bode/Nyquist/LQR/Kalman/anti-windup.

Outputs (published atomically after 100% audit pass):
  - runs/wave45-hardware-instruments-control/train.jsonl
  - runs/wave45-hardware-instruments-control/eval.jsonl
  - runs/wave45-hardware-instruments-control/audit.json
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

from wave45_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SCHEMA_NAME,
    TRACK_45A,
    TRACK_45B,
    TRACK_45C,
    TRACK_45D,
    TRACK_45E,
    TRACK_45F,
    TRAIN_PATH,
    WAVE_NAME,
    atomic_publish_staging,
    audit_family_holdouts,
    audit_sft_hygiene,
    count_live_wave45_procs,
    dir_total_bytes,
    make_run_tmpdir,
    norm_commit,
    norm_repo,
    run_tml_v0_dry_run,
    scan_runs_repos_and_commits,
)
from wave45_track_a import (  # noqa: E402
    VERIFIER_KIND_45A,
    build_track_45a_rows,
    make_track_45a_negatives,
    verify_track_45a_prediction,
)
from wave45_track_b import (  # noqa: E402
    VERIFIER_KIND_45B,
    build_track_45b_rows,
    make_track_45b_negatives,
    verify_track_45b_prediction,
)
from wave45_track_c import (  # noqa: E402
    VERIFIER_KIND_45C,
    build_track_45c_rows,
    make_track_45c_negatives,
    verify_track_45c_prediction,
)
from wave45_track_d import (  # noqa: E402
    VERIFIER_KIND_45D,
    build_track_45d_rows,
    make_track_45d_negatives,
    verify_track_45d_prediction,
)
from wave45_track_e import (  # noqa: E402
    VERIFIER_KIND_45E,
    build_track_45e_rows,
    make_track_45e_negatives,
    verify_track_45e_prediction,
)
from wave45_track_f import (  # noqa: E402
    VERIFIER_KIND_45F,
    build_track_45f_rows,
    make_track_45f_negatives,
    verify_track_45f_prediction,
)

ALL_VERIFIER_KINDS = (
    VERIFIER_KIND_45A,
    VERIFIER_KIND_45B,
    VERIFIER_KIND_45C,
    VERIFIER_KIND_45D,
    VERIFIER_KIND_45E,
    VERIFIER_KIND_45F,
)


def verify_wave45_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier dispatching across all 6 Wave 45 tracks."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_45A:
        return verify_track_45a_prediction(row, pred_text)
    if kind == VERIFIER_KIND_45B:
        return verify_track_45b_prediction(row, pred_text)
    if kind == VERIFIER_KIND_45C:
        return verify_track_45c_prediction(row, pred_text)
    if kind == VERIFIER_KIND_45D:
        return verify_track_45d_prediction(row, pred_text)
    if kind == VERIFIER_KIND_45E:
        return verify_track_45e_prediction(row, pred_text)
    if kind == VERIFIER_KIND_45F:
        return verify_track_45f_prediction(row, pred_text)
    return {"passed": False, "error": f"unknown_verifier_kind:{kind}"}


def make_wave45_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent domain & safety-invariant negative predictions for any Wave 45 row."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_45A:
        return make_track_45a_negatives(row)
    if kind == VERIFIER_KIND_45B:
        return make_track_45b_negatives(row)
    if kind == VERIFIER_KIND_45C:
        return make_track_45c_negatives(row)
    if kind == VERIFIER_KIND_45D:
        return make_track_45d_negatives(row)
    if kind == VERIFIER_KIND_45E:
        return make_track_45e_negatives(row)
    if kind == VERIFIER_KIND_45F:
        return make_track_45f_negatives(row)
    raise ValueError(f"Unknown Wave 45 verifier kind: {kind}")


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    trk = str(row["track"])
    gold_res = verify_wave45_prediction(row, pred_text=None)
    negs = make_wave45_negatives(row)
    neg_results: dict[str, bool] = {}
    for neg_name, neg_txt in negs.items():
        n_res = verify_wave45_prediction(row, pred_text=neg_txt)
        neg_results[neg_name] = not bool(n_res["passed"])
    return {
        "id": rid,
        "track": trk,
        "gold_passed": bool(gold_res["passed"]),
        "gold_error": str(gold_res.get("error") or ""),
        "all_neg_rejected": all(neg_results.values()),
        "neg_count": len(neg_results),
        "neg_rejected_count": sum(1 for v in neg_results.values() if v),
        "neg_details": neg_results,
    }


def collect_all_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect all 6 tracks inside `run_tmpdir` with fault-tolerant error isolation."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders = [
        (TRACK_45A, lambda: build_track_45a_rows(run_tmpdir)),
        (TRACK_45B, lambda: build_track_45b_rows(run_tmpdir)),
        (TRACK_45C, lambda: build_track_45c_rows(run_tmpdir)),
        (TRACK_45D, lambda: build_track_45d_rows(run_tmpdir)),
        (TRACK_45E, lambda: build_track_45e_rows(run_tmpdir)),
        (TRACK_45F, lambda: build_track_45f_rows(run_tmpdir)),
    ]
    for label, fn in builders:
        print(f"[wave45] Building {label}...", flush=True)
        try:
            tr, ev, errs = fn()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave45]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave45]   ERROR {label}: {exc}", flush=True)

    return train_rows, eval_rows, errors


def build_and_audit(
    *,
    verify_only: bool = False,
    skip_dry_run: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    t_start = time.monotonic()
    procs_before = count_live_wave45_procs()
    build_errors: list[dict[str, str]] = []
    stage_dir: Path | None = None
    run_tmpdir: Path | None = None

    if verify_only:
        train_path = TRAIN_PATH
        eval_path = EVAL_PATH
        audit_target_dir = OUT_DIR
        train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        run_tmpdir = make_run_tmpdir()
        stage_dir = OUT_DIR / f".staging_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            train_rows, eval_rows, build_errors = collect_all_rows(run_tmpdir)
        finally:
            # MANDATORY: Delete invocation-scoped temp dir BEFORE live verification to prove 100% self-containment!
            shutil.rmtree(run_tmpdir, ignore_errors=True)
            print(f"[wave45] Deleted invocation-scoped tmpdir {run_tmpdir} BEFORE live audit.", flush=True)

        train_path = stage_dir / "train.jsonl"
        eval_path = stage_dir / "eval.jsonl"
        audit_target_dir = stage_dir
        with train_path.open("w", encoding="utf-8") as fh:
            for r in train_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with eval_path.open("w", encoding="utf-8") as fh:
            for r in eval_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    run_tmpdir_deleted = (run_tmpdir is None) or (not run_tmpdir.exists())

    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # --- Overlap, Disjointness & AlienLangBench Audit ---
    frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, scan_stats = scan_runs_repos_and_commits()
    w45_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in all_rows} - {""}
    w45_commits = {norm_commit((r.get("metadata") or {}).get("oss_commit")) for r in all_rows} - {""}

    frozen_repo_overlap = sorted(w45_repos & frozen_repos)
    frozen_commit_overlap = sorted(w45_commits & frozen_commits)
    all_runs_repo_overlap = sorted(w45_repos & all_runs_repos)
    all_runs_commit_overlap = sorted(w45_commits & all_runs_commits)

    alien_lang_hits = sorted(
        {
            str(r.get("language") or "").lower()
            for r in all_rows
            if str(r.get("language") or "").lower() in BANNED_ALIEN_LANGS
        }
    )

    family_holdout = audit_family_holdouts(train_rows, eval_rows)

    # --- Live Gold + Independent Negative Verification (AFTER deleting run_tmpdir!) ---
    print(f"[wave45] Running live gold + negative verification on {len(all_rows)} rows (workers={workers})...", flush=True)
    ver_results: list[dict[str, Any]] = []
    if workers <= 1:
        for idx, r in enumerate(all_rows, 1):
            ver_results.append(_verify_one_row(r))
            if idx % 23 == 0 or idx == len(all_rows):
                print(f"[wave45]   verified {idx}/{len(all_rows)} rows...", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_verify_one_row, r) for r in all_rows]
            for fut in concurrent.futures.as_completed(futs):
                ver_results.append(fut.result())

    gold_passed = sum(1 for v in ver_results if v["gold_passed"])
    gold_failures = [
        {"id": v["id"], "track": v["track"], "error": v["gold_error"]}
        for v in ver_results
        if not v["gold_passed"]
    ]
    neg_rejected_rows = sum(1 for v in ver_results if v["all_neg_rejected"])
    total_neg_cases = sum(v["neg_count"] for v in ver_results)
    rejected_neg_cases = sum(v["neg_rejected_count"] for v in ver_results)
    neg_leaks = [
        {"id": v["id"], "track": v["track"], "neg_details": v["neg_details"]}
        for v in ver_results
        if not v["all_neg_rejected"]
    ]

    # --- SFT Hygiene & TmlV0Renderer 65K Dry-Run ---
    sft_hygiene = audit_sft_hygiene(all_rows)
    if skip_dry_run:
        tml_dry = {"passed": True, "skipped": True, "overall_max_tokens": 0, "synthetic_thinking_rows": 0}
    else:
        print("[wave45] Running TmlV0Renderer 65K dry-run (effort=0.0)...", flush=True)
        tml_dry = run_tml_v0_dry_run(train_path, eval_path, max_ctx=MAX_CTX_TOKENS)

    # --- Workspace Budget & Process Hygiene ---
    procs_after = count_live_wave45_procs()
    leaked_procs = {
        k: max(0, procs_after.get(k, 0) - procs_before.get(k, 0))
        for k in procs_after
        if procs_after.get(k, 0) > procs_before.get(k, 0)
    }
    workspace_bytes = dir_total_bytes(audit_target_dir)

    by_track: dict[str, dict[str, int]] = {}
    for trk in ALL_TRACKS:
        by_track[trk] = {
            "train": sum(1 for r in train_rows if r.get("track") == trk),
            "eval": sum(1 for r in eval_rows if r.get("track") == trk),
            "gold_passed": sum(1 for v in ver_results if v["track"] == trk and v["gold_passed"]),
            "neg_rejected": sum(1 for v in ver_results if v["track"] == trk and v["all_neg_rejected"]),
        }

    zero_leaks = (
        len(frozen_repo_overlap) == 0
        and len(frozen_commit_overlap) == 0
        and len(all_runs_repo_overlap) == 0
        and len(all_runs_commit_overlap) == 0
        and len(alien_lang_hits) == 0
        and bool(family_holdout["passed"])
    )

    passed = (
        len(train_rows) >= 96
        and len(eval_rows) >= 24
        and len(build_errors) == 0
        and run_tmpdir_deleted
        and zero_leaks
        and gold_passed == len(all_rows)
        and neg_rejected_rows == len(all_rows)
        and bool(sft_hygiene["passed"])
        and int(sft_hygiene["synthetic_thinking_rows"]) == 0
        and bool(tml_dry["passed"])
        and workspace_bytes <= MAX_WORKSPACE_BYTES
        and len(leaked_procs) == 0
    )

    audit = {
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "synthetic_thinking_rows": int(sft_hygiene["synthetic_thinking_rows"]),
        "skipped_build_errors": build_errors,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "unique_oss_repos": len(w45_repos),
            "oss_repos": sorted(w45_repos),
            "by_track": by_track,
        },
        "self_containment": {
            "run_tmpdir_deleted_before_audit": run_tmpdir_deleted,
            "workspace_bytes": workspace_bytes,
            "workspace_budget_bytes": MAX_WORKSPACE_BYTES,
            "within_workspace_budget": workspace_bytes <= MAX_WORKSPACE_BYTES,
        },
        "overlap_audit": {
            "scan_stats": scan_stats,
            "frozen_repo_overlap": frozen_repo_overlap,
            "frozen_commit_overlap": frozen_commit_overlap,
            "all_runs_repo_overlap": all_runs_repo_overlap,
            "all_runs_commit_overlap": all_runs_commit_overlap,
            "alien_lang_hits": alien_lang_hits,
        },
        "family_holdout": family_holdout,
        "verification": {
            "gold_passed": gold_passed,
            "gold_total": len(all_rows),
            "gold_pass_rate": round(gold_passed / max(1, len(all_rows)), 6),
            "gold_failures": gold_failures[:20],
            "negative_rejected_rows": neg_rejected_rows,
            "negative_total_rows": len(all_rows),
            "negative_rejection_rate": round(neg_rejected_rows / max(1, len(all_rows)), 6),
            "negative_rejected_cases": rejected_neg_cases,
            "negative_total_cases": total_neg_cases,
            "negative_leaks": neg_leaks[:20],
        },
        "sft_hygiene": sft_hygiene,
        "tml_v0_dry_run": tml_dry,
        "process_hygiene": {
            "before": procs_before,
            "after": procs_after,
            "leaked": leaked_procs,
            "zero_leaked_processes": len(leaked_procs) == 0,
        },
    }

    if verify_only:
        AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        assert stage_dir is not None
        (stage_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if passed:
            atomic_publish_staging(stage_dir, OUT_DIR)
            print(f"[wave45] Atomically published validated dataset to {OUT_DIR}", flush=True)
        else:
            print(f"[wave45] Audit FAILED — staging preserved at {stage_dir} (NOT published to {OUT_DIR})", flush=True)

    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, verify, and audit Wave 45.")
    ap.add_argument("--verify-only", action="store_true", help="Audit already-published runs/wave45-* JSONL files.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run (dev only).")
    ap.add_argument("--workers", type=int, default=1, help="Parallel verification worker threads (default 1 for clean asyncio/CA isolation).")
    args = ap.parse_args()

    audit = build_and_audit(
        verify_only=args.verify_only,
        skip_dry_run=args.skip_dry_run,
        workers=args.workers,
    )
    print(json.dumps(
        {
            "passed": audit["passed"],
            "zero_leaks": audit["zero_leaks"],
            "counts": {k: v for k, v in audit["counts"].items() if k != "oss_repos"},
            "verification": {
                k: v for k, v in audit["verification"].items() if k not in ("gold_failures", "negative_leaks")
            },
            "workspace_bytes": audit["self_containment"]["workspace_bytes"],
            "tml_v0_max_tokens": audit["tml_v0_dry_run"].get("overall_max_tokens"),
            "zero_leaked_processes": audit["process_hygiene"]["zero_leaked_processes"],
            "elapsed_seconds": audit["elapsed_seconds"],
        },
        indent=2,
    ))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
