#!/usr/bin/env python3
"""Stage 12 Wave 12 Part 1 — Copyleft / GPL / LGPL / AGPL / MPL / EPL Real-World OSS Giants
(`runs/stage12-wave12-copyleft-giants/`, 22 tasks: 16 train / 6 dev).

Mines, builds, and 100% natively verifies 22 brand-new real copyleft OSS tasks across
22 unique pinned-SHA copyleft OSS giants (ZERO overlap across ALL existing `runs/*` pools):

  - Track 12A (`9` train / `3` dev = `12` tasks, `NumericalOptLoopEnv`, ZERO algorithmic hints):
      Real copyleft scientific, solver, CAD, physics, DSP & optimization OSS giants
      (`ampl/gsl`, `FFTW/fftw3`, `solvespace/solvespace`, `CGAL/cgal`, `eigenteam/eigen-git-mirror`,
      `coin-or/Ipopt`, `gromacs/gromacs`, `ElmerCSC/elmerfem`, `gnu-octave/octave`,
      `FreeCAD/FreeCAD`, `dealii/dealii`, `Ultimaker/CuraEngine`).
      All 12 verified with `gold_score >= 1.25` and `100% NEG REJECT`.

  - Track 12B (`7` train / `3` dev = `10` tasks, `TransformRepoEnv`, 45-85 real source files):
      * 4 chained 2-3 window `context.handover` mega-repo refactors (`TinyCC/tinycc`,
        `ccache/ccache`, `RsyncProject/rsync`, `radareorg/radare2`)
      * 3 Futamura F2/F3 partial evaluation / specializer tasks (`gitgnu/gnu_bash`,
        `gitgnu/gnu_gawk`, `gitgnu/gnu_guile`)
      * 3 disjoint cross-language ports (`akimd/bison` C->Rust, `FFmpeg/FFmpeg` C->Go,
        `isc-projects/bind9` C->Python)
      All 10 verified `GOLD PASS`, `NEG REJECT`, and live chained `context.handover`.

Deliverables:
  - `runs/stage12-wave12-copyleft-giants/vloop_train.jsonl` (16 tasks)
  - `runs/stage12-wave12-copyleft-giants/vloop_dev.jsonl`   (6 tasks)
  - `runs/stage12-wave12-copyleft-giants/manifest_part1.json`

Hard resource guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse temp clones deleted immediately in `try/finally` (< 150 MiB temp disk)
  - Peak RSS < 1.5 GiB (`1536 MiB`), final output directory < 25 MiB
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage12_wave12_part1_common import (  # noqa: E402
    COPYLEFT_LICENSES,
    LINEAGE,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OUT_DIR,
    audit_global_zero_leakage,
    audit_track12a_zero_hints,
    dir_size_mib,
    get_peak_temp_disk_mib,
    load_wave12_leakage_index,
    make_gold_and_neg_plans,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_jsonl,
)
from stage12_wave12_track_12a import ALL_12A_SPECS, mine_track_12a  # noqa: E402
from stage12_wave12_track_12b import ALL_12B_SPECS, mine_track_12b  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_disk_reload(out_dir: Path, global_index: dict[str, dict[str, set[str]]]) -> dict[str, Any]:
    """Independently reload `vloop_train.jsonl` and `vloop_dev.jsonl` from disk and re-verify all 22 tasks."""
    print("\n=== [Independent Disk-Reload Verification] Reloading 22 tasks from disk ===", flush=True)
    tr_path = out_dir / "vloop_train.jsonl"
    dv_path = out_dir / "vloop_dev.jsonl"
    train_rows = [json.loads(line) for line in tr_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in dv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(train_rows) == 16, f"Expected 16 train rows on disk, got {len(train_rows)}"
    assert len(dev_rows) == 6, f"Expected 6 dev rows on disk, got {len(dev_rows)}"

    # Build gold-file lookup directly from spec definitions by task ID
    spec_by_tid: dict[str, dict[str, Any]] = {}
    for fn in ALL_12A_SPECS:
        sp = fn()
        tid = f"s12-w12-t12a-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "12a", "sp": sp}
    for fn in ALL_12B_SPECS:
        sp = fn()
        tid = f"s12-w12-t12b-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "12b", "sp": sp}

    all_rows = train_rows + dev_rows
    gold_pass = 0
    neg_reject = 0
    min_12a_score = 999.0
    max_12a_score = 0.0
    reload_results: list[dict[str, Any]] = []

    for i, row in enumerate(all_rows, 1):
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        assert row["oss_license"] in COPYLEFT_LICENSES, f"{tid}: non-copyleft license {row['oss_license']}"
        assert len(row["oss_commit"]) == 40, f"{tid}: bad commit SHA {row['oss_commit']}"

        # Verify workspace tar artifact exists on disk and matches recorded SHA256
        v = row["verifier"]
        ws_tar = out_dir / v["workspace_tar_gz"] if not Path(v["workspace_tar_gz"]).is_absolute() else Path(v["workspace_tar_gz"])
        if not ws_tar.is_file():
            ws_tar = REPO_ROOT / v["workspace_tar_gz"]
        assert ws_tar.is_file(), f"{tid}: missing workspace tar {v['workspace_tar_gz']}"
        actual_sha = _file_sha256(ws_tar)
        assert actual_sha == row["workspace_tar_sha256"], f"{tid}: tar sha256 mismatch!"

        entry = spec_by_tid[tid]
        sp = entry["sp"]
        if entry["kind"] == "12a":
            starter_full = {**sp["starter"], **sp["locked_driver"]}
            gold_full = {**sp["gold"], **sp["locked_driver"]}
            read_files = [f"dst://{k}" for k in starter_full.keys()]
            changed_gold = {f"dst://{k}": val for k, val in gold_full.items() if starter_full.get(k) != val}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files,
                gold_files=changed_gold,
                think_inspect=f"Inspect dst:// workspace for {tid}.",
                think_design=sp["think_design"],
                think_verify="Run public verification suite.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"] and gr["score"] >= 1.25, f"{tid}: disk-reload GOLD score {gr['score']} < 1.25"
            assert not nr["passed"], f"{tid}: disk-reload NEG unexpectedly passed"
            min_12a_score = min(min_12a_score, gr["score"])
            max_12a_score = max(max_12a_score, gr["score"])
        else:
            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            ho_windows = int(sp.get("handover_windows", 2))
            gold_plan = [
                {"thinking": "Map mega-repo layout.", "tool": "repo.atlas", "args": {"root": "src://"}},
                {"thinking": "Read starter files.", "parallel_reads": read_files},
                {"thinking": "Hand over to Window 2.", "tool": "context.handover", "args": {"state": f"Ready to implement {sp['edit_files']}."}},
                {"thinking": "Write implementation.", "write_files": write_files},
            ]
            if ho_windows >= 3:
                gold_plan.append({"thinking": "Hand over to Window 3.", "tool": "context.handover", "args": {"state": "Run final tests and submit."}})
            gold_plan.extend([
                {"thinking": "Verify public tests.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Submit verified implementation.", "submit": f"Completed {tid}."},
            ])
            neg_plan = [{"thinking": "Submit unmodified starter.", "submit": "Unmodified starter."}]
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=16)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"], f"{tid}: disk-reload GOLD failed"
            assert not nr["passed"], f"{tid}: disk-reload NEG unexpectedly passed"

        gold_pass += 1
        neg_reject += 1
        reload_results.append({
            "id": tid,
            "env_type": row["env_type"],
            "gold_score": round(gr["score"], 4),
            "neg_score": round(nr["score"], 4),
        })
        print(
            f"  [RELOAD {i:02d}/22] {tid:48s} GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB",
            flush=True,
        )
        gc.collect()

    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, [], global_index=global_index)
    assert leak_audit["passed"], f"Disk-reload zero-leakage audit failed: {leak_audit}"
    hint_audit = audit_track12a_zero_hints(all_rows)
    assert hint_audit["passed"], f"Disk-reload zero-hint audit failed: {hint_audit}"

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    return {
        "passed": True,
        "gold_passed": gold_pass,
        "gold_total": len(all_rows),
        "neg_rejected": neg_reject,
        "neg_total": len(all_rows),
        "track12a_min_gold_score": round(min_12a_score, 4),
        "track12a_max_gold_score": round(max_12a_score, 4),
        "leak_audit_passed": leak_audit["passed"],
        "hint_audit_passed": hint_audit["passed"],
        "results": reload_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage12_wave12_leak_check.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--only-track", choices=["12a", "12b"], default=None)
    ap.add_argument("--verify-only", action="store_true", help="Only run independent disk-reload verification on existing JSONLs")
    ap.add_argument("--skip-reload-verify", action="store_true", help="Skip the post-write disk-reload re-verification pass")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave12_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.verify_only:
        res = verify_disk_reload(out_dir, global_index)
        print(
            f"\n[VERIFY-ONLY COMPLETE] {res['gold_passed']}/{res['gold_total']} GOLD PASS, "
            f"{res['neg_rejected']}/{res['neg_total']} NEG REJECT, "
            f"12A scores=[{res['track12a_min_gold_score']:.3f}, {res['track12a_max_gold_score']:.3f}], "
            f"leaks=0, hints=0, RSS={rss_mib():.1f} MiB",
            flush=True,
        )
        return 0

    if args.only_track is not None:
        if args.only_track == "12a":
            vtr, vdv, lg = mine_track_12a(used_repos, out_dir)
            ha = audit_track12a_zero_hints(vtr + vdv)
            assert ha["passed"], f"Track 12A zero-hint audit failed: {ha}"
            print(f"[SMOKE 12A] train={len(vtr)} dev={len(vdv)} min_score={min(x['gold_score'] for x in lg):.3f} RSS={rss_mib():.1f} MiB", flush=True)
        else:
            vtr, vdv, lg = mine_track_12b(used_repos, out_dir)
            print(f"[SMOKE 12B] train={len(vtr)} dev={len(vdv)} RSS={rss_mib():.1f} MiB", flush=True)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0

    # Clean artifact store for fresh reproducible build
    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)

    print("[2/5] Mining and 100%-verifying Track 12A (12) + Track 12B (10) = 22 copyleft OSS tasks...", flush=True)
    tr_12a, dv_12a, log_12a = mine_track_12a(used_repos, out_dir)
    gc.collect()
    tr_12b, dv_12b, log_12b = mine_track_12b(used_repos, out_dir)
    gc.collect()

    vloop_train = tr_12a + tr_12b
    vloop_dev = dv_12a + dv_12b
    all_rows = vloop_train + vloop_dev
    all_logs = log_12a + log_12b

    assert len(tr_12a) == 9 and len(dv_12a) == 3, f"12A split mismatch: {len(tr_12a)}/{len(dv_12a)}"
    assert len(tr_12b) == 7 and len(dv_12b) == 3, f"12B split mismatch: {len(tr_12b)}/{len(dv_12b)}"
    assert len(vloop_train) == 16 and len(vloop_dev) == 6, f"Total split mismatch: {len(vloop_train)}/{len(vloop_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage & Track 12A zero-hint audits...", flush=True)
    leak_audit = audit_global_zero_leakage(vloop_train, vloop_dev, [], global_index=global_index)
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track12a_zero_hints(all_rows)
    if not hint_audit["passed"]:
        raise RuntimeError(f"ZERO-HINT / ZERO-BUG AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(x["oss_repo"]) for x in all_logs}
    sha_set = {x["oss_commit"] for x in all_logs}
    assert len(repo_set) == 22, f"Expected 22 unique copyleft repos, got {len(repo_set)}"
    assert len(sha_set) == 22, f"Expected 22 unique pinned SHAs, got {len(sha_set)}"
    for x in all_logs:
        assert x["oss_license"] in COPYLEFT_LICENSES, f"Non-copyleft license: {x}"
        assert x["gold_passed"] and x["neg_rejected"], f"Incomplete verification: {x}"
    for x in log_12a:
        assert x["gold_score"] >= 1.25, f"12A score < 1.25: {x}"

    print("[4/5] Writing vloop_train.jsonl (16), vloop_dev.jsonl (6) & manifest_part1.json...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    file_hashes = {
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vloop_train),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vloop_dev),
    }

    disk_reload_summary: dict[str, Any] = {"skipped": True}
    if not args.skip_reload_verify:
        disk_reload_summary = verify_disk_reload(out_dir, global_index)

    peak_rss = round(rss_mib(), 1)
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    manifest = {
        "suite": "stage12-wave12-copyleft-giants-part1",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "peak_temp_disk_mib": peak_tmp,
        "max_temp_disk_guardrail_mib": MAX_TEMP_DISK_MIB,
        "counts": {
            "total_tasks": 22,
            "train_total": 16,
            "dev_total": 6,
            "unique_copyleft_repos": len(repo_set),
            "by_file": {
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
            },
            "by_track": {
                "12A_copyleft_scientific_numopt_vloop": {"train": len(tr_12a), "dev": len(dv_12a), "total": len(log_12a)},
                "12B_copyleft_megarepo_handover_selfspec_vloop": {"train": len(tr_12b), "dev": len(dv_12b), "total": len(log_12b)},
            },
            "by_operator": dict(Counter(r["operator"] for r in all_rows)),
            "by_language": dict(Counter(r["language"] for r in all_rows)),
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "track12a_min_gold_score": min(x["gold_score"] for x in log_12a),
            "track12a_max_gold_score": max(x["gold_score"] for x in log_12a),
            "track12b_min_packed_files": min(x["file_count"] for x in log_12b),
            "track12b_max_packed_files": max(x["file_count"] for x in log_12b),
            "track12b_handover_tasks": sum(1 for x in log_12b if x.get("handover_count", 0) >= 1),
            "disk_reload_verification": disk_reload_summary,
        },
        "leak_check": leak_audit,
        "zero_hint_audit": hint_audit,
        "licenses": dict(Counter(x["oss_license"] for x in all_logs)),
        "repos": [
            {
                "id": x["id"],
                "track": x["track"],
                "split": x["split"],
                "env_type": x["env_type"],
                "language": x["language"],
                "oss_repo": x["oss_repo"],
                "oss_commit": x["oss_commit"],
                "oss_license": x["oss_license"],
                "file_count": x["file_count"],
                "upstream_source_files": x["upstream_source_files"],
                "gold_score": x["gold_score"],
                "neg_rejected": x["neg_rejected"],
            }
            for x in all_logs
        ],
        "sha256": file_hashes,
        "verification_log": all_logs,
    }
    manifest_path = out_dir / "manifest_part1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    disk_mib = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = disk_mib
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if disk_mib >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Output directory size {disk_mib} MiB exceeded strict guardrail {MAX_OUT_DISK_MIB} MiB")

    print(
        f"\n[5/5] STAGE 12 WAVE 12 PART 1 COMPLETE!\n"
        f"  Output dir  : {out_dir}\n"
        f"  Disk size   : {disk_mib:.2f} MiB (< {MAX_OUT_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak tmp    : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS    : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Tasks       : 22 (16 train / 6 dev) across 22 unique copyleft OSS giants\n"
        f"  Track 12A   : 9/3 NumericalOptLoopEnv (scores=[{manifest['verification']['track12a_min_gold_score']:.3f}, {manifest['verification']['track12a_max_gold_score']:.3f}])\n"
        f"  Track 12B   : 7/3 TransformRepoEnv (files=[{manifest['verification']['track12b_min_packed_files']}, {manifest['verification']['track12b_max_packed_files']}])\n"
        f"  Verification: {manifest['verification']['gold_passed']}/22 GOLD PASS, {manifest['verification']['neg_rejected']}/22 NEG REJECT\n"
        f"  Leak check  : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, overlaps={leak_audit.get('total_overlaps', sum(leak_audit.get('global_overlaps', {}).values()))})\n"
        f"  Zero-hint   : passed={hint_audit['passed']} (hints={hint_audit['hint_matches']}, bugs={hint_audit['bug_matches']})\n"
        f"  Licenses    : {manifest['licenses']}\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
