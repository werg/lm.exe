#!/usr/bin/env python3
"""Stage 11 Wave 11 — Extreme Stretch, Zero-Shot Unseen Languages, Adversarial Chaotic I/O &
Ill-Conditioned Numerical Pack Miner (`42` tasks: `30` train / `12` dev).

Mines, builds, and 100%-verifies 42 brand-new real permissive OSS tasks across 42 unique pinned-SHA
permissive OSS repositories (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / Unlicense / Zlib;
ZERO overlap across ALL existing `runs/*` pools) under `runs/stage11-wave11-extreme-stretch/`:

  - Track 11A (14 tasks: 9 train / 5 dev):
      * `single_train.jsonl`: 7, `single_dev.jsonl`: 4 (6 distinct unseen-language spec-to-exec + compact
        `<state_note>`, 3 non-mainstream Prolog/Forth/OCaml stateful repair, 2 multi-file CLI FS-delta).
      * `bridge_train.jsonl`: 2, `bridge_dev.jsonl`: 1 (unseen-language VM 3-level `coro.*` ReactiveSession).
  - Track 11B (14 tasks: 10 train / 4 dev):
      * `bridge_train.jsonl`: +7 -> 9, `bridge_dev.jsonl`: +3 -> 4 (chaotic multi-fault DB SAVEPOINT/rollback
        + peer DB/FS mutations, cascading HTTP ETIMEDOUT/429/503->200 recovery, Browser DOM/Storage fault
        recovery, and real `gcc -O3 -flto -s` stripped ELF + `wat2wasm`/`wasm-strip` WASM bridges).
      * `vloop_train.jsonl`: 3, `vloop_dev.jsonl`: 1 (stripped `-O3 -flto -s` ELF & stripped WASM
        reverse-engineering & semantic reconstruction via `TransformRepoEnv`).
  - Track 11C (14 tasks: 11 train / 3 dev):
      * `vloop_train.jsonl`: +11 -> 14, `vloop_dev.jsonl`: +3 -> 4 (unhinted ill-conditioned / ULP-extreme /
        high-DOF numerical optimization & multi-stage differentiable-compute E2E via `NumericalOptLoopEnv`
        across C, C++, Rust, Go, Python, JavaScript; ZERO formula/algorithmic hints, ZERO `BUG:` comments).

Hard resource guardrails:
  - Strictly sequential (`--workers 1`, `OMP_NUM_THREADS=1`, single-threaded compilers)
  - Shallow `--depth 1 --filter=blob:none` temp clones deleted immediately after each repo
  - Peak RSS < 1.5 GiB (`1536 MiB`), final output directory < 15 MiB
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

from stage11_wave11_common import (  # noqa: E402
    LINEAGE,
    MAX_DISK_MIB,
    MAX_RSS_MIB,
    OUT_DIR,
    WAVE11_PERMISSIVE_LICENSES,
    audit_global_zero_leakage,
    audit_track11c_zero_hints,
    dir_size_mib,
    load_wave11_leakage_index,
    normalize_repo_url,
    rss_mib,
    write_jsonl,
)
from stage11_wave11_track_a import mine_track_11a  # noqa: E402
from stage11_wave11_track_b import mine_track_11b  # noqa: E402
from stage11_wave11_track_c import mine_track_11c  # noqa: E402


def _audit_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize `oss_repo` & `(system, user)` message pair for 5-axis global leakage audit."""
    out: list[dict[str, Any]] = []
    for r in rows:
        nr = dict(r)
        if "oss_repo" not in nr and isinstance(nr.get("metadata"), dict):
            nr["oss_repo"] = nr["metadata"].get("oss_repo", "")
        msgs = nr.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 3 and isinstance(msgs[1], dict) and msgs[1].get("role") == "tool_declare":
            nr["messages"] = [msgs[0], msgs[2]]
        out.append(nr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage11_wave11_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Ignore any cached completed tracks and rebuild from scratch")
    ap.add_argument("--only-track", choices=["11a", "11b", "11c"], default=None, help="Optional single-track smoke test")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    track_cache_dir = Path("/tmp/stage11_wave11_track_cache")
    if args.no_resume:
        shutil.rmtree(track_cache_dir, ignore_errors=True)
    if args.only_track is None and args.no_resume:
        shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave11_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.only_track is not None:
        if args.only_track == "11a":
            str_, sdv, btr, bdv, lg = mine_track_11a(used_repos, out_dir)
            print(f"[SMOKE 11A] single={len(str_)}/{len(sdv)} bridge={len(btr)}/{len(bdv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        elif args.only_track == "11b":
            btr, bdv, vtr, vdv, lg = mine_track_11b(used_repos, out_dir)
            print(f"[SMOKE 11B] bridge={len(btr)}/{len(bdv)} vloop={len(vtr)}/{len(vdv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        else:
            vtr, vdv, lg = mine_track_11c(used_repos, out_dir)
            ha = audit_track11c_zero_hints(vtr + vdv)
            assert ha["passed"], f"Track 11C zero-hint/bug audit failed: {ha}"
            print(f"[SMOKE 11C] vloop={len(vtr)}/{len(vdv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0

    print("[2/5] Mining and 100%-verifying all 3 tracks (42 tasks: 30 train / 12 dev)...", flush=True)
    track_cache_dir.mkdir(parents=True, exist_ok=True)
    c11a = track_cache_dir / "track_11a.json"
    c11b = track_cache_dir / "track_11b.json"
    c11c = track_cache_dir / "track_11c.json"

    if c11a.is_file():
        d = json.loads(c11a.read_text(encoding="utf-8"))
        str_11a, sdv_11a, btr_11a, bdv_11a, log_11a = d["str"], d["sdv"], d["btr"], d["bdv"], d["log"]
        for x in log_11a:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 11A (single={len(str_11a)}/{len(sdv_11a)}, bridge={len(btr_11a)}/{len(bdv_11a)})", flush=True)
    else:
        str_11a, sdv_11a, btr_11a, bdv_11a, log_11a = mine_track_11a(used_repos, out_dir)
        c11a.write_text(
            json.dumps({"str": str_11a, "sdv": sdv_11a, "btr": btr_11a, "bdv": bdv_11a, "log": log_11a}, ensure_ascii=False),
            encoding="utf-8",
        )
    gc.collect()

    if c11b.is_file():
        d = json.loads(c11b.read_text(encoding="utf-8"))
        btr_11b, bdv_11b, vtr_11b, vdv_11b, log_11b = d["btr"], d["bdv"], d["vtr"], d["vdv"], d["log"]
        for x in log_11b:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 11B (bridge={len(btr_11b)}/{len(bdv_11b)}, vloop={len(vtr_11b)}/{len(vdv_11b)})", flush=True)
    else:
        btr_11b, bdv_11b, vtr_11b, vdv_11b, log_11b = mine_track_11b(used_repos, out_dir)
        c11b.write_text(
            json.dumps({"btr": btr_11b, "bdv": bdv_11b, "vtr": vtr_11b, "vdv": vdv_11b, "log": log_11b}, ensure_ascii=False),
            encoding="utf-8",
        )
    gc.collect()

    if c11c.is_file():
        d = json.loads(c11c.read_text(encoding="utf-8"))
        vtr_11c, vdv_11c, log_11c = d["vtr"], d["vdv"], d["log"]
        for x in log_11c:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 11C (vloop={len(vtr_11c)}/{len(vdv_11c)})", flush=True)
    else:
        vtr_11c, vdv_11c, log_11c = mine_track_11c(used_repos, out_dir)
        c11c.write_text(
            json.dumps({"vtr": vtr_11c, "vdv": vdv_11c, "log": log_11c}, ensure_ascii=False),
            encoding="utf-8",
        )
    gc.collect()

    single_train = str_11a
    single_dev = sdv_11a
    bridge_train = btr_11a + btr_11b
    bridge_dev = bdv_11a + bdv_11b
    vloop_train = vtr_11b + vtr_11c
    vloop_dev = vdv_11b + vdv_11c

    all_train = single_train + bridge_train + vloop_train
    all_dev = single_dev + bridge_dev + vloop_dev
    all_logs = log_11a + log_11b + log_11c

    assert len(single_train) == 7 and len(single_dev) == 4, f"single mismatch: {len(single_train)}/{len(single_dev)}"
    assert len(bridge_train) == 9 and len(bridge_dev) == 4, f"bridge mismatch: {len(bridge_train)}/{len(bridge_dev)}"
    assert len(vloop_train) == 14 and len(vloop_dev) == 4, f"vloop mismatch: {len(vloop_train)}/{len(vloop_dev)}"
    assert len(all_train) == 30 and len(all_dev) == 12, f"Total mismatch: {len(all_train)}/{len(all_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage & Track 11C zero-hint audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track11c_zero_hints(all_train + all_dev)
    if not hint_audit["passed"]:
        raise RuntimeError(f"ZERO-HINT / ZERO-BUG AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(entry["oss_repo"]) for entry in all_logs}
    assert len(repo_set) == 42, f"Expected 42 unique OSS repos, got {len(repo_set)}"
    for entry in all_logs:
        assert entry["oss_license"] in WAVE11_PERMISSIVE_LICENSES, f"Disallowed license: {entry}"
        assert entry["gold_passed"] and entry["neg_rejected"], f"Incomplete verification: {entry}"

    print("[4/5] Writing JSONL deliverables & manifest.json...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    file_hashes = {
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vloop_train),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vloop_dev),
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", bridge_train),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bridge_dev),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
    }

    peak_rss = round(rss_mib(), 1)
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")

    br_logs = [x for x in all_logs if x.get("env_type") == "ReactiveSession"]
    num_logs = [x for x in log_11c if x.get("env_type") == "NumericalOptLoopEnv"]
    manifest = {
        "suite": "stage11-wave11-extreme-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "counts": {
            "total_tasks": 42,
            "train_total": 30,
            "dev_total": 12,
            "unique_oss_repos": len(repo_set),
            "by_file": {
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
                "bridge_train.jsonl": len(bridge_train),
                "bridge_dev.jsonl": len(bridge_dev),
                "single_train.jsonl": len(single_train),
                "single_dev.jsonl": len(single_dev),
            },
            "by_track": {
                "11A_unseen_lang_spec_repair_fsdelta_single": {"train": len(str_11a), "dev": len(sdv_11a), "total": len(str_11a) + len(sdv_11a)},
                "11A_unseen_lang_vm_coro_bridge": {"train": len(btr_11a), "dev": len(bdv_11a), "total": len(btr_11a) + len(bdv_11a)},
                "11B_chaotic_multifault_io_binary_bridge": {"train": len(btr_11b), "dev": len(bdv_11b), "total": len(btr_11b) + len(bdv_11b)},
                "11B_stripped_elf_wasm_reverse_vloop": {"train": len(vtr_11b), "dev": len(vdv_11b), "total": len(vtr_11b) + len(vdv_11b)},
                "11C_illcond_ulp_highdof_numopt_vloop": {"train": len(vtr_11c), "dev": len(vdv_11c), "total": len(vtr_11c) + len(vdv_11c)},
            },
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "bridge_nested_depth2_verified": sum(1 for x in br_logs if x.get("max_coro_depth", 0) >= 2),
            "bridge_dag_commute_passed": sum(1 for x in br_logs if x.get("dag_commute_passed")),
            "bridge_causal_violation_rejected": sum(1 for x in br_logs if x.get("causal_violation_rejected")),
            "bridge_handover_verified": sum(1 for x in br_logs if x.get("handover_verified")),
            "track11b_total_faults_triggered": sum(int(x.get("faults_triggered", 0)) for x in log_11b),
            "track11b_total_peer_mutations": sum(int(x.get("peer_mutations_triggered", 0)) for x in log_11b),
            "track11c_numopt_min_gold_score": min(x["gold_score"] for x in num_logs),
            "track11c_numopt_max_gold_score": max(x["gold_score"] for x in num_logs),
        },
        "leak_check": leak_audit,
        "zero_hint_audit": hint_audit,
        "licenses": dict(Counter(x["oss_license"] for x in all_logs)),
        "repos": [
            {
                "id": x["id"],
                "track": x["track"],
                "split": x["split"],
                "oss_repo": x["oss_repo"],
                "oss_commit": x["oss_commit"],
                "oss_license": x["oss_license"],
            }
            for x in all_logs
        ],
        "sha256": file_hashes,
        "verification_log": all_logs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Remove track cache after clean completion so /tmp stays clean
    shutil.rmtree(track_cache_dir, ignore_errors=True)

    disk_mib = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = disk_mib
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if disk_mib >= MAX_DISK_MIB:
        raise RuntimeError(f"Output directory size {disk_mib} MiB exceeded strict guardrail {MAX_DISK_MIB} MiB")

    print(
        f"\n[5/5] STAGE 11 WAVE 11 COMPLETE!\n"
        f"  Output dir  : {out_dir}\n"
        f"  Disk size   : {disk_mib:.2f} MiB (< {MAX_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS    : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Tasks       : 42 (30 train / 12 dev) across 42 unique permissive OSS repos\n"
        f"  JSONL counts: vloop={len(vloop_train)}/{len(vloop_dev)}, bridge={len(bridge_train)}/{len(bridge_dev)}, single={len(single_train)}/{len(single_dev)}\n"
        f"  Verification: {manifest['verification']['gold_passed']}/42 GOLD PASS, "
        f"{manifest['verification']['neg_rejected']}/42 NEG REJECT\n"
        f"  Leak check  : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, overlaps={leak_audit.get('total_overlaps', sum(leak_audit.get('global_overlaps', {}).values()))})\n"
        f"  Zero-hint   : passed={hint_audit['passed']} (hints={hint_audit['hint_matches']}, bugs={hint_audit['bug_matches']})\n"
        f"  Licenses    : {manifest['licenses']}\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
