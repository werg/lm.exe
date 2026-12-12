#!/usr/bin/env python3
"""Stage 10 Wave 10 — Deep Compositional Systems, Nested `coro.*` Orchestration & Mega-Repo
Self-Specialization Pack Miner (`42` tasks: `30` train / `12` dev).

Mines, builds, and 100%-verifies 42 brand-new real permissive OSS tasks across 42 unique pinned-SHA
permissive OSS repositories (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / Unlicense / Zlib;
ZERO overlap across ALL existing `runs/*` pools) under `runs/stage10-wave10-compositional-coro/`:

  - Track 10A (`bridge_train.jsonl`: 10, `bridge_dev.jsonl`: 4 -> 14 tasks):
      Nested 3-level `coro.spawn(parentId+kbFamily)`, multi-level `coro.fork`, `coro.resume`,
      `coro.yield`, `coro.list`, `coro.close`, and `context.handover` over live SQLite + FS +
      HTTP (503->200 fault injection) + Browser DOM/Worker/Storage + `proc.exec` (`ReactiveSession`).
  - Track 10B (`vloop_train.jsonl`: 10, `vloop_dev.jsonl`: 4 -> 14 tasks):
      Mega-Repo (50-110+ real OSS files packed cleanly, chained 2-3 window `context.handover`)
      multi-module refactoring, disjoint cross-language porting, and Futamura F2/F3 partial evaluation
      & self-specialization (`TransformRepoEnv`).
  - Track 10C (`vloop_train.jsonl`: +5 -> 15, `vloop_dev.jsonl`: +2 -> 6;
               `single_train.jsonl`: 5, `single_dev.jsonl`: 2 -> 14 tasks):
      - 10C-vloop (7): 4 unhinted coupled multi-physics/3D CAD/geometry `NumericalOptLoopEnv`
        (continuous `[0.0, 1.5]`, zero hints) + 2 Verilog RTL `RtlLoopEnv` (`iverilog`+`vvp` VCD)
        + 1 Lean 4 formal proof `FormalLoopEnv` (live `lean`).
      - 10C-single (7): 4 deep 7-8 window causal `<state_note>` (`wave30_exec_json`) + 1 multi-file
        SAT/cardinality solver repair (`wave39_native_bugfix`) + 2 multi-file CLI FS-delta
        (`neural_filesystem_delta`, live `node` oracle).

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

from stage10_wave10_common import (  # noqa: E402
    LINEAGE,
    MAX_DISK_MIB,
    MAX_RSS_MIB,
    OUT_DIR,
    WAVE10_PERMISSIVE_LICENSES,
    audit_global_zero_leakage,
    audit_track10c_zero_hints,
    dir_size_mib,
    load_wave10_leakage_index,
    normalize_repo_url,
    rss_mib,
    write_jsonl,
)
from stage10_wave10_track_a import mine_track_10a  # noqa: E402
from stage10_wave10_track_b import mine_track_10b  # noqa: E402
from stage10_wave10_track_c import mine_track_10c  # noqa: E402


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
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage10_wave10_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Ignore any cached completed tracks and rebuild from scratch")
    ap.add_argument("--only-track", choices=["10a", "10b", "10c"], default=None, help="Optional single-track smoke test")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    track_cache_dir = Path("/tmp/stage10_wave10_track_cache")
    if args.no_resume:
        shutil.rmtree(track_cache_dir, ignore_errors=True)
    if args.only_track is None and args.no_resume:
        shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave10_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.only_track is not None:
        if args.only_track == "10a":
            tr, dv, lg = mine_track_10a(used_repos, out_dir)
            print(f"[SMOKE 10A] train={len(tr)} dev={len(dv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        elif args.only_track == "10b":
            tr, dv, lg = mine_track_10b(used_repos, out_dir)
            print(f"[SMOKE 10B] train={len(tr)} dev={len(dv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        else:
            vtr, vdv, str_, sdv, lg = mine_track_10c(used_repos, out_dir)
            ha = audit_track10c_zero_hints(vtr + vdv + str_ + sdv)
            assert ha["passed"], f"Track 10C zero-hint/bug audit failed: {ha}"
            print(f"[SMOKE 10C] vloop={len(vtr)}/{len(vdv)} single={len(str_)}/{len(sdv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0

    print("[2/5] Mining and 100%-verifying all 3 tracks (42 tasks: 30 train / 12 dev)...", flush=True)
    track_cache_dir.mkdir(parents=True, exist_ok=True)
    c10a = track_cache_dir / "track_10a.json"
    c10b = track_cache_dir / "track_10b.json"
    c10c = track_cache_dir / "track_10c.json"

    if c10a.is_file():
        d = json.loads(c10a.read_text(encoding="utf-8"))
        tr_10a, dv_10a, log_10a = d["train"], d["dev"], d["log"]
        for x in log_10a:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 10A ({len(tr_10a)} train / {len(dv_10a)} dev)", flush=True)
    else:
        tr_10a, dv_10a, log_10a = mine_track_10a(used_repos, out_dir)
        c10a.write_text(json.dumps({"train": tr_10a, "dev": dv_10a, "log": log_10a}, ensure_ascii=False), encoding="utf-8")
    gc.collect()

    if c10b.is_file():
        d = json.loads(c10b.read_text(encoding="utf-8"))
        tr_10b, dv_10b, log_10b = d["train"], d["dev"], d["log"]
        for x in log_10b:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 10B ({len(tr_10b)} train / {len(dv_10b)} dev)", flush=True)
    else:
        tr_10b, dv_10b, log_10b = mine_track_10b(used_repos, out_dir)
        c10b.write_text(json.dumps({"train": tr_10b, "dev": dv_10b, "log": log_10b}, ensure_ascii=False), encoding="utf-8")
    gc.collect()

    if c10c.is_file():
        d = json.loads(c10c.read_text(encoding="utf-8"))
        vtr_10c, vdv_10c, str_10c, sdv_10c, log_10c = d["vtr"], d["vdv"], d["str"], d["sdv"], d["log"]
        for x in log_10c:
            used_repos.add(normalize_repo_url(x["oss_repo"]))
        print(f"  [RESUME] Loaded cached Track 10C ({len(vtr_10c)}+{len(str_10c)} train / {len(vdv_10c)}+{len(sdv_10c)} dev)", flush=True)
    else:
        vtr_10c, vdv_10c, str_10c, sdv_10c, log_10c = mine_track_10c(used_repos, out_dir)
        c10c.write_text(json.dumps({"vtr": vtr_10c, "vdv": vdv_10c, "str": str_10c, "sdv": sdv_10c, "log": log_10c}, ensure_ascii=False), encoding="utf-8")
    gc.collect()

    bridge_train = tr_10a
    bridge_dev = dv_10a
    vloop_train = tr_10b + vtr_10c
    vloop_dev = dv_10b + vdv_10c
    single_train = str_10c
    single_dev = sdv_10c

    all_train = bridge_train + vloop_train + single_train
    all_dev = bridge_dev + vloop_dev + single_dev
    all_logs = log_10a + log_10b + log_10c

    assert len(bridge_train) == 10 and len(bridge_dev) == 4, f"10A mismatch: {len(bridge_train)}/{len(bridge_dev)}"
    assert len(tr_10b) == 10 and len(dv_10b) == 4, f"10B mismatch: {len(tr_10b)}/{len(dv_10b)}"
    assert len(vtr_10c) == 5 and len(vdv_10c) == 2, f"10C-vloop mismatch: {len(vtr_10c)}/{len(vdv_10c)}"
    assert len(single_train) == 5 and len(single_dev) == 2, f"10C-single mismatch: {len(single_train)}/{len(single_dev)}"
    assert len(vloop_train) == 15 and len(vloop_dev) == 6, f"vloop total mismatch: {len(vloop_train)}/{len(vloop_dev)}"
    assert len(all_train) == 30 and len(all_dev) == 12, f"Total mismatch: {len(all_train)}/{len(all_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage & Track 10C zero-hint audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track10c_zero_hints(all_train + all_dev)
    if not hint_audit["passed"]:
        raise RuntimeError(f"ZERO-HINT / ZERO-BUG AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(entry["oss_repo"]) for entry in all_logs}
    assert len(repo_set) == 42, f"Expected 42 unique OSS repos, got {len(repo_set)}"
    for entry in all_logs:
        assert entry["oss_license"] in WAVE10_PERMISSIVE_LICENSES, f"Disallowed license: {entry}"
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

    num_logs = [x for x in log_10c if x.get("env_type") == "NumericalOptLoopEnv"]
    manifest = {
        "suite": "stage10-wave10-compositional-coro",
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
                "10A_nested_coro_compositional_bridge": {"train": len(tr_10a), "dev": len(dv_10a), "total": len(tr_10a) + len(dv_10a)},
                "10B_megarepo_handover_selfspec": {"train": len(tr_10b), "dev": len(dv_10b), "total": len(tr_10b) + len(dv_10b)},
                "10C_vloop_multiphysics_cad_formal_rtl": {"train": len(vtr_10c), "dev": len(vdv_10c), "total": len(vtr_10c) + len(vdv_10c)},
                "10C_single_statenote_protocol_fsdelta": {"train": len(single_train), "dev": len(single_dev), "total": len(single_train) + len(single_dev)},
            },
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "track10a_nested_depth2_verified": sum(1 for x in log_10a if int(x.get("max_coro_depth", 0)) >= 2),
            "track10a_coro_list_verified": sum(1 for x in log_10a if x.get("coro_list_used")),
            "track10a_dag_commute_passed": sum(1 for x in log_10a if x.get("dag_commute_passed")),
            "track10a_causal_violation_rejected": sum(1 for x in log_10a if x.get("causal_violation_rejected")),
            "track10a_handover_verified": sum(1 for x in log_10a if x.get("handover_verified")),
            "track10b_min_packed_files": min(x["packed_src_files"] for x in log_10b),
            "track10b_max_packed_files": max(x["packed_src_files"] for x in log_10b),
            "track10b_handover_total": sum(x["handover_count"] for x in log_10b),
            "track10c_numopt_min_gold_score": round(min(x["gold_score"] for x in num_logs), 4),
            "track10c_numopt_max_gold_score": round(max(x["gold_score"] for x in num_logs), 4),
            "track10c_rtl_vcd_verified": sum(1 for x in log_10c if x.get("env_type") == "RtlLoopEnv" and x["gold_passed"]),
            "track10c_lean4_verified": sum(1 for x in log_10c if x.get("env_type") == "FormalLoopEnv" and x["gold_passed"]),
        },
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "total_overlaps": sum(leak_audit["global_overlaps"].values()) + sum(leak_audit["train_dev_overlaps"].values()),
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
        },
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
        "file_sha256": file_hashes,
        "tasks": all_logs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    disk_mib = round(dir_size_mib(out_dir), 3)
    manifest["disk_size_mib"] = disk_mib
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if disk_mib >= MAX_DISK_MIB:
        raise RuntimeError(f"Output directory size {disk_mib} MiB exceeded strict guardrail {MAX_DISK_MIB} MiB")

    shutil.rmtree(track_cache_dir, ignore_errors=True)
    print(
        f"\n[5/5] DONE! 42/42 tasks verified (gold=42/42 PASS, neg=42/42 REJECT, leaks=0, "
        f"hints=0, disk={disk_mib:.2f} MiB < {MAX_DISK_MIB:.0f} MiB, "
        f"peak_rss={peak_rss:.1f} MiB < {MAX_RSS_MIB:.0f} MiB, elapsed={manifest['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
