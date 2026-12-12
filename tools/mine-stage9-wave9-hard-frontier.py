#!/usr/bin/env python3
"""Stage 9 Wave 9 — Hard-Frontier Breakthrough Pack Miner (`40` tasks: `28` train / `12` dev).

Mines, builds, and 100%-verifies 40 brand-new real permissive OSS tasks across 40 unique pinned-SHA
permissive OSS repositories (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / Unlicense / Zlib;
ZERO overlap across ALL existing `runs/*` pools) under `runs/stage9-wave9-hard-frontier/`:

  - Track 9A (`vloop_train.jsonl`: 7, `vloop_dev.jsonl`: 3 -> 10 tasks):
      Unhinted Hard Numerical: Interval/AD Root-Finding, Stiff/Symplectic ODE-PDE,
      Sparse Eigen/SVD & MCMC/SMC (`NumericalOptLoopEnv`, continuous RL reward in `[0.0, 1.5]`).
  - Track 9B (`vloop_train.jsonl`: +7 -> 14, `vloop_dev.jsonl`: +3 -> 6 -> 10 tasks):
      Futamura F2/F3 Partial Evaluation, Binding-Time Specialization & Disjoint Cross-Language
      Transpilation (`TransformRepoEnv`).
  - Track 9C (`bridge_train.jsonl`: 7, `bridge_dev.jsonl`: 3 -> 10 tasks):
      Multi-File Native Interpreters, Real Stripped/Lazy WASM Multi-Func Bridge (`wat2wasm` +
      `wasm-strip`) & `coro.*` Host-Callback Execution (`ReactiveSession`).
  - Track 9D (`single_train.jsonl`: 7, `single_dev.jsonl`: 3 -> 10 tasks):
      Deep Causal `<state_note>` & Multi-Window Out-of-Core Handover Reasoning, Paradigm-Diverse
      Stateful Repair (Prolog/Forth/Erlang/OCaml) & CLI FS-Delta (`dispatch_unified_verifier`).

Hard resource guardrails:
  - Strictly sequential (`--workers 1`, `OMP_NUM_THREADS=1`, single-threaded compilers)
  - Cleans temporary clones immediately after each repo
  - Enforces Peak RSS < 1.5 GiB (`1536 MiB`)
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

from stage9_wave9_common import (  # noqa: E402
    LINEAGE,
    MAX_RSS_MIB,
    OUT_DIR,
    WAVE9_PERMISSIVE_LICENSES,
    audit_global_zero_leakage,
    audit_track9a_zero_hints,
    load_wave9_leakage_index,
    normalize_repo_url,
    rss_mib,
    write_jsonl,
)
from stage9_wave9_track_a import mine_track_9a  # noqa: E402
from stage9_wave9_track_b import mine_track_9b  # noqa: E402
from stage9_wave9_track_c import mine_track_9c  # noqa: E402
from stage9_wave9_track_d import mine_track_9d  # noqa: E402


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
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage9_wave9_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--only-track", choices=["9a", "9b", "9c", "9d"], default=None, help="Optional single-track smoke test")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only_track is None:
        shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave9_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.only_track is not None:
        if args.only_track == "9a":
            tr, dv, lg = mine_track_9a(used_repos, out_dir)
            ha = audit_track9a_zero_hints(tr + dv)
            assert ha["passed"], f"Track 9A hint/bug audit failed: {ha}"
        elif args.only_track == "9b":
            tr, dv, lg = mine_track_9b(used_repos, out_dir)
        elif args.only_track == "9c":
            tr, dv, lg = mine_track_9c(used_repos, out_dir)
        else:
            tr, dv, lg = mine_track_9d(used_repos, out_dir)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        print(f"[SMOKE {args.only_track.upper()}] train={len(tr)} dev={len(dv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        return 0

    print("[2/5] Mining and 100%-verifying all 4 tracks (40 tasks: 28 train / 12 dev)...", flush=True)
    tr_9a, dv_9a, log_9a = mine_track_9a(used_repos, out_dir)
    gc.collect()
    tr_9b, dv_9b, log_9b = mine_track_9b(used_repos, out_dir)
    gc.collect()
    tr_9c, dv_9c, log_9c = mine_track_9c(used_repos, out_dir)
    gc.collect()
    tr_9d, dv_9d, log_9d = mine_track_9d(used_repos, out_dir)
    gc.collect()

    vloop_train = tr_9a + tr_9b
    vloop_dev = dv_9a + dv_9b
    bridge_train = tr_9c
    bridge_dev = dv_9c
    single_train = tr_9d
    single_dev = dv_9d

    all_train = vloop_train + bridge_train + single_train
    all_dev = vloop_dev + bridge_dev + single_dev
    all_logs = log_9a + log_9b + log_9c + log_9d

    assert len(tr_9a) == 7 and len(dv_9a) == 3, f"9A mismatch: {len(tr_9a)}/{len(dv_9a)}"
    assert len(tr_9b) == 7 and len(dv_9b) == 3, f"9B mismatch: {len(tr_9b)}/{len(dv_9b)}"
    assert len(tr_9c) == 7 and len(dv_9c) == 3, f"9C mismatch: {len(tr_9c)}/{len(dv_9c)}"
    assert len(tr_9d) == 7 and len(dv_9d) == 3, f"9D mismatch: {len(tr_9d)}/{len(dv_9d)}"
    assert len(all_train) == 28 and len(all_dev) == 12, f"Total mismatch: {len(all_train)}/{len(all_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage & Track 9A zero-hint audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track9a_zero_hints(all_train + all_dev)
    if not hint_audit["passed"]:
        raise RuntimeError(f"ZERO-HINT / ZERO-BUG AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(entry["oss_repo"]) for entry in all_logs}
    assert len(repo_set) == 40, f"Expected 40 unique OSS repos, got {len(repo_set)}"
    for entry in all_logs:
        assert entry["oss_license"] in WAVE9_PERMISSIVE_LICENSES, f"Disallowed license: {entry}"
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

    manifest = {
        "suite": "stage9-wave9-hard-frontier",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "counts": {
            "total_tasks": 40,
            "train_total": 28,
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
                "9A_unhinted_hard_numerical": {"train": len(tr_9a), "dev": len(dv_9a), "total": len(tr_9a) + len(dv_9a)},
                "9B_futamura_disjoint_transpile": {"train": len(tr_9b), "dev": len(dv_9b), "total": len(tr_9b) + len(dv_9b)},
                "9C_interp_wasm_coro_bridge": {"train": len(tr_9c), "dev": len(dv_9c), "total": len(tr_9c) + len(dv_9c)},
                "9D_causal_statenote_handover": {"train": len(tr_9d), "dev": len(dv_9d), "total": len(tr_9d) + len(dv_9d)},
            },
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "track9a_min_gold_score": round(min(x["gold_score"] for x in log_9a), 4),
            "track9a_max_gold_score": round(max(x["gold_score"] for x in log_9a), 4),
            "coro_fork_commutativity_passed": sum(1 for x in log_9c if x.get("dag_commute_passed")),
            "coro_causal_violation_rejected": sum(1 for x in log_9c if x.get("causal_violation_rejected")),
            "bridge_context_handover_verified": sum(1 for x in log_9c if x.get("handover_verified")),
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

    print(
        f"\n[5/5] DONE! 40/40 tasks verified (gold=40/40 PASS, neg=40/40 REJECT, leaks=0, "
        f"hints=0, peak_rss={peak_rss:.1f} MiB < {MAX_RSS_MIB:.0f} MiB, elapsed={manifest['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
