#!/usr/bin/env python3
"""Stage 8B Wave 8 — Real-OSS Frontier Stretch & Weakspot Pack Miner (`36` tasks: `24` train / `12` dev).

Mines, builds, and 100%-verifies 36 brand-new real permissive OSS tasks across 36 unique pinned-SHA
permissive OSS repositories (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / Unlicense / Zlib;
ZERO overlap across ALL existing `runs/*` pools) under `runs/stage8b-wave8-frontier-stretch/`:

  - Track 8A (`vloop_train.jsonl`: 6, `vloop_dev.jsonl`: 4 -> 10 tasks):
      Unhinted Multi-File Frontier Numerical Solvers (`NumericalOptLoopEnv`, continuous RL reward in `[0.0, 1.5]`).
  - Track 8B (`bridge_train.jsonl`: 6, `bridge_dev.jsonl`: 4 -> 10 tasks):
      Deep `coro.*` Embedded-Harness + SQLite/FS/HTTP/Browser DOM effects & Messy-I/O Polyglot Bridge with `context.handover` (`ReactiveSession`).
  - Track 8C (`vloop_train.jsonl`: +6 -> 12, `vloop_dev.jsonl`: +2 -> 6 -> 8 tasks):
      Multi-File Futamura F2/F3 Specialization & Disjoint Polyglot Transpilation (`TransformRepoEnv`).
  - Track 8D (`single_train.jsonl`: 6, `single_dev.jsonl`: 2 -> 8 tasks):
      Concise Wave-31/34-Style Prolog/Forth/OCaml/Erlang & Multi-File CLI FS-Delta (`dispatch_unified_verifier`).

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

from stage8b_wave8_common import (  # noqa: E402
    LINEAGE,
    MAX_RSS_MIB,
    OUT_DIR,
    WAVE8_PERMISSIVE_LICENSES,
    audit_global_zero_leakage,
    audit_track8a_zero_hints,
    load_wave8_leakage_index,
    normalize_repo_url,
    rss_mib,
    write_jsonl,
)
from stage8b_wave8_track_a import mine_track_8a  # noqa: E402
from stage8b_wave8_track_b import mine_track_8b  # noqa: E402
from stage8b_wave8_track_c import mine_track_8c  # noqa: E402
from stage8b_wave8_track_d import mine_track_8d  # noqa: E402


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
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage8b_wave8_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--only-track", choices=["8a", "8b", "8c", "8d"], default=None, help="Optional single-track smoke test")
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
    global_index = load_wave8_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.only_track is not None:
        if args.only_track == "8a":
            tr, dv, lg = mine_track_8a(used_repos, out_dir)
            ha = audit_track8a_zero_hints(tr + dv)
            assert ha["passed"], f"Track 8A hint/bug audit failed: {ha}"
        elif args.only_track == "8b":
            tr, dv, lg = mine_track_8b(used_repos, out_dir)
        elif args.only_track == "8c":
            tr, dv, lg = mine_track_8c(used_repos, out_dir)
        else:
            tr, dv, lg = mine_track_8d(used_repos, out_dir)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        print(f"[SMOKE {args.only_track.upper()}] train={len(tr)} dev={len(dv)} verified={len(lg)} RSS={rss_mib():.1f} MiB", flush=True)
        return 0

    print("[2/5] Mining and 100%-verifying all 4 tracks (36 tasks: 24 train / 12 dev)...", flush=True)
    tr_8a, dv_8a, log_8a = mine_track_8a(used_repos, out_dir)
    gc.collect()
    tr_8b, dv_8b, log_8b = mine_track_8b(used_repos, out_dir)
    gc.collect()
    tr_8c, dv_8c, log_8c = mine_track_8c(used_repos, out_dir)
    gc.collect()
    tr_8d, dv_8d, log_8d = mine_track_8d(used_repos, out_dir)
    gc.collect()

    vloop_train = tr_8a + tr_8c
    vloop_dev = dv_8a + dv_8c
    bridge_train = tr_8b
    bridge_dev = dv_8b
    single_train = tr_8d
    single_dev = dv_8d

    all_train = vloop_train + bridge_train + single_train
    all_dev = vloop_dev + bridge_dev + single_dev
    all_logs = log_8a + log_8b + log_8c + log_8d

    # Exact count assertions
    assert len(tr_8a) == 6 and len(dv_8a) == 4, f"8A mismatch: {len(tr_8a)}/{len(dv_8a)}"
    assert len(tr_8b) == 6 and len(dv_8b) == 4, f"8B mismatch: {len(tr_8b)}/{len(dv_8b)}"
    assert len(tr_8c) == 6 and len(dv_8c) == 2, f"8C mismatch: {len(tr_8c)}/{len(dv_8c)}"
    assert len(tr_8d) == 6 and len(dv_8d) == 2, f"8D mismatch: {len(tr_8d)}/{len(dv_8d)}"
    assert len(all_train) == 24 and len(all_dev) == 12, f"Total mismatch: {len(all_train)}/{len(all_dev)}"

    print("\n[3/5] Running global 5-axis zero-leakage & Track 8A zero-hint audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track8a_zero_hints(all_train + all_dev)
    if not hint_audit["passed"]:
        raise RuntimeError(f"ZERO-HINT / ZERO-BUG AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(entry["oss_repo"]) for entry in all_logs}
    assert len(repo_set) == 36, f"Expected 36 unique OSS repos, got {len(repo_set)}"
    for entry in all_logs:
        assert entry["oss_license"] in WAVE8_PERMISSIVE_LICENSES, f"Disallowed license: {entry}"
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
        "suite": "stage8b-wave8-frontier-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "counts": {
            "total_tasks": 36,
            "train_total": 24,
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
                "8A_unhinted_numerical": {"train": len(tr_8a), "dev": len(dv_8a), "total": len(tr_8a) + len(dv_8a)},
                "8B_coro_messy_bridge": {"train": len(tr_8b), "dev": len(dv_8b), "total": len(tr_8b) + len(dv_8b)},
                "8C_futamura_disjoint_transpile": {"train": len(tr_8c), "dev": len(dv_8c), "total": len(tr_8c) + len(dv_8c)},
                "8D_rare_lang_fs_delta": {"train": len(tr_8d), "dev": len(dv_8d), "total": len(tr_8d) + len(dv_8d)},
            },
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
            "track8a_min_gold_score": round(min(x["gold_score"] for x in log_8a), 4),
            "track8a_max_gold_score": round(max(x["gold_score"] for x in log_8a), 4),
            "coro_fork_commutativity_passed": sum(1 for x in log_8b if x.get("dag_commute_passed")),
            "coro_causal_violation_rejected": sum(1 for x in log_8b if x.get("causal_violation_rejected")),
            "bridge_context_handover_verified": sum(1 for x in log_8b if x.get("handover_verified")),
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
        f"\n[5/5] DONE! 36/36 tasks verified (gold=36/36 PASS, neg=36/36 REJECT, leaks=0, "
        f"hints=0, peak_rss={peak_rss:.1f} MiB < {MAX_RSS_MIB:.0f} MiB, elapsed={manifest['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
