#!/usr/bin/env python3
"""Wave 15: Faster-Than-Classical 7-Domain Pack + Fresh 1-Epoch Browser & Stack/Array VM Upkeep
(`runs/stage13-wave15-faster-than-classical/`, 36 unique pinned-SHA real-OSS repos: 26 train / 10 dev).

Subtracks:
  - 15A (`stage15_w15_np_hard_combinatorial_primal`, 6 repos: 4 train / 2 dev -> `single`)
  - 15B (`stage15_w15_amortized_bayesian_mcmc_ppl`, 6 repos: 4 train / 2 dev -> `single`)
  - 15C (`stage15_w15_superopt_symbolic_synth`, 6 repos: 4 train / 2 dev -> `vloop`, `NumericalOptLoopEnv`)
  - 15D (`stage15_w15_physics_circuit_eda_render_surrogate`, 6 repos: 4 train / 2 dev -> `single` 2/0, `bridge` 2/2)
  - 15E (`stage15_w15_engine1_polybench_clbg_hpc`, 6 repos: 4 train / 2 dev -> `vloop`, unhinted `NumericalOptLoopEnv`)
  - 15F (`stage15_w15_browser_and_stack_array_vm_upkeep`, 6 repos: 6 train / 0 dev -> `bridge` 3 browser + `single` 3 VM)

Totals:
  - `single_train.jsonl`: 13 | `single_dev.jsonl`: 4
  - `bridge_train.jsonl`:  5 | `bridge_dev.jsonl`: 2
  - `vloop_train.jsonl`:   8 | `vloop_dev.jsonl`:  4
  - Total: 26 train / 10 dev = 36 unique pinned-SHA real-OSS repos (100% GOLD PASS, 100% NEG REJECT).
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

from stage15_wave15_common import (  # noqa: E402
    ALL_TRACK_NAMES,
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OUT_DIR,
    TRACK15A_NAME,
    TRACK15B_NAME,
    TRACK15C_NAME,
    TRACK15D_NAME,
    TRACK15E_NAME,
    TRACK15F_NAME,
    WAVE15_OSS_LICENSES,
    WORK_ROOT,
    audit_global_zero_leakage,
    dir_size_mib,
    file_sha256,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    has_bug_comment,
    has_unhinted_leak,
    load_wave15_leakage_index,
    make_gold_and_neg_plans,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    track_peak_rss,
    write_jsonl,
)
from stage15_wave15_tracks_ab import mine_track_15a, mine_track_15b  # noqa: E402
from stage15_wave15_tracks_ce import ALL_15C_SPECS, ALL_15E_SPECS, mine_track_15c, mine_track_15e  # noqa: E402
from stage15_wave15_tracks_df import mine_track_15d, mine_track_15f  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _audit_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _audit_no_bug_comments(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits: list[str] = []
    for r in rows:
        tid = str(r.get("id", ""))
        if has_bug_comment(str(r.get("prompt") or "")):
            hits.append(f"{tid}:prompt")
        for m in r.get("messages") or []:
            if isinstance(m, dict) and m.get("role") in ("system", "user"):
                if has_bug_comment(str(m.get("content") or "")):
                    hits.append(f"{tid}:msg_{m.get('role')}")
    return {"passed": len(hits) == 0, "bug_matches": len(hits), "samples": hits[:10]}


def _audit_track15e_unhinted(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits: list[str] = []
    for r in rows:
        if r.get("track") != TRACK15E_NAME:
            continue
        leaks = has_unhinted_leak(str(r.get("prompt") or ""))
        if leaks:
            hits.append(f"{r['id']}:{','.join(leaks)}")
    return {"passed": len(hits) == 0, "hint_leaks": len(hits), "samples": hits[:10]}


def _reload_verify_bridge_row(row: dict[str, Any]) -> None:
    tid = row["id"]
    assert len(row["oss_commit"]) == 40 and row["commit_sha"] == row["oss_commit"]
    assert row["oss_license"] in WAVE15_OSS_LICENSES
    assert str(row.get("language", "")).lower() not in FORBIDDEN_EVAL_LANGS
    assert "context.handover" in row["task"]["declaredTools"]
    assert _messages_declare_tool(row["messages"], "context.handover")
    assert "context.handover" in json.loads(row["messages"][2]["content"]).get("operations", [])
    sess = ReactiveSession(row["task"])
    try:
        final_res = None
        for msg in row["messages"]:
            if msg.get("role") == "assistant":
                final_res = sess.step(msg)
        assert final_res and final_res["done"] and final_res["grade"]["success"], f"{tid}: reload GOLD failed: {final_res}"
    finally:
        sess.close()
    nsess = ReactiveSession(row["task"])
    try:
        nres = nsess.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}})})
        assert nres["done"] and not nres["grade"]["success"], f"{tid}: reload NEG unexpectedly passed"
    finally:
        nsess.close()


def _reload_verify_single_row(row: dict[str, Any]) -> None:
    tid = row["id"]
    assert len(row["oss_commit"]) == 40 and row["commit_sha"] == row["oss_commit"]
    assert row["oss_license"] in WAVE15_OSS_LICENSES
    assert str(row.get("language", "")).lower() not in FORBIDDEN_EVAL_LANGS
    for m in row["messages"]:
        assert m.get("role") != "tool_declare" and not m.get("tool_calls")
    gold_pred = str(row["messages"][-1]["content"])
    gres = dispatch_unified_verifier(row, gold_pred)
    assert gres.get("passed"), f"{tid}: reload GOLD failed: {gres}"
    nres = dispatch_unified_verifier(row, '{"__wrong__": 999999}')
    assert not nres.get("passed"), f"{tid}: reload NEG unexpectedly passed: {nres}"


def verify_disk_reload_all(
    out_dir: Path,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Independently reload ALL 36 Wave 15 tasks from disk and re-verify GOLD PASS & NEG REJECT."""
    print("\n=== [Independent Disk-Reload Audit] Reloading all 36 Wave 15 tasks ===", flush=True)
    btr = _read_jsonl(out_dir / "bridge_train.jsonl")
    bdv = _read_jsonl(out_dir / "bridge_dev.jsonl")
    str_ = _read_jsonl(out_dir / "single_train.jsonl")
    sdv = _read_jsonl(out_dir / "single_dev.jsonl")
    vtr = _read_jsonl(out_dir / "vloop_train.jsonl")
    vdv = _read_jsonl(out_dir / "vloop_dev.jsonl")

    assert (len(btr), len(bdv)) == (5, 2), f"Bridge split mismatch: {len(btr)}/{len(bdv)}"
    assert (len(str_), len(sdv)) == (13, 4), f"Single split mismatch: {len(str_)}/{len(sdv)}"
    assert (len(vtr), len(vdv)) == (8, 4), f"Vloop split mismatch: {len(vtr)}/{len(vdv)}"

    spec_by_tid: dict[str, dict[str, Any]] = {}
    for fn in ALL_15C_SPECS:
        sp = fn()
        tid = f"s15-w15-t15c-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "15c", "sp": sp}
    for fn in ALL_15E_SPECS:
        sp = fn()
        tid = f"s15-w15-t15e-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "15e", "sp": sp}

    bridge_ok = 0
    for i, row in enumerate(btr + bdv, 1):
        _reload_verify_bridge_row(row)
        bridge_ok += 1
        track_peak_rss()
        print(f"  [RELOAD BRIDGE {i:02d}/07] {row['id']:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    single_ok = 0
    for i, row in enumerate(str_ + sdv, 1):
        _reload_verify_single_row(row)
        single_ok += 1
        track_peak_rss()
        print(f"  [RELOAD SINGLE {i:02d}/17] {row['id']:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    vloop_ok = 0
    for i, row in enumerate(vtr + vdv, 1):
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        assert len(row["oss_commit"]) == 40 and row["commit_sha"] == row["oss_commit"]
        v = row["verifier"]
        ws_tar = Path(v["workspace_tar_gz"])
        if not ws_tar.is_absolute():
            ws_tar = REPO_ROOT / v["workspace_tar_gz"]
            if not ws_tar.is_file():
                ws_tar = out_dir / v["workspace_tar_gz"]
        assert ws_tar.is_file(), f"{tid}: missing workspace tar"
        assert file_sha256(ws_tar) == row["workspace_tar_sha256"], f"{tid}: tar sha256 mismatch"
        entry = spec_by_tid[tid]
        sp = entry["sp"]
        starter_full = {**sp["starter"], **sp["locked_driver"]}
        gold_full = {**sp["gold"], **sp["locked_driver"]}
        read_files = [f"dst://{k}" for k in starter_full.keys()]
        changed_gold = {f"dst://{k}": val for k, val in gold_full.items() if starter_full.get(k) != val}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=read_files,
            gold_files=changed_gold,
            think_inspect=f"Inspect dst:// workspace for {sp['subtrack']}.",
            think_design=sp["think_design"],
            think_verify="Run public tests.",
            summary=sp["summary"],
        )
        gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
        nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
        assert gr["passed"] and not nr["passed"], f"{tid}: vloop reload audit failed"
        vloop_ok += 1
        track_peak_rss()
        print(f"  [RELOAD {entry['kind'].upper()}    {i:02d}/12] {tid:48s} GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    all_train = btr + str_ + vtr
    all_dev = bdv + sdv + vdv
    all_rows = all_train + all_dev

    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    assert leak_audit["passed"], f"Disk-reload 5-axis zero-leakage audit failed: {leak_audit}"
    bug_audit = _audit_no_bug_comments(all_rows)
    assert bug_audit["passed"], f"BUG comment audit failed: {bug_audit}"
    unhinted_audit = _audit_track15e_unhinted(all_rows)
    assert unhinted_audit["passed"], f"Track 15E unhinted audit failed: {unhinted_audit}"
    langs = {str(r.get("language", "")).lower() for r in all_rows}
    assert not (langs & FORBIDDEN_EVAL_LANGS), f"AlienLangBench overlap: {langs & FORBIDDEN_EVAL_LANGS}"

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    return {
        "passed": True,
        "gold_passed": bridge_ok + single_ok + vloop_ok,
        "gold_total": len(all_rows),
        "neg_rejected": bridge_ok + single_ok + vloop_ok,
        "neg_total": len(all_rows),
        "leak_audit": leak_audit,
        "bug_comment_audit": bug_audit,
        "unhinted_15e_audit": unhinted_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": get_peak_rss_mib(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage15_wave15_leak_check.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)

    t0 = time.time()
    print(f"[1/6] Loading global 5-axis zero-leakage index across ALL of runs/ and benchmarks/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave15_leakage_index((out_dir,), args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    used_ids: set[str] = {i for b in global_index.values() for i in b.get("ids", set())}
    prior_repo_count = len(used_repos)
    print(
        f"      Loaded {len(global_index)} pools, {prior_repo_count} excluded repos, "
        f"{len(used_ids)} excluded IDs (RSS={rss_mib():.0f} MiB)",
        flush=True,
    )

    if args.verify_only:
        rep = verify_disk_reload_all(out_dir, global_index)
        print(
            f"\n[VERIFY-ONLY COMPLETE] Wave15={rep['gold_passed']}/{rep['gold_total']} GOLD+NEG, "
            f"peak_rss={rep['peak_rss_mib']} MiB",
            flush=True,
        )
        return 0

    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)

    print("[2/6] Mining and 100%-verifying all 6 Wave 15 subtracks (36 unique real-OSS repos: 26 train / 10 dev)...", flush=True)
    str_a, sdv_a, log_15a = mine_track_15a(used_repos)
    gc.collect()
    str_b, sdv_b, log_15b = mine_track_15b(used_repos)
    gc.collect()
    vtr_c, vdv_c, log_15c = mine_track_15c(used_repos, out_dir)
    gc.collect()
    str_d, btr_d, bdv_d, log_15d = mine_track_15d(used_repos)
    gc.collect()
    vtr_e, vdv_e, log_15e = mine_track_15e(used_repos, out_dir)
    gc.collect()
    btr_f, str_f, log_15f = mine_track_15f(used_repos)
    gc.collect()

    single_train = str_a + str_b + str_d + str_f
    single_dev = sdv_a + sdv_b
    bridge_train = btr_d + btr_f
    bridge_dev = bdv_d
    vloop_train = vtr_c + vtr_e
    vloop_dev = vdv_c + vdv_e

    all_train = bridge_train + single_train + vloop_train
    all_dev = bridge_dev + single_dev + vloop_dev
    all_rows = all_train + all_dev
    all_logs = log_15a + log_15b + log_15c + log_15d + log_15e + log_15f

    assert (len(single_train), len(single_dev)) == (13, 4)
    assert (len(bridge_train), len(bridge_dev)) == (5, 2)
    assert (len(vloop_train), len(vloop_dev)) == (8, 4)
    assert (len(all_train), len(all_dev), len(all_rows)) == (26, 10, 36)

    print("\n[3/6] Running global 5-axis zero-leakage, BUG-comment, unhinted-15E & AlienLangBench audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"GLOBAL 5-AXIS ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    bug_audit = _audit_no_bug_comments(all_rows)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG COMMENT AUDIT FAILED: {json.dumps(bug_audit, indent=2)}")

    unhinted_audit = _audit_track15e_unhinted(all_rows)
    if not unhinted_audit["passed"]:
        raise RuntimeError(f"TRACK 15E UNHINTED AUDIT FAILED: {json.dumps(unhinted_audit, indent=2)}")

    w15_repos = {normalize_repo_url(x["oss_repo"]) for x in all_logs}
    w15_shas = {x["oss_commit"] for x in all_logs}
    w15_ids = {x["id"] for x in all_logs}
    assert len(w15_repos) == 36, f"Expected 36 unique Wave 15 repos, got {len(w15_repos)}"
    assert len(w15_shas) == 36, f"Expected 36 unique SHAs, got {len(w15_shas)}"
    assert len(w15_ids) == 36, f"Expected 36 unique IDs, got {len(w15_ids)}"

    print("[4/6] Writing JSONL pools and running independent disk-reload audit (36/36)...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)

    w15_hashes = {
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", bridge_train),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bridge_dev),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vloop_train),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vloop_dev),
    }

    reload_report = verify_disk_reload_all(out_dir, global_index)

    peak_rss = get_peak_rss_mib()
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    by_track: dict[str, dict[str, int]] = {}
    for tname in ALL_TRACK_NAMES:
        sub = [x for x in all_logs if x["track"] == tname]
        by_track[tname] = {
            "train": sum(1 for x in sub if x["split"] == "train"),
            "dev": sum(1 for x in sub if x["split"] == "dev"),
            "total": len(sub),
        }

    manifest = {
        "suite": "stage13-wave15-faster-than-classical",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "counts": {
            "total_tasks": 36,
            "train_total": 26,
            "dev_total": 10,
            "unique_oss_repos": len(w15_repos),
            "by_file": {
                "bridge_train.jsonl": len(bridge_train),
                "bridge_dev.jsonl": len(bridge_dev),
                "single_train.jsonl": len(single_train),
                "single_dev.jsonl": len(single_dev),
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
            },
            "by_track": by_track,
            "by_language": dict(Counter(x["language"] for x in all_logs)),
            "by_license": dict(Counter(x["oss_license"] for x in all_logs)),
        },
        "verification": {
            "build_time": {"gold_passed": 36, "gold_total": 36, "neg_rejected": 36, "neg_total": 36},
            "disk_reload": reload_report,
        },
        "leak_check": leak_audit,
        "bug_comment_audit": bug_audit,
        "unhinted_15e_audit": unhinted_audit,
        "alienlangbench_disjoint": True,
        "repos": all_logs,
        "sha256": w15_hashes,
    }
    audit = {
        "suite": "stage13-wave15-faster-than-classical",
        "lineage": LINEAGE,
        "passed": True,
        "build_time_gold_passed": 36,
        "build_time_gold_total": 36,
        "build_time_neg_rejected": 36,
        "build_time_neg_total": 36,
        "disk_reload_gold_passed": reload_report["gold_passed"],
        "disk_reload_gold_total": reload_report["gold_total"],
        "disk_reload_neg_rejected": reload_report["neg_rejected"],
        "disk_reload_neg_total": reload_report["neg_total"],
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
            "total_global_overlaps": sum(leak_audit["global_overlaps"].values()),
            "total_train_dev_overlaps": sum(leak_audit["train_dev_overlaps"].values()),
            "excluded_prior_repos": prior_repo_count,
            "excluded_prior_ids": len(used_ids),
        },
        "bug_comment_audit": bug_audit,
        "unhinted_15e_audit": unhinted_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "sha256": w15_hashes,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    w15_disk = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = w15_disk
    audit["disk_size_mib"] = w15_disk
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if w15_disk >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Wave 15 output dir size {w15_disk} MiB exceeded {MAX_OUT_DISK_MIB} MiB guardrail")

    print(
        f"\n[6/6] STAGE 13 WAVE 15 COMPLETE (36 UNIQUE REAL-OSS REPOS: 26 TRAIN / 10 DEV)!\n"
        f"  Output dir   : {out_dir} ({w15_disk:.2f} MiB)\n"
        f"  Peak tmp     : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS     : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Splits       : single=13/4, bridge=5/2, vloop=8/4 (26 train / 10 dev)\n"
        f"  Verification : 36/36 GOLD PASS, 36/36 NEG REJECT (build + independent disk-reload)\n"
        f"  Leak check   : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, global_overlaps=0, train_dev=0)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
