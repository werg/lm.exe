#!/usr/bin/env python3
"""Stage 13 Wave 13 — Real-OSS Extreme Stretch Pack
(`runs/stage13-wave13-extreme-stretch/`, 28 unique pinned-SHA real OSS repos: 20 train / 8 dev).

Mines, builds, natively verifies, and independently disk-reload-audits 28 brand-new real OSS tasks
across 4 extreme-stretch tracks with ZERO overlap across ALL existing `runs/` pools and ZERO
language overlap with `AlienLangBench v1` (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`):

  - Track 13A (`stage13_w13_coro_fanout_cancel_bridge`, 5 train / 2 dev, `ReactiveSession`):
      Dynamic fan-out/fan-in + cancellation `coro.*` pools (`coro.spawn`, `coro.fork`,
      `coro.resume`, `coro.list`, `coro.close`) + live SQLite `SAVEPOINT` / HTTP `429`/`503`
      fault recovery + `context.handover` explicitly declared in `operations` & `tool_declare`.
  - Track 13B (`stage13_w13_deep_10w_statenote_notool`, 5 train / 2 dev, `dispatch_unified_verifier`):
      Zero-tool 10–12 window deep `<state_note>` execution (VM/AEAD/LZMA2/Kconfig) & live native
      10–12 round Forth (`gforth`), Prolog (`swipl`), Erlang (`erlc`+`escript`) execution.
  - Track 13C (`stage13_w13_megarepo_port_multibin_vloop`, 5 train / 2 dev, `TransformRepoEnv`):
      80–200+ file real OSS repos with chained 2–3 window `context.handover` cross-language ports
      (C->Rust, Python->Go, JS->Rust, C->Go) and multi-module stripped `-O3 -flto -s` ELF+`.so`
      (+ stripped WASM) reverse-execution & specialization.
  - Track 13D (`stage13_w13_coupled_pde_opt_vloop`, 5 train / 2 dev, `NumericalOptLoopEnv`):
      Unhinted coupled multi-stage scientific/HPC/optimization tasks (`gold >= 1.35`, ZERO hints).

Hard resource guardrails (shared 30 GB host running live Stage 10 RL):
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse temp clones deleted immediately in `try/finally` (< 190 MiB temp disk)
  - Peak RSS < 1200 MiB (`< 1.2 GB`), output directory < 25 MiB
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

from stage13_wave13_common import (  # noqa: E402
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OSS_LICENSES,
    OUT_DIR,
    TRACK13A_NAME,
    TRACK13B_NAME,
    TRACK13C_NAME,
    TRACK13D_NAME,
    audit_global_zero_leakage,
    audit_track13d_zero_hints,
    dir_size_mib,
    file_sha256,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    load_wave13_leakage_index,
    make_gold_and_neg_plans,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    track_peak_rss,
    write_jsonl,
)
from stage13_wave13_track_13a import mine_track_13a  # noqa: E402
from stage13_wave13_track_13b import mine_track_13b  # noqa: E402
from stage13_wave13_track_13c import ALL_13C_SPECS, mine_track_13c  # noqa: E402
from stage13_wave13_track_13d import ALL_13D_SPECS, mine_track_13d  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def verify_disk_reload_all(out_dir: Path, global_index: dict[str, dict[str, set[str]]]) -> dict[str, Any]:
    """Independently reload ALL 6 JSONL files (28 tasks) from disk and re-verify GOLD PASS + NEG REJECT + audits."""
    print("\n=== [Independent Disk-Reload Audit] Reloading all 28 Wave 13 tasks from disk ===", flush=True)
    btr = _read_jsonl(out_dir / "bridge_train.jsonl")
    bdv = _read_jsonl(out_dir / "bridge_dev.jsonl")
    str_ = _read_jsonl(out_dir / "single_train.jsonl")
    sdv = _read_jsonl(out_dir / "single_dev.jsonl")
    vtr = _read_jsonl(out_dir / "vloop_train.jsonl")
    vdv = _read_jsonl(out_dir / "vloop_dev.jsonl")

    assert len(btr) == 5 and len(bdv) == 2, f"Bridge split mismatch: {len(btr)}/{len(bdv)}"
    assert len(str_) == 5 and len(sdv) == 2, f"Single split mismatch: {len(str_)}/{len(sdv)}"
    assert len(vtr) == 10 and len(vdv) == 4, f"Vloop split mismatch: {len(vtr)}/{len(vdv)}"

    spec_by_tid: dict[str, dict[str, Any]] = {}
    for fn in ALL_13C_SPECS:
        sp = fn()
        tid = f"s13-w13-t13c-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "13c", "sp": sp}
    for fn in ALL_13D_SPECS:
        sp = fn()
        tid = f"s13-w13-t13d-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "13d", "sp": sp}

    bridge_gold = bridge_neg = 0
    for i, row in enumerate(btr + bdv, 1):
        tid = row["id"]
        assert len(row["oss_commit"]) == 40
        assert row["oss_license"] in OSS_LICENSES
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
            bridge_gold += 1
        finally:
            sess.close()
        nsess = ReactiveSession(row["task"])
        try:
            nres = nsess.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}})})
            assert nres["done"] and not nres["grade"]["success"], f"{tid}: reload NEG unexpectedly passed"
            bridge_neg += 1
        finally:
            nsess.close()
        track_peak_rss()
        print(f"  [RELOAD 13A {i:02d}/07] {tid:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    single_gold = single_neg = 0
    for i, row in enumerate(str_ + sdv, 1):
        tid = row["id"]
        assert len(row["oss_commit"]) == 40
        assert str(row.get("language", "")).lower() not in FORBIDDEN_EVAL_LANGS
        for m in row["messages"]:
            assert m.get("role") != "tool_declare" and not m.get("tool_calls")
        gold_pred = str(row["messages"][-1]["content"])
        gres = dispatch_unified_verifier(row, gold_pred)
        assert gres.get("passed"), f"{tid}: reload GOLD failed: {gres}"
        single_gold += 1
        nres = dispatch_unified_verifier(row, '{"__wrong__": 999999}')
        assert not nres.get("passed"), f"{tid}: reload NEG unexpectedly passed: {nres}"
        single_neg += 1
        track_peak_rss()
        print(f"  [RELOAD 13B {i:02d}/07] {tid:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    vloop_gold = vloop_neg = 0
    min_13d_score = 999.0
    max_13d_score = 0.0
    for i, row in enumerate(vtr + vdv, 1):
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        assert len(row["oss_commit"]) == 40
        v = row["verifier"]
        ws_tar = Path(v["workspace_tar_gz"])
        if not ws_tar.is_absolute():
            ws_tar = REPO_ROOT / v["workspace_tar_gz"]
            if not ws_tar.is_file():
                ws_tar = out_dir / v["workspace_tar_gz"]
        assert ws_tar.is_file(), f"{tid}: missing workspace tar {v['workspace_tar_gz']}"
        assert file_sha256(ws_tar) == row["workspace_tar_sha256"], f"{tid}: tar sha256 mismatch"

        entry = spec_by_tid[tid]
        sp = entry["sp"]
        if entry["kind"] == "13d":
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
            assert gr["passed"] and gr["score"] >= 1.35, f"{tid}: disk-reload GOLD score {gr['score']} < 1.35"
            assert not nr["passed"], f"{tid}: disk-reload NEG unexpectedly passed"
            min_13d_score = min(min_13d_score, gr["score"])
            max_13d_score = max(max_13d_score, gr["score"])
        else:
            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            ho_windows = int(sp.get("handover_windows", 2))
            gold_plan: list[dict[str, Any]] = [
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

        vloop_gold += 1
        vloop_neg += 1
        track_peak_rss()
        tag = "13D" if entry["kind"] == "13d" else "13C"
        print(f"  [RELOAD {tag} {i:02d}/14] {tid:48s} GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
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
    hint_audit = audit_track13d_zero_hints(all_rows)
    assert hint_audit["passed"], f"Disk-reload zero-hint audit failed: {hint_audit}"

    langs = {str(r.get("language", "")).lower() for r in all_rows}
    assert not (langs & FORBIDDEN_EVAL_LANGS), f"AlienLangBench overlap: {langs & FORBIDDEN_EVAL_LANGS}"

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    return {
        "passed": True,
        "gold_passed": bridge_gold + single_gold + vloop_gold,
        "gold_total": len(all_rows),
        "neg_rejected": bridge_neg + single_neg + vloop_neg,
        "neg_total": len(all_rows),
        "by_env": {
            "bridge": {"gold_passed": bridge_gold, "neg_rejected": bridge_neg, "total": len(btr) + len(bdv)},
            "single": {"gold_passed": single_gold, "neg_rejected": single_neg, "total": len(str_) + len(sdv)},
            "vloop": {"gold_passed": vloop_gold, "neg_rejected": vloop_neg, "total": len(vtr) + len(vdv)},
        },
        "track13d_min_gold_score": round(min_13d_score, 4),
        "track13d_max_gold_score": round(max_13d_score, 4),
        "leak_audit": leak_audit,
        "zero_hint_audit": hint_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": get_peak_rss_mib(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage13_wave13_leak_check.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--only-track", choices=["13a", "13b", "13c", "13d"], default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave13_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    used_ids: set[str] = {i for b in global_index.values() for i in b.get("ids", set())}
    print(
        f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos, "
        f"{len(used_ids)} excluded IDs (RSS={rss_mib():.0f} MiB)",
        flush=True,
    )

    if args.verify_only:
        rep = verify_disk_reload_all(out_dir, global_index)
        print(f"\n[VERIFY-ONLY COMPLETE] {rep['gold_passed']}/{rep['gold_total']} GOLD PASS, "
              f"{rep['neg_rejected']}/{rep['neg_total']} NEG REJECT, "
              f"13D scores=[{rep['track13d_min_gold_score']:.3f}, {rep['track13d_max_gold_score']:.3f}], "
              f"peak_rss={rep['peak_rss_mib']} MiB", flush=True)
        return 0

    if args.only_track is not None:
        if args.only_track == "13a":
            tr, dv, lg = mine_track_13a(used_repos, out_dir)
        elif args.only_track == "13b":
            tr, dv, lg = mine_track_13b(used_repos, out_dir)
        elif args.only_track == "13c":
            tr, dv, lg = mine_track_13c(used_repos, out_dir)
        else:
            tr, dv, lg = mine_track_13d(used_repos, out_dir)
            ha = audit_track13d_zero_hints(tr + dv)
            assert ha["passed"], f"Track 13D zero-hint audit failed: {ha}"
        print(f"[SMOKE {args.only_track.upper()}] train={len(tr)} dev={len(dv)} verified={len(lg)} "
              f"peak_tmp={get_peak_temp_disk_mib()}MiB peak_rss={get_peak_rss_mib()}MiB", flush=True)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0

    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)

    print("[2/5] Mining and 100%-verifying all 4 Wave 13 tracks (28 repos: 20 train / 8 dev)...", flush=True)
    btr, bdv, log_13a = mine_track_13a(used_repos, out_dir)
    gc.collect()
    str_, sdv, log_13b = mine_track_13b(used_repos, out_dir)
    gc.collect()
    vtr_c, vdv_c, log_13c = mine_track_13c(used_repos, out_dir)
    gc.collect()
    vtr_d, vdv_d, log_13d = mine_track_13d(used_repos, out_dir)
    gc.collect()

    vtr = vtr_c + vtr_d
    vdv = vdv_c + vdv_d
    all_train = btr + str_ + vtr
    all_dev = bdv + sdv + vdv
    all_rows = all_train + all_dev
    all_logs = log_13a + log_13b + log_13c + log_13d

    assert len(btr) == 5 and len(bdv) == 2
    assert len(str_) == 5 and len(sdv) == 2
    assert len(vtr_c) == 5 and len(vdv_c) == 2
    assert len(vtr_d) == 5 and len(vdv_d) == 2
    assert len(all_train) == 20 and len(all_dev) == 8 and len(all_rows) == 28

    print("\n[3/5] Running global 5-axis zero-leakage, zero-hint & AlienLangBench audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"GLOBAL 5-AXIS ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    hint_audit = audit_track13d_zero_hints(all_rows)
    if not hint_audit["passed"]:
        raise RuntimeError(f"TRACK 13D ZERO-HINT AUDIT FAILED: {json.dumps(hint_audit, indent=2)}")

    repo_set = {normalize_repo_url(x["oss_repo"]) for x in all_logs}
    sha_set = {x["oss_commit"] for x in all_logs}
    id_set = {x["id"] for x in all_logs}
    assert len(repo_set) == 28, f"Expected 28 unique repos, got {len(repo_set)}"
    assert len(sha_set) == 28, f"Expected 28 unique SHAs, got {len(sha_set)}"
    assert len(id_set) == 28, f"Expected 28 unique IDs, got {len(id_set)}"
    for x in all_logs:
        assert len(x["oss_commit"]) == 40
        assert x["gold_passed"] and x["neg_rejected"]
        assert str(x["language"]).lower() not in FORBIDDEN_EVAL_LANGS

    print("[4/5] Writing JSONL pools and running independent disk-reload audit (28/28)...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    file_hashes = {
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", btr),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bdv),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", str_),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", sdv),
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vtr),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vdv),
    }

    reload_report = verify_disk_reload_all(out_dir, global_index)

    peak_rss = get_peak_rss_mib()
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    manifest = {
        "suite": "stage13-wave13-extreme-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "peak_temp_disk_mib": peak_tmp,
        "max_temp_disk_guardrail_mib": MAX_TEMP_DISK_MIB,
        "counts": {
            "total_tasks": 28,
            "train_total": 20,
            "dev_total": 8,
            "unique_oss_repos": len(repo_set),
            "unique_pinned_shas": len(sha_set),
            "by_file": {
                "bridge_train.jsonl": len(btr),
                "bridge_dev.jsonl": len(bdv),
                "single_train.jsonl": len(str_),
                "single_dev.jsonl": len(sdv),
                "vloop_train.jsonl": len(vtr),
                "vloop_dev.jsonl": len(vdv),
            },
            "by_track": {
                TRACK13A_NAME: {"train": len(btr), "dev": len(bdv), "total": len(log_13a)},
                TRACK13B_NAME: {"train": len(str_), "dev": len(sdv), "total": len(log_13b)},
                TRACK13C_NAME: {"train": len(vtr_c), "dev": len(vdv_c), "total": len(log_13c)},
                TRACK13D_NAME: {"train": len(vtr_d), "dev": len(vdv_d), "total": len(log_13d)},
            },
            "by_language": dict(Counter(x["language"] for x in all_logs)),
            "by_license": dict(Counter(x["oss_license"] for x in all_logs)),
        },
        "verification": {
            "build_time": {
                "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
                "gold_total": len(all_logs),
                "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
                "neg_total": len(all_logs),
                "track13a_handover_verified": sum(1 for x in log_13a if x.get("handover_verified")),
                "track13b_min_windows": min(int(x.get("state_note_windows", 0)) for x in log_13b),
                "track13b_max_windows": max(int(x.get("state_note_windows", 0)) for x in log_13b),
                "track13c_min_packed_files": min(int(x.get("file_count", 0)) for x in log_13c),
                "track13c_max_packed_files": max(int(x.get("file_count", 0)) for x in log_13c),
                "track13c_multibin_oracle_verified": sum(1 for x in log_13c if x.get("multibin_oracle_verified")),
                "track13d_min_gold_score": min(float(x["gold_score"]) for x in log_13d),
                "track13d_max_gold_score": max(float(x["gold_score"]) for x in log_13d),
            },
            "disk_reload": reload_report,
        },
        "leak_check": leak_audit,
        "zero_hint_audit": hint_audit,
        "alienlangbench_disjoint": True,
        "repos": [
            {
                "id": x["id"],
                "track": x["track"],
                "subtrack": x["subtrack"],
                "split": x["split"],
                "env_type": x["env_type"],
                "language": x["language"],
                "oss_repo": x["oss_repo"],
                "oss_commit": x["oss_commit"],
                "oss_license": x["oss_license"],
                "upstream_source_files": x.get("upstream_source_files", 0),
                "file_count": x.get("file_count"),
                "gold_passed": x["gold_passed"],
                "gold_score": x.get("gold_score"),
                "neg_rejected": x["neg_rejected"],
            }
            for x in all_logs
        ],
        "sha256": file_hashes,
        "verification_log": all_logs,
    }

    audit_report = {
        "suite": "stage13-wave13-extreme-stretch",
        "lineage": LINEAGE,
        "passed": True,
        "build_time_gold_passed": manifest["verification"]["build_time"]["gold_passed"],
        "build_time_gold_total": 28,
        "build_time_neg_rejected": manifest["verification"]["build_time"]["neg_rejected"],
        "build_time_neg_total": 28,
        "disk_reload_gold_passed": reload_report["gold_passed"],
        "disk_reload_gold_total": reload_report["gold_total"],
        "disk_reload_neg_rejected": reload_report["neg_rejected"],
        "disk_reload_neg_total": reload_report["neg_total"],
        "track13d_score_range": [
            reload_report["track13d_min_gold_score"],
            reload_report["track13d_max_gold_score"],
        ],
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
            "total_global_overlaps": sum(leak_audit["global_overlaps"].values()),
            "total_train_dev_overlaps": sum(leak_audit["train_dev_overlaps"].values()),
            "excluded_prior_repos": len(used_repos) - 28,
            "excluded_prior_ids": len(used_ids),
        },
        "zero_hint_audit": hint_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "sha256": file_hashes,
    }

    manifest_path = out_dir / "manifest.json"
    audit_path = out_dir / "audit_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit_path.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    disk_mib = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = disk_mib
    audit_report["disk_size_mib"] = disk_mib
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit_path.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")
    if disk_mib >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Output directory size {disk_mib} MiB exceeded strict guardrail {MAX_OUT_DISK_MIB} MiB")

    print(
        f"\n[5/5] STAGE 13 WAVE 13 COMPLETE (ALL 28 REAL-OSS EXTREME STRETCH REPOS)!\n"
        f"  Output dir  : {out_dir}\n"
        f"  Disk size   : {disk_mib:.2f} MiB (< {MAX_OUT_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak tmp    : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS    : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Tasks       : 28 (20 train / 8 dev) across 28 unique pinned-SHA OSS repos\n"
        f"  Files       : bridge=5/2, single=5/2, vloop=10/4 (13C=5/2, 13D=5/2)\n"
        f"  Verification: 28/28 GOLD PASS, 28/28 NEG REJECT (build + independent disk-reload)\n"
        f"  13D scores  : [{reload_report['track13d_min_gold_score']:.3f}, {reload_report['track13d_max_gold_score']:.3f}] (>= 1.35)\n"
        f"  Leak check  : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, global_overlaps=0, train_dev=0)\n"
        f"  Zero-hint   : passed={hint_audit['passed']} (hints=0, bugs=0)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
