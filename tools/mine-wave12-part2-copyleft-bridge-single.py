#!/usr/bin/env python3
"""Stage 12 Wave 12 Part 2 — Copyleft / GPL / LGPL / AGPL / MPL Systems, Stripped-Binary,
Reactive Bridge & Deep Execution Giants (`22` unique pinned-SHA copyleft OSS repos:
`16` train / `6` dev), completing the full `44`-repo Wave 12 pack (`32` train / `12` dev)
under `runs/stage12-wave12-copyleft-giants/`.

Tracks in Part 2:
  - Track 12C (`8` train / `3` dev = `11` tasks -> `bridge_train.jsonl`, `bridge_dev.jsonl`, `ReactiveSession`):
      3 stripped `-O3 -flto -s` ELF / `wat2wasm`+`wasm-strip` WASM bridges,
      3 multi-hop `coro.*` + live SQLite/FS/HTTP fault-injection sessions,
      5 messy stateful multi-file CLI/FS/HTTP/DOM/DB host-bridge executions.
      ALL 11/11 pass `ReactiveSession` GOLD + NEG REJECT + DAG commutativity + causal violation check.
  - Track 12D (`8` train / `3` dev = `11` tasks -> `single_train.jsonl`, `single_dev.jsonl`, `dispatch_unified_verifier`):
      4 deep 6-8 window `<state_note>` stateful causal-trace tasks,
      4 native real-OSS execution tasks (Forth `gforth`, Prolog `swipl`, Erlang `erlc`+`escript`, OCaml `ocaml`),
      3 native real-OSS bugfix tasks verified by real native compilers/test runners (C `gcc`, Python `python3`, Erlang `erlc`+`escript`).
      ALL 11/11 pass `dispatch_unified_verifier` GOLD + NEG REJECT.

Merges `manifest_part1.json` (22 vloop tasks) + Part 2 (11 bridge + 11 single tasks) into the unified
44-repo `runs/stage12-wave12-copyleft-giants/manifest.json` with full 5-axis zero-leakage proof.

Hard resource guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse temp clones deleted immediately in `try/finally` (< 150 MiB peak temp disk)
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
import copy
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
    dir_size_mib,
    get_peak_temp_disk_mib,
    load_wave12_leakage_index,
    normalize_repo_url,
    rss_mib,
    write_jsonl,
)
from stage12_wave12_track_12c import mine_track_12c  # noqa: E402
from stage12_wave12_track_12d import FORBIDDEN_EVAL_LANGS, mine_track_12d  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_disk_reload_part2(out_dir: Path) -> dict[str, Any]:
    """Independently reload Part 2 JSONLs from disk and re-verify 11/11 bridge + 11/11 single GOLD & NEG."""
    print("\n=== [Independent Disk-Reload Verification] Reloading 22 Part 2 tasks from disk ===", flush=True)
    btr = _read_jsonl(out_dir / "bridge_train.jsonl")
    bdv = _read_jsonl(out_dir / "bridge_dev.jsonl")
    str_ = _read_jsonl(out_dir / "single_train.jsonl")
    sdv = _read_jsonl(out_dir / "single_dev.jsonl")
    assert len(btr) == 8 and len(bdv) == 3, f"Bridge counts mismatch on disk: {len(btr)}/{len(bdv)}"
    assert len(str_) == 8 and len(sdv) == 3, f"Single counts mismatch on disk: {len(str_)}/{len(sdv)}"

    bridge_gold = bridge_neg = 0
    for i, row in enumerate(btr + bdv, 1):
        tid = row["id"]
        assert row["oss_license"] in COPYLEFT_LICENSES, f"{tid}: non-copyleft {row['oss_license']}"
        assert len(row["oss_commit"]) == 40, f"{tid}: bad SHA"
        task = row["task"]
        # GOLD replay in fresh ReactiveSession from assistant tool_calls + final complete in messages
        sess = ReactiveSession(task)
        try:
            final_res = None
            for msg in row["messages"]:
                if msg.get("role") != "assistant":
                    continue
                final_res = sess.step(msg)
            assert final_res and final_res["done"] and final_res["grade"]["success"], f"{tid}: reload GOLD failed: {final_res}"
            bridge_gold += 1
        finally:
            sess.close()
        # NEG control: premature wrong completion must fail
        nsess = ReactiveSession(task)
        try:
            nres = nsess.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}})})
            assert nres["done"] and not nres["grade"]["success"], f"{tid}: reload NEG unexpectedly passed"
            bridge_neg += 1
        finally:
            nsess.close()
        print(f"  [RELOAD 12C {i:02d}/11] {tid:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    single_gold = single_neg = 0
    for i, row in enumerate(str_ + sdv, 1):
        tid = row["id"]
        assert row["oss_license"] in COPYLEFT_LICENSES, f"{tid}: non-copyleft {row['oss_license']}"
        assert len(row["oss_commit"]) == 40, f"{tid}: bad SHA"
        assert str(row.get("language", "")).lower() not in FORBIDDEN_EVAL_LANGS, f"{tid}: forbidden eval lang"
        gold_pred = str(row["messages"][-1]["content"])
        gres = dispatch_unified_verifier(row, gold_pred)
        assert gres.get("passed"), f"{tid}: reload GOLD failed: {gres}"
        single_gold += 1

        v = row["verifier"]
        if v["kind"].endswith("_exec_json"):
            neg_pred = '{"__wrong__": 999999}'
        else:
            bug_file = v["bug_file"]
            orig_buggy = v["workspace_files"][bug_file]
            neg_pred = f"```{row['language']}\n{orig_buggy}\n```"
        nres = dispatch_unified_verifier(row, neg_pred)
        assert not nres.get("passed"), f"{tid}: reload NEG unexpectedly passed: {nres}"
        single_neg += 1
        print(f"  [RELOAD 12D {i:02d}/11] {tid:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    return {
        "passed": True,
        "bridge_gold_passed": bridge_gold,
        "bridge_neg_rejected": bridge_neg,
        "single_gold_passed": single_gold,
        "single_neg_rejected": single_neg,
        "total_gold_passed": bridge_gold + single_gold,
        "total_neg_rejected": bridge_neg + single_neg,
        "total_tasks": 22,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage12_wave12_leak_check.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--only-track", choices=["12c", "12d"], default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    p1_manifest_path = out_dir / "manifest_part1.json"
    assert p1_manifest_path.is_file(), f"Missing Part 1 manifest: {p1_manifest_path}"
    p1_manifest = json.loads(p1_manifest_path.read_text(encoding="utf-8"))
    vloop_train = _read_jsonl(out_dir / "vloop_train.jsonl")
    vloop_dev = _read_jsonl(out_dir / "vloop_dev.jsonl")
    assert len(vloop_train) == 16 and len(vloop_dev) == 6, f"Part 1 vloop counts unexpected: {len(vloop_train)}/{len(vloop_dev)}"

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ + Wave 12 Part 1 (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave12_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    # Exclude ALL 22 Part 1 repos before mining Part 2
    p1_repos = {normalize_repo_url(r["oss_repo"]) for r in p1_manifest.get("repos", [])}
    assert len(p1_repos) == 22, f"Expected 22 Part 1 repos, got {len(p1_repos)}"
    used_repos.update(p1_repos)
    print(f"      Loaded {len(global_index)} prior pools + 22 Part 1 repos = {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    if args.verify_only:
        res = verify_disk_reload_part2(out_dir)
        print(f"\n[VERIFY-ONLY COMPLETE] {res}", flush=True)
        return 0

    if args.only_track is not None:
        if args.only_track == "12c":
            btr, bdv, lg = mine_track_12c(used_repos, out_dir)
            print(f"[SMOKE 12C] train={len(btr)} dev={len(bdv)} verified={len(lg)} peak_tmp={get_peak_temp_disk_mib()}MiB RSS={rss_mib():.1f}MiB", flush=True)
        else:
            str_, sdv, lg = mine_track_12d(used_repos, out_dir)
            print(f"[SMOKE 12D] train={len(str_)} dev={len(sdv)} verified={len(lg)} peak_tmp={get_peak_temp_disk_mib()}MiB RSS={rss_mib():.1f}MiB", flush=True)
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0

    print("[2/5] Mining and 100%-verifying Track 12C (11 bridge) + Track 12D (11 single) = 22 copyleft OSS tasks...", flush=True)
    bridge_train, bridge_dev, log_12c = mine_track_12c(used_repos, out_dir)
    gc.collect()
    single_train, single_dev, log_12d = mine_track_12d(used_repos, out_dir)
    gc.collect()

    assert len(bridge_train) == 8 and len(bridge_dev) == 3
    assert len(single_train) == 8 and len(single_dev) == 3

    part2_train = bridge_train + single_train
    part2_dev = bridge_dev + single_dev
    part2_logs = log_12c + log_12d

    all_w12_train = vloop_train + part2_train
    all_w12_dev = vloop_dev + part2_dev
    assert len(all_w12_train) == 32 and len(all_w12_dev) == 12

    print("\n[3/5] Running unified 44-repo 5-axis global zero-leakage & strict license audits...", flush=True)
    # A. Part 2 vs Part 1 strict disjointness
    p2_repo_set = {normalize_repo_url(x["oss_repo"]) for x in part2_logs}
    p2_sha_set = {x["oss_commit"] for x in part2_logs}
    p1_sha_set = {r["oss_commit"] for r in p1_manifest["repos"]}
    p1_id_set = {r["id"] for r in p1_manifest["repos"]}
    p2_id_set = {x["id"] for x in part2_logs}
    assert len(p2_repo_set) == 22, f"Expected 22 unique Part 2 repos, got {len(p2_repo_set)}"
    assert len(p2_sha_set) == 22, f"Expected 22 unique Part 2 SHAs, got {len(p2_sha_set)}"
    assert not (p1_repos & p2_repo_set), f"Part 1 / Part 2 repo overlap: {p1_repos & p2_repo_set}"
    assert not (p1_sha_set & p2_sha_set), f"Part 1 / Part 2 SHA overlap: {p1_sha_set & p2_sha_set}"
    assert not (p1_id_set & p2_id_set), f"Part 1 / Part 2 ID overlap: {p1_id_set & p2_id_set}"

    # B. Full 44-repo (32 train / 12 dev) 5-axis audit against ALL 678+ prior pools + internal train/dev split
    leak_audit = audit_global_zero_leakage(
        _audit_view(all_w12_train),
        _audit_view(all_w12_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"UNIFIED 44-REPO ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    for x in part2_logs:
        assert x["oss_license"] in COPYLEFT_LICENSES, f"Non-copyleft license in Part 2: {x}"
        assert len(x["oss_commit"]) == 40, f"Invalid SHA in Part 2: {x}"
        assert x["gold_passed"] and x["neg_rejected"], f"Incomplete verification: {x}"
        assert str(x["language"]).lower() not in FORBIDDEN_EVAL_LANGS, f"AlienLangBench leak: {x}"

    print("[4/5] Writing Part 2 JSONLs & unified 44-repo manifest.json...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    part2_hashes = {
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", bridge_train),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bridge_dev),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
    }

    reload_summary = verify_disk_reload_part2(out_dir)

    peak_rss = round(rss_mib(), 1)
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    # Merge Part 1 + Part 2 into unified 44-repo manifest.json
    p1_repos_list = list(p1_manifest["repos"])
    p2_repos_list = [
        {
            "id": x["id"],
            "track": x["track"],
            "split": x["split"],
            "env_type": x["env_type"],
            "language": x["language"],
            "oss_repo": x["oss_repo"],
            "oss_commit": x["oss_commit"],
            "oss_license": x["oss_license"],
            "upstream_source_files": x.get("upstream_source_files", 0),
            "gold_passed": x["gold_passed"],
            "neg_rejected": x["neg_rejected"],
        }
        for x in part2_logs
    ]
    all_44_repos = p1_repos_list + p2_repos_list
    assert len({normalize_repo_url(r["oss_repo"]) for r in all_44_repos}) == 44
    assert len({r["oss_commit"] for r in all_44_repos}) == 44
    assert len({r["id"] for r in all_44_repos}) == 44

    all_hashes = {
        "vloop_train.jsonl": _file_sha256(out_dir / "vloop_train.jsonl"),
        "vloop_dev.jsonl": _file_sha256(out_dir / "vloop_dev.jsonl"),
        **part2_hashes,
    }
    combined_licenses = dict(Counter(r["oss_license"] for r in all_44_repos))
    combined_langs = dict(Counter(r["language"] for r in all_44_repos))
    p1_peak_rss = float(p1_manifest.get("peak_rss_mib", 0.0))
    p1_peak_tmp = float(p1_manifest.get("peak_temp_disk_mib", 0.0))

    manifest = {
        "suite": "stage12-wave12-copyleft-giants",
        "lineage": LINEAGE,
        "part1_elapsed_s": p1_manifest.get("elapsed_s"),
        "part2_elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": max(peak_rss, p1_peak_rss),
        "part1_peak_rss_mib": p1_peak_rss,
        "part2_peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "peak_temp_disk_mib": max(peak_tmp, p1_peak_tmp),
        "part1_peak_temp_disk_mib": p1_peak_tmp,
        "part2_peak_temp_disk_mib": peak_tmp,
        "max_temp_disk_guardrail_mib": MAX_TEMP_DISK_MIB,
        "counts": {
            "total_tasks": 44,
            "train_total": 32,
            "dev_total": 12,
            "unique_copyleft_repos": 44,
            "unique_pinned_shas": 44,
            "by_file": {
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
                "bridge_train.jsonl": len(bridge_train),
                "bridge_dev.jsonl": len(bridge_dev),
                "single_train.jsonl": len(single_train),
                "single_dev.jsonl": len(single_dev),
            },
            "by_track": {
                **p1_manifest["counts"]["by_track"],
                "12C_copyleft_systems_binary_reactive_bridge": {"train": len(bridge_train), "dev": len(bridge_dev), "total": len(log_12c)},
                "12D_copyleft_deep_exec_statenote_bugfix_single": {"train": len(single_train), "dev": len(single_dev), "total": len(log_12d)},
            },
            "by_language": combined_langs,
        },
        "verification": {
            "gold_passed": 44,
            "gold_total": 44,
            "neg_rejected": 44,
            "neg_total": 44,
            "part1_vloop": {
                "gold_passed": p1_manifest["verification"]["gold_passed"],
                "gold_total": p1_manifest["verification"]["gold_total"],
                "neg_rejected": p1_manifest["verification"]["neg_rejected"],
                "neg_total": p1_manifest["verification"]["neg_total"],
                "track12a_min_gold_score": p1_manifest["verification"]["track12a_min_gold_score"],
                "track12a_max_gold_score": p1_manifest["verification"]["track12a_max_gold_score"],
                "track12b_min_packed_files": p1_manifest["verification"]["track12b_min_packed_files"],
                "track12b_max_packed_files": p1_manifest["verification"]["track12b_max_packed_files"],
                "track12b_handover_tasks": p1_manifest["verification"]["track12b_handover_tasks"],
            },
            "part2_bridge_12c": {
                "gold_passed": sum(1 for x in log_12c if x["gold_passed"]),
                "gold_total": len(log_12c),
                "neg_rejected": sum(1 for x in log_12c if x["neg_rejected"]),
                "neg_total": len(log_12c),
                "nested_depth2_verified": sum(1 for x in log_12c if x.get("max_coro_depth", 0) >= 2),
                "coro_list_verified": sum(1 for x in log_12c if x.get("coro_list_used")),
                "dag_commute_passed": sum(1 for x in log_12c if x.get("dag_commute_passed")),
                "causal_violation_rejected": sum(1 for x in log_12c if x.get("causal_violation_rejected")),
                "handover_verified": sum(1 for x in log_12c if x.get("handover_verified")),
                "total_faults_triggered": sum(int(x.get("faults_triggered", 0)) for x in log_12c),
                "total_peer_mutations": sum(int(x.get("peer_mutations_triggered", 0)) for x in log_12c),
            },
            "part2_single_12d": {
                "gold_passed": sum(1 for x in log_12d if x["gold_passed"]),
                "gold_total": len(log_12d),
                "neg_rejected": sum(1 for x in log_12d if x["neg_rejected"]),
                "neg_total": len(log_12d),
                "state_note_6_to_8w_tasks": sum(1 for x in log_12d if int(x.get("state_note_windows", 0)) >= 6),
                "native_exec_tasks": sum(1 for x in log_12d if x.get("verifier_kind") == "wave31_exec_json"),
                "native_bugfix_tasks": sum(1 for x in log_12d if str(x.get("verifier_kind", "")).endswith("_native_bugfix")),
            },
            "part2_disk_reload_verification": reload_summary,
        },
        "leak_check": {
            **leak_audit,
            "part1_vs_part2_repo_overlaps": 0,
            "part1_vs_part2_sha_overlaps": 0,
            "part1_vs_part2_id_overlaps": 0,
            "alienlangbench_disjoint": True,
        },
        "zero_hint_audit": p1_manifest.get("zero_hint_audit", {"passed": True}),
        "licenses": combined_licenses,
        "repos": all_44_repos,
        "sha256": all_hashes,
        "verification_log_part1": p1_manifest.get("verification_log", []),
        "verification_log_part2": part2_logs,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    disk_mib = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = disk_mib
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if disk_mib >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Output directory size {disk_mib} MiB exceeded strict guardrail {MAX_OUT_DISK_MIB} MiB")

    print(
        f"\n[5/5] STAGE 12 WAVE 12 COMPLETE (ALL 44 COPYLEFT OSS GIANTS)!\n"
        f"  Output dir  : {out_dir}\n"
        f"  Disk size   : {disk_mib:.2f} MiB (< {MAX_OUT_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Part 2 tmp  : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Part 2 RSS  : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Full Wave 12: 44 tasks (32 train / 12 dev) across 44 unique copyleft OSS giants\n"
        f"  Files       : vloop=16/6, bridge=8/3, single=8/3\n"
        f"  Verification: 44/44 GOLD PASS, 44/44 NEG REJECT\n"
        f"  Leak check  : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, overlaps={sum(leak_audit['global_overlaps'].values())}, train_dev={sum(leak_audit['train_dev_overlaps'].values())})\n"
        f"  Licenses    : {combined_licenses}\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
