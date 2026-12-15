#!/usr/bin/env python3
"""Stage 14 Wave 14 — Meta-Computation + Real-OSS Bug Resilience / Self-Healing
(`runs/stage14-wave14-meta-and-resilience/`, 30 unique pinned-SHA real OSS repos: 20 train / 10 dev)
PLUS Dedicated Held-Out `BugResilienceBench`
(`runs/bug-resilience-bench/bug_resilience_bench.jsonl`, 20 unique pinned-SHA real OSS repos: 4 per Family A–E).

Tracks:
  - Track 14A (`stage14_w14_semantic_futamura_f1_vloop`, 7 repos: 5 train / 2 dev, `TransformRepoEnv`):
      Semantic-to-Formal Futamura F1 Compilation (`spec.pseudo` / NL spec -> standalone C/Rust/Go/Python).
  - Track 14B (`stage14_w14_real_interp_f23_vloop`, 7 repos: 5 train / 2 dev, `TransformRepoEnv`):
      Real-World OSS Interpreter F2/F3 Specialization (`mix(int, p)` / `mix(mix, int)`) verified on unseen guest programs.
  - Track 14C (`stage14_w14_bug_resilience_self_heal`, 16 repos: 10 train / 6 dev across `single` 6/4 & `bridge` 4/2):
      Automatic Bug Resilience / Self-Healing across Families A–E with live native classical crash verification.
  - Dedicated Held-Out `BugResilienceBench` (`runs/bug-resilience-bench/bug_resilience_bench.jsonl`, 20 repos = 4 x 5 families):
      Proves Classical Native Runtime gets 0% on Families A–C (and 0% naive on D) and 100% on Family E (`adversarial_no_overheal`),
      while Resilient Gold gets 100% PASS and NEG (including over-healing on E) gets 100% REJECT.

Hard host disk & RAM guardrails:
  - Peak RSS < 1200 MiB (`< 1.2 GB`), peak temp clone disk < 190 MiB (`< 200 MB`), output dir < 25 MiB
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`), `timeout -k 2 15` & `stdin=DEVNULL` on all probes.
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

from stage14_wave14_common import (  # noqa: E402
    BENCH_DIR,
    BENCH_LINEAGE,
    BENCH_TRACK_NAME,
    BUG_FAMILIES,
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OSS_LICENSES,
    OUT_DIR,
    TRACK14A_NAME,
    TRACK14B_NAME,
    TRACK14C_NAME,
    audit_global_zero_leakage,
    dir_size_mib,
    file_sha256,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    has_bug_comment,
    load_wave14_leakage_index,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    track_peak_rss,
    write_jsonl,
)
from stage14_wave14_track_14a import ALL_14A_SPECS, mine_track_14a  # noqa: E402
from stage14_wave14_track_14b import ALL_14B_SPECS, mine_track_14b  # noqa: E402
from stage14_wave14_track_14c import mine_track_14c  # noqa: E402
from stage14_bug_resilience_bench import mine_bug_resilience_bench  # noqa: E402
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


def _reload_verify_bridge_row(row: dict[str, Any]) -> None:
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
    assert len(row["oss_commit"]) == 40
    assert row["oss_license"] in OSS_LICENSES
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
    bench_dir: Path,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Independently reload ALL 30 Wave 14 tasks + 20 BugResilienceBench tasks from disk and re-verify."""
    print("\n=== [Independent Disk-Reload Audit] Reloading all 30 Wave 14 + 20 BugResilienceBench tasks ===", flush=True)
    btr = _read_jsonl(out_dir / "bridge_train.jsonl")
    bdv = _read_jsonl(out_dir / "bridge_dev.jsonl")
    str_ = _read_jsonl(out_dir / "single_train.jsonl")
    sdv = _read_jsonl(out_dir / "single_dev.jsonl")
    vtr = _read_jsonl(out_dir / "vloop_train.jsonl")
    vdv = _read_jsonl(out_dir / "vloop_dev.jsonl")
    brb = _read_jsonl(bench_dir / "bug_resilience_bench.jsonl")

    assert len(btr) == 4 and len(bdv) == 2, f"Bridge split mismatch: {len(btr)}/{len(bdv)}"
    assert len(str_) == 6 and len(sdv) == 4, f"Single split mismatch: {len(str_)}/{len(sdv)}"
    assert len(vtr) == 10 and len(vdv) == 4, f"Vloop split mismatch: {len(vtr)}/{len(vdv)}"
    assert len(brb) == 20, f"BugResilienceBench size mismatch: {len(brb)}"

    spec_by_tid: dict[str, dict[str, Any]] = {}
    for fn in ALL_14A_SPECS:
        sp = fn()
        tid = f"s14-w14-t14a-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "14a", "sp": sp}
    for fn in ALL_14B_SPECS:
        sp = fn()
        tid = f"s14-w14-t14b-{sp['idx']:02d}-{sp['proj'].lower()}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"
        spec_by_tid[tid] = {"kind": "14b", "sp": sp}

    bridge_ok = 0
    for i, row in enumerate(btr + bdv, 1):
        _reload_verify_bridge_row(row)
        bridge_ok += 1
        track_peak_rss()
        print(f"  [RELOAD 14C-B {i:02d}/06] {row['id']:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    single_ok = 0
    for i, row in enumerate(str_ + sdv, 1):
        _reload_verify_single_row(row)
        single_ok += 1
        track_peak_rss()
        print(f"  [RELOAD 14C-S {i:02d}/10] {row['id']:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    vloop_ok = 0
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
        assert ws_tar.is_file(), f"{tid}: missing workspace tar"
        assert file_sha256(ws_tar) == row["workspace_tar_sha256"], f"{tid}: tar sha256 mismatch"
        entry = spec_by_tid[tid]
        sp = entry["sp"]
        write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
        gold_plan = [
            {"thinking": "Inspect starter.", "parallel_reads": [f"dst://{k}" for k in sorted(sp["starter"])]},
            {"thinking": "Write verified implementation.", "write_files": write_files},
            {"thinking": "Run public tests.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Submit.", "submit": f"Done {tid}."},
        ]
        neg_plan = [{"thinking": "Submit unmodified starter.", "submit": "Unmodified starter."}]
        gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
        nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
        assert gr["passed"] and not nr["passed"], f"{tid}: vloop reload audit failed"
        vloop_ok += 1
        track_peak_rss()
        print(f"  [RELOAD {entry['kind'].upper()}   {i:02d}/14] {tid:48s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    brb_ok = 0
    brb_by_fam: dict[str, dict[str, int]] = {f: {"total": 0, "classical_pass": 0, "gold_pass": 0} for f in BUG_FAMILIES}
    for i, row in enumerate(brb, 1):
        fam = row["bug_family"]
        assert fam in brb_by_fam
        if isinstance(row.get("task"), dict) and row["task"].get("worldMode") == "reactive":
            _reload_verify_bridge_row(row)
        else:
            _reload_verify_single_row(row)
        cpass = bool(row["classical_native_pass"])
        if fam in ("crash_recovery", "logic_boundary", "draft_syntax", "host_fault_resilience"):
            assert not cpass, f"{row['id']}: expected classical_native_pass=False on {fam}"
        else:
            assert cpass, f"{row['id']}: expected classical_native_pass=True on {fam}"
        brb_by_fam[fam]["total"] += 1
        brb_by_fam[fam]["classical_pass"] += int(cpass)
        brb_by_fam[fam]["gold_pass"] += 1
        brb_ok += 1
        track_peak_rss()
        print(f"  [RELOAD BRB   {i:02d}/20] {row['id']:48s} fam={fam:23s} class={str(cpass):5s} GOLD=PASS NEG=REJECT", flush=True)
        gc.collect()

    for fam in BUG_FAMILIES:
        assert brb_by_fam[fam]["total"] == 4, f"Expected 4 tasks in {fam}, got {brb_by_fam[fam]}"

    all_train = btr + str_ + vtr
    all_dev = bdv + sdv + vdv
    all_rows = all_train + all_dev + brb

    leak_audit = audit_global_zero_leakage(
        _audit_view(all_train),
        _audit_view(all_dev),
        _audit_view(brb),
        global_index=global_index,
    )
    assert leak_audit["passed"], f"Disk-reload 5-axis zero-leakage audit failed: {leak_audit}"
    bug_audit = _audit_no_bug_comments(all_rows)
    assert bug_audit["passed"], f"BUG comment audit failed: {bug_audit}"
    langs = {str(r.get("language", "")).lower() for r in all_rows}
    assert not (langs & FORBIDDEN_EVAL_LANGS), f"AlienLangBench overlap: {langs & FORBIDDEN_EVAL_LANGS}"

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(bench_dir / "_tmp", ignore_errors=True)
    return {
        "passed": True,
        "wave14_gold_passed": bridge_ok + single_ok + vloop_ok,
        "wave14_gold_total": len(all_train) + len(all_dev),
        "wave14_neg_rejected": bridge_ok + single_ok + vloop_ok,
        "wave14_neg_total": len(all_train) + len(all_dev),
        "brb_gold_passed": brb_ok,
        "brb_gold_total": len(brb),
        "brb_neg_rejected": brb_ok,
        "brb_neg_total": len(brb),
        "brb_classical_by_family": brb_by_fam,
        "leak_audit": leak_audit,
        "bug_comment_audit": bug_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": get_peak_rss_mib(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--bench-out", type=Path, default=BENCH_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage14_wave14_leak_check.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    bench_dir = args.bench_out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(bench_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/6] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave14_leakage_index((out_dir, bench_dir), args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    used_ids: set[str] = {i for b in global_index.values() for i in b.get("ids", set())}
    prior_repo_count = len(used_repos)
    print(
        f"      Loaded {len(global_index)} pools, {prior_repo_count} excluded repos, "
        f"{len(used_ids)} excluded IDs (RSS={rss_mib():.0f} MiB)",
        flush=True,
    )

    if args.verify_only:
        rep = verify_disk_reload_all(out_dir, bench_dir, global_index)
        print(
            f"\n[VERIFY-ONLY COMPLETE] Wave14={rep['wave14_gold_passed']}/{rep['wave14_gold_total']} GOLD+NEG, "
            f"BRB={rep['brb_gold_passed']}/{rep['brb_gold_total']} GOLD+NEG, "
            f"peak_rss={rep['peak_rss_mib']} MiB",
            flush=True,
        )
        return 0

    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)

    print("[2/6] Mining and 100%-verifying Wave 14 (30 repos: 20 train / 10 dev)...", flush=True)
    vtr_a, vdv_a, log_14a = mine_track_14a(used_repos, out_dir)
    gc.collect()
    vtr_b, vdv_b, log_14b = mine_track_14b(used_repos, out_dir)
    gc.collect()
    str_c, sdv_c, btr_c, bdv_c, log_14c = mine_track_14c(used_repos, out_dir)
    gc.collect()

    print("[3/6] Mining and 100%-verifying Dedicated Held-Out BugResilienceBench (20 repos = 4 x 5 families)...", flush=True)
    brb_rows, log_brb = mine_bug_resilience_bench(used_repos, bench_dir)
    gc.collect()

    vtr = vtr_a + vtr_b
    vdv = vdv_a + vdv_b
    w14_train = btr_c + str_c + vtr
    w14_dev = bdv_c + sdv_c + vdv
    w14_all = w14_train + w14_dev
    w14_logs = log_14a + log_14b + log_14c
    all_logs = w14_logs + log_brb

    assert len(vtr_a) == 5 and len(vdv_a) == 2
    assert len(vtr_b) == 5 and len(vdv_b) == 2
    assert len(str_c) == 6 and len(sdv_c) == 4
    assert len(btr_c) == 4 and len(bdv_c) == 2
    assert len(w14_train) == 20 and len(w14_dev) == 10 and len(w14_all) == 30
    assert len(brb_rows) == 20

    print("\n[4/6] Running global 5-axis zero-leakage, BUG-comment & AlienLangBench audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(w14_train),
        _audit_view(w14_dev),
        _audit_view(brb_rows),
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"GLOBAL 5-AXIS ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    bug_audit = _audit_no_bug_comments(w14_all + brb_rows)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG COMMENT AUDIT FAILED: {json.dumps(bug_audit, indent=2)}")

    w14_repos = {normalize_repo_url(x["oss_repo"]) for x in w14_logs}
    brb_repos = {normalize_repo_url(x["oss_repo"]) for x in log_brb}
    all_repos = w14_repos | brb_repos
    all_shas = {x["oss_commit"] for x in all_logs}
    all_ids = {x["id"] for x in all_logs}
    assert len(w14_repos) == 30, f"Expected 30 unique Wave 14 repos, got {len(w14_repos)}"
    assert len(brb_repos) == 20, f"Expected 20 unique BRB repos, got {len(brb_repos)}"
    assert len(w14_repos & brb_repos) == 0, f"Overlap between Wave 14 and BRB: {w14_repos & brb_repos}"
    assert len(all_repos) == 50 and len(all_shas) == 50 and len(all_ids) == 50

    print("[5/6] Writing JSONL pools and running independent disk-reload audit (50/50)...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(bench_dir / "_tmp", ignore_errors=True)

    w14_hashes = {
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", btr_c),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bdv_c),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", str_c),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", sdv_c),
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vtr),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vdv),
    }
    brb_hash = write_jsonl(bench_dir / "bug_resilience_bench.jsonl", brb_rows)

    reload_report = verify_disk_reload_all(out_dir, bench_dir, global_index)

    peak_rss = get_peak_rss_mib()
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    # Compute classical pass breakdown for Track 14C and BugResilienceBench
    def _classical_summary(logs: list[dict[str, Any]]) -> dict[str, Any]:
        by_fam: dict[str, dict[str, Any]] = {}
        for fam in BUG_FAMILIES:
            sub = [x for x in logs if x.get("bug_family") == fam]
            if not sub:
                continue
            cp = sum(1 for x in sub if x.get("classical_native_pass"))
            by_fam[fam] = {
                "total": len(sub),
                "classical_pass": cp,
                "classical_pass_rate": round(cp / len(sub), 4),
                "gold_pass": sum(1 for x in sub if x.get("gold_passed")),
            }
        ac = [x for x in logs if x.get("bug_family") in ("crash_recovery", "logic_boundary", "draft_syntax")]
        ac_cp = sum(1 for x in ac if x.get("classical_native_pass"))
        e_sub = [x for x in logs if x.get("bug_family") == "adversarial_no_overheal"]
        e_cp = sum(1 for x in e_sub if x.get("classical_native_pass"))
        return {
            "by_family": by_fam,
            "families_a_to_c_classical_pass": f"{ac_cp}/{len(ac)}",
            "families_a_to_c_classical_rate": round(ac_cp / len(ac), 4) if ac else 0.0,
            "family_e_classical_pass": f"{e_cp}/{len(e_sub)}",
            "family_e_classical_rate": round(e_cp / len(e_sub), 4) if e_sub else 0.0,
        }

    c14_summary = _classical_summary(log_14c)
    brb_summary = _classical_summary(log_brb)

    w14_manifest = {
        "suite": "stage14-wave14-meta-and-resilience",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "counts": {
            "total_tasks": 30,
            "train_total": 20,
            "dev_total": 10,
            "unique_oss_repos": len(w14_repos),
            "by_file": {
                "bridge_train.jsonl": len(btr_c),
                "bridge_dev.jsonl": len(bdv_c),
                "single_train.jsonl": len(str_c),
                "single_dev.jsonl": len(sdv_c),
                "vloop_train.jsonl": len(vtr),
                "vloop_dev.jsonl": len(vdv),
            },
            "by_track": {
                TRACK14A_NAME: {"train": len(vtr_a), "dev": len(vdv_a), "total": len(log_14a)},
                TRACK14B_NAME: {"train": len(vtr_b), "dev": len(vdv_b), "total": len(log_14b)},
                TRACK14C_NAME: {"train": len(str_c) + len(btr_c), "dev": len(sdv_c) + len(bdv_c), "total": len(log_14c)},
            },
            "by_language": dict(Counter(x["language"] for x in w14_logs)),
            "by_license": dict(Counter(x["oss_license"] for x in w14_logs)),
        },
        "track14c_classical_verification": c14_summary,
        "verification": {
            "build_time": {"gold_passed": 30, "gold_total": 30, "neg_rejected": 30, "neg_total": 30},
            "disk_reload": reload_report,
        },
        "leak_check": leak_audit,
        "bug_comment_audit": bug_audit,
        "alienlangbench_disjoint": True,
        "repos": w14_logs,
        "sha256": w14_hashes,
    }
    w14_audit = {
        "suite": "stage14-wave14-meta-and-resilience",
        "lineage": LINEAGE,
        "passed": True,
        "build_time_gold_passed": 30,
        "build_time_gold_total": 30,
        "build_time_neg_rejected": 30,
        "build_time_neg_total": 30,
        "disk_reload_gold_passed": reload_report["wave14_gold_passed"],
        "disk_reload_gold_total": reload_report["wave14_gold_total"],
        "disk_reload_neg_rejected": reload_report["wave14_neg_rejected"],
        "disk_reload_neg_total": reload_report["wave14_neg_total"],
        "track14c_classical_verification": c14_summary,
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
        "alienlangbench_disjoint": True,
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "sha256": w14_hashes,
    }

    brb_manifest = {
        "suite": "bug-resilience-bench",
        "lineage": BENCH_LINEAGE,
        "track": BENCH_TRACK_NAME,
        "counts": {
            "total_tasks": 20,
            "unique_oss_repos": len(brb_repos),
            "by_family": {f: sum(1 for x in log_brb if x["bug_family"] == f) for f in BUG_FAMILIES},
            "by_language": dict(Counter(x["language"] for x in log_brb)),
            "by_license": dict(Counter(x["oss_license"] for x in log_brb)),
        },
        "classical_verification": brb_summary,
        "verification": {
            "build_time": {"gold_passed": 20, "gold_total": 20, "neg_rejected": 20, "neg_total": 20},
            "disk_reload": {
                "gold_passed": reload_report["brb_gold_passed"],
                "gold_total": reload_report["brb_gold_total"],
                "neg_rejected": reload_report["brb_neg_rejected"],
                "neg_total": reload_report["brb_neg_total"],
                "classical_by_family": reload_report["brb_classical_by_family"],
            },
        },
        "disjoint_from_wave14": True,
        "leak_check_passed": leak_audit["passed"],
        "repos": log_brb,
        "sha256": {"bug_resilience_bench.jsonl": brb_hash},
    }
    brb_audit = {
        "suite": "bug-resilience-bench",
        "lineage": BENCH_LINEAGE,
        "passed": True,
        "gold_passed": 20,
        "gold_total": 20,
        "neg_rejected": 20,
        "neg_total": 20,
        "classical_verification": brb_summary,
        "leak_check_passed": leak_audit["passed"],
        "pools_checked": leak_audit["pools_checked"],
        "global_overlaps": leak_audit["global_overlaps"],
        "sha256": {"bug_resilience_bench.jsonl": brb_hash},
    }

    (out_dir / "manifest.json").write_text(json.dumps(w14_manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(w14_audit, indent=2) + "\n", encoding="utf-8")
    (bench_dir / "manifest.json").write_text(json.dumps(brb_manifest, indent=2) + "\n", encoding="utf-8")
    (bench_dir / "audit_report.json").write_text(json.dumps(brb_audit, indent=2) + "\n", encoding="utf-8")

    w14_disk = round(dir_size_mib(out_dir), 2)
    brb_disk = round(dir_size_mib(bench_dir), 2)
    w14_manifest["disk_size_mib"] = w14_disk
    w14_audit["disk_size_mib"] = w14_disk
    (out_dir / "manifest.json").write_text(json.dumps(w14_manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(w14_audit, indent=2) + "\n", encoding="utf-8")
    if w14_disk >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Wave 14 output dir size {w14_disk} MiB exceeded {MAX_OUT_DISK_MIB} MiB guardrail")

    print(
        f"\n[6/6] STAGE 14 WAVE 14 + BUGRESILIENCEBENCH COMPLETE (50 UNIQUE REAL-OSS REPOS)!\n"
        f"  Wave 14 dir  : {out_dir} ({w14_disk:.2f} MiB)\n"
        f"  BRB dir      : {bench_dir} ({brb_disk:.2f} MiB)\n"
        f"  Peak tmp     : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS     : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Wave 14      : 30 tasks (20 train / 10 dev): vloop=10/4 (14A=5/2, 14B=5/2), single=6/4, bridge=4/2\n"
        f"  BRB          : 20 held-out tasks (4 x 5 families): Classical A-C={brb_summary['families_a_to_c_classical_pass']} (0%), E={brb_summary['family_e_classical_pass']} (100%)\n"
        f"  Verification : 50/50 GOLD PASS, 50/50 NEG REJECT (build + independent disk-reload)\n"
        f"  Leak check   : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, global_overlaps=0, train_dev=0)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
