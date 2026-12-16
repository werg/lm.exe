#!/usr/bin/env python3
"""Wave 18: Weakness-Killer & Saturation-Stretch Pack
(`runs/stage14-wave18-weakness-saturation-stretch/`, 48 unique pinned-SHA real-OSS repos:
 36 train / 12 dev + 36 strict `max_top_line == 1` zero-loop teacher_ll rows).

Pillars:
  - Pillar 18A (`stage18_w18a_resilient_direct_exec`, 16 repos: 12 train / 4 dev -> `vloop` + `teacher_ll`):
      Multi-file (`>= 10` real upstream files) direct resilient execution (`LargeRepoExecLoopEnv` with `direct_exec_mode=True`):
      6/2 `deep_crossfile_crash`, 4/1 `stateful_host_fault_world`, 2/1 `unhinted_adversarial_no_overheal`.
  - Pillar 18B (`stage18_w18b_tacit_stack_array_vms`, 12 repos: 9 train / 3 dev -> `single` + tabular `teacher_ll`):
      18B-1 (5/1): Reverse-Polish / 2-Stack / Bytecode VMs (`forth`, `postscript`, `factor`, `joy`, `wasm`)
      18B-2 (4/2): Rank-Polymorphic Tacit Array Languages (`bqn`, `apl`, `j`, `k`)
      Strictly 100% disjoint from `AlienLangBench v1` (`uxntal`, `uiua`, `rexx`, `snobol4`, `icon`).
  - Pillar 18C (`stage18_w18c_saturation_stretch_bridges`, 20 repos: 15 train / 5 dev -> `bridge` 13/4 + `vloop` 2/1 + `teacher_ll` 15):
      18C-1 (4/1): Multi-statement transactional SQLite/SQL (BEGIN/COMMIT, recursive CTE, triggers, savepoint rollback)
      18C-2 (4/2): Hard core bridge `bash` (trap/subshell/FD) & `wasm` (zig-compiled codecs + stateful FS)
      18C-3 (3/1): Closed-loop multi-instrument SCPI calibration with fault recovery + Kconfig/Protobuf wire bridge
      18C-4 (4/1): Multi-file `17C_bridge` (`lm.pseudo/free`) + concise `codebase_to_free_pseudo` & `HVar` specialization

Totals:
  - `bridge_train.jsonl`: 13 | `bridge_dev.jsonl`: 4
  - `single_train.jsonl`:  9 | `single_dev.jsonl`: 3
  - `vloop_train.jsonl`:  14 | `vloop_dev.jsonl`:  5
  - `teacher_ll.jsonl`:   36 (train-only, STRICT `max_top_line == 1`, zero dev leaks)
  - Peak RSS < 600 MiB, 0 global/eval/train-dev overlaps on all 5 axes, 48/48 GOLD PASS + NEG REJECT.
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

from stage18_wave18_common import (  # noqa: E402
    ALL_PILLAR_TRACKS,
    FORBIDDEN_EVAL_LANGS,
    LEAK_SQLITE_PATH,
    LINEAGE,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OUT_DIR,
    PILLAR_A_TRACK,
    PILLAR_B_TRACK,
    PILLAR_C_TRACK,
    WAVE18_OSS_LICENSES,
    WORK_ROOT,
    audit_global_zero_leakage_sqlite,
    audit_teacher_ll_row,
    check_prompt_neutrality,
    dir_size_mib,
    ensure_leak_sqlite_index,
    file_sha256,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    grade_direct_exec,
    grade_exec_and_patch,
    has_bug_comment,
    load_used_repos_from_sqlite,
    make_gold_and_neg_plans,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    track_peak_rss,
    write_jsonl,
)
from stage18_wave18_pillar_a import mine_pillar_18a  # noqa: E402
from stage18_wave18_pillar_b import mine_pillar_18b  # noqa: E402
from stage18_wave18_pillar_c import (  # noqa: E402
    FREE_PSEUDO_18C4_SPECS,
    HVAR_18C4_SPEC,
    mine_pillar_18c,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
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


def _build_pillar_c_vloop_gold_map() -> dict[str, tuple[list[str], dict[str, str]]]:
    m: dict[str, tuple[list[str], dict[str, str]]] = {}
    for sp in FREE_PSEUDO_18C4_SPECS:
        m[sp["id"]] = (
            ["dst://roundtrip.py"],
            {"dst://spec.pseudo": sp["spec_pseudo"].strip() + "\n", "dst://roundtrip.py": sp["roundtrip_py"]},
        )
    m[HVAR_18C4_SPEC["id"]] = (["src://hvar_spec.txt", "dst://main.py"], {"dst://main.py": HVAR_18C4_SPEC["gold_py"]})
    return m


def _reload_verify_pillar_a_vloop(row: dict[str, Any]) -> None:
    tid = row["id"]
    assert classify_interactive_env(row) == "large_repo_loop"
    ws_tar = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
    assert ws_tar.is_file() and file_sha256(ws_tar) == row["workspace_tar_sha256"]
    assert not check_prompt_neutrality(str(row["messages"][0]["content"]) + "\n" + str(row["messages"][1]["content"]))
    assert not has_bug_comment(str(row["prompt"]))

    v = row["verifier"]
    gold_json = json.dumps(v["expected_direct_output"], separators=(",", ":"))
    neg_json = json.dumps(v["neg_direct_output"], separators=(",", ":"))

    assert grade_direct_exec(row, f"```json\n{gold_json}\n```")["passed"] is True, f"{tid}: reload direct_exec GOLD failed"
    assert grade_direct_exec(row, f"```json\n{neg_json}\n```")["passed"] is False, f"{tid}: reload direct_exec NEG passed"

    eg = grade_exec_and_patch(row, json.dumps({"edits": v["gold_edits"], "output": v["expected_direct_output"]}))
    en = grade_exec_and_patch(row, json.dumps({"edits": v["neg_edits"], "output": v["neg_direct_output"]}))
    assert eg["passed"] and eg["joint_pass"], f"{tid}: reload exec_and_patch GOLD failed: {eg}"
    assert not en["passed"], f"{tid}: reload exec_and_patch NEG passed: {en}"

    with LargeRepoExecLoopEnv(row, max_turns=4) as env:
        env.reset()
        r1 = env.step("<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"path": v["entry_file"], "start_line": 1, "end_line": 80}}) + "</tool_call>")
        assert not r1.done and r1.tool_result.get("ok")
        r2 = env.step(f"```json\n{gold_json}\n```")
        assert r2.done and r2.passed, f"{tid}: reload LargeRepoExecLoopEnv GOLD failed: {r2.metrics}"
    with LargeRepoExecLoopEnv(row, max_turns=4) as nenv:
        nenv.reset()
        nr = nenv.step(f"```json\n{neg_json}\n```")
        assert nr.done and not nr.passed, f"{tid}: reload LargeRepoExecLoopEnv NEG passed"


def _reload_verify_bridge_row(row: dict[str, Any]) -> None:
    tid = row["id"]
    assert len(row["commit_sha"]) == 40 and row["oss_commit"] == row["commit_sha"]
    assert row["license"] in WAVE18_OSS_LICENSES
    assert str(row["language"]).lower() not in FORBIDDEN_EVAL_LANGS
    assert "context.handover" in row["task"]["declaredTools"]
    assert _messages_declare_tool(row["messages"], "context.handover")
    assert "context.handover" in json.loads(row["messages"][2]["content"]).get("operations", [])

    sess = ReactiveSession(row["task"])
    try:
        fin = None
        for msg in row["messages"]:
            if msg.get("role") == "assistant":
                fin = sess.step(msg)
        assert fin and fin["done"] and fin["grade"]["success"], f"{tid}: reload bridge GOLD failed: {fin}"
    finally:
        sess.close()

    nsess = ReactiveSession(row["task"])
    try:
        nr = nsess.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}})})
        assert nr["done"] and not nr["grade"]["success"], f"{tid}: reload bridge NEG passed"
    finally:
        nsess.close()


def _reload_verify_single_row(row: dict[str, Any]) -> None:
    tid = row["id"]
    assert len(row["commit_sha"]) == 40 and row["oss_commit"] == row["commit_sha"]
    assert row["license"] in WAVE18_OSS_LICENSES
    assert str(row["language"]).lower() not in FORBIDDEN_EVAL_LANGS
    for m in row["messages"]:
        assert m.get("role") != "tool_declare" and not m.get("tool_calls")
    gold_pred = str(row["messages"][-1]["content"])
    assert dispatch_unified_verifier(row, gold_pred)["passed"] is True, f"{tid}: reload single GOLD failed"
    assert dispatch_unified_verifier(row, '{"__wrong__": 999999}')["passed"] is False, f"{tid}: reload single NEG passed"


def verify_disk_reload_all(out_dir: Path, db_path: Path) -> dict[str, Any]:
    """Independently reload ALL 48 Wave 18 tasks + 36 teacher_ll traces from disk and re-verify 100%."""
    print("\n=== [Independent Disk-Reload Audit] Reloading all 48 tasks + 36 teacher_ll traces ===", flush=True)
    vtr = _read_jsonl(out_dir / "vloop_train.jsonl")
    vdv = _read_jsonl(out_dir / "vloop_dev.jsonl")
    btr = _read_jsonl(out_dir / "bridge_train.jsonl")
    bdv = _read_jsonl(out_dir / "bridge_dev.jsonl")
    str_ = _read_jsonl(out_dir / "single_train.jsonl")
    sdv = _read_jsonl(out_dir / "single_dev.jsonl")
    tll = _read_jsonl(out_dir / "teacher_ll.jsonl")

    assert (len(vtr), len(vdv)) == (14, 5), f"vloop mismatch: {len(vtr)}/{len(vdv)}"
    assert (len(btr), len(bdv)) == (13, 4), f"bridge mismatch: {len(btr)}/{len(bdv)}"
    assert (len(str_), len(sdv)) == (9, 3), f"single mismatch: {len(str_)}/{len(sdv)}"
    assert len(tll) == 36, f"teacher_ll mismatch: {len(tll)}"

    c_gold_map = _build_pillar_c_vloop_gold_map()

    ok_count = 0
    for row in btr + bdv:
        _reload_verify_bridge_row(row)
        ok_count += 1
    print(f"  [RELOAD BRIDGE] 17/17 GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    for row in str_ + sdv:
        _reload_verify_single_row(row)
        ok_count += 1
    print(f"  [RELOAD SINGLE] 12/12 GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    for row in vtr + vdv:
        if row["track"] == PILLAR_A_TRACK:
            _reload_verify_pillar_a_vloop(row)
        else:
            tid = row["id"]
            assert classify_interactive_env(row) == "large_repo_loop"
            ws_tar = Path(row["verifier"]["workspace_tar_gz"])
            if not ws_tar.is_absolute():
                ws_tar = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
                if not ws_tar.is_file():
                    ws_tar = out_dir / row["verifier"]["workspace_tar_gz"]
            assert ws_tar.is_file() and file_sha256(ws_tar) == row["workspace_tar_sha256"]
            read_files, write_map = c_gold_map[tid]
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files, gold_files=write_map,
                think_inspect=f"Inspect {tid}.", think_design=f"Implement {tid}.",
                think_verify="Run tests.", summary=f"Done {tid}.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"] and not nr["passed"], f"{tid}: reload Pillar C vloop failed"
        ok_count += 1
        gc.collect()
    print(f"  [RELOAD VLOOP ] 19/19 GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    dev_ids = {r["id"] for r in (vdv + bdv + sdv)}
    max_top = 0
    max_len = 0
    for tr in tll:
        assert tr["id"] not in dev_ids, f"DEV ID leaked into teacher_ll.jsonl: {tr['id']}"
        cap = 4500 if tr["track"] == PILLAR_B_TRACK else 6500
        st = audit_teacher_ll_row(tr, max_chars=cap, max_top_line=1)
        max_top = max(max_top, st["max_top_line"])
        max_len = max(max_len, st["assistant_chars"])
    assert max_top == 1, f"Expected strict max_top_line == 1, got {max_top}"
    print(f"  [RELOAD T_LL  ] 36/36 CLEAN max_top_line={max_top} max_chars={max_len} (0 dev IDs)", flush=True)

    all_train = vtr + btr + str_
    all_dev = vdv + bdv + sdv
    leak_audit = audit_global_zero_leakage_sqlite(
        _audit_view(all_train),
        _audit_view(all_dev),
        tll,
        db_path=db_path,
    )
    assert leak_audit["passed"], f"Disk-reload 5-axis zero-leakage failed: {leak_audit}"
    langs = {str(r.get("language", "")).lower() for r in (all_train + all_dev)}
    assert not (langs & FORBIDDEN_EVAL_LANGS), f"AlienLangBench leak: {langs & FORBIDDEN_EVAL_LANGS}"

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    return {
        "passed": True,
        "gold_passed": ok_count,
        "gold_total": 48,
        "neg_rejected": ok_count,
        "neg_total": 48,
        "teacher_ll_rows": len(tll),
        "teacher_ll_max_top_line": max_top,
        "teacher_ll_max_chars": max_len,
        "leak_audit": leak_audit,
        "alienlangbench_disjoint": True,
        "peak_rss_mib": get_peak_rss_mib(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--leak-db", type=Path, default=LEAK_SQLITE_PATH)
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)

    t0 = time.time()
    print(f"[1/6] Ensuring SQLite 5-axis zero-leakage index across ALL runs/ & benchmarks/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    db_path = ensure_leak_sqlite_index(args.leak_db, rebuild=args.rebuild_index)
    used_repos, n_pools, n_prior_ids = load_used_repos_from_sqlite(db_path)
    prior_repos_n = len({u for u in used_repos if u.startswith("github.com/")})
    print(
        f"      Indexed {n_pools} pools | {prior_repos_n} excluded repos | {n_prior_ids} excluded IDs (RSS={rss_mib():.0f} MiB)",
        flush=True,
    )

    if args.verify_only:
        rep = verify_disk_reload_all(out_dir, db_path)
        print(f"\n[VERIFY-ONLY COMPLETE] {rep['gold_passed']}/{rep['gold_total']} GOLD+NEG, peak_rss={rep['peak_rss_mib']} MiB", flush=True)
        return 0

    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "workspaces", ignore_errors=True)

    print("[2/6] Mining and 100%-verifying all 3 Wave 18 Pillars (48 unique real-OSS repos: 36 train / 12 dev)...", flush=True)
    vtr_a, vdv_a, tll_a, log_a = mine_pillar_18a(used_repos, out_dir)
    gc.collect()
    str_b, sdv_b, tll_b, log_b = mine_pillar_18b(used_repos)
    gc.collect()
    btr_c, bdv_c, vtr_c, vdv_c, tll_c, log_c = mine_pillar_18c(used_repos, out_dir)
    gc.collect()

    vloop_train = vtr_a + vtr_c
    vloop_dev = vdv_a + vdv_c
    bridge_train = btr_c
    bridge_dev = bdv_c
    single_train = str_b
    single_dev = sdv_b
    teacher_ll = tll_a + tll_b + tll_c

    all_train = vloop_train + bridge_train + single_train
    all_dev = vloop_dev + bridge_dev + single_dev
    all_rows = all_train + all_dev
    all_logs = log_a + log_b + log_c

    assert (len(vloop_train), len(vloop_dev)) == (14, 5)
    assert (len(bridge_train), len(bridge_dev)) == (13, 4)
    assert (len(single_train), len(single_dev)) == (9, 3)
    assert (len(all_train), len(all_dev), len(all_rows), len(teacher_ll)) == (36, 12, 48, 36)

    print("\n[3/6] Running global 5-axis zero-leakage, neutrality, strict top1=1 & AlienLangBench audits...", flush=True)
    leak_audit = audit_global_zero_leakage_sqlite(
        _audit_view(all_train),
        _audit_view(all_dev),
        teacher_ll,
        db_path=db_path,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"GLOBAL 5-AXIS ZERO-LEAKAGE FAILED: {json.dumps(leak_audit, indent=2)}")

    w18_repos = {normalize_repo_url(x["repo_url"]) for x in all_logs}
    w18_shas = {x["commit_sha"] for x in all_logs}
    w18_ids = {x["id"] for x in all_logs}
    assert len(w18_repos) == 48, f"Expected 48 unique repos, got {len(w18_repos)}"
    assert len(w18_shas) == 48, f"Expected 48 unique SHAs, got {len(w18_shas)}"
    assert len(w18_ids) == 48, f"Expected 48 unique IDs, got {len(w18_ids)}"

    print("[4/6] Writing JSONL pools and running independent disk-reload audit (48/48)...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(WORK_ROOT, ignore_errors=True)

    hashes = {
        "vloop_train.jsonl": write_jsonl(out_dir / "vloop_train.jsonl", vloop_train),
        "vloop_dev.jsonl": write_jsonl(out_dir / "vloop_dev.jsonl", vloop_dev),
        "bridge_train.jsonl": write_jsonl(out_dir / "bridge_train.jsonl", bridge_train),
        "bridge_dev.jsonl": write_jsonl(out_dir / "bridge_dev.jsonl", bridge_dev),
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
        "teacher_ll.jsonl": write_jsonl(out_dir / "teacher_ll.jsonl", teacher_ll),
    }

    reload_report = verify_disk_reload_all(out_dir, db_path)

    peak_rss = get_peak_rss_mib()
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")
    if peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Peak temp disk {peak_tmp} MiB exceeded strict guardrail {MAX_TEMP_DISK_MIB} MiB")

    by_track: dict[str, dict[str, int]] = {}
    for tname in ALL_PILLAR_TRACKS:
        sub = [x for x in all_logs if x["track"] == tname]
        by_track[tname] = {
            "train": sum(1 for x in sub if x["split"] == "train"),
            "dev": sum(1 for x in sub if x["split"] == "dev"),
            "total": len(sub),
        }

    manifest = {
        "suite": "stage14-wave18-weakness-saturation-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "counts": {
            "total_tasks": 48,
            "train_total": 36,
            "dev_total": 12,
            "teacher_ll_rows": len(teacher_ll),
            "unique_oss_repos": len(w18_repos),
            "by_file": {
                "vloop_train.jsonl": len(vloop_train),
                "vloop_dev.jsonl": len(vloop_dev),
                "bridge_train.jsonl": len(bridge_train),
                "bridge_dev.jsonl": len(bridge_dev),
                "single_train.jsonl": len(single_train),
                "single_dev.jsonl": len(single_dev),
                "teacher_ll.jsonl": len(teacher_ll),
            },
            "by_track": by_track,
            "by_language": dict(Counter(x["language"] for x in all_logs)),
            "by_license": dict(Counter(x["license"] for x in all_logs)),
        },
        "verification": {
            "build_time": {"gold_passed": 48, "gold_total": 48, "neg_rejected": 48, "neg_total": 48},
            "disk_reload": reload_report,
        },
        "leak_check": leak_audit,
        "alienlangbench_disjoint": True,
        "repos": all_logs,
        "sha256": hashes,
    }
    audit = {
        "suite": "stage14-wave18-weakness-saturation-stretch",
        "lineage": LINEAGE,
        "passed": True,
        "build_time_gold_passed": 48,
        "build_time_gold_total": 48,
        "build_time_neg_rejected": 48,
        "build_time_neg_total": 48,
        "disk_reload_gold_passed": reload_report["gold_passed"],
        "disk_reload_gold_total": reload_report["gold_total"],
        "disk_reload_neg_rejected": reload_report["neg_rejected"],
        "disk_reload_neg_total": reload_report["neg_total"],
        "teacher_ll_rows": len(teacher_ll),
        "teacher_ll_max_top_line": reload_report["teacher_ll_max_top_line"],
        "teacher_ll_max_chars": reload_report["teacher_ll_max_chars"],
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
            "total_global_overlaps": sum(leak_audit["global_overlaps"].values()),
            "total_train_dev_overlaps": sum(leak_audit["train_dev_overlaps"].values()),
            "excluded_prior_repos": prior_repos_n,
            "excluded_prior_ids": n_prior_ids,
        },
        "alienlangbench_disjoint": True,
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "sha256": hashes,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    disk_mib = round(dir_size_mib(out_dir), 2)
    manifest["disk_size_mib"] = disk_mib
    audit["disk_size_mib"] = disk_mib
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if disk_mib >= MAX_OUT_DISK_MIB:
        raise RuntimeError(f"Wave 18 output dir size {disk_mib} MiB exceeded {MAX_OUT_DISK_MIB} MiB guardrail")

    print(
        f"\n[6/6] WAVE 18 WEAKNESS-KILLER & SATURATION-STRETCH COMPLETE (48 UNIQUE REAL-OSS REPOS: 36 TRAIN / 12 DEV)!\n"
        f"  Output dir   : {out_dir} ({disk_mib:.2f} MiB)\n"
        f"  Peak tmp     : {peak_tmp:.2f} MiB (< {MAX_TEMP_DISK_MIB:.0f} MiB guardrail)\n"
        f"  Peak RSS     : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.0f} MiB guardrail)\n"
        f"  Splits       : vloop=14/5, bridge=13/4, single=9/3, teacher_ll=36 (max_top_line={reload_report['teacher_ll_max_top_line']})\n"
        f"  Verification : 48/48 GOLD PASS, 48/48 NEG REJECT (build + independent disk-reload)\n"
        f"  Leak check   : passed={leak_audit['passed']} (pools={leak_audit['pools_checked']}, global=0, train_dev=0)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
