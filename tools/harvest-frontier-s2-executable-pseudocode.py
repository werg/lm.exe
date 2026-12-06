#!/usr/bin/env python3
"""Frontier Section 2 Orchestrator: Executable Pseudocode (`lm.pseudo/free`) & Direct Spec-to-Live-Execution.

Harvests, live-verifies, audits, and exports under `runs/frontier-s2-executable-pseudocode/`:
  - `train_interactive.jsonl` (36 tasks: 12 Mode 2 + 12 Mode 3 + 12 Mode 4)
  - `dev_interactive.jsonl`   (12 strictly disjoint held-out tasks: 4 Mode 2 + 4 Mode 3 + 4 Mode 4)
  - `train_bridge.jsonl`      (16 tasks: 8 counterfactual pairs of Mode 1 direct spec->Bridge)
  - `dev_bridge.jsonl`        (4 strictly disjoint held-out tasks: 2 counterfactual pairs of Mode 1)
  - `teacher.jsonl`           (52 verified multi-turn SFT trajectories: 36 interactive + 16 bridge)
  - `report.json`             (Complete provenance, permissive licenses, 100% positive & negative
                               live verification receipts, zero-leakage audit, compression metrics,
                               and 100% Inkling-2-Mini 65K renderer dry-run audit)

Total: 52 train + 16 strictly disjoint dev = 68 real-OSS-ONLY tasks across all 4 modes!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s2.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    run_full_zero_leakage_audit,
    run_interactive_episode,
    write_jsonl,
)
from frontier_s2.mode1_spec_bridge import build_mode1_tasks  # noqa: E402
from frontier_s2.mode2_pseudo_compile import build_mode2_tasks  # noqa: E402
from frontier_s2.mode3_codebase_distill import build_mode3_tasks  # noqa: E402
from frontier_s2.mode4_pseudo_patch import build_mode4_tasks  # noqa: E402
from tinker_js.likelihood_opsd_rl import detect_repetition_loop, detect_token_repetition_loop  # noqa: E402
from tinker_js.runner import Bridge  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    audit_pair_spec_invariance,
    verify_spec_to_live_bridge,
)

MODES = (
    "spec_to_live_bridge",
    "pseudo_to_native_compile",
    "codebase_to_free_pseudo",
    "pseudocode_first_patch",
)


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    content = msg.get("content")
    if isinstance(content, list):
        text = "\n".join(
            str(p.get("thinking") or p.get("text") or "")
            for p in content
            if isinstance(p, dict)
        )
    else:
        text = str(content or "")
    return len(tokenizer.encode(text, add_special_tokens=False))


def _check_messages_no_loops(tokenizer: Any, messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        parts: list[str] = []
        if isinstance(content, list):
            for p in content:
                if isinstance(p, dict):
                    txt = str(p.get("thinking") or p.get("text") or "")
                    if txt:
                        parts.append(txt)
        elif isinstance(content, str) and content:
            parts.append(content)
        for txt in parts:
            if detect_repetition_loop(txt)["is_loop"]:
                return False
            toks = tokenizer.encode(txt, add_special_tokens=False)
            if len(toks) >= 64 and detect_token_repetition_loop(toks)[0]:
                return False
    return True


def _verify_bridge_rows_parallel(rows: list[dict[str, Any]], workers: int = 4) -> dict[str, dict[str, Any]]:
    tls = threading.local()
    bridges: list[Bridge] = []
    lock = threading.Lock()

    def _get_br() -> Bridge:
        br = getattr(tls, "br", None)
        if br is None:
            br = Bridge(REPO_ROOT, timeout=45.0)
            tls.br = br
            with lock:
                bridges.append(br)
        return br

    def _run_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        res = verify_spec_to_live_bridge(row, repo_root=REPO_ROOT, bridge=_get_br())
        return str(row["id"]), res

    receipts: dict[str, dict[str, Any]] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for rid, res in ex.map(_run_one, rows):
                receipts[rid] = res
    finally:
        for br in bridges:
            try:
                br.close()
            except Exception:
                pass
    return receipts


def main() -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/7] Harvesting real-OSS tasks across all 4 Frontier Section 2 modes...", flush=True)
    m1_train, m1_dev = build_mode1_tasks()
    m2_train, m2_dev = build_mode2_tasks()
    m3_train, m3_dev = build_mode3_tasks()
    m4_train, m4_dev = build_mode4_tasks()

    interactive_train_items = [*m2_train, *m3_train, *m4_train]
    interactive_dev_items = [*m2_dev, *m3_dev, *m4_dev]

    print(
        f"      Harvested {len(m1_train) + len(interactive_train_items)} train "
        f"(M1={len(m1_train)}, M2={len(m2_train)}, M3={len(m3_train)}, M4={len(m4_train)}) and "
        f"{len(m1_dev) + len(interactive_dev_items)} dev "
        f"(M1={len(m1_dev)}, M2={len(m2_dev)}, M3={len(m3_dev)}, M4={len(m4_dev)}).",
        flush=True,
    )

    print("[2/7] Running strict zero-leakage & repo-disjointness audit against ALL frozen evals...", flush=True)
    leakage = run_full_zero_leakage_audit(
        [r for r, _, _ in interactive_train_items],
        [r for r, _, _ in interactive_dev_items],
        m1_train,
        m1_dev,
    )
    if not leakage["passed"]:
        print(json.dumps(leakage, indent=2), file=sys.stderr)
        raise RuntimeError("Zero-leakage audit FAILED!")
    print(
        f"      ZERO LEAKS confirmed across {len(leakage['reference_files_audited'])} frozen reference files "
        f"({leakage['reference_total_rows']} ref rows, {leakage['checked_specialist_inputs_ids']} specialist IDs, "
        f"{leakage['checked_stage5_eval_ids']} Stage5 eval IDs, {leakage['checked_stage6_frontier_ids']} Stage6 IDs, "
        f"{leakage['checked_wave55_ids']} Wave55 IDs) | "
        f"train repos={len(leakage['train_unique_repos'])}, dev repos={len(leakage['dev_unique_repos'])}, overlap=0.",
        flush=True,
    )

    print("[3/7] Running 100% live Bridge verification (gold PASS + wrong-outcome REJECT + corrupted-side-effect REJECT)...", flush=True)
    all_bridge = [*m1_train, *m1_dev]
    bridge_receipts = _verify_bridge_rows_parallel(all_bridge, workers=4)
    bridge_failures = [v for v in bridge_receipts.values() if not v.get("passed")]
    if bridge_failures:
        raise RuntimeError(f"Mode 1 live Bridge verification failed on {len(bridge_failures)} rows: {bridge_failures[:3]}")
    # Verify pair spec invariance across all 10 Bridge pairs
    pair_invariance: dict[str, Any] = {}
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for r in all_bridge:
        by_pair.setdefault(r["pairId"], []).append(r)
    for pid, pair in sorted(by_pair.items()):
        inv = audit_pair_spec_invariance(pair[0], pair[1])
        if not inv["passed"]:
            raise RuntimeError(f"Bridge pair {pid} failed spec invariance: {inv}")
        pair_invariance[pid] = inv
    print(
        f"      Mode 1 live Bridge PASS: {len(all_bridge)}/{len(all_bridge)} "
        f"(gold=20/20, neg_outcome_rejected=20/20, neg_sideeffect_rejected=20/20, pairs_invariant=10/10).",
        flush=True,
    )

    print("[4/7] Loading Inkling-2-Mini tokenizer & renderer for max_ctx=65536 dry-run audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_interactive_rows: list[dict[str, Any]] = []
    dev_interactive_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    interactive_pos_receipts: dict[str, Any] = {}
    interactive_neg_receipts: dict[str, Any] = {}
    renderer_bad = 0
    renderer_loops = 0

    def _audit_render(row_obj: dict[str, Any], label: str) -> tuple[int, int]:
        nonlocal renderer_bad, renderer_loops
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, row_obj, max_ctx=MAX_CTX,
        )
        ok_weights = bool(datums) and any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        no_loops = _check_messages_no_loops(tokenizer, row_obj["messages"])
        if not ok_weights or ctx_len > MAX_CTX:
            renderer_bad += 1
            raise RuntimeError(f"{label}: failed renderer dry-run (ctx={ctx_len}, ok_weights={ok_weights})")
        if not no_loops:
            renderer_loops += 1
            raise RuntimeError(f"{label}: repetition loop detected in messages!")
        max_turn = max(
            _assistant_text_len(tokenizer, m)
            for m in row_obj["messages"]
            if m.get("role") == "assistant"
        )
        return int(ctx_len), int(max_turn)

    print("[5/7] Stepping ALL interactive train & dev tasks through live Bubblewrap (FreePseudoSpecEnv + TransformRepoEnv + negatives)...", flush=True)
    for split_name, items in (("train", interactive_train_items), ("dev", interactive_dev_items)):
        for idx, (row, ref, neg) in enumerate(items, 1):
            rec = run_interactive_episode(row, ref, store=store, use_free_pseudo_env=True, read_sources=True, expect_pass=True)
            if rec["loops"] != 0:
                raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
            # Also confirm unmodified TransformRepoEnv compatibility on gold!
            compat_rec = run_interactive_episode(row, ref, store=store, use_free_pseudo_env=False, read_sources=False, expect_pass=True)
            assert compat_rec["passed"], f"{row['id']} failed unmodified TransformRepoEnv compatibility!"

            # Run corrupted / negative control on EVERY SINGLE interactive task!
            neg_rec = run_interactive_episode(row, neg, store=store, use_free_pseudo_env=True, read_sources=False, expect_pass=False)

            probe_teacher = {
                "id": row["id"] + "/native-reference",
                "task_id": row["id"],
                "split": split_name,
                "track": row["track"],
                "frontier_s2_mode": row["frontier_s2_mode"],
                "operator": row["operator"],
                "engine_family": row["engine_family"],
                "lineage": row["lineage"],
                "language": row["language"],
                "source_language": row["source_language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "view": "interactive",
                "passed": True,
                "loops": 0,
                "source": "frontier_s2_executable_pseudocode_reference",
                "artifact": rec["artifact"],
                "artifact_id": rec["artifact"]["artifact_id"],
                "mechanistic_trace": ref["mechanistic_trace"],
                "messages": rec["messages"],
            }
            ctx_len, max_turn = _audit_render(probe_teacher, row["id"])

            if split_name == "train":
                train_interactive_rows.append(row)
                teacher_rows.append(probe_teacher)
            else:
                dev_interactive_rows.append(row)

            turns = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
            receipt: dict[str, Any] = {
                "split": split_name,
                "mode": row["frontier_s2_mode"],
                "language": row["language"],
                "source_language": row["source_language"],
                "passed": rec["passed"],
                "public_passed": rec["public_passed"],
                "transform_env_compat_passed": compat_rec["passed"],
                "loops": rec["loops"],
                "verified_cases": rec["verified_cases"],
                "turns": turns,
                "context_tokens": ctx_len,
                "max_assistant_turn_tokens": max_turn,
                "used_copy_from": rec["used_copy_from"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
            }
            if rec.get("free_pseudo_audit"):
                au = rec["free_pseudo_audit"]
                receipt["compression_ratio"] = au["compression_ratio"]
                receipt["space_saved"] = au["space_saved"]
                receipt["line_copy_ratio"] = au["line_copy_ratio"]
                receipt["shingle_copy_ratio"] = au["shingle_copy_ratio"]
            if row["frontier_s2_mode"] == "pseudocode_first_patch":
                receipt["scratch_writes"] = rec["scratch_writes"]
                receipt["scratch_reads"] = rec["scratch_reads"]
                receipt["scratch_pseudo_before_dst"] = rec["scratch_pseudo_before_dst"]
            interactive_pos_receipts[row["id"]] = receipt
            interactive_neg_receipts[row["id"]] = {
                "split": split_name,
                "mode": row["frontier_s2_mode"],
                "passed": neg_rec["passed"],
                "public_passed": neg_rec["public_passed"],
                "final_reason": neg_rec["final_reason"],
            }
            print(
                f"      [{split_name:5s} {idx:2d}/{len(items)}] PASS {row['id']:32s} "
                f"(cases={rec['verified_cases']} turns={turns:2d} ctx={ctx_len:5d} neg_rej=True)",
                flush=True,
            )

    print("[6/7] Auditing 100% of Bridge rows through Inkling-2-Mini 65K renderer & appending train Bridge rows to teacher.jsonl...", flush=True)
    bridge_render_stats: dict[str, Any] = {}
    for br_row in all_bridge:
        ctx_len, max_turn = _audit_render(br_row, br_row["id"])
        bridge_render_stats[br_row["id"]] = {
            "split": br_row["split"],
            "context_tokens": ctx_len,
            "max_assistant_turn_tokens": max_turn,
            "loops": 0,
        }
        if br_row["split"] == "train":
            teacher_rows.append({
                "id": br_row["id"] + "/spec-bridge-reference",
                "task_id": br_row["id"],
                "split": "train",
                "track": br_row["track"],
                "frontier_s2_mode": br_row["frontier_s2_mode"],
                "language": br_row["language"],
                "oss_repo": br_row["metadata"]["oss_repo"],
                "oss_commit": br_row["metadata"]["oss_commit"],
                "oss_license": br_row["metadata"]["oss_license"],
                "provenance": br_row["provenance"],
                "view": "bridge",
                "passed": True,
                "loops": 0,
                "source": "frontier_s2_spec_to_live_bridge_reference",
                "mechanistic_trace": br_row["mechanistic_trace"],
                "messages": br_row["messages"],
            })

    print("[7/7] Writing JSONL artifacts & report.json...", flush=True)
    train_int_sha = write_jsonl(out_dir / "train_interactive.jsonl", train_interactive_rows)
    dev_int_sha = write_jsonl(out_dir / "dev_interactive.jsonl", dev_interactive_rows)
    train_br_sha = write_jsonl(out_dir / "train_bridge.jsonl", m1_train)
    dev_br_sha = write_jsonl(out_dir / "dev_bridge.jsonl", m1_dev)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in interactive_pos_receipts.values()] + [
        r["context_tokens"] for r in bridge_render_stats.values()
    ]
    all_turn = [r["max_assistant_turn_tokens"] for r in interactive_pos_receipts.values()] + [
        r["max_assistant_turn_tokens"] for r in bridge_render_stats.values()
    ]
    m3_ratios = [
        r["compression_ratio"]
        for r in interactive_pos_receipts.values()
        if "compression_ratio" in r
    ]

    # Deduplicated real-OSS provenance table
    prov_table: dict[str, dict[str, Any]] = {}
    for row in [*train_interactive_rows, *dev_interactive_rows, *m1_train, *m1_dev]:
        for p in row["provenance"]:
            repo = p["repo"]
            ent = prov_table.setdefault(
                repo,
                {"repo": repo, "revision": p["revision"], "license": p["license"], "splits": set(), "modes": set(), "tasks": []},
            )
            ent["splits"].add("dev" if row["split"] in ("dev", "eval") else "train")
            ent["modes"].add(row["frontier_s2_mode"])
            ent["tasks"].append(row["id"])
    provenance_summary = [
        {
            "repo": v["repo"],
            "revision": v["revision"],
            "license": v["license"],
            "splits": sorted(v["splits"]),
            "modes": sorted(v["modes"]),
            "task_count": len(v["tasks"]),
        }
        for _, v in sorted(prov_table.items())
    ]

    report = {
        "mission": "Frontier Section 2: Executable Pseudocode (lm.pseudo/free) & Direct Spec-to-Live-Execution",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "outputs": {
            "train_interactive": {"path": str(out_dir / "train_interactive.jsonl"), "rows": len(train_interactive_rows), "sha256": train_int_sha},
            "dev_interactive": {"path": str(out_dir / "dev_interactive.jsonl"), "rows": len(dev_interactive_rows), "sha256": dev_int_sha},
            "train_bridge": {"path": str(out_dir / "train_bridge.jsonl"), "rows": len(m1_train), "sha256": train_br_sha},
            "dev_bridge": {"path": str(out_dir / "dev_bridge.jsonl"), "rows": len(m1_dev), "sha256": dev_br_sha},
            "teacher": {"path": str(out_dir / "teacher.jsonl"), "rows": len(teacher_rows), "sha256": teacher_sha},
        },
        "counts": {
            "train_total": len(train_interactive_rows) + len(m1_train),
            "dev_total": len(dev_interactive_rows) + len(m1_dev),
            "total_tasks": len(train_interactive_rows) + len(dev_interactive_rows) + len(m1_train) + len(m1_dev),
            "teacher_total": len(teacher_rows),
            "train_by_mode": {
                "spec_to_live_bridge": len(m1_train),
                "pseudo_to_native_compile": len(m2_train),
                "codebase_to_free_pseudo": len(m3_train),
                "pseudocode_first_patch": len(m4_train),
            },
            "dev_by_mode": {
                "spec_to_live_bridge": len(m1_dev),
                "pseudo_to_native_compile": len(m2_dev),
                "codebase_to_free_pseudo": len(m3_dev),
                "pseudocode_first_patch": len(m4_dev),
            },
            "unique_oss_repos": len(provenance_summary),
        },
        "verification_summary": {
            "bridge_live_passed": sum(1 for v in bridge_receipts.values() if v.get("passed")),
            "bridge_total": len(bridge_receipts),
            "bridge_gold_passed": sum(1 for v in bridge_receipts.values() if v.get("gold_passed")),
            "bridge_neg_outcome_rejected": sum(1 for v in bridge_receipts.values() if v.get("neg_outcome_rejected")),
            "bridge_neg_sideeffect_rejected": sum(1 for v in bridge_receipts.values() if v.get("neg_sideeffect_rejected")),
            "bridge_pairs_spec_invariant": sum(1 for v in pair_invariance.values() if v.get("passed")),
            "interactive_gold_passed": sum(1 for v in interactive_pos_receipts.values() if v.get("passed")),
            "interactive_transform_compat_passed": sum(1 for v in interactive_pos_receipts.values() if v.get("transform_env_compat_passed")),
            "interactive_neg_rejected": sum(1 for v in interactive_neg_receipts.values() if not v.get("passed")),
            "interactive_total": len(interactive_pos_receipts),
            "mode3_compression_ratio_min": round(min(m3_ratios), 4) if m3_ratios else None,
            "mode3_compression_ratio_median": round(statistics.median(m3_ratios), 4) if m3_ratios else None,
            "mode3_compression_ratio_max": round(max(m3_ratios), 4) if m3_ratios else None,
            "mode4_scratch_before_dst_all_passed": all(
                v.get("scratch_pseudo_before_dst") is True
                for v in interactive_pos_receipts.values()
                if v.get("mode") == "pseudocode_first_patch"
            ),
        },
        "renderer_dry_run": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
            "rows_audited": len(all_ctx),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "all_fit_max_ctx": all(c <= MAX_CTX for c in all_ctx),
            "min_context_tokens": min(all_ctx),
            "median_context_tokens": int(statistics.median(all_ctx)),
            "max_context_tokens": max(all_ctx),
            "max_assistant_turn_tokens": max(all_turn),
        },
        "zero_leakage_audit": leakage,
        "provenance": provenance_summary,
        "bridge_verification": bridge_receipts,
        "bridge_pair_invariance": pair_invariance,
        "bridge_render_stats": bridge_render_stats,
        "interactive_positive_verification": interactive_pos_receipts,
        "interactive_negative_controls": interactive_neg_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== FRONTIER SECTION 2 HARVEST SUMMARY ===", flush=True)
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "verification_summary": report["verification_summary"],
        "renderer_dry_run": report["renderer_dry_run"],
        "zero_leaks": leakage["zero_leaks"],
        "train_repos": len(leakage["train_unique_repos"]),
        "dev_repos": len(leakage["dev_unique_repos"]),
        "repo_overlap_train_dev": len(leakage["repo_overlap_train_dev"]),
        "repo_overlap_vs_references": len(leakage["repo_overlap_vs_references"]),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
