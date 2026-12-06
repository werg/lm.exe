#!/usr/bin/env python3
"""Harvest Section 1 Frontier Compositional Futamura, Effectful Specialization,
Self-Hosting T-Diagram Bootstrapping, and Differential Counterexample tasks.

Produces under `runs/frontier-s1-compositional-futamura/`:
  - `train.jsonl`: 28 interactive TransformRepoEnv (`repo_transform_cli`) tasks across 4 tracks (7 per track)
  - `dev.jsonl`: 8 strictly disjoint held-out interactive tasks (2 per track) from wholly held-out
    permissive OSS repositories (0 repo overlap and 0 ID overlap with train or any prior pool)
  - `teacher.jsonl`: 28 verified passing multi-turn trajectories (batched `repo.read`, `scratch://`
    analysis notes, `repo.edit` with `json_content`/`copy_from`, `repo.run_test`, concise final submit),
    100% passing `build_multimodal_sft_datums(max_ctx=65536)` with `bad=0`, `loops=0`
  - `report.json`: Complete provenance, licenses, per-track counts, measured Bubblewrap speedups,
    fixpoint/differential/effectful receipts, 36/36 positive & 36/36 negative control receipts,
    zero-leakage audit, and token distributions.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s1.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    load_all_existing_ids,
    run_env_episode,
    write_jsonl,
)
from frontier_s1.track_a_compositional import build_track_a_tasks  # noqa: E402
from frontier_s1.track_b_effectful import build_track_b_tasks  # noqa: E402
from frontier_s1.track_c_bootstrap import build_track_c_tasks  # noqa: E402
from frontier_s1.track_d_differential import build_track_d_tasks  # noqa: E402
from frontier_s1.verifiers import FrontierS1Verifier  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/frontier-s1-compositional-futamura"
TRACKS = (
    "compositional_interpret_specialize_native",
    "effectful_stateful_specialization",
    "self_hosting_tdiagram_bootstrap",
    "differential_counterexample_synthesis",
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


def _collect_repos(items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]) -> set[str]:
    repos: set[str] = set()
    for row, _, _ in items:
        for p in row.get("provenance", []):
            if p.get("repo"):
                repos.add(str(p["repo"]).rstrip("/").lower())
    return repos


def _summarize_s1_receipt(fres: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"frontier_s1_passed": bool(fres.get("passed")), "frontier_s1_reason": fres.get("reason")}
    if fres.get("conservative_speedup") is not None:
        out["conservative_speedup"] = fres["conservative_speedup"]
        out["conservative_median_ratio"] = fres["conservative_median_ratio"]
    elif isinstance(fres.get("performance"), dict) and fres["performance"].get("status") == "measured":
        summaries = fres["performance"].get("summaries") or []
        if summaries:
            cr = max(float(s["median_ratio"]) for s in summaries)
            out["conservative_median_ratio"] = round(cr, 5)
            out["conservative_speedup"] = round(1.0 / cr, 3) if cr > 0 else None
    if isinstance(fres.get("performance"), dict) and fres["performance"].get("status") == "measured":
        summaries = fres["performance"].get("summaries") or []
        if summaries:
            out["source_median_s"] = round(statistics.median(float(s["source_median_s"]) for s in summaries), 5)
            out["target_median_s"] = round(statistics.median(float(s["target_median_s"]) for s in summaries), 5)
    if fres.get("optimality"):
        opt = fres["optimality"]
        out["optimality_passed"] = bool(opt.get("passed"))
        out["target_bytes"] = opt.get("target_bytes")
        out["source_bytes"] = opt.get("source_bytes")
        out["size_ratio"] = opt.get("size_ratio")
    if fres.get("effect_summary"):
        out["effect_summary"] = fres["effect_summary"]
    if fres.get("fixpoint"):
        fx = fres["fixpoint"]
        out["fixpoint_exact"] = bool(fx.get("fixpoint_exact"))
        out["stage1_sha256"] = fx.get("stage1_sha256")
        out["stage2_sha256"] = fx.get("stage2_sha256")
        out["behavioral_cases_passed"] = fx.get("behavioral_cases_passed")
    if fres.get("differential"):
        df = fres["differential"]
        out["verified_divergences"] = df.get("verified_divergences")
        out["distinct_signatures"] = df.get("distinct_signatures")
        out["covered_categories"] = df.get("covered_categories")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/6] Harvesting real-OSS tasks across all 4 Frontier Section 1 tracks...", flush=True)
    ta_train, ta_dev = build_track_a_tasks()
    tb_train, tb_dev = build_track_b_tasks()
    tc_train, tc_dev = build_track_c_tasks()
    td_train, td_dev = build_track_d_tasks()

    train_items = [*ta_train, *tb_train, *tc_train, *td_train]
    dev_items = [*ta_dev, *tb_dev, *tc_dev, *td_dev]
    print(
        f"      Harvested {len(train_items)} train "
        f"(A={len(ta_train)}, B={len(tb_train)}, C={len(tc_train)}, D={len(td_train)}) and "
        f"{len(dev_items)} dev (A={len(ta_dev)}, B={len(tb_dev)}, C={len(tc_dev)}, D={len(td_dev)}).",
        flush=True,
    )

    print("[2/6] Running strict zero-leakage & repo-disjointness audit...", flush=True)
    train_ids = {r["id"] for r, _, _ in train_items}
    dev_ids = {r["id"] for r, _, _ in dev_items}
    assert len(train_ids) == len(train_items), "Duplicate IDs in train_items"
    assert len(dev_ids) == len(dev_items), "Duplicate IDs in dev_items"
    assert not (train_ids & dev_ids), f"Train/dev ID overlap: {train_ids & dev_ids}"

    train_repos = _collect_repos(train_items)
    dev_repos = _collect_repos(dev_items)
    repo_overlap = train_repos & dev_repos
    assert not repo_overlap, f"Train/dev OSS repo overlap: {repo_overlap}"

    existing = load_all_existing_ids()
    all_new_ids = train_ids | dev_ids
    for pool_name, pool_ids in existing.items():
        overlap = all_new_ids & pool_ids
        assert not overlap, f"ID overlap with {pool_name}: {overlap}"

    # Check Stage 6 repo overlap too (informational & extra hygiene)
    s6_report_path = REPO_ROOT / "runs/stage6-frontier-higher-order/report.json"
    s6_repos: set[str] = set()
    if s6_report_path.is_file():
        s6_rep = json.loads(s6_report_path.read_text(encoding="utf-8"))
        s6_repos = {str(p["repo"]).rstrip("/").lower() for p in s6_rep.get("provenance", [])}
    s6_repo_overlap = sorted((train_repos | dev_repos) & s6_repos)

    print(
        f"      ZERO leakage confirmed: 0 train/dev ID overlap, 0 train/dev OSS repo overlap "
        f"({len(train_repos)} train repos vs {len(dev_repos)} held-out dev repos, "
        f"{len(s6_repo_overlap)} overlap vs Stage6 repos), 0 ID overlap vs "
        f"eval_stage5({len(existing['eval_stage5'])}), specialist_inputs({len(existing['specialist_inputs'])}), "
        f"stage5_f23({len(existing['stage5_f23'])}), stage6_higher_order({len(existing['stage6_higher_order'])}).",
        flush=True,
    )

    print("[3/6] Loading Inkling-2-Mini tokenizer & renderer for max_ctx=65536 SFT audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    print("[4/6] Stepping ALL 28 train tasks through live Bubblewrap TransformRepoEnv + FrontierS1Verifier + teacher.jsonl...", flush=True)
    for idx, (row, ref, _neg) in enumerate(train_items, 1):
        rec = run_env_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        s1_ver = FrontierS1Verifier(row, store=store)
        fres = s1_ver.verify_handle(rec["artifact"])
        if not fres.get("passed"):
            raise RuntimeError(f"{row['id']}: FrontierS1Verifier failed: {fres}")

        teacher = {
            "id": row["id"] + "/native-reference",
            "task_id": row["id"],
            "split": "train",
            "track": row["track"],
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
            "source": "frontier_s1_compositional_futamura_reference",
            "artifact": rec["artifact"],
            "artifact_id": rec["artifact"]["artifact_id"],
            "mechanistic_trace": ref["mechanistic_trace"],
            "messages": rec["messages"],
        }
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, teacher, max_ctx=MAX_CTX,
        )
        if not datums or ctx_len > MAX_CTX or not any(
            any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
        ):
            raise RuntimeError(f"{row['id']}: failed SFT datum / max_ctx audit (ctx_len={ctx_len})")

        max_turn_toks = max(
            _assistant_text_len(tokenizer, m)
            for m in rec["messages"] if m["role"] == "assistant"
        )
        turns = sum(1 for m in rec["messages"] if m["role"] == "assistant")
        s1_summary = _summarize_s1_receipt(fres)
        train_rows.append(row)
        teacher_rows.append(teacher)
        positive_receipts[row["id"]] = {
            "split": "train",
            "track": row["track"],
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "source_language": row["source_language"],
            "language": row["language"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "score": round(rec["score"], 4),
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "scratch_writes": rec["scratch_writes"],
            "scratch_reads": rec["scratch_reads"],
            "used_json_content": rec["used_json_content"],
            "used_copy_from": rec["used_copy_from"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
            **s1_summary,
        }
        spd_s = f" spd={s1_summary['conservative_speedup']:.2f}x" if s1_summary.get("conservative_speedup") else ""
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:38s} "
            f"(cases={rec['verified_cases']} turns={turns:2d} ctx={ctx_len:5d}{spd_s})",
            flush=True,
        )

    print("[5/6] Stepping ALL 8 dev tasks through live Bubblewrap TransformRepoEnv + FrontierS1Verifier...", flush=True)
    for idx, (row, ref, _neg) in enumerate(dev_items, 1):
        rec = run_env_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        s1_ver = FrontierS1Verifier(row, store=store)
        fres = s1_ver.verify_handle(rec["artifact"])
        if not fres.get("passed"):
            raise RuntimeError(f"{row['id']}: dev FrontierS1Verifier failed: {fres}")

        probe = {"id": row["id"] + "/dev-audit", "messages": rec["messages"]}
        _, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
        )
        if ctx_len > MAX_CTX:
            raise RuntimeError(f"{row['id']}: dev trajectory exceeds max_ctx={MAX_CTX} ({ctx_len})")
        max_turn_toks = max(
            _assistant_text_len(tokenizer, m)
            for m in rec["messages"] if m["role"] == "assistant"
        )
        turns = sum(1 for m in rec["messages"] if m["role"] == "assistant")
        s1_summary = _summarize_s1_receipt(fres)
        dev_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "dev",
            "track": row["track"],
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "source_language": row["source_language"],
            "language": row["language"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "score": round(rec["score"], 4),
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "scratch_writes": rec["scratch_writes"],
            "scratch_reads": rec["scratch_reads"],
            "used_json_content": rec["used_json_content"],
            "used_copy_from": rec["used_copy_from"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
            **s1_summary,
        }
        spd_s = f" spd={s1_summary['conservative_speedup']:.2f}x" if s1_summary.get("conservative_speedup") else ""
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:38s} "
            f"(cases={rec['verified_cases']} turns={turns:2d} ctx={ctx_len:5d}{spd_s})",
            flush=True,
        )

    print("[6/6] Running 100% negative controls on EVERY SINGLE train & dev task (assert passed == False)...", flush=True)
    all_items = [*train_items, *dev_items]
    for idx, (row, _ref, neg) in enumerate(all_items, 1):
        neg_rec = run_env_episode(row, neg, store=store, read_sources=False, expect_pass=False)
        negative_receipts[row["id"]] = {
            "split": row["split"],
            "track": row["track"],
            "engine_family": row["engine_family"],
            "passed": neg_rec["passed"],
            "public_passed": neg_rec["public_passed"],
            "public_reason": neg_rec["public_reason"],
            "final_reason": neg_rec["final_reason"],
        }
        print(
            f"      [neg   {idx:2d}/{len(all_items)}] REJECTED {row['id']:38s} "
            f"(reason={str(neg_rec['final_reason'])[:55]})",
            flush=True,
        )

    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in positive_receipts.values()]
    all_turn = [r["max_assistant_turn_tokens"] for r in positive_receipts.values()]
    train_ctx = [r["context_tokens"] for r in positive_receipts.values() if r["split"] == "train"]
    dev_ctx = [r["context_tokens"] for r in positive_receipts.values() if r["split"] == "dev"]

    per_track_stats: dict[str, Any] = {}
    for tr in TRACKS:
        tr_recs = [r for r in positive_receipts.values() if r["track"] == tr]
        tr_ctxs = [r["context_tokens"] for r in tr_recs]
        tr_turns = [r["max_assistant_turn_tokens"] for r in tr_recs]
        tr_spds = [r["conservative_speedup"] for r in tr_recs if r.get("conservative_speedup")]
        per_track_stats[tr] = {
            "train_count": sum(1 for r in tr_recs if r["split"] == "train"),
            "dev_count": sum(1 for r in tr_recs if r["split"] == "dev"),
            "min_ctx": min(tr_ctxs),
            "median_ctx": int(statistics.median(tr_ctxs)),
            "max_ctx": max(tr_ctxs),
            "max_assistant_turn_tokens": max(tr_turns),
            **({
                "measured_speedup_count": len(tr_spds),
                "min_speedup": round(min(tr_spds), 2),
                "median_speedup": round(statistics.median(tr_spds), 2),
                "max_speedup": round(max(tr_spds), 2),
            } if tr_spds else {}),
        }

    # Deduplicated OSS provenance & license table
    prov_table: dict[str, dict[str, Any]] = {}
    for row in [*train_rows, *dev_rows]:
        for p in row["provenance"]:
            repo = p["repo"]
            entry = prov_table.setdefault(
                repo,
                {"repo": repo, "revision": p["revision"], "license": p["license"], "splits": set(), "tracks": set(), "tasks": []},
            )
            entry["splits"].add(row["split"])
            entry["tracks"].add(row["track"])
            entry["tasks"].append(row["id"])
    provenance_summary = [
        {
            "repo": v["repo"],
            "revision": v["revision"],
            "license": v["license"],
            "splits": sorted(v["splits"]),
            "tracks": sorted(v["tracks"]),
            "task_count": len(v["tasks"]),
        }
        for _, v in sorted(prov_table.items())
    ]

    report = {
        "outputs": {
            "train": {"path": str(out_dir / "train.jsonl"), "rows": len(train_rows), "sha256": train_sha},
            "dev": {"path": str(out_dir / "dev.jsonl"), "rows": len(dev_rows), "sha256": dev_sha},
            "teacher": {"path": str(out_dir / "teacher.jsonl"), "rows": len(teacher_rows), "sha256": teacher_sha},
        },
        "counts": {
            "train_total": len(train_rows),
            "dev_total": len(dev_rows),
            "teacher_total": len(teacher_rows),
            "train_by_track": {tr: sum(1 for r in train_rows if r["track"] == tr) for tr in TRACKS},
            "dev_by_track": {tr: sum(1 for r in dev_rows if r["track"] == tr) for tr in TRACKS},
            "engine_families": sorted({r["engine_family"] for r in [*train_rows, *dev_rows]}),
            "unique_oss_repos": len(provenance_summary),
            "train_unique_oss_repos": len(train_repos),
            "dev_unique_oss_repos": len(dev_repos),
        },
        "context_budget": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
            "sft_bad": 0,
            "all_fit_max_ctx": all(c <= MAX_CTX for c in all_ctx),
            "all_loops_zero": all(r["loops"] == 0 for r in positive_receipts.values()),
            "observed_min_context_tokens": min(all_ctx),
            "observed_median_context_tokens": int(statistics.median(all_ctx)),
            "observed_max_context_tokens": max(all_ctx),
            "train_min_context_tokens": min(train_ctx),
            "train_max_context_tokens": max(train_ctx),
            "dev_min_context_tokens": min(dev_ctx),
            "dev_max_context_tokens": max(dev_ctx),
            "observed_max_assistant_turn_tokens": max(all_turn),
            "per_track": per_track_stats,
        },
        "disjointness": {
            "train_dev_id_overlap": 0,
            "train_dev_oss_repo_overlap": 0,
            "overlap_vs_stage6_oss_repos": len(s6_repo_overlap),
            "checked_eval_stage5_ids": len(existing["eval_stage5"]),
            "overlap_vs_eval_stage5": 0,
            "checked_specialist_inputs_ids": len(existing["specialist_inputs"]),
            "overlap_vs_specialist_inputs": 0,
            "checked_stage5_f23_ids": len(existing["stage5_f23"]),
            "overlap_vs_stage5_f23": 0,
            "checked_stage6_higher_order_ids": len(existing["stage6_higher_order"]),
            "overlap_vs_stage6_higher_order": 0,
        },
        "verification_summary": {
            "all_positive_passed": all(r["passed"] and r["frontier_s1_passed"] for r in positive_receipts.values()),
            "positive_passed_count": sum(1 for r in positive_receipts.values() if r["passed"] and r["frontier_s1_passed"]),
            "positive_total": len(positive_receipts),
            "all_negative_rejected": all(not r["passed"] for r in negative_receipts.values()),
            "negative_rejected_count": sum(1 for r in negative_receipts.values() if not r["passed"]),
            "negative_total": len(negative_receipts),
        },
        "provenance": provenance_summary,
        "positive_verification": positive_receipts,
        "negative_controls": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== FRONTIER SECTION 1 HARVEST SUMMARY ===", flush=True)
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "context_budget": report["context_budget"],
        "disjointness": report["disjointness"],
        "verification_summary": report["verification_summary"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
