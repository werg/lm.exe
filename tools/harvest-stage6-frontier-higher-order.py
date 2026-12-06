#!/usr/bin/env python3
"""Harvest brand-new, harder, real-OSS-ONLY Stage 6 frontier higher-order interactive tasks.

Produces under `runs/stage6-frontier-higher-order/`:
  - `train.jsonl`: 30 interactive TransformRepoEnv (`repo_transform_cli`) tasks across 3 tracks:
      1. `hard_multifile_vm_interp` (10 train)
      2. `hard_multimodule_pseudo_roundtrip` (10 train)
      3. `frontier_f23_dsl_compilers` (10 train)
  - `dev.jsonl`: 9 strictly disjoint held-out interactive tasks (3 per track) from wholly held-out
    permissive OSS repositories (0 repo overlap and 0 ID overlap with train or any prior pool).
  - `teacher.jsonl`: Verified multi-turn trajectories (`repo.read` -> `repo.edit` [using `json_content`
    for `.json`/`.ir.json` and `copy_from` for upstream notices] -> `repo.run_test` -> concise submit)
    with concise thinking, `loops=0`, and `max_ctx <= 65536` verified via `build_multimodal_sft_datums`.
  - `report.json`: Complete provenance, licenses, positive/negative Bubblewrap verification receipts,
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

from stage6_higher_order.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    load_all_existing_ids,
    run_env_episode,
    write_jsonl,
)
from stage6_higher_order.track1_vm import build_track1_tasks  # noqa: E402
from stage6_higher_order.track2_pseudo import build_track2_tasks  # noqa: E402
from stage6_higher_order.track3_f23_dsl import build_track3_tasks  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage6-frontier-higher-order"
TRACKS = (
    "hard_multifile_vm_interp",
    "hard_multimodule_pseudo_roundtrip",
    "frontier_f23_dsl_compilers",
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
                repos.add(str(p["repo"]).rstrip("/"))
    return repos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/6] Harvesting real-OSS task definitions across all 3 frontier tracks...", flush=True)
    t1_train, t1_dev = build_track1_tasks()
    t2_train, t2_dev = build_track2_tasks()
    t3_train, t3_dev = build_track3_tasks()

    train_items = [*t1_train, *t2_train, *t3_train]
    dev_items = [*t1_dev, *t2_dev, *t3_dev]
    print(
        f"      Harvested {len(train_items)} train "
        f"(T1={len(t1_train)}, T2={len(t2_train)}, T3={len(t3_train)}) and "
        f"{len(dev_items)} dev (T1={len(t1_dev)}, T2={len(t2_dev)}, T3={len(t3_dev)}).",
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

    eval_ids, specialist_ids, f23_ids = load_all_existing_ids()
    all_new_ids = train_ids | dev_ids
    assert not (all_new_ids & eval_ids), f"Overlap with eval-stage5-operators.py: {all_new_ids & eval_ids}"
    assert not (all_new_ids & specialist_ids), f"Overlap with specialist-inputs.json: {all_new_ids & specialist_ids}"
    assert not (all_new_ids & f23_ids), f"Overlap with stage5-futamura-f23-interactive: {all_new_ids & f23_ids}"
    print(
        f"      ZERO overlap confirmed: 0 train/dev ID overlap, 0 train/dev repo overlap "
        f"({len(train_repos)} train repos vs {len(dev_repos)} held-out dev repos), "
        f"0 overlap vs {len(specialist_ids)} specialist-inputs IDs, {len(eval_ids)} Stage5 eval IDs, "
        f"and {len(f23_ids)} Stage5 F2/F3 IDs.",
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

    print("[4/6] Stepping ALL train tasks through live Bubblewrap TransformRepoEnv + building teacher.jsonl...", flush=True)
    for idx, (row, ref, _neg) in enumerate(train_items, 1):
        rec = run_env_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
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
            "source": "stage6_frontier_higher_order_reference",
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
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_json_content": rec["used_json_content"],
            "used_copy_from": rec["used_copy_from"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:54s} "
            f"(cases={rec['verified_cases']} turns={turns:2d} loops=0 ctx={ctx_len:5d} max_turn={max_turn_toks:4d})",
            flush=True,
        )

    print("[5/6] Stepping ALL dev tasks through live Bubblewrap TransformRepoEnv...", flush=True)
    for idx, (row, ref, _neg) in enumerate(dev_items, 1):
        rec = run_env_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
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
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_json_content": rec["used_json_content"],
            "used_copy_from": rec["used_copy_from"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:54s} "
            f"(cases={rec['verified_cases']} turns={turns:2d} loops=0 ctx={ctx_len:5d} max_turn={max_turn_toks:4d})",
            flush=True,
        )

    print("[6/6] Running negative controls across EVERY track and engine family (assert passed == False)...", flush=True)
    seen_keys: set[tuple[str, str]] = set()
    for row, _ref, neg in [*train_items, *dev_items]:
        key = (row["track"], row["engine_family"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        neg_rec = run_env_episode(row, neg, store=store, read_sources=False, expect_pass=False)
        receipt_key = f"{row['track']}::{row['engine_family']}"
        negative_receipts[receipt_key] = {
            "track": row["track"],
            "engine_family": row["engine_family"],
            "task_id": row["id"],
            "passed": neg_rec["passed"],
            "public_passed": neg_rec["public_passed"],
            "public_reason": neg_rec["public_reason"],
            "final_reason": neg_rec["final_reason"],
        }
        print(
            f"      [neg   {receipt_key:52s}] REJECTED on {row['id']} "
            f"(reason={str(neg_rec['final_reason'])[:65]})",
            flush=True,
        )

    # Confirm all 3 tracks have negative controls verified
    neg_tracks = {v["track"] for v in negative_receipts.values()}
    assert neg_tracks == set(TRACKS), f"Missing negative control tracks: {set(TRACKS) - neg_tracks}"

    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in positive_receipts.values()]
    all_turn = [r["max_assistant_turn_tokens"] for r in positive_receipts.values()]
    train_ctx = [r["context_tokens"] for r in positive_receipts.values() if r["split"] == "train"]
    dev_ctx = [r["context_tokens"] for r in positive_receipts.values() if r["split"] == "dev"]

    per_track_tokens: dict[str, Any] = {}
    for tr in TRACKS:
        tr_ctxs = [r["context_tokens"] for r in positive_receipts.values() if r["track"] == tr]
        tr_turns = [r["max_assistant_turn_tokens"] for r in positive_receipts.values() if r["track"] == tr]
        per_track_tokens[tr] = {
            "count": len(tr_ctxs),
            "min_ctx": min(tr_ctxs),
            "median_ctx": int(statistics.median(tr_ctxs)),
            "max_ctx": max(tr_ctxs),
            "max_assistant_turn_tokens": max(tr_turns),
        }

    # Build deduplicated OSS provenance & license table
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
        },
        "context_budget": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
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
            "per_track": per_track_tokens,
        },
        "disjointness": {
            "train_dev_id_overlap": 0,
            "train_dev_oss_repo_overlap": 0,
            "train_oss_repos_count": len(train_repos),
            "dev_oss_repos_count": len(dev_repos),
            "checked_specialist_inputs_ids": len(specialist_ids),
            "overlap_vs_specialist_inputs": 0,
            "checked_stage5_eval_ids": len(eval_ids),
            "overlap_vs_stage5_eval": 0,
            "checked_stage5_f23_ids": len(f23_ids),
            "overlap_vs_stage5_f23": 0,
        },
        "provenance": provenance_summary,
        "positive_verification": positive_receipts,
        "negative_controls": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== STAGE 6 FRONTIER HIGHER-ORDER HARVEST SUMMARY ===", flush=True)
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "context_budget": report["context_budget"],
        "disjointness": report["disjointness"],
        "all_positive_passed": all(r["passed"] for r in positive_receipts.values()),
        "all_negative_rejected": all(not r["passed"] for r in negative_receipts.values()),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
