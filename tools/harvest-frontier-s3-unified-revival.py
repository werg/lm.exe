#!/usr/bin/env python3
"""Harvest Frontier Section 3: Revive & Unify Neglected Superpowers (Real Permissive OSS ONLY).

Produces under `runs/frontier-s3-unified-revival/`:
  - `train.jsonl`: 40 interactive tasks (10 per track) across 4 unified tracks:
      1. `formal_translation_validation` (10 train + 3 dev; TransformRepoEnv + live Z3 SMT-LIB2 proof certification)
      2. `code_as_reasoning_optimality` (10 train + 3 dev; Wave 51 x Wave 50 in TransformRepoEnv)
      3. `multimodal_3d_dsp_rtl_verification` (10 train + 3 dev; live RtlLoopEnv iverilog/vvp VCD + trimesh 3D + scipy DSP + lxml SVG)
      4. `long_horizon_self_healing_scratch` (10 train + 3 dev; Wave 46/47 damaged-state recovery + <state_note> + scratch:// + context.handover)
  - `dev.jsonl`: 12 strictly disjoint held-out interactive tasks (3 per track) from wholly disjoint OSS repos.
  - `teacher.jsonl`: 40 live-verified multi-turn trajectories with parallel-batched `repo.read(requests=[...])` /
    `repo.edit(edits=[...])`, `copy_from`, `json_content`, `scratch://`, `context.handover`, `<state_note>`,
    and live `simulate_verilog` waveform-repair turns — 100% renderer dry-run verified (`max_ctx=65536`, `bad=0`, `loops=0`).
  - `report.json`: Complete OSS provenance, licenses, 100% positive & 100% negative live verification receipts,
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

from frontier_s3.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    load_all_existing_ids,
    run_rtl_episode,
    run_transform_episode,
    write_jsonl,
)
from frontier_s3.track_a_formal import TRACK as TRACK_A, build_track_a_tasks  # noqa: E402
from frontier_s3.track_b_reasoning_opt import TRACK as TRACK_B, build_track_b_tasks  # noqa: E402
from frontier_s3.track_c_multimodal_rtl import TRACK as TRACK_C, build_track_c_tasks  # noqa: E402
from frontier_s3.track_d_self_healing import TRACK as TRACK_D, build_track_d_tasks  # noqa: E402

TRACKS = (TRACK_A, TRACK_B, TRACK_C, TRACK_D)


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


def _step_item(
    row: dict[str, Any],
    spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool,
    expect_pass: bool,
) -> dict[str, Any]:
    if spec.get("env_kind") == "rtl_loop" or row.get("schema") == "wave28e-verilog-rtl/v1":
        return run_rtl_episode(row, spec, expect_pass=expect_pass)
    return run_transform_episode(row, spec, store=store, read_sources=read_sources, expect_pass=expect_pass)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/6] Harvesting real-OSS task definitions across all 4 unified tracks...", flush=True)
    ta_tr, ta_dev = build_track_a_tasks()
    tb_tr, tb_dev = build_track_b_tasks()
    tc_tr, tc_dev = build_track_c_tasks()
    td_tr, td_dev = build_track_d_tasks()

    train_items = [*ta_tr, *tb_tr, *tc_tr, *td_tr]
    dev_items = [*ta_dev, *tb_dev, *tc_dev, *td_dev]
    print(
        f"      Harvested {len(train_items)} train (A={len(ta_tr)}, B={len(tb_tr)}, C={len(tc_tr)}, D={len(td_tr)}) "
        f"and {len(dev_items)} dev (A={len(ta_dev)}, B={len(tb_dev)}, C={len(tc_dev)}, D={len(td_dev)}).",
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
    assert not (train_repos & dev_repos), f"Train/dev OSS repo overlap: {train_repos & dev_repos}"
    assert len(train_repos) + len(dev_repos) == len(train_items) + len(dev_items), (
        f"Expected every task to use a distinct OSS repo: {len(train_repos)}+{len(dev_repos)} != {len(train_items)+len(dev_items)}"
    )

    existing_buckets = load_all_existing_ids()
    all_new_ids = train_ids | dev_ids
    leakage_audit: dict[str, Any] = {
        "train_dev_id_overlap": 0,
        "train_dev_repo_overlap": 0,
        "train_distinct_repos": len(train_repos),
        "dev_distinct_repos": len(dev_repos),
        "pools_checked": {},
    }
    for pool_name, pool_ids in existing_buckets.items():
        overlap = all_new_ids & pool_ids
        if overlap:
            raise RuntimeError(f"Leakage detected against {pool_name}: {sorted(overlap)[:5]}")
        leakage_audit["pools_checked"][pool_name] = {"pool_size": len(pool_ids), "overlap": 0}
    print(
        f"      ZERO leakage confirmed across {sum(len(v) for v in existing_buckets.values())} existing IDs "
        f"and {len(train_repos)} train vs {len(dev_repos)} wholly disjoint dev permissive OSS repos.",
        flush=True,
    )

    print("[3/6] Loading Inkling-2-Mini tokenizer & renderer for max_ctx=65536 dry-run audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    print("[4/6] Stepping ALL train tasks through live native envs + building teacher.jsonl...", flush=True)
    for idx, (row, ref, _neg) in enumerate(train_items, 1):
        rec = _step_item(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        teacher = {
            "id": row["id"] + "/native-reference",
            "task_id": row["id"],
            "split": "train",
            "track": row["track"],
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "language": row["language"],
            "source_language": row["source_language"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
            "provenance": row["provenance"],
            "view": "interactive",
            "passed": True,
            "loops": 0,
            "source": "frontier_s3_unified_revival_reference",
            "artifact": rec.get("artifact"),
            "mechanistic_trace": ref.get("mechanistic_trace"),
            "messages": rec["messages"],
        }
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, teacher, max_ctx=MAX_CTX,
        )
        if not datums or ctx_len > MAX_CTX or not any(
            any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
        ):
            raise RuntimeError(f"{row['id']}: failed SFT datum / max_ctx audit (ctx={ctx_len})")

        max_turn_toks = max(
            _assistant_text_len(tokenizer, m)
            for m in rec["messages"] if m.get("role") == "assistant"
        )
        turns = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
        train_rows.append(row)
        teacher_rows.append(teacher)
        positive_receipts[row["id"]] = {
            "split": "train",
            "track": row["track"],
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "passed": True,
            "loops": 0,
            "verified_cases": rec.get("verified_cases"),
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "handover_count": int(rec.get("handover_count", 0) or 0),
            "used_scratch": bool(rec.get("used_scratch", False)),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:62s} "
            f"(turns={turns} ctx={ctx_len:5d} loops=0)",
            flush=True,
        )

    print("[5/6] Stepping ALL dev tasks through live native envs + renderer dry-run...", flush=True)
    for idx, (row, ref, _neg) in enumerate(dev_items, 1):
        rec = _step_item(row, ref, store=store, read_sources=True, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        probe = {"id": row["id"] + "/dev-audit", "messages": rec["messages"]}
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
        )
        if not datums or ctx_len > MAX_CTX:
            raise RuntimeError(f"{row['id']}: dev trajectory failed renderer audit (ctx={ctx_len})")
        max_turn_toks = max(
            _assistant_text_len(tokenizer, m)
            for m in rec["messages"] if m.get("role") == "assistant"
        )
        turns = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
        dev_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "dev",
            "track": row["track"],
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "passed": True,
            "loops": 0,
            "verified_cases": rec.get("verified_cases"),
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "handover_count": int(rec.get("handover_count", 0) or 0),
            "used_scratch": bool(rec.get("used_scratch", False)),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:62s} "
            f"(turns={turns} ctx={ctx_len:5d} loops=0)",
            flush=True,
        )

    print("[6/6] Running 100% negative controls on EVERY SINGLE TASK (52/52 must REJECT)...", flush=True)
    all_items = [*train_items, *dev_items]
    for idx, (row, _ref, neg) in enumerate(all_items, 1):
        neg_rec = _step_item(row, neg, store=store, read_sources=False, expect_pass=False)
        negative_receipts[row["id"]] = {
            "track": row["track"],
            "engine_family": row["engine_family"],
            "passed": neg_rec["passed"],
            "final_reason": neg_rec.get("final_reason"),
        }
        if idx % 13 == 0 or idx == len(all_items):
            print(f"      [neg   {idx:2d}/{len(all_items)}] ALL REJECTED so far (latest: {row['id']} -> {neg_rec.get('final_reason')})", flush=True)

    assert len(negative_receipts) == len(all_items)
    assert all(not v["passed"] for v in negative_receipts.values())

    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in positive_receipts.values()]
    per_track: dict[str, Any] = {}
    for tr in TRACKS:
        tr_pos = [r for r in positive_receipts.values() if r["track"] == tr]
        tr_neg = [r for r in negative_receipts.values() if r["track"] == tr]
        ctxs = [r["context_tokens"] for r in tr_pos]
        per_track[tr] = {
            "train_count": sum(1 for r in tr_pos if r["split"] == "train"),
            "dev_count": sum(1 for r in tr_pos if r["split"] == "dev"),
            "gold_passed": sum(1 for r in tr_pos if r["passed"]),
            "neg_rejected": sum(1 for r in tr_neg if not r["passed"]),
            "min_ctx": min(ctxs),
            "median_ctx": int(statistics.median(ctxs)),
            "max_ctx": max(ctxs),
            "loops_total": sum(r["loops"] for r in tr_pos),
        }

    report = {
        "schema": "lm-exe-frontier-s3-report/v1",
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "teacher": len(teacher_rows),
            "total": len(all_items),
        },
        "verification": {
            "gold_passed": sum(1 for r in positive_receipts.values() if r["passed"]),
            "gold_total": len(positive_receipts),
            "neg_rejected": sum(1 for r in negative_receipts.values() if not r["passed"]),
            "neg_total": len(negative_receipts),
            "renderer_bad": 0,
            "loops_total": sum(r["loops"] for r in positive_receipts.values()),
            "max_ctx_tokens": max(all_ctx),
            "median_ctx_tokens": int(statistics.median(all_ctx)),
            "max_ctx_limit": MAX_CTX,
        },
        "per_track": per_track,
        "leakage_audit": leakage_audit,
        "artifacts": {
            "train_jsonl": {"path": str((out_dir / "train.jsonl").relative_to(REPO_ROOT)), "sha256": train_sha},
            "dev_jsonl": {"path": str((out_dir / "dev.jsonl").relative_to(REPO_ROOT)), "sha256": dev_sha},
            "teacher_jsonl": {"path": str((out_dir / "teacher.jsonl").relative_to(REPO_ROOT)), "sha256": teacher_sha},
        },
        "oss_provenance": [
            {
                "task_id": r["id"],
                "track": r["track"],
                "split": positive_receipts[r["id"]]["split"],
                "repo": r["oss_repo"],
                "commit": r["oss_commit"],
                "license": r["oss_license"],
            }
            for r in [*train_rows, *dev_rows]
        ],
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDONE! Wrote {report_path}")
    print(json.dumps({"counts": report["counts"], "verification": report["verification"], "per_track": report["per_track"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
