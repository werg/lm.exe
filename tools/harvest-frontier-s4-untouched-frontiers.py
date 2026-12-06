#!/usr/bin/env python3
"""Harvest, live-verify, and audit Section 4: Untouched Computational Frontiers.

Produces under `runs/frontier-s4-untouched-frontiers/`:
  - `train.jsonl`: 50 real-OSS tasks (10 per track across 5 untouched computational frontiers)
  - `dev.jsonl`:   15 strictly disjoint held-out tasks (3 per track from wholly held-out OSS repos)
  - `teacher.jsonl`: 50 verified multi-turn trajectories with batched/parallel tool calls,
                     `loops=0`, and 100% `TmlV0Renderer` dry-run PASS (`max_ctx=65536`, `bad=0`)
  - `report.json`: Complete per-track counts, 65 unique permissive OSS repos/commits/licenses,
                   `causal_concurrency_grader` unit test receipt, 65/65 positive + 65/65 negative
                   live verification receipts, zero-leakage audit, and token distributions.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import statistics
import sys
import time
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s4.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    load_all_forbidden_ids_and_repos,
    norm_repo_slug,
    run_bugfix_episode,
    run_causal_concurrency_episode,
    run_transform_episode,
    write_jsonl,
)
from frontier_s4.track1_concurrency import build_track1_tasks  # noqa: E402
from frontier_s4.track2_decompilation import build_track2_tasks  # noqa: E402
from frontier_s4.track3_asan_ubsan import build_track3_tasks  # noqa: E402
from frontier_s4.track4_ieee754_stochastic import build_track4_tasks  # noqa: E402
from frontier_s4.track5_simd_kernels import build_track5_tasks  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/frontier-s4-untouched-frontiers"
TRACKS = (
    "causal_concurrency_and_races",
    "real_binary_decompilation",
    "asan_ubsan_fault_debugging",
    "ieee754_and_stochastic_compute",
    "simd_vectorized_kernels",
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


def _run_grader_unit_tests() -> dict[str, Any]:
    suite = unittest.defaultTestLoader.discover(
        str(REPO_ROOT / "training/tests"),
        pattern="test_causal_concurrency_grader.py",
    )
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise RuntimeError(f"test_causal_concurrency_grader.py FAILED:\n{buf.getvalue()}")
    return {
        "test_module": "training/tests/test_causal_concurrency_grader.py",
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
    }


def _dispatch_episode(
    row: dict[str, Any],
    spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool,
    expect_pass: bool,
) -> dict[str, Any]:
    vkind = row["verifier"]["kind"]
    if vkind == "causal_concurrency_dag":
        return run_causal_concurrency_episode(row, spec, expect_pass=expect_pass)
    if vkind == "large_repo_bugfix":
        return run_bugfix_episode(row, spec, read_sources=read_sources, expect_pass=expect_pass)
    if vkind == "repo_transform_cli":
        return run_transform_episode(row, spec, store=store, read_sources=read_sources, expect_pass=expect_pass)
    raise ValueError(f"Unsupported verifier kind: {vkind!r}")


def main() -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/7] Running causal_concurrency_grader.py unit test suite...", flush=True)
    grader_tests = _run_grader_unit_tests()
    print(f"      PASS: {grader_tests['tests_run']}/{grader_tests['tests_run']} unit tests green.", flush=True)

    print("[2/7] Building all 5 real-OSS untouched computational frontier tracks...", flush=True)
    t1_tr, t1_dv = build_track1_tasks()
    t2_tr, t2_dv = build_track2_tasks()
    t3_tr, t3_dv = build_track3_tasks()
    t4_tr, t4_dv = build_track4_tasks()
    t5_tr, t5_dv = build_track5_tasks()

    train_items = [*t1_tr, *t2_tr, *t3_tr, *t4_tr, *t5_tr]
    dev_items = [*t1_dv, *t2_dv, *t3_dv, *t4_dv, *t5_dv]
    print(
        f"      Built {len(train_items)} train (T1={len(t1_tr)}, T2={len(t2_tr)}, T3={len(t3_tr)}, "
        f"T4={len(t4_tr)}, T5={len(t5_tr)}) and {len(dev_items)} dev "
        f"(T1={len(t1_dv)}, T2={len(t2_dv)}, T3={len(t3_dv)}, T4={len(t4_dv)}, T5={len(t5_dv)}).",
        flush=True,
    )

    print("[3/7] Running strict zero-leakage & repo-disjointness audit...", flush=True)
    train_ids = {r["id"] for r, _, _ in train_items}
    dev_ids = {r["id"] for r, _, _ in dev_items}
    assert len(train_ids) == len(train_items), "Duplicate IDs in train"
    assert len(dev_ids) == len(dev_items), "Duplicate IDs in dev"
    assert not (train_ids & dev_ids), f"Train/dev ID overlap: {train_ids & dev_ids}"

    train_repos = {norm_repo_slug(r["oss_repo"]) for r, _, _ in train_items}
    dev_repos = {norm_repo_slug(r["oss_repo"]) for r, _, _ in dev_items}
    assert not (train_repos & dev_repos), f"Train/dev repo overlap: {train_repos & dev_repos}"

    forbidden_ids, forbidden_repos, audit_pool_stats = load_all_forbidden_ids_and_repos()
    all_new_ids = train_ids | dev_ids
    all_new_repos = train_repos | dev_repos
    id_leaks = all_new_ids & forbidden_ids
    repo_leaks = all_new_repos & forbidden_repos
    assert not id_leaks, f"ID overlap with existing benchmarks: {sorted(id_leaks)[:10]}"
    assert not repo_leaks, f"OSS repo overlap with existing benchmarks: {sorted(repo_leaks)[:10]}"
    print(
        f"      ZERO leakage verified: 0 ID overlap (vs {len(forbidden_ids)} existing IDs), "
        f"0 OSS repo overlap (vs {len(forbidden_repos)} existing repos), "
        f"0 train/dev repo overlap ({len(train_repos)} train vs {len(dev_repos)} dev unique repos).",
        flush=True,
    )

    print("[4/7] Loading Inkling-2-Mini tokenizer & TmlV0Renderer for max_ctx=65536 dry-run...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}
    renderer_bad = 0

    print("[5/7] Live-verifying ALL 50 train tasks (gold + negative) + renderer dry-run...", flush=True)
    for idx, (row, ref, neg) in enumerate(train_items, 1):
        rec = _dispatch_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        neg_rec = _dispatch_episode(row, neg, store=store, read_sources=False, expect_pass=False)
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
            "source": "frontier_s4_untouched_frontiers_reference",
            "mechanistic_trace": ref["mechanistic_trace"],
            "messages": rec["messages"],
            **({"artifact": rec["artifact"], "artifact_id": rec["artifact"]["artifact_id"]} if rec.get("artifact") else {}),
            **({"parallelism": rec["parallelism"]} if rec.get("parallelism") else {}),
        }
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, teacher, max_ctx=MAX_CTX,
        )
        ok_render = bool(
            datums
            and ctx_len <= MAX_CTX
            and any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        )
        if not ok_render:
            renderer_bad += 1
            raise RuntimeError(f"{row['id']}: failed TmlV0Renderer dry-run (ctx_len={ctx_len})")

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
            "verifier_kind": row["verifier"]["kind"],
            "oss_repo": row["oss_repo"],
            "oss_license": row["oss_license"],
            "passed": rec["passed"],
            "loops": rec["loops"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_parallel_batching": bool(rec.get("used_parallel_batching")),
            **({"parallelism": rec["parallelism"], "commuted_lenient_passed": rec["commuted_lenient_passed"]} if rec.get("parallelism") else {}),
            **({"sanitizer_verification": row["sanitizer_verification"]} if "sanitizer_verification" in row else {}),
            **({"simd_instructions_verified": row["simd_instructions_verified"]} if "simd_instructions_verified" in row else {}),
        }
        negative_receipts[row["id"]] = {
            "split": "train",
            "track": row["track"],
            "passed": neg_rec["passed"],
            "reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:180],
        }
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:40s} "
            f"turns={turns:2d} ctx={ctx_len:5d} par={int(bool(rec.get('used_parallel_batching')))} neg_rej=1",
            flush=True,
        )

    print("[6/7] Live-verifying ALL 15 dev tasks (gold + negative) + renderer dry-run...", flush=True)
    for idx, (row, ref, neg) in enumerate(dev_items, 1):
        rec = _dispatch_episode(row, ref, store=store, read_sources=True, expect_pass=True)
        neg_rec = _dispatch_episode(row, neg, store=store, read_sources=False, expect_pass=False)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        probe = {"id": row["id"] + "/dev-audit", "messages": rec["messages"]}
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
        )
        if not datums or ctx_len > MAX_CTX:
            renderer_bad += 1
            raise RuntimeError(f"{row['id']}: dev trajectory failed renderer dry-run ({ctx_len})")
        max_turn_toks = max(
            _assistant_text_len(tokenizer, m)
            for m in rec["messages"] if m["role"] == "assistant"
        )
        turns = sum(1 for m in rec["messages"] if m["role"] == "assistant")
        dev_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "dev",
            "track": row["track"],
            "verifier_kind": row["verifier"]["kind"],
            "oss_repo": row["oss_repo"],
            "oss_license": row["oss_license"],
            "passed": rec["passed"],
            "loops": rec["loops"],
            "turns": turns,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_parallel_batching": bool(rec.get("used_parallel_batching")),
            **({"parallelism": rec["parallelism"], "commuted_lenient_passed": rec["commuted_lenient_passed"]} if rec.get("parallelism") else {}),
            **({"sanitizer_verification": row["sanitizer_verification"]} if "sanitizer_verification" in row else {}),
            **({"simd_instructions_verified": row["simd_instructions_verified"]} if "simd_instructions_verified" in row else {}),
        }
        negative_receipts[row["id"]] = {
            "split": "dev",
            "track": row["track"],
            "passed": neg_rec["passed"],
            "reason": str(neg_rec.get("final_reason") or neg_rec.get("public_reason") or "rejected")[:180],
        }
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:40s} "
            f"turns={turns:2d} ctx={ctx_len:5d} par={int(bool(rec.get('used_parallel_batching')))} neg_rej=1",
            flush=True,
        )

    print("[7/7] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in positive_receipts.values()]
    all_turn = [r["max_assistant_turn_tokens"] for r in positive_receipts.values()]
    per_track: dict[str, Any] = {}
    for tr in TRACKS:
        tr_recs = [r for r in positive_receipts.values() if r["track"] == tr]
        ctxs = [r["context_tokens"] for r in tr_recs]
        per_track[tr] = {
            "train": sum(1 for r in tr_recs if r["split"] == "train"),
            "dev": sum(1 for r in tr_recs if r["split"] == "dev"),
            "min_ctx": min(ctxs),
            "median_ctx": int(statistics.median(ctxs)),
            "max_ctx": max(ctxs),
            "parallel_batched_count": sum(1 for r in tr_recs if r["used_parallel_batching"]),
        }

    prov_list = [
        {
            "slug": r["oss_repo"],
            "repo": r["provenance"][0]["repo"],
            "revision": r["oss_commit"],
            "license": r["oss_license"],
            "split": r["split"],
            "track": r["track"],
            "task_id": r["id"],
        }
        for r in [*train_rows, *dev_rows]
    ]

    report = {
        "outputs": {
            "train": {"path": str(out_dir / "train.jsonl"), "rows": len(train_rows), "sha256": train_sha},
            "dev": {"path": str(out_dir / "dev.jsonl"), "rows": len(dev_rows), "sha256": dev_sha},
            "teacher": {"path": str(out_dir / "teacher.jsonl"), "rows": len(teacher_rows), "sha256": teacher_sha},
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "counts": {
            "train_total": len(train_rows),
            "dev_total": len(dev_rows),
            "teacher_total": len(teacher_rows),
            "unique_oss_repos": len(all_new_repos),
            "train_by_track": {tr: sum(1 for r in train_rows if r["track"] == tr) for tr in TRACKS},
            "dev_by_track": {tr: sum(1 for r in dev_rows if r["track"] == tr) for tr in TRACKS},
        },
        "causal_concurrency_grader_tests": grader_tests,
        "renderer_dry_run": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
            "checked_trajectories": len(positive_receipts),
            "bad": renderer_bad,
            "loops": sum(r["loops"] for r in positive_receipts.values()),
            "all_fit_max_ctx": all(c <= MAX_CTX for c in all_ctx),
            "min_ctx": min(all_ctx),
            "median_ctx": int(statistics.median(all_ctx)),
            "max_ctx_observed": max(all_ctx),
            "max_assistant_turn_tokens": max(all_turn),
            "per_track": per_track,
        },
        "zero_leakage_audit": {
            "train_dev_id_overlap": 0,
            "train_dev_repo_overlap": 0,
            "existing_ids_checked": len(forbidden_ids),
            "existing_repos_checked": len(forbidden_repos),
            "id_overlap_with_existing": 0,
            "repo_overlap_with_existing": 0,
            "pools_checked": audit_pool_stats,
        },
        "verification_summary": {
            "gold_passed": sum(1 for r in positive_receipts.values() if r["passed"]),
            "gold_total": len(positive_receipts),
            "negative_rejected": sum(1 for r in negative_receipts.values() if not r["passed"]),
            "negative_total": len(negative_receipts),
            "parallel_batched_trajectories": sum(1 for r in positive_receipts.values() if r["used_parallel_batching"]),
        },
        "provenance": prov_list,
        "positive_verification": positive_receipts,
        "negative_controls": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== SECTION 4 UNTOUCHED FRONTIERS HARVEST SUMMARY ===", flush=True)
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "causal_concurrency_grader_tests": report["causal_concurrency_grader_tests"],
        "renderer_dry_run": report["renderer_dry_run"],
        "zero_leakage_audit": report["zero_leakage_audit"],
        "verification_summary": report["verification_summary"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
