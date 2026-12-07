#!/usr/bin/env python3
"""Strictly Single-Process, Low-RAM Real-OSS Harvester for Stage 6.5 Stretch Phase 2.

Harvests 45-60+ live-verified real-OSS tasks under `runs/stage6-stretch-visual-healing/`:
  - Track S3 (20-30 verified tasks): Multi-File Stateful OSS Web / Visual / SVG / Canvas / 3D / DSP
    Stretch (`BrowserUiLoopEnv` live headless Chrome CDP multi-state visual/DOM debugging +
    `LargeRepoExecLoopEnv` multi-file OSS Web/SVG/3D/geometry/DSP git bugfixes).
  - Track S4 (25-30 verified tasks): Multi-Subsystem Crash & Corrupt-State Self-Healing Stretch
    (`>= 20` files real OSS repos across Python/Go/C/JS/TS/Ruby/PHP: `LargeRepoExecLoopEnv`
    genuine upstream crash/corrupt-state/resilience git bugfixes + `NoCrutchTransformEnv`
    multi-subsystem corrupt-state recovery without crutches, `public_cases=[]`).

CRITICAL SYSTEM SAFETY GUARDRAILS:
  - Strictly sequential (`--workers 1`): NO ThreadPoolExecutor / ProcessPoolExecutor.
  - OMP_NUM_THREADS=1, CARGO_BUILD_JOBS=1, MAKEFLAGS=-j1, GOMAXPROCS=1 on all subprocesses.
  - Ephemeral shallow cloning (--depth 50) under `_work/` with immediate `shutil.rmtree` after every repo;
    `_work/` is completely removed on completion.
  - Headless Chrome instances closed cleanly after every single BrowserUiLoopEnv task.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import MAX_CTX, MODEL_NAME, write_jsonl  # noqa: E402
from stage6_stretch_visual_healing.catalog import (  # noqa: E402
    S3_3D_GEOM_DSP_CANDIDATES,
    S3_WEB_SVG_CANDIDATES,
    S4_CRASH_HEALING_CANDIDATES,
    filter_fresh_candidates,
)
from stage6_stretch_visual_healing.common import (  # noqa: E402
    OUT_DIR,
    audit_four_axis_zero_leakage,
    audit_no_bug_comments_extended,
    ensure_output_dirs,
    load_excluded_repos,
    load_jsonl_checkpoint,
    low_ram_env,
    normalize_repo_canon,
    run_env_episode_local,
)
from stage6_stretch_visual_healing.git_bugfix_core import mine_git_catalog_sequential  # noqa: E402
from stage6_stretch_visual_healing.track_s3_browser import mine_track_s3_browser_sequential  # noqa: E402
from stage6_stretch_visual_healing.track_s4_nocrutch import (  # noqa: E402
    S4_NOCRUTCH_RESERVED_SLUGS,
    build_track_s4_nocrutch_sequential,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.ui_interaction_env import BrowserUiLoopEnv  # noqa: E402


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


def _assign_repo_disjoint_splits(
    records: list[dict[str, Any]],
    *,
    dev_ratio: float = 0.20,
    stratify_key: str = "subtrack",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records ~80/20 into (train, dev) with ZERO shared `oss_repo`, stratified cleanly."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_repo[normalize_repo_canon(rec["row"]["oss_repo"])].append(rec)

    by_bucket: dict[str, list[str]] = defaultdict(list)
    for repo, rlist in sorted(by_repo.items()):
        b = str(rlist[0]["row"].get(stratify_key) or "other")
        by_bucket[b].append(repo)

    for b in by_bucket:
        by_bucket[b].sort(key=lambda r: (len(by_repo[r]), r))

    dev_target = max(1, int(round(len(records) * dev_ratio))) if records else 0
    dev_repos: set[str] = set()
    dev_count = 0
    buckets = sorted(by_bucket.keys(), key=lambda b: (-len(by_bucket[b]), b))
    bucket_ptrs = {b: 0 for b in buckets}

    made_progress = True
    while dev_count < dev_target and made_progress:
        made_progress = False
        for b in buckets:
            if dev_count >= dev_target:
                break
            rlist = by_bucket[b]
            ptr = bucket_ptrs[b]
            if len(rlist) < 2 or len(rlist) - (ptr + 1) < 1:
                continue
            if ptr < len(rlist):
                repo = rlist[ptr]
                bucket_ptrs[b] = ptr + 1
                if repo not in dev_repos:
                    dev_repos.add(repo)
                    dev_count += len(by_repo[repo])
                    made_progress = True

    train_recs: list[dict[str, Any]] = []
    dev_recs: list[dict[str, Any]] = []
    for repo in sorted(by_repo.keys()):
        is_dev = repo in dev_repos
        for rec in by_repo[repo]:
            rec["row"]["split"] = "dev" if is_dev else "train"
            if is_dev:
                dev_recs.append(rec)
            else:
                train_recs.append(rec)
    return train_recs, dev_recs


def _histogram_int(values: list[int], edges: list[tuple[str, int, int]]) -> dict[str, int]:
    return {label: sum(1 for v in values if lo <= v < hi) for label, lo, hi in edges}


def _verify_single_record_sequential(
    rec: dict[str, Any],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    row = rec["row"]
    gp = rec["gold_plan"]
    np = rec["neg_plan"]
    env_type = row["env_type"]
    is_train = row["split"] == "train"

    if classify_interactive_env(row) is None:
        raise RuntimeError(f"{row['id']}: classify_interactive_env(row) is None")

    if env_type == "BrowserUiLoopEnv":
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", row["id"])
        shot_dir = (out_dir / "screenshots" / safe_id) if is_train else None
        if shot_dir is not None and shot_dir.exists():
            shutil.rmtree(shot_dir, ignore_errors=True)
        gr = run_env_episode_local(
            BrowserUiLoopEnv,
            row,
            gp,
            expect_pass=True,
            max_turns=18,
            out_dir=out_dir,
            persistent_artifact_dir=shot_dir,
        )
        nr = run_env_episode_local(
            BrowserUiLoopEnv,
            row,
            np,
            expect_pass=False,
            max_turns=10,
            out_dir=out_dir,
            persistent_artifact_dir=None,
        )
    elif env_type == "LargeRepoExecLoopEnv":
        gr = run_env_episode_local(
            LargeRepoExecLoopEnv,
            row,
            gp,
            expect_pass=True,
            max_turns=35,
            out_dir=out_dir,
        )
        nr = run_env_episode_local(
            LargeRepoExecLoopEnv,
            row,
            np,
            expect_pass=False,
            max_turns=10,
            out_dir=out_dir,
        )
        ft = gr.get("first_test") or {}
        lt = gr.get("last_test") or {}
        if ft.get("passed"):
            raise RuntimeError(f"{row['id']}: first repo.run_test on parent unexpectedly PASSED!")
        if not lt.get("passed"):
            raise RuntimeError(f"{row['id']}: final repo.run_test after fix did NOT pass!")
    elif env_type == "NoCrutchTransformEnv":
        gr = run_env_episode_local(
            NoCrutchTransformEnv,
            row,
            gp,
            expect_pass=True,
            max_turns=35,
            out_dir=out_dir,
        )
        nr = run_env_episode_local(
            NoCrutchTransformEnv,
            row,
            np,
            expect_pass=False,
            max_turns=10,
            out_dir=out_dir,
        )
        tel = gr["telemetry"]
        if tel.get("self_test_runs", 0) < 1 or tel.get("self_test_passed_runs", 0) < 1:
            raise RuntimeError(f"{row['id']}: NoCrutchTransformEnv gold did not pass self_test!")
    else:
        raise RuntimeError(f"Unsupported env_type: {env_type}")

    if gr["loops"] != 0:
        raise RuntimeError(f"{row['id']}: repetition loop detected in teacher trajectory!")

    return {
        "row": row,
        "gold": gr,
        "neg": {
            "passed": False,
            "score": nr["score"],
            "reason": nr["reason"] or str(nr["metrics"].get("failed_checks") or "rejected"),
        },
        "mine_receipt": rec.get("mine_receipt"),
    }


def main() -> int:
    env_upd = low_ram_env()
    for k in (
        "PATH", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "CARGO_BUILD_JOBS", "MAKEFLAGS", "GOMAXPROCS", "RAYON_NUM_THREADS",
    ):
        os.environ[k] = env_upd[k]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--stage",
        choices=("all", "mine-s3-browser", "mine-s3-git", "mine-s4-nocrutch", "mine-s4-git", "finalize"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=1, help="Strictly 1 (sequential) for system safety.")
    parser.add_argument("--target-s3-web", type=int, default=10)
    parser.add_argument("--target-s3-3d", type=int, default=10)
    parser.add_argument("--target-s4-git", type=int, default=20)
    parser.add_argument("--dev-ratio", type=float, default=0.20)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[GUARDRAIL] Overriding --workers {args.workers} -> 1 (strictly sequential).", flush=True)

    out_dir: Path = args.out.resolve()
    ensure_output_dirs(out_dir)
    ckpts_dir = out_dir / "checkpoints"
    resume = not args.no_resume

    # Stage 1: Track S3-A (Live Headless Chrome Multi-File Visual/SVG/Canvas/3D/UI)
    if args.stage in ("all", "mine-s3-browser"):
        s3a = mine_track_s3_browser_sequential(out_dir=out_dir, resume=resume)
        print(f"[Stage 1] S3-A Browser complete: {len(s3a)} tasks.", flush=True)
        if args.stage == "mine-s3-browser":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 2: Track S3-B & S3-C (Multi-File Web/SVG & 3D/Geometry/DSP Git Bugfixes)
    if args.stage in ("all", "mine-s3-git"):
        excl = load_excluded_repos(own_out_dir=out_dir)
        s3a_existing = load_jsonl_checkpoint(ckpts_dir / "track_s3_browser.jsonl")
        s3a_repos = {normalize_repo_canon((r.get("row") or {}).get("oss_repo")) for r in s3a_existing}
        excl_s3 = excl | s3a_repos | {normalize_repo_canon(s) for s in S4_NOCRUTCH_RESERVED_SLUGS}

        web_cands = filter_fresh_candidates(S3_WEB_SVG_CANDIDATES, excluded=excl_s3, out_dir=out_dir)
        print(f"[Stage 2A] Fresh S3-B Web/SVG catalog: {len(web_cands)} repos.", flush=True)
        s3b = mine_git_catalog_sequential(
            web_cands,
            track="stage6_stretch_visual_web_3d",
            subtrack="multifile_web_svg_git_bugfix",
            id_prefix="s6vh-s3b",
            ckpt_name="track_s3_web_git.jsonl",
            done_log_name="track_s3_web_repos_tried.jsonl",
            target_total=args.target_s3_web,
            lang_cap=6,
            prefer_crash_healing=False,
            out_dir=out_dir,
            resume=resume,
        )

        s3b_repos = {normalize_repo_canon((r.get("row") or {}).get("oss_repo")) for r in s3b}
        g3d_cands = filter_fresh_candidates(S3_3D_GEOM_DSP_CANDIDATES, excluded=excl_s3 | s3b_repos, out_dir=out_dir)
        print(f"[Stage 2B] Fresh S3-C 3D/Geom/DSP catalog: {len(g3d_cands)} repos.", flush=True)
        s3c = mine_git_catalog_sequential(
            g3d_cands,
            track="stage6_stretch_visual_web_3d",
            subtrack="multifile_3d_geom_dsp_git_bugfix",
            id_prefix="s6vh-s3c",
            ckpt_name="track_s3_3d_git.jsonl",
            done_log_name="track_s3_3d_repos_tried.jsonl",
            target_total=args.target_s3_3d,
            lang_cap=6,
            prefer_crash_healing=False,
            out_dir=out_dir,
            resume=resume,
        )
        print(f"[Stage 2] S3 Git complete: S3-B={len(s3b)}, S3-C={len(s3c)}.", flush=True)
        if args.stage == "mine-s3-git":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 3: Track S4-B (Multi-Subsystem Corrupt-State Self-Healing NoCrutchTransformEnv)
    if args.stage in ("all", "mine-s4-nocrutch"):
        s4b = build_track_s4_nocrutch_sequential(out_dir=out_dir, resume=resume)
        print(f"[Stage 3] S4-B NoCrutch complete: {len(s4b)} tasks.", flush=True)
        if args.stage == "mine-s4-nocrutch":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 4: Track S4-A (Large Multi-File Crash/Resilience Git Bugfixes, >=20 files)
    if args.stage in ("all", "mine-s4-git"):
        excl = load_excluded_repos(own_out_dir=out_dir)
        used_other: set[str] = set()
        for ck in ("track_s3_browser.jsonl", "track_s3_web_git.jsonl", "track_s3_3d_git.jsonl", "track_s4_nocrutch.jsonl"):
            for r in load_jsonl_checkpoint(ckpts_dir / ck):
                used_other.add(normalize_repo_canon((r.get("row") or {}).get("oss_repo")))
        excl_s4 = excl | used_other | {normalize_repo_canon(s) for s in S4_NOCRUTCH_RESERVED_SLUGS}
        s4_cands = filter_fresh_candidates(S4_CRASH_HEALING_CANDIDATES, excluded=excl_s4, out_dir=out_dir)
        print(f"[Stage 4] Fresh S4-A Crash/Healing catalog: {len(s4_cands)} repos.", flush=True)
        s4a = mine_git_catalog_sequential(
            s4_cands,
            track="stage6_stretch_crash_self_healing",
            subtrack="large_repo_crash_healing_git_bugfix",
            id_prefix="s6vh-s4a",
            ckpt_name="track_s4_git.jsonl",
            done_log_name="track_s4_git_repos_tried.jsonl",
            target_total=args.target_s4_git,
            lang_cap=12,
            prefer_crash_healing=True,
            out_dir=out_dir,
            resume=resume,
        )
        print(f"[Stage 4] S4-A Git complete: {len(s4a)} tasks.", flush=True)
        if args.stage == "mine-s4-git":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Finalize: Deduplicate (<=2/repo), enforce S3/S4 repo disjointness, assign ~80/20 repo-disjoint splits
    print("[Finalize 1/5] Deduplicating checkpoints (<=2/repo) and assigning repo-disjoint ~80/20 splits...", flush=True)
    s3a_raw = load_jsonl_checkpoint(ckpts_dir / "track_s3_browser.jsonl")
    s3b_raw = load_jsonl_checkpoint(ckpts_dir / "track_s3_web_git.jsonl")
    s3c_raw = load_jsonl_checkpoint(ckpts_dir / "track_s3_3d_git.jsonl")
    s4a_raw = load_jsonl_checkpoint(ckpts_dir / "track_s4_git.jsonl")
    s4b_raw = load_jsonl_checkpoint(ckpts_dir / "track_s4_nocrutch.jsonl")

    def _dedup(
        recs: list[dict[str, Any]],
        max_per_repo: int = 2,
        forbid_repos: set[str] | None = None,
        min_files: int = 8,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        repo_cnt: Counter[str] = Counter()
        for r in recs:
            row = r.get("row") or {}
            tid = row.get("id")
            repo_norm = normalize_repo_canon(row.get("oss_repo"))
            v = row.get("verifier") or {}
            wtar = v.get("workspace_tar_gz")
            tpng = v.get("target_png")
            if not tid or tid in seen_ids or not repo_norm:
                continue
            if int(row.get("file_count") or 0) < min_files:
                continue
            if forbid_repos and repo_norm in forbid_repos:
                continue
            if wtar and not (REPO_ROOT / wtar).is_file():
                continue
            if tpng and not (REPO_ROOT / tpng).is_file():
                continue
            if repo_cnt[repo_norm] >= max_per_repo:
                continue
            seen_ids.add(tid)
            repo_cnt[repo_norm] += 1
            out.append(r)
        return out

    s3_recs = _dedup([*s3a_raw, *s3b_raw, *s3c_raw], max_per_repo=2, min_files=8)
    s3_repos = {normalize_repo_canon(r["row"]["oss_repo"]) for r in s3_recs}
    s4_recs = _dedup([*s4b_raw, *s4a_raw], max_per_repo=2, forbid_repos=s3_repos, min_files=20)

    s3_train, s3_dev = _assign_repo_disjoint_splits(s3_recs, dev_ratio=args.dev_ratio, stratify_key="subtrack")
    s4_train, s4_dev = _assign_repo_disjoint_splits(s4_recs, dev_ratio=args.dev_ratio, stratify_key="subtrack")

    all_recs = [*s3_train, *s4_train, *s3_dev, *s4_dev]
    print(
        f"           Split plan: S3 ({len(s3_train)} train / {len(s3_dev)} dev, {len(s3_repos)} repos) + "
        f"S4 ({len(s4_train)} train / {len(s4_dev)} dev, {len({normalize_repo_canon(r['row']['oss_repo']) for r in s4_recs})} repos) "
        f"= {len(all_recs)} total.",
        flush=True,
    )

    # Finalize 2/5: STRICTLY SEQUENTIAL 100% live gold PASS + negative control REJECT verification!
    print("[Finalize 2/5] Running 100% LIVE sequential gold PASS + negative control REJECT verification...", flush=True)
    verified_results: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    for idx, rec in enumerate(all_recs, 1):
        tid = rec["row"]["id"]
        sp = rec["row"]["split"]
        try:
            vres = _verify_single_record_sequential(rec, out_dir=out_dir)
            verified_results.append(vres)
            tel = vres["gold"]["telemetry"]
            print(
                f"      [{idx:3d}/{len(all_recs)}] PASS [{sp:5s}] {tid:52s} "
                f"(env={rec['row']['env_type']:20s} segs={len(vres['gold']['segments'])} turns={tel.get('total_turns', 0):2d} loops=0)",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"split": sp, "id": tid, "error": str(exc)[:300]})
            print(f"      [{idx:3d}/{len(all_recs)}] SKIP [{sp:5s}] {tid}: {exc}", flush=True)

    verified_results.sort(key=lambda v: (v["row"]["split"], v["row"]["track"], v["row"]["id"]))

    # Finalize 3/5: Inkling-2-Mini TmlV0Renderer dry-run audit (strictly TRAIN-ONLY teacher.jsonl!)
    print(f"[Finalize 3/5] Auditing 100% of teacher trajectories with {MODEL_NAME} (TmlV0Renderer, max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"           Loaded renderer={renderer_name}", flush=True)

    def _audit_segments(task_id: str, segments: list[list[dict[str, Any]]]) -> list[tuple[int, int]]:
        stats: list[tuple[int, int]] = []
        for s_idx, seg_msgs in enumerate(segments):
            probe = {"id": f"{task_id}::seg{s_idx}", "messages": seg_msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX
            )
            if not datums or ctx_len > MAX_CTX or not any(
                any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
            ):
                raise RuntimeError(
                    f"{task_id} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len}, max_ctx={MAX_CTX})"
                )
            max_turn = max(
                (_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"),
                default=0,
            )
            stats.append((int(ctx_len), int(max_turn)))
        return stats

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    for vres in verified_results:
        row = vres["row"]
        gr = vres["gold"]
        nr = vres["neg"]
        seg_stats: list[tuple[int, int]] = []
        if row["split"] == "train":
            try:
                seg_stats = _audit_segments(row["id"], gr["segments"])
            except Exception as exc:
                skipped_errors.append({"split": row["split"], "id": row["id"], "error": f"renderer_audit:{exc}"})
                print(f"      [RENDER SKIP] {row['id']}: {exc}", flush=True)
                continue

        tel = gr["telemetry"]
        if row["split"] == "train":
            train_rows.append(row)
            for s_idx, (seg_msgs, (ctx_len, max_turn)) in enumerate(zip(gr["segments"], seg_stats)):
                teacher_rows.append({
                    "id": f"{row['id']}/teacher::seg{s_idx}",
                    "task_id": row["id"],
                    "split": "train",
                    "track": row["track"],
                    "subtrack": row.get("subtrack"),
                    "domain": row.get("domain"),
                    "operator": row["operator"],
                    "engine_family": row["engine_family"],
                    "env_type": row["env_type"],
                    "lineage": row["lineage"],
                    "language": row["language"],
                    "source_language": row["source_language"],
                    "oss_repo": row["oss_repo"],
                    "oss_commit": row["oss_commit"],
                    "oss_license": row["oss_license"],
                    "provenance": row["provenance"],
                    "handover_segment": s_idx,
                    "handover_total_segments": len(gr["segments"]),
                    "passed": True,
                    "loops": 0,
                    "context_tokens": ctx_len,
                    "max_assistant_turn_tokens": max_turn,
                    "telemetry": tel,
                    "messages": seg_msgs,
                })
        else:
            dev_rows.append(row)

        ft = gr.get("first_test") or {}
        lt = gr.get("last_test") or {}
        positive_receipts[row["id"]] = {
            "split": row["split"],
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "domain": row.get("domain"),
            "env_type": row["env_type"],
            "language": row["language"],
            "source_language": row["source_language"],
            "passed": True,
            "loops": 0,
            "parent_test_passed": bool(ft.get("passed")) if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "child_test_passed": bool(lt.get("passed")) if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "ssim": gr["metrics"].get("ssim") if row["env_type"] == "BrowserUiLoopEnv" else None,
            "handover_segments": len(gr["segments"]),
            "max_segment_ctx_tokens": max((c for c, _ in seg_stats), default=None),
            "max_assistant_turn_tokens": max((t for _, t in seg_stats), default=None),
            "file_count": row.get("file_count"),
            "workspace_bytes": row.get("workspace_bytes"),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_parent_commit": row.get("oss_parent_commit"),
            "oss_license": row["oss_license"],
            "telemetry": tel,
        }
        negative_receipts[row["id"]] = nr

    # Prune orphan workspaces, target PNGs, and dev/unused screenshots
    all_final = [*train_rows, *dev_rows]
    kept_tars = {
        Path(r["verifier"]["workspace_tar_gz"]).name
        for r in all_final
        if (r.get("verifier") or {}).get("workspace_tar_gz")
    }
    for tfp in (out_dir / "workspaces").glob("*.tar.gz"):
        if tfp.name not in kept_tars:
            tfp.unlink(missing_ok=True)

    kept_targets = {
        Path(r["verifier"]["target_png"]).name
        for r in all_final
        if (r.get("verifier") or {}).get("target_png")
    }
    for tp in (out_dir / "targets").glob("*.png"):
        if tp.name not in kept_targets:
            tp.unlink(missing_ok=True)

    kept_shot_dirs = {
        re.sub(r"[^A-Za-z0-9_.-]+", "_", r["id"])
        for r in train_rows
        if r["env_type"] == "BrowserUiLoopEnv"
    }
    if (out_dir / "screenshots").is_dir():
        for sd in (out_dir / "screenshots").iterdir():
            if sd.name not in kept_shot_dirs:
                shutil.rmtree(sd, ignore_errors=True)

    # Clean `_work/` completely before final audits
    shutil.rmtree(out_dir / "_work", ignore_errors=True)

    # Finalize 4/5: Global 4-axis zero-leakage audit & extended 0 BUG-comment audit
    print("[Finalize 4/5] Running global 4-axis zero-leakage audit & 0 BUG-comment audit...", flush=True)
    leakage_audit = audit_four_axis_zero_leakage(train_rows, dev_rows, teacher_rows, own_out_dir=out_dir)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2500]}")

    bug_audit = audit_no_bug_comments_extended(out_dir, all_final, teacher_rows)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG-comment audit FAILED: {bug_audit}")

    print(
        f"           4-axis audit PASSED across {leakage_audit['pools_checked']} pools "
        f"(train_repos={leakage_audit['train_repos_count']}, dev_repos={leakage_audit['dev_repos_count']}, "
        f"train_dev_overlaps={leakage_audit['train_dev_overlaps']}, global_overlaps={leakage_audit['global_overlaps']}); "
        f"BUG-comment audit PASSED (archives={bug_audit['archives_checked']}, gz_ws={bug_audit['gz_workspaces_checked']}, "
        f"files={bug_audit['files_checked']}, msgs={bug_audit['messages_checked']}, matches=0).",
        flush=True,
    )

    # Finalize 5/5: Write final JSONL & comprehensive report.json
    print("[Finalize 5/5] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    s3_final = [r for r in all_final if r["track"] == "stage6_stretch_visual_web_3d"]
    s4_final = [r for r in all_final if r["track"] == "stage6_stretch_crash_self_healing"]

    ctx_lens = [int(r["context_tokens"]) for r in teacher_rows]
    turn_lens = [int(r["max_assistant_turn_tokens"]) for r in teacher_rows]
    s3_files = [int(r.get("file_count") or 0) for r in s3_final]
    s4_files = [int(r.get("file_count") or 0) for r in s4_final]
    all_files = [int(r.get("file_count") or 0) for r in all_final]

    report = {
        "suite": "stage6-stretch-visual-healing",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "total_tasks": len(all_final),
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "unique_oss_repos_total": len({normalize_repo_canon(r["oss_repo"]) for r in all_final}),
            "unique_oss_repos_train": len({normalize_repo_canon(r["oss_repo"]) for r in train_rows}),
            "unique_oss_repos_dev": len({normalize_repo_canon(r["oss_repo"]) for r in dev_rows}),
            "by_env_type": dict(Counter(r["env_type"] for r in all_final)),
            "by_track": dict(Counter(r["track"] for r in all_final)),
            "by_subtrack": dict(Counter(r.get("subtrack") for r in all_final)),
            "by_source_language": dict(Counter(r["source_language"] for r in all_final)),
            "by_license": dict(Counter(r["oss_license"] for r in all_final)),
            "track_s3_visual_web_3d": {
                "total": len(s3_final),
                "train": sum(1 for r in train_rows if r["track"] == "stage6_stretch_visual_web_3d"),
                "dev": sum(1 for r in dev_rows if r["track"] == "stage6_stretch_visual_web_3d"),
                "unique_repos": len({normalize_repo_canon(r["oss_repo"]) for r in s3_final}),
                "by_env_type": dict(Counter(r["env_type"] for r in s3_final)),
                "by_subtrack": dict(Counter(r.get("subtrack") for r in s3_final)),
                "by_language": dict(Counter(r["source_language"] for r in s3_final)),
            },
            "track_s4_crash_self_healing": {
                "total": len(s4_final),
                "train": sum(1 for r in train_rows if r["track"] == "stage6_stretch_crash_self_healing"),
                "dev": sum(1 for r in dev_rows if r["track"] == "stage6_stretch_crash_self_healing"),
                "unique_repos": len({normalize_repo_canon(r["oss_repo"]) for r in s4_final}),
                "by_env_type": dict(Counter(r["env_type"] for r in s4_final)),
                "by_subtrack": dict(Counter(r.get("subtrack") for r in s4_final)),
                "by_source_language": dict(Counter(r["source_language"] for r in s4_final)),
            },
        },
        "scale_histograms": {
            "all_file_count": {
                "min": min(all_files, default=0),
                "median": int(statistics.median(all_files)) if all_files else 0,
                "max": max(all_files, default=0),
                "buckets": _histogram_int(all_files, [
                    ("8-19", 8, 20), ("20-49", 20, 50), ("50-149", 50, 150),
                    ("150-499", 150, 500), ("500+", 500, 10**9),
                ]),
            },
            "track_s3_file_count": {
                "min": min(s3_files, default=0),
                "median": int(statistics.median(s3_files)) if s3_files else 0,
                "max": max(s3_files, default=0),
                "buckets": _histogram_int(s3_files, [
                    ("8-19", 8, 20), ("20-49", 20, 50), ("50-149", 50, 150),
                    ("150-499", 150, 500), ("500+", 500, 10**9),
                ]),
            },
            "track_s4_file_count": {
                "min": min(s4_files, default=0),
                "median": int(statistics.median(s4_files)) if s4_files else 0,
                "max": max(s4_files, default=0),
                "buckets": _histogram_int(s4_files, [
                    ("20-49", 20, 50), ("50-149", 50, 150), ("150-499", 150, 500), ("500+", 500, 10**9),
                ]),
            },
        },
        "verification_summary": {
            "classify_interactive_env_valid": f"{sum(1 for r in all_final if classify_interactive_env(r) is not None)}/{len(all_final)}",
            "live_gold_pass": f"{len(positive_receipts)}/{len(all_final)}",
            "live_neg_reject": f"{sum(1 for v in negative_receipts.values() if not v['passed'])}/{len(all_final)}",
            "bugfix_parent_fail_and_child_pass": (
                f"{sum(1 for v in positive_receipts.values() if v['env_type'] == 'LargeRepoExecLoopEnv' and v['parent_test_passed'] is False and v['child_test_passed'] is True)}/"
                f"{sum(1 for r in all_final if r['env_type'] == 'LargeRepoExecLoopEnv')}"
            ),
            "browser_visual_ssim_pass": (
                f"{sum(1 for v in positive_receipts.values() if v['env_type'] == 'BrowserUiLoopEnv' and (v.get('ssim') or 0) >= 0.96)}/"
                f"{sum(1 for r in all_final if r['env_type'] == 'BrowserUiLoopEnv')}"
            ),
        },
        "inkling_renderer_audit": {
            "passed": True,
            "total_teacher_segments": len(teacher_rows),
            "bad": 0,
            "loops": 0,
            "min_ctx_tokens": min(ctx_lens) if ctx_lens else 0,
            "median_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "artifacts": {
            "train_jsonl": {"path": str((out_dir / "train.jsonl").relative_to(REPO_ROOT)), "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": str((out_dir / "dev.jsonl").relative_to(REPO_ROOT)), "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": str((out_dir / "teacher.jsonl").relative_to(REPO_ROOT)), "sha256": teacher_sha, "rows": len(teacher_rows)},
        },
        "four_axis_zero_leakage_audit": leakage_audit,
        "bug_comment_audit": bug_audit,
        "skipped_errors": skipped_errors,
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE! Total={len(all_final)} ({len(train_rows)} train, {len(dev_rows)} dev), "
        f"S3={len(s3_final)} ({report['counts']['track_s3_visual_web_3d']['by_env_type']}), "
        f"S4={len(s4_final)} ({report['counts']['track_s4_crash_self_healing']['by_env_type']}), "
        f"teacher_segments={len(teacher_rows)} (bad=0, loops=0, max_ctx={report['inkling_renderer_audit']['max_ctx_tokens']}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
