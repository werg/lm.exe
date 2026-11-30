"""Unified builder & strict auditor for Wave 23 (`runs/wave23-web-vision/train.jsonl`)
and its strictly repo-disjoint held-out benchmark `WebVisionBench v1`
(`runs/web-vision-bench-v1/benchmark.jsonl`).

Runs/merges all 4 parts:
  - Part 1: tools/wave23_image_to_svg.py
  - Part 2A: tools/wave23_image_to_html.py
  - Part 2B: tools/wave23_html_manipulation.py
  - Part 3: tools/wave23_unminify.py
  - Part 4: tools/wave23_image_ops.py

Audits:
  - Strict 0 repo overlap between train and eval
  - Strict 0 cross-split asset path leakage
  - 100% image existence + PIL load integrity + dimension/size statistics
  - 100% deterministic verifier self-check pass rate (score >= 0.99)
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23_image_to_svg as part1  # noqa: E402
import wave23_image_to_html as part2a  # noqa: E402
import wave23_html_manipulation as part2b  # noqa: E402
import wave23_unminify as part3  # noqa: E402
import wave23_image_ops as part4  # noqa: E402

PART_FILES = [
    "part1_image_to_svg.jsonl",
    "part2a_image_to_html.jsonl",
    "part2b_html_manipulation.jsonl",
    "part3_unminify.jsonl",
    "part4_image_ops.jsonl",
]


def _audit_split(
    split: str,
    rows: list[dict[str, Any]],
    *,
    other_split_repos: set[str],
) -> dict[str, Any]:
    expected_prefix = "runs/wave23-web-vision/assets/" if split == "train" else "runs/web-vision-bench-v1/assets/"
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    missing_images: list[str] = []
    bad_images: list[str] = []
    cross_split_assets: list[str] = []
    failed_self_checks: list[dict[str, Any]] = []
    checked_assets: dict[str, dict[str, Any]] = {}

    track_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    verifier_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()

    for row in rows:
        rid = row["id"]
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)

        track = row["track"]
        track_counts[track] += 1
        family_counts[row["family"]] += 1
        repo_counts[row["oss_repo"]] += 1
        license_counts[row["oss_license"]] += 1
        verifier_counts[row["verifier"]["kind"]] += 1

        sc_pass = bool(row["verifier"].get("self_check_passed"))
        sc_score = float(row["verifier"].get("self_check_score", 0.0))
        if sc_pass and sc_score >= 0.99:
            track_pass[track] += 1
        else:
            failed_self_checks.append(
                {"id": rid, "track": track, "score": sc_score, "details": row["verifier"].get("self_check_details")}
            )

        # Verify image paths in both `image_paths` and user message blocks
        msg_img_paths = [
            blk["path"]
            for msg in row.get("messages", [])
            if isinstance(msg.get("content"), list)
            for blk in msg["content"]
            if isinstance(blk, dict) and blk.get("type") == "image_path"
        ]
        all_paths = list(dict.fromkeys([*row.get("image_paths", []), *msg_img_paths]))
        for rel_p in all_paths:
            if not rel_p.startswith(expected_prefix):
                cross_split_assets.append(f"{rid}:{rel_p}")
            if rel_p in checked_assets:
                continue
            abs_p = lib.resolve_repo_path(rel_p)
            if not abs_p.is_file():
                missing_images.append(rel_p)
                continue
            try:
                with Image.open(abs_p) as im:
                    im.verify()
                with Image.open(abs_p) as im2:
                    w, h = im2.size
                    mode = im2.mode
                checked_assets[rel_p] = {"width": w, "height": h, "mode": mode, "bytes": abs_p.stat().st_size}
            except Exception as exc:
                bad_images.append(f"{rel_p}:{exc}")

    # Also compute total assets directory footprint
    assets_root = lib.split_out_dir(split) / "assets"
    all_asset_files = [p for p in assets_root.rglob("*") if p.is_file()] if assets_root.is_dir() else []
    total_asset_bytes = sum(p.stat().st_size for p in all_asset_files)
    referenced_bytes = sum(v["bytes"] for v in checked_assets.values())

    repos_set = set(repo_counts.keys())
    overlap_repos = sorted(repos_set & other_split_repos)
    multimodal_rows = sum(1 for r in rows if r.get("image_paths"))

    per_track_summary = {
        t: {
            "count": track_counts[t],
            "self_check_passed": track_pass[t],
            "pass_rate": round(track_pass[t] / max(track_counts[t], 1), 6),
        }
        for t in sorted(track_counts.keys())
    }

    all_ok = (
        len(dup_ids) == 0
        and len(overlap_repos) == 0
        and len(missing_images) == 0
        and len(bad_images) == 0
        and len(cross_split_assets) == 0
        and len(failed_self_checks) == 0
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "audit_passed": all_ok,
        "total_rows": len(rows),
        "multimodal_rows": multimodal_rows,
        "text_only_rows": len(rows) - multimodal_rows,
        "self_check_passed_rows": sum(track_pass.values()),
        "self_check_pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 6),
        "unique_oss_repos": len(repos_set),
        "oss_repos": sorted(repos_set),
        "repo_overlap_with_other_split": overlap_repos,
        "per_track": per_track_summary,
        "per_family": dict(sorted(family_counts.items())),
        "per_repo": dict(sorted(repo_counts.items())),
        "per_license": dict(sorted(license_counts.items())),
        "per_verifier_kind": dict(sorted(verifier_counts.items())),
        "assets": {
            "referenced_unique_images": len(checked_assets),
            "referenced_bytes": referenced_bytes,
            "referenced_mb": round(referenced_bytes / (1024 * 1024), 3),
            "total_asset_files_on_disk": len(all_asset_files),
            "total_asset_bytes_on_disk": total_asset_bytes,
            "total_asset_mb_on_disk": round(total_asset_bytes / (1024 * 1024), 3),
        },
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_images": missing_images,
            "bad_images": bad_images,
            "cross_split_assets": cross_split_assets,
            "failed_self_checks": failed_self_checks,
        },
    }


def _prune_unreferenced_assets(split: str, rows: list[dict[str, Any]]) -> int:
    """Remove any unreferenced candidate PNGs under `assets/` so disk footprint stays clean and lean."""
    referenced = {
        lib.resolve_repo_path(p).resolve()
        for r in rows
        for p in r.get("image_paths", [])
    }
    assets_root = lib.split_out_dir(split) / "assets"
    removed = 0
    if assets_root.is_dir():
        for p in list(assets_root.rglob("*.png")):
            if p.resolve() not in referenced:
                p.unlink(missing_ok=True)
                removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 23 Web Vision + WebVisionBench v1.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rebuild", action="store_true", help="Re-run all 4 parts from scratch.")
    parser.add_argument("--reverify", action="store_true", help="Re-run deterministic verifier on 100%% of merged rows.")
    parser.add_argument("--prune-unused-assets", action="store_true", default=True)
    args = parser.parse_args()

    # Check if all part files already exist unless --rebuild
    need_p1 = args.rebuild or not (lib.TRAIN_OUT_DIR / PART_FILES[0]).is_file() or not (lib.EVAL_OUT_DIR / PART_FILES[0]).is_file()
    need_p2a = args.rebuild or not (lib.TRAIN_OUT_DIR / PART_FILES[1]).is_file() or not (lib.EVAL_OUT_DIR / PART_FILES[1]).is_file()
    need_p2b = args.rebuild or not (lib.TRAIN_OUT_DIR / PART_FILES[2]).is_file() or not (lib.EVAL_OUT_DIR / PART_FILES[2]).is_file()
    need_p3 = args.rebuild or not (lib.TRAIN_OUT_DIR / PART_FILES[3]).is_file() or not (lib.EVAL_OUT_DIR / PART_FILES[3]).is_file()
    need_p4 = args.rebuild or not (lib.TRAIN_OUT_DIR / PART_FILES[4]).is_file() or not (lib.EVAL_OUT_DIR / PART_FILES[4]).is_file()

    if need_p1:
        print("[build] Running Part 1: image -> SVG...")
        tr, ev = part1.build_image_to_svg(max_workers=args.workers)
        lib.save_jsonl(lib.TRAIN_OUT_DIR / PART_FILES[0], tr)
        lib.save_jsonl(lib.EVAL_OUT_DIR / PART_FILES[0], ev)

    if need_p2a:
        print("[build] Running Part 2A: image -> HTML/CSS...")
        tr, ev = part2a.build_image_to_html(max_workers=args.workers)
        lib.save_jsonl(lib.TRAIN_OUT_DIR / PART_FILES[1], tr)
        lib.save_jsonl(lib.EVAL_OUT_DIR / PART_FILES[1], ev)

    if need_p2b:
        print("[build] Running Part 2B: HTML manipulation (2b-2f)...")
        tr, ev = part2b.build_html_manipulation(max_workers=args.workers)
        lib.save_jsonl(lib.TRAIN_OUT_DIR / PART_FILES[2], tr)
        lib.save_jsonl(lib.EVAL_OUT_DIR / PART_FILES[2], ev)

    if need_p3:
        print("[build] Running Part 3: Un-minification (JS + HTML/CSS)...")
        tr, ev = part3.build_unminify(max_workers=args.workers)
        lib.save_jsonl(lib.TRAIN_OUT_DIR / PART_FILES[3], tr)
        lib.save_jsonl(lib.EVAL_OUT_DIR / PART_FILES[3], ev)

    if need_p4:
        print("[build] Running Part 4: Image manipulation ops...")
        tr, ev = part4.build_image_ops(max_workers=args.workers)
        lib.save_jsonl(lib.TRAIN_OUT_DIR / PART_FILES[4], tr)
        lib.save_jsonl(lib.EVAL_OUT_DIR / PART_FILES[4], ev)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for pf in PART_FILES:
        train_rows.extend(lib.load_jsonl(lib.TRAIN_OUT_DIR / pf))
        eval_rows.extend(lib.load_jsonl(lib.EVAL_OUT_DIR / pf))

    if args.reverify:
        print(f"[build] Re-verifying {len(train_rows)} train + {len(eval_rows)} eval rows...")
        train_rows = lib.self_verify_rows(train_rows, max_workers=args.workers)
        eval_rows = lib.self_verify_rows(eval_rows, max_workers=args.workers)

    # Filter strictly to verified rows (should be 100%)
    if args.prune_unused_assets:
        pr_t = _prune_unreferenced_assets("train", train_rows)
        pr_e = _prune_unreferenced_assets("eval", eval_rows)
        print(f"[build] Pruned unreferenced assets: train={pr_t}, eval={pr_e}")

    train_out = lib.TRAIN_OUT_DIR / "train.jsonl"
    eval_out = lib.EVAL_OUT_DIR / "benchmark.jsonl"
    lib.save_jsonl(train_out, train_rows)
    lib.save_jsonl(eval_out, eval_rows)

    train_repos = {r["oss_repo"] for r in train_rows}
    eval_repos = {r["oss_repo"] for r in eval_rows}

    train_audit = _audit_split("train", train_rows, other_split_repos=eval_repos)
    eval_audit = _audit_split("eval", eval_rows, other_split_repos=train_repos)

    (lib.TRAIN_OUT_DIR / "audit.json").write_text(json.dumps(train_audit, indent=2) + "\n", encoding="utf-8")
    (lib.EVAL_OUT_DIR / "audit.json").write_text(json.dumps(eval_audit, indent=2) + "\n", encoding="utf-8")

    print("\n================ WAVE 23 AUDIT SUMMARY ================")
    print(f"TRAIN ({train_out.relative_to(lib.REPO_ROOT)}): rows={train_audit['total_rows']} "
          f"(multimodal={train_audit['multimodal_rows']}, text_only={train_audit['text_only_rows']}) "
          f"self_check={train_audit['self_check_passed_rows']}/{train_audit['total_rows']} "
          f"repos={train_audit['unique_oss_repos']} overlap={len(train_audit['repo_overlap_with_other_split'])} "
          f"assets={train_audit['assets']['referenced_unique_images']} ({train_audit['assets']['total_asset_mb_on_disk']} MB) "
          f"PASSED={train_audit['audit_passed']}")
    for t, info in train_audit["per_track"].items():
        print(f"  [train] {t:30s} {info['count']:4d}  (pass={info['self_check_passed']}/{info['count']})")

    print(f"\nEVAL  ({eval_out.relative_to(lib.REPO_ROOT)}): rows={eval_audit['total_rows']} "
          f"(multimodal={eval_audit['multimodal_rows']}, text_only={eval_audit['text_only_rows']}) "
          f"self_check={eval_audit['self_check_passed_rows']}/{eval_audit['total_rows']} "
          f"repos={eval_audit['unique_oss_repos']} overlap={len(eval_audit['repo_overlap_with_other_split'])} "
          f"assets={eval_audit['assets']['referenced_unique_images']} ({eval_audit['assets']['total_asset_mb_on_disk']} MB) "
          f"PASSED={eval_audit['audit_passed']}")
    for t, info in eval_audit["per_track"].items():
        print(f"  [eval ] {t:30s} {info['count']:4d}  (pass={info['self_check_passed']}/{info['count']})")

    if not (train_audit["audit_passed"] and eval_audit["audit_passed"]):
        print("\n[ERROR] Audit failed! Inspect audit.json files.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
