"""Wave 23 Part 1: Real OSS `image -> SVG` recovery corpus & held-out `WebVisionBench v1` split.

Train repos (strictly disjoint from eval):
  - lucide-icons/lucide (ISC) — 30 icons
  - feathericons/feather (MIT) — 30 icons
  - tabler/tabler-icons (MIT) — 30 icons (15 outline + 15 filled)
Held-out Eval repo (`WebVisionBench v1`):
  - tailwindlabs/heroicons (MIT) — 30 icons (15 outline + 15 solid)

Every icon is rendered via headless Chrome at 256x256 PNG and self-checked for
valid XML + exact round-trip foreground IoU == 1.0 and SSIM == 1.0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402

SYSTEM_PROMPT = (
    "You are an expert vector graphics engineer. Given a 256x256 PNG rendering of a vector icon "
    "on a white background, reconstruct clean, valid, standalone <svg>...</svg> markup that reproduces "
    "the icon geometry, stroke/fill style, and proportions accurately. Return only the <svg>...</svg> markup."
)

SVG_SOURCES: list[dict[str, Any]] = [
    {
        "split": "train",
        "repo": "lucide-icons/lucide",
        "license": "ISC",
        "subdirs": [("icons", "outline", 30)],
    },
    {
        "split": "train",
        "repo": "feathericons/feather",
        "license": "MIT",
        "subdirs": [("icons", "outline", 30)],
    },
    {
        "split": "train",
        "repo": "tabler/tabler-icons",
        "license": "MIT",
        "subdirs": [("icons/outline", "outline", 15), ("icons/filled", "filled", 15)],
    },
    {
        "split": "eval",
        "repo": "tailwindlabs/heroicons",
        "license": "MIT",
        "subdirs": [("src/24/outline", "outline", 15), ("src/24/solid", "solid", 15)],
    },
]


def clean_svg_markup(raw: str) -> str | None:
    """Strip XML comments / declarations and validate clean <svg>...</svg> markup."""
    s = re.sub(r"<!--.*?-->", "", raw, flags=re.S).strip()
    m = re.search(r"<svg\b[^>]*>.*?</svg>", s, flags=re.S | re.I)
    if not m:
        return None
    svg = m.group(0).strip()
    # Normalize blank lines while preserving clean readable formatting
    svg = re.sub(r"\n{2,}", "\n", svg)
    try:
        root = ET.fromstring(svg)
    except Exception:
        return None
    if not root.tag.lower().endswith("svg"):
        return None
    # Skip overly huge SVGs (keep crisp icons <= 3200 chars)
    if len(svg) > 3200 or len(svg) < 60:
        return None
    return svg


def _svg_complexity(svg: str) -> tuple[int, int]:
    root = ET.fromstring(svg)
    elems = [el for el in root.iter() if not el.tag.lower().endswith("svg")]
    return (len(elems), len(svg))


def _stratified_select(candidates: list[tuple[Path, str]], target_n: int, seed: int) -> list[tuple[Path, str]]:
    """Select `target_n` icons stratified across simple, medium, and rich multi-path SVGs."""
    rng = random.Random(seed)
    scored = []
    for path, svg in candidates:
        el_cnt, char_len = _svg_complexity(svg)
        scored.append((el_cnt, char_len, path.name, path, svg))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    if len(scored) <= target_n:
        return [(p, s) for _, _, _, p, s in scored]
    # Split into 3 complexity terciles
    n = len(scored)
    buckets = [scored[: n // 3], scored[n // 3 : 2 * n // 3], scored[2 * n // 3 :]]
    per_bucket = [target_n // 3] * 3
    for i in range(target_n % 3):
        per_bucket[i] += 1
    chosen: list[tuple[Path, str]] = []
    for bucket, k in zip(buckets, per_bucket):
        pool = list(bucket)
        rng.shuffle(pool)
        # Prefer diverse icon names (unique first prefix)
        seen_prefix: set[str] = set()
        picked = []
        for item in pool:
            prefix = item[2].split("-")[0]
            if prefix not in seen_prefix or len(pool) - len(picked) <= k:
                picked.append((item[3], item[4]))
                seen_prefix.add(prefix)
                if len(picked) >= k:
                    break
        if len(picked) < k:
            already = {p for p, _ in picked}
            for item in pool:
                if item[3] not in already:
                    picked.append((item[3], item[4]))
                    if len(picked) >= k:
                        break
        chosen.extend(picked)
    return chosen[:target_n]


def _extract_viewbox(svg: str) -> str:
    m = re.search(r'viewBox="([^"]+)"', svg)
    return m.group(1).strip() if m else "0 0 24 24"


def _build_one_svg_row(job: dict[str, Any]) -> dict[str, Any] | None:
    split = job["split"]
    repo = job["repo"]
    lic = job["license"]
    commit = job["commit"]
    rel_file = job["rel_file"]
    style_kind = job["style_kind"]
    svg = job["svg"]
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{repo.split('/')[-1]}_{style_kind}_{Path(rel_file).stem}").lower()
    row_id = f"w23_svg_{split}_{slug}"

    out_png = lib.assets_dir_for(split, "svg") / f"{slug}.png"
    try:
        lib.render_svg_to_png(svg, out_png, size=256, padding=16, bg="#ffffff")
        arr = lib.load_rgb_float(out_png)
        fg_frac = float((np.min(arr, axis=2) < 0.96).mean())
        if fg_frac < 0.004 or fg_frac > 0.88:
            return None
    except Exception as exc:
        print(f"[warn] svg render failed {repo}/{rel_file}: {exc}", file=sys.stderr)
        return None

    vb = _extract_viewbox(svg)
    el_cnt, _ = _svg_complexity(svg)
    vb_hint = f' Use `viewBox="{vb}"`.' if vb != "0 0 24 24" else ' Use a standard 24x24 viewBox (`viewBox="0 0 24 24"`).'
    style_hint = (
        " This is a filled/solid icon."
        if style_kind in ("filled", "solid")
        else " This is an outline/stroke-based icon."
    )
    user_text = (
        f"Recover the exact SVG markup for this rendered 256x256 vector icon.{vb_hint}{style_hint} "
        "Output only valid standalone `<svg>...</svg>` XML."
    )
    rel_png = lib.repo_rel(out_png)
    verifier = {
        "kind": "svg_render_match",
        "ref_png": rel_png,
        "render_size": 256,
        "padding": 16,
        "min_iou": 0.90,
        "min_ssim": 0.95,
    }
    return lib.make_multimodal_row(
        row_id=row_id,
        split=split,
        family="image-to-svg",
        track="image-to-svg",
        task_type="vector_recovery",
        oss_repo=repo,
        oss_license=lic,
        oss_file=rel_file,
        oss_commit=commit,
        image_paths=[rel_png],
        system_prompt=SYSTEM_PROMPT,
        user_text=user_text,
        assistant_output=svg,
        verifier=verifier,
        extra_meta={
            "style_kind": style_kind,
            "viewBox": vb,
            "svg_element_count": el_cnt,
            "fg_pixel_fraction": round(fg_frac, 4),
        },
    )


def build_image_to_svg(max_workers: int = 8, seed: int = 2301) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jobs: list[dict[str, Any]] = []
    for idx, src in enumerate(SVG_SOURCES):
        repo_dir, commit = lib.ensure_oss_repo(src["repo"])
        for sub_idx, (subdir, style_kind, count) in enumerate(src["subdirs"]):
            d = repo_dir / subdir
            raw_svgs = sorted(d.glob("*.svg"))
            cleaned: list[tuple[Path, str]] = []
            for p in raw_svgs:
                svg = clean_svg_markup(p.read_text(encoding="utf-8", errors="ignore"))
                if svg is not None:
                    cleaned.append((p, svg))
            selected = _stratified_select(cleaned, count + 6, seed + idx * 100 + sub_idx * 17)
            for p, svg in selected:
                jobs.append(
                    {
                        "split": src["split"],
                        "repo": src["repo"],
                        "license": src["license"],
                        "commit": commit,
                        "rel_file": p.relative_to(repo_dir).as_posix(),
                        "style_kind": style_kind,
                        "svg": svg,
                        "target_group": (src["split"], src["repo"], subdir, count),
                    }
                )

    built = lib.run_parallel(_build_one_svg_row, jobs, max_workers=max_workers)
    # Trim each (split, repo, subdir) cleanly to its exact target count
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for job, row in zip(jobs, built):
        if row is None:
            continue
        key = job["target_group"]
        grouped.setdefault(key, []).append(row)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for (split, _repo, _subdir, count), rows in grouped.items():
        trimmed = rows[:count]
        if split == "train":
            train_rows.extend(trimmed)
        else:
            eval_rows.extend(trimmed)

    train_rows = lib.self_verify_rows(train_rows, max_workers=max_workers)
    eval_rows = lib.self_verify_rows(eval_rows, max_workers=max_workers)
    return train_rows, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 23 Part 1: image -> SVG corpus & eval split.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2301)
    args = parser.parse_args()
    train_rows, eval_rows = build_image_to_svg(max_workers=args.workers, seed=args.seed)
    lib.save_jsonl(lib.TRAIN_OUT_DIR / "part1_image_to_svg.jsonl", train_rows)
    lib.save_jsonl(lib.EVAL_OUT_DIR / "part1_image_to_svg.jsonl", eval_rows)
    t_pass = sum(1 for r in train_rows if r["verifier"]["self_check_passed"])
    e_pass = sum(1 for r in eval_rows if r["verifier"]["self_check_passed"])
    print(f"[part1 image-to-svg] train={len(train_rows)} (self_check={t_pass}/{len(train_rows)}), eval={len(eval_rows)} (self_check={e_pass}/{len(eval_rows)})")


if __name__ == "__main__":
    main()
