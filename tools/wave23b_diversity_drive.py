#!/usr/bin/env python3
"""Wave 23B Real-World Web/Vision/SVG/Unminify Diversity Drive.

Additive builder & strict auditor generating:
  - `runs/wave23b-web-vision-diverse/train.jsonl` (~180 rich rows)
  - `runs/web-vision-bench-v1/diverse-eval.jsonl` (~59 strictly repo-disjoint rows)
  - `runs/wave23b-web-vision-diverse/audit.json`

Does NOT overwrite `runs/wave23-web-vision/train.jsonl` or `runs/web-vision-bench-v1/benchmark.jsonl`,
and NEVER edits any existing tracked file.

Tracks:
  1. `image-to-svg-color` (~80 train + ~24 eval): Full-color, multi-layer, gradient-rich real OSS SVGs
  2. `image-to-html-rich` (~36 train + ~12 eval): Multi-component, dark/light, responsive viewports + `<script>`
  3. `html-messy-debug` (~24 train + ~8 eval): Compound CSS visual + JS event/state bugfixes
  4. `unminify-js-effectful` (~40 train + ~15 eval): Real OSS JS modules with fs/HTTP/fetch/WS/timers/events/LRU
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23b_verifiers as v23b  # noqa: E402
import wave23b_html_rich as part_b  # noqa: E402
import wave23b_unminify_fx as part_c  # noqa: E402


TRAIN_DIR = lib.REPO_ROOT / "runs" / "wave23b-web-vision-diverse"
TRAIN_OUT = TRAIN_DIR / "train.jsonl"
EVAL_OUT = lib.EVAL_OUT_DIR / "diverse-eval.jsonl"
AUDIT_OUT = TRAIN_DIR / "audit.json"

SYSTEM_SVG_COLOR = (
    "You are an expert vector graphics engineer. Given a 256x256 PNG rendering of a full-color "
    "vector illustration, flag, or logo on a white background, reconstruct clean, standalone "
    "`<svg>...</svg>` markup preserving every color, gradient, layer order, and proportion. "
    "Return only the `<svg>...</svg>` markup."
)


# ---------------------------------------------------------------------------
# Part A: Full-Color, Multi-Layer, Complex Real-OSS SVGs (`image-to-svg-color`)
# ---------------------------------------------------------------------------

def _clean_color_svg(raw: str) -> str | None:
    s = re.sub(r"<\?xml[^>]*\?>", "", raw, flags=re.I)
    s = re.sub(r"<!DOCTYPE[^>]*>", "", s, flags=re.I)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S).strip()
    m = re.search(r"<svg\b[^>]*>.*?</svg>", s, flags=re.S | re.I)
    if not m:
        return None
    svg = m.group(0).strip()
    lower = svg.lower()
    if any(bad in lower for bad in ("<script", "<foreignobject", "<image", "javascript:")):
        return None
    if len(svg.encode("utf-8")) > 12288 or len(svg) < 80:
        return None
    try:
        root = ET.fromstring(svg)
    except Exception:
        return None
    if not root.tag.lower().endswith("svg"):
        return None
    # Ensure viewBox exists when numeric width & height are given so Chrome scales cleanly
    has_vb = any(k.lower() == "viewbox" for k in root.attrib)
    if not has_vb:
        w_str = root.attrib.get("width", "")
        h_str = root.attrib.get("height", "")
        mw = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", w_str)
        mh = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", h_str)
        if not (mw and mh):
            return None
        svg = re.sub(r"<svg\b", f'<svg viewBox="0 0 {mw.group(1)} {mh.group(1)}"', svg, count=1, flags=re.I)
    svg = re.sub(r"\n{2,}", "\n", svg)
    return svg


def _svg_asset_dir(split: str) -> Path:
    if split == "train":
        p = TRAIN_DIR / "assets" / "svg_color"
    else:
        p = lib.EVAL_OUT_DIR / "assets_23b" / "svg_color"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _collect_svg_candidates(
    repo: str,
    glob_pat: str,
    *,
    exclude_stems: set[str] | None = None,
    prefer_gradients: bool = False,
    pool_limit: int = 120,
    seed: int = 42,
) -> tuple[str, list[tuple[Path, str, str]]]:
    repo_dir, commit = lib.ensure_oss_repo(repo)
    raw_files = sorted(repo_dir.glob(glob_pat))
    valid: list[tuple[bool, int, Path, str, str]] = []
    for f in raw_files:
        if exclude_stems and f.stem.lower() in exclude_stems:
            continue
        if f.stat().st_size > 16384:
            continue
        raw = f.read_text(encoding="utf-8", errors="ignore")
        svg = _clean_color_svg(raw)
        if not svg:
            continue
        has_grad = ("lineargradient" in svg.lower()) or ("radialgradient" in svg.lower())
        rel = f.relative_to(repo_dir).as_posix()
        valid.append((has_grad, len(svg), f, rel, svg))

    rng = random.Random(seed)
    if prefer_gradients:
        grads = [v for v in valid if v[0]]
        flats = [v for v in valid if not v[0]]
        rng.shuffle(grads)
        rng.shuffle(flats)
        ordered = grads[: pool_limit // 2 + 10] + flats[: pool_limit]
    else:
        ordered = list(valid)
        rng.shuffle(ordered)
    return commit, [(f, rel, svg) for _, _, f, rel, svg in ordered[:pool_limit]]


def _process_svg_candidate(job: dict[str, Any]) -> dict[str, Any] | None:
    split = job["split"]
    repo = job["repo"]
    svg = job["svg"]
    rel_file = job["rel_file"]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(rel_file).stem).lower()
    row_id = f"w23b_svgc_{split}_{repo.split('/')[1].replace('-', '_')}_{stem}"
    png_path = _svg_asset_dir(split) / f"{row_id}.png"
    try:
        lib.render_svg_to_png(svg, png_path, size=256, padding=16, bg="#ffffff")
        div = v23b.measure_png_color_diversity(png_path)
    except Exception:
        png_path.unlink(missing_ok=True)
        return None

    # Enforce genuinely multi-color non-blank graphics
    if not (0.03 <= div["fg_ratio"] <= 0.96):
        png_path.unlink(missing_ok=True)
        return None
    if div["chromatic_ratio"] < 0.12 or div["distinct_quantized_colors"] < 2:
        png_path.unlink(missing_ok=True)
        return None

    stats = v23b.extract_svg_palette_and_stats(svg)
    if stats["total_hex_colors"] < 2 and stats["gradient_count"] == 0:
        png_path.unlink(missing_ok=True)
        return None

    rel_png = lib.repo_rel(png_path)
    idx = job["idx"]
    user_text = v23b.pick_prompt(v23b.SVG_COLOR_PROMPTS, idx)
    thinking = v23b.build_svg_thinking(svg, stats)

    verifier = {
        "kind": "svg_color_render_match",
        "ref_png": rel_png,
        "render_size": 256,
        "padding": 16,
        "max_l1": 0.015,
        "min_ssim": 0.98,
        "min_iou": 0.95,
        "color_preserving": True,
    }
    return v23b.make_multimodal_row_with_thinking(
        row_id=row_id,
        split=split,
        family="image-to-svg",
        track="image-to-svg-color",
        task_type="image_to_svg_color",
        oss_repo=repo,
        oss_license=job["license"],
        oss_file=rel_file,
        oss_commit=job["commit"],
        image_paths=[rel_png],
        system_prompt=SYSTEM_SVG_COLOR,
        user_text=user_text,
        thinking_text=thinking,
        assistant_text=svg,
        verifier=verifier,
        prompt_template_idx=idx % len(v23b.SVG_COLOR_PROMPTS),
        extra_meta={
            "svg_bytes": len(svg.encode("utf-8")),
            "hex_colors": stats["total_hex_colors"],
            "gradient_count": stats["gradient_count"],
            "chromatic_ratio": div["chromatic_ratio"],
            "distinct_colors": div["distinct_quantized_colors"],
            "is_color_svg": True,
        },
    )


def build_color_svgs(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources = [
        # Train (~80)
        {"split": "train", "repo": "twitter/twemoji", "license": "MIT/CC-BY-4.0", "glob": "assets/svg/*.svg", "target": 30, "prefer_grad": False, "seed": 101},
        {"split": "train", "repo": "lipis/flag-icons", "license": "MIT", "glob": "flags/4x3/*.svg", "target": 25, "prefer_grad": False, "seed": 202},
        {"split": "train", "repo": "devicons/devicon", "license": "MIT", "glob": "icons/*/*-original.svg", "target": 25, "prefer_grad": True, "seed": 303},
        # Disjoint Eval (~24)
        {"split": "eval", "repo": "gilbarbara/logos", "license": "CC0-1.0", "glob": "logos/*.svg", "target": 14, "prefer_grad": True, "seed": 404},
        {"split": "eval", "repo": "hampusborgos/country-flags", "license": "Public-Domain", "glob": "svg/*.svg", "target": 10, "prefer_grad": False, "seed": 505},
    ]

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    train_flag_stems: set[str] = set()
    global_idx = 0

    for src in sources:
        exclude = train_flag_stems if src["repo"] == "hampusborgos/country-flags" else None
        commit, cands = _collect_svg_candidates(
            src["repo"],
            src["glob"],
            exclude_stems=exclude,
            prefer_gradients=src["prefer_grad"],
            pool_limit=src["target"] * 4,
            seed=src["seed"],
        )
        jobs = []
        for f, rel, svg in cands:
            jobs.append({
                "split": src["split"],
                "repo": src["repo"],
                "license": src["license"],
                "commit": commit,
                "rel_file": rel,
                "svg": svg,
                "idx": global_idx,
            })
            global_idx += 1

        results = lib.run_parallel(_process_svg_candidate, jobs, max_workers=max_workers)
        kept = [r for r in results if r is not None][: src["target"]]
        # Unlink unused candidate PNGs from this source
        kept_pngs = {lib.resolve_repo_path(r["image_paths"][0]).resolve() for r in kept}
        for r in results:
            if r is not None:
                p = lib.resolve_repo_path(r["image_paths"][0]).resolve()
                if p not in kept_pngs:
                    p.unlink(missing_ok=True)

        if src["repo"] == "lipis/flag-icons":
            train_flag_stems = {Path(r["oss_file"]).stem.lower() for r in kept}

        if src["split"] == "train":
            train_rows.extend(kept)
        else:
            eval_rows.extend(kept)
        print(f"[partA svg-color] {src['split']:5s} {src['repo']:28s} kept={len(kept)}/{src['target']}")

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Comprehensive Audit + Quality Metrics
# ---------------------------------------------------------------------------

def _audit_wave23b(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    w23_train_repos: set[str],
    w23_eval_repos: set[str],
) -> dict[str, Any]:
    def _check_split(split: str, rows: list[dict[str, Any]], other_repos: set[str]) -> dict[str, Any]:
        expected_prefix = "runs/wave23b-web-vision-diverse/assets/" if split == "train" else "runs/web-vision-bench-v1/assets_23b/"
        seen_ids: set[str] = set()
        dup_ids: list[str] = []
        missing_imgs: list[str] = []
        bad_imgs: list[str] = []
        bad_prefixes: list[str] = []
        failed_sc: list[dict[str, Any]] = []
        missing_thinking: list[str] = []

        track_counts: Counter[str] = Counter()
        track_pass: Counter[str] = Counter()
        prompt_templates_per_track: dict[str, set[int]] = {}
        repo_counts: Counter[str] = Counter()
        license_counts: Counter[str] = Counter()
        viewports: Counter[str] = Counter()
        themes: Counter[str] = Counter()

        checked_imgs: dict[str, dict[str, Any]] = {}
        for row in rows:
            rid = row["id"]
            if rid in seen_ids:
                dup_ids.append(rid)
            seen_ids.add(rid)
            tr = row["track"]
            track_counts[tr] += 1
            repo_counts[row["oss_repo"]] += 1
            license_counts[row["oss_license"]] += 1
            prompt_templates_per_track.setdefault(tr, set()).add(int(row.get("meta", {}).get("prompt_template_idx", -1)))
            if "viewport" in row.get("meta", {}):
                viewports[row["meta"]["viewport"]] += 1
            if "theme" in row.get("meta", {}):
                themes[row["meta"]["theme"]] += 1

            # Verify structured `thinking` + `text` assistant format
            acontent = row["messages"][-1]["content"]
            if not (
                isinstance(acontent, list)
                and len(acontent) == 2
                and acontent[0].get("type") == "thinking"
                and len(acontent[0].get("thinking", "").strip()) >= 20
                and acontent[1].get("type") == "text"
                and len(acontent[1].get("text", "").strip()) >= 20
            ):
                missing_thinking.append(rid)

            sc_ok = bool(row["verifier"].get("self_check_passed")) and float(row["verifier"].get("self_check_score", 0.0)) >= 0.99
            if sc_ok:
                track_pass[tr] += 1
            else:
                failed_sc.append({"id": rid, "track": tr, "details": row["verifier"].get("self_check_details")})

            for rel_p in row.get("image_paths", []):
                if not rel_p.startswith(expected_prefix):
                    bad_prefixes.append(f"{rid}:{rel_p}")
                if rel_p in checked_imgs:
                    continue
                abs_p = lib.resolve_repo_path(rel_p)
                if not abs_p.is_file():
                    missing_imgs.append(rel_p)
                    continue
                try:
                    with Image.open(abs_p) as im:
                        im.verify()
                    with Image.open(abs_p) as im2:
                        checked_imgs[rel_p] = {"w": im2.size[0], "h": im2.size[1], "bytes": abs_p.stat().st_size}
                except Exception as exc:
                    bad_imgs.append(f"{rel_p}:{exc}")

        svg_rows = [r for r in rows if r["track"] == "image-to-svg-color"]
        color_svg_cnt = sum(1 for r in svg_rows if r.get("meta", {}).get("is_color_svg"))
        grad_svg_cnt = sum(1 for r in svg_rows if r.get("meta", {}).get("gradient_count", 0) > 0)

        html_rows = [r for r in rows if r["track"] in ("image-to-html-rich", "html-messy-debug")]
        script_html_cnt = sum(1 for r in html_rows if r.get("meta", {}).get("has_script"))

        js_rows = [r for r in rows if r["track"] == "unminify-js-effectful"]
        fx_js_cnt = sum(1 for r in js_rows if r.get("meta", {}).get("has_side_effects"))

        repos_set = set(repo_counts.keys())
        overlap = sorted(repos_set & other_repos)
        ok = (
            len(dup_ids) == 0
            and len(overlap) == 0
            and len(missing_imgs) == 0
            and len(bad_imgs) == 0
            and len(bad_prefixes) == 0
            and len(failed_sc) == 0
            and len(missing_thinking) == 0
        )
        return {
            "split": split,
            "audit_passed": ok,
            "total_rows": len(rows),
            "multimodal_rows": sum(1 for r in rows if r.get("image_paths")),
            "text_only_rows": sum(1 for r in rows if not r.get("image_paths")),
            "self_check_passed_rows": sum(track_pass.values()),
            "self_check_pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 6),
            "thinking_coverage": round((len(rows) - len(missing_thinking)) / max(len(rows), 1), 6),
            "prompt_templates_used_per_track": {k: len(v) for k, v in sorted(prompt_templates_per_track.items())},
            "unique_oss_repos": len(repos_set),
            "oss_repos": sorted(repos_set),
            "repo_overlap_with_other_split": overlap,
            "per_track": {
                t: {
                    "count": track_counts[t],
                    "self_check_passed": track_pass[t],
                    "pass_rate": round(track_pass[t] / max(track_counts[t], 1), 6),
                }
                for t in sorted(track_counts.keys())
            },
            "diversity_metrics": {
                "color_svg_count": color_svg_cnt,
                "color_svg_total": len(svg_rows),
                "color_svg_pct": round(100.0 * color_svg_cnt / max(len(svg_rows), 1), 2),
                "gradient_svg_count": grad_svg_cnt,
                "script_html_count": script_html_cnt,
                "script_html_total": len(html_rows),
                "script_html_pct": round(100.0 * script_html_cnt / max(len(html_rows), 1), 2),
                "effectful_js_count": fx_js_cnt,
                "effectful_js_total": len(js_rows),
                "effectful_js_pct": round(100.0 * fx_js_cnt / max(len(js_rows), 1), 2),
                "viewports": dict(sorted(viewports.items())),
                "themes": dict(sorted(themes.items())),
            },
            "per_repo": dict(sorted(repo_counts.items())),
            "per_license": dict(sorted(license_counts.items())),
            "assets_count": len(checked_imgs),
            "assets_mb": round(sum(v["bytes"] for v in checked_imgs.values()) / (1024 * 1024), 3),
            "errors": {
                "duplicate_ids": dup_ids,
                "missing_images": missing_imgs,
                "bad_images": bad_imgs,
                "bad_prefixes": bad_prefixes,
                "missing_thinking": missing_thinking,
                "failed_self_checks": failed_sc,
            },
        }

    tr_repos = {r["oss_repo"] for r in train_rows}
    ev_repos = {r["oss_repo"] for r in eval_rows}
    # Check cross-wave disjointness as well (23B train vs 23 eval, and 23B eval vs 23 train)
    cross_wave_train_vs_w23eval = sorted(tr_repos & w23_eval_repos)
    cross_wave_eval_vs_w23train = sorted(ev_repos & w23_train_repos)

    tr_audit = _check_split("train", train_rows, ev_repos)
    ev_audit = _check_split("eval", eval_rows, tr_repos)

    neg_train = v23b.run_negative_verifier_checks(train_rows)
    neg_eval = v23b.run_negative_verifier_checks(eval_rows)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train": tr_audit,
        "eval": ev_audit,
        "cross_wave_disjointness": {
            "23b_train_vs_23_eval_overlap": cross_wave_train_vs_w23eval,
            "23b_eval_vs_23_train_overlap": cross_wave_eval_vs_w23train,
            "clean": len(cross_wave_train_vs_w23eval) == 0 and len(cross_wave_eval_vs_w23train) == 0,
        },
        "negative_checks": {
            "train": neg_train,
            "eval": neg_eval,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 23B Diversity Drive.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    print("[Wave 23B] Building Part A: image-to-svg-color...")
    svg_tr, svg_ev = build_color_svgs(max_workers=args.workers)

    print("[Wave 23B] Building Part B: image-to-html-rich & html-messy-debug...")
    html_tr, html_ev = part_b.build_html_rich_and_debug(max_workers=args.workers)

    print("[Wave 23B] Building Part C: unminify-js-effectful...")
    js_tr, js_ev = part_c.build_unminify_effectful(max_workers=args.workers)

    train_rows = svg_tr + html_tr + js_tr
    eval_rows = svg_ev + html_ev + js_ev

    print(f"[Wave 23B] Running 100% deterministic self-verification on {len(train_rows)} train + {len(eval_rows)} eval rows...")
    train_rows = v23b.self_verify_rows_23b(train_rows, max_workers=args.workers)
    eval_rows = v23b.self_verify_rows_23b(eval_rows, max_workers=args.workers)

    lib.save_jsonl(TRAIN_OUT, train_rows)
    lib.save_jsonl(EVAL_OUT, eval_rows)

    w23_train_audit = json.loads((lib.TRAIN_OUT_DIR / "audit.json").read_text(encoding="utf-8")) if (lib.TRAIN_OUT_DIR / "audit.json").is_file() else {}
    w23_eval_audit = json.loads((lib.EVAL_OUT_DIR / "audit.json").read_text(encoding="utf-8")) if (lib.EVAL_OUT_DIR / "audit.json").is_file() else {}
    w23_tr_repos = set(w23_train_audit.get("oss_repos", []))
    w23_ev_repos = set(w23_eval_audit.get("oss_repos", []))

    audit = _audit_wave23b(
        train_rows=train_rows,
        eval_rows=eval_rows,
        w23_train_repos=w23_tr_repos,
        w23_eval_repos=w23_ev_repos,
    )

    if not args.skip_dry_run:
        print("[Wave 23B] Running TmlV0Renderer tokenization & ImageChunk dry-run check...")
        dry_run = v23b.run_tml_v0_dry_run_check(TRAIN_OUT, EVAL_OUT, max_ctx=65536)
        audit["tml_v0_dry_run"] = dry_run
    else:
        audit["tml_v0_dry_run"] = {"skipped": True}

    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    tr_a = audit["train"]
    ev_a = audit["eval"]
    neg_ok = audit["negative_checks"]["train"]["all_negative_checks_rejected"] and audit["negative_checks"]["eval"]["all_negative_checks_rejected"]
    dry_ok = audit["tml_v0_dry_run"].get("passed", False) if not args.skip_dry_run else True

    print("\n================ WAVE 23B AUDIT SUMMARY ================")
    print(f"TRAIN ({TRAIN_OUT.relative_to(lib.REPO_ROOT)}): rows={tr_a['total_rows']} pass={tr_a['self_check_passed_rows']}/{tr_a['total_rows']} "
          f"thinking={tr_a['thinking_coverage']*100:.1f}% repos={tr_a['unique_oss_repos']} overlap={len(tr_a['repo_overlap_with_other_split'])} OK={tr_a['audit_passed']}")
    for t, info in tr_a["per_track"].items():
        print(f"  [train] {t:26s} {info['count']:4d} (pass={info['self_check_passed']}/{info['count']})")
    print(f"EVAL  ({EVAL_OUT.relative_to(lib.REPO_ROOT)}): rows={ev_a['total_rows']} pass={ev_a['self_check_passed_rows']}/{ev_a['total_rows']} "
          f"thinking={ev_a['thinking_coverage']*100:.1f}% repos={ev_a['unique_oss_repos']} overlap={len(ev_a['repo_overlap_with_other_split'])} OK={ev_a['audit_passed']}")
    for t, info in ev_a["per_track"].items():
        print(f"  [eval ] {t:26s} {info['count']:4d} (pass={info['self_check_passed']}/{info['count']})")
    print(f"Cross-wave clean: {audit['cross_wave_disjointness']['clean']} | Negative checks rejected: {neg_ok} | TmlV0Renderer dry-run: {dry_ok}")

    if not (tr_a["audit_passed"] and ev_a["audit_passed"] and audit["cross_wave_disjointness"]["clean"] and neg_ok and dry_ok):
        print("[ERROR] Wave 23B audit failed! Inspect runs/wave23b-web-vision-diverse/audit.json", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
