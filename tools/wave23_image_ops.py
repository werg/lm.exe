"""Wave 23 Part 4: Verifiable Image Manipulation Computations from Image Input.

Strictly preserves the repo-disjoint Train vs Eval (`WebVisionBench v1`) split across all 4 tracks:
  4a. image-color-grade-recovery (28 train, 10 eval): (source_img, target_img) -> exact parametric color transform JSON
  4b. image-visual-diff          (24 train,  8 eval): (before_ui, after_ui) -> changed bbox [x,y,w,h] + diff metrics JSON
  4c. image-design-tokens        (24 train,  8 eval): ui_png -> dominant palette, bg/fg hex, WCAG contrast, whitespace JSON
  4d. image-chart-to-json        (24 train,  8 eval): real OSS repo metrics rendered as bar/line charts -> exact JSON series
"""

from __future__ import annotations

import argparse
from html import escape as html_escape
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23_image_to_html as h2i  # noqa: E402


# ---------------------------------------------------------------------------
# Track 4A: image-color-grade-recovery
# ---------------------------------------------------------------------------

SYSTEM_COLOR_GRADE = (
    "You are a computational imaging and color-grading specialist. Given two images "
    "(Image 1: original source image, Image 2: color-graded target image), recover the exact "
    "parametric color transform JSON that maps Image 1 to Image 2. "
    "Supported ops: brightness_contrast, saturation, hue_rotate, sepia, invert, affine_rgb. "
    "Return only valid JSON."
)

COLOR_GRADE_PRESETS: list[tuple[str, dict[str, Any]]] = [
    ("bright_contrast_up", {"op": "brightness_contrast", "brightness": 0.08, "contrast": 1.25}),
    ("bright_contrast_down", {"op": "brightness_contrast", "brightness": -0.14, "contrast": 0.82}),
    ("desaturate_soft", {"op": "saturation", "factor": 0.25}),
    ("saturate_vivid", {"op": "saturation", "factor": 1.85}),
    ("hue_plus90", {"op": "hue_rotate", "degrees": 90.0}),
    ("hue_minus75", {"op": "hue_rotate", "degrees": -75.0}),
    ("hue_180", {"op": "hue_rotate", "degrees": 180.0}),
    ("sepia_full", {"op": "sepia", "amount": 0.9}),
    ("sepia_warm", {"op": "sepia", "amount": 0.55}),
    ("invert_full", {"op": "invert", "amount": 1.0}),
    ("invert_partial", {"op": "invert", "amount": 0.75}),
    (
        "affine_warm_tint",
        {
            "op": "affine_rgb",
            "matrix": [[1.05, 0.04, 0.0], [0.0, 0.96, 0.0], [0.0, 0.0, 0.82]],
            "bias": [0.03, 0.0, -0.02],
        },
    ),
    (
        "affine_cool_cyan",
        {
            "op": "affine_rgb",
            "matrix": [[0.84, 0.0, 0.0], [0.0, 0.98, 0.04], [0.0, 0.05, 1.04]],
            "bias": [-0.02, 0.01, 0.04],
        },
    ),
    (
        "affine_night_blue",
        {
            "op": "affine_rgb",
            "matrix": [[0.72, 0.0, 0.0], [0.0, 0.78, 0.0], [0.0, 0.04, 0.92]],
            "bias": [0.0, 0.02, 0.06],
        },
    ),
]


def _build_color_grade_rows(
    split: str,
    html_rows: list[dict[str, Any]],
    svg_rows: list[dict[str, Any]],
    target_n: int,
) -> list[dict[str, Any]]:
    # Prefer rich colorful HTML UI screenshots plus a few SVG renders (all strictly from `split` repos!)
    pool: list[tuple[str, str, str, str, str]] = []
    for r in html_rows:
        if r["image_paths"]:
            pool.append((r["image_paths"][0], r["oss_repo"], r["oss_license"], r["oss_file"], r["oss_commit"]))
    for r in svg_rows[:6]:
        if r["image_paths"]:
            pool.append((r["image_paths"][0], r["oss_repo"], r["oss_license"], r["oss_file"], r["oss_commit"]))

    out: list[dict[str, Any]] = []
    preset_idx = 0
    for idx, (src_rel, repo, lic, oss_file, commit) in enumerate(pool):
        if len(out) >= target_n:
            break
        src_arr = lib.load_rgb_float(src_rel)
        # Try presets starting at preset_idx until we get a clearly visible color shift (L1 >= 0.025)
        chosen = None
        for offset in range(len(COLOR_GRADE_PRESETS)):
            p_name, spec = COLOR_GRADE_PRESETS[(preset_idx + offset) % len(COLOR_GRADE_PRESETS)]
            tgt_arr = lib.apply_color_transform(src_arr, spec)
            l1 = lib.compute_l1(src_arr, tgt_arr)
            if l1 >= 0.025:
                chosen = (p_name, spec, tgt_arr, l1)
                preset_idx = (preset_idx + offset + 1) % len(COLOR_GRADE_PRESETS)
                break
        if chosen is None:
            continue
        p_name, spec, tgt_arr, l1 = chosen
        stem = Path(src_rel).stem
        out_png = lib.assets_dir_for(split, "image_ops") / f"grade_{stem}_{p_name}.png"
        im = Image.fromarray((np.clip(tgt_arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
        im.save(out_png, format="PNG", optimize=True)
        tgt_rel = lib.repo_rel(out_png)

        user_text = (
            "Image 1 is the original rendered UI/graphic. Image 2 was produced by applying a deterministic "
            f"`{spec['op']}` RGB color transform to Image 1.\n"
            "Recover the exact JSON transform specification mapping Image 1 to Image 2.\n"
            "Supported JSON formats:\n"
            '- `{"op": "brightness_contrast", "brightness": float, "contrast": float}`\n'
            '- `{"op": "saturation", "factor": float}`\n'
            '- `{"op": "hue_rotate", "degrees": float}`\n'
            '- `{"op": "sepia", "amount": float}`\n'
            '- `{"op": "invert", "amount": float}`\n'
            '- `{"op": "affine_rgb", "matrix": [[3x3 floats]], "bias": [3 floats]}`'
        )
        verifier = {
            "kind": "image_color_transform",
            "source_png": src_rel,
            "target_png": tgt_rel,
            "source_vs_target_l1": round(l1, 5),
            "max_l1": 0.025,
            "min_ssim": 0.96,
        }
        out.append(
            lib.make_multimodal_row(
                row_id=f"w23_cgrade_{split}_{idx:02d}_{p_name}",
                split=split,
                family="image-ops",
                track="image-color-grade-recovery",
                task_type=f"color_grade_{spec['op']}",
                oss_repo=repo,
                oss_license=lic,
                oss_file=oss_file,
                oss_commit=commit,
                image_paths=[src_rel, tgt_rel],
                system_prompt=SYSTEM_COLOR_GRADE,
                user_text=user_text,
                assistant_output=json.dumps(spec, indent=2),
                verifier=verifier,
                extra_meta={"preset": p_name},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Track 4B: image-visual-diff (localized + structural UI diffs from real OSS HTML)
# ---------------------------------------------------------------------------

SYSTEM_VISUAL_DIFF = (
    "You are a visual regression analysis system. Given two 512x384 UI screenshots "
    "(Image 1: before edit, Image 2: after edit), compute the exact bounding box `[x, y, width, height]` "
    "in pixels of the changed region, the `changed_pixel_ratio`, the `mean_abs_diff` in [0, 1], "
    "the primary `region` (`top`, `middle`, `bottom`, `left`, `right`, or `full_canvas`), and a concise `summary`. "
    "Return only valid JSON."
)

LOCALIZED_EDITS: list[tuple[str, str, str]] = [
    (
        "heading_accent_color",
        "Heading color and bottom accent rule changed.",
        "h1, h2, h3, h4, header { color: #dc2626 !important; border-bottom: 3px solid #dc2626 !important; }",
    ),
    (
        "button_highlight",
        "Primary action/link styling changed to high-contrast indigo pill.",
        "a, button, .button, input[type=submit] { background: #4338ca !important; color: #ffffff !important; border-radius: 999px !important; padding: 4px 10px !important; }",
    ),
    (
        "first_child_banner",
        "Top component block received a soft amber callout highlight and left accent bar.",
        "body > * > :first-child { background: #fef3c7 !important; border-left: 6px solid #d97706 !important; padding: 10px !important; }",
    ),
    (
        "last_child_callout",
        "Lower section block received a slate card background and emerald border.",
        "body > * > :last-child { background: #ecfdf5 !important; border: 2px solid #059669 !important; padding: 10px !important; }",
    ),
    (
        "table_or_list_stripe",
        "List/table items gained distinct alternating row background highlights.",
        "li:nth-child(odd), tr:nth-child(odd) { background: #dbeafe !important; }",
    ),
]


def _classify_region(bbox: list[int], width: int, height: int) -> str:
    x, y, w, h = bbox
    area_frac = (w * h) / max(float(width * height), 1.0)
    if area_frac >= 0.60:
        return "full_canvas"
    cy = (y + h / 2.0) / height
    cx = (x + w / 2.0) / width
    if cy < 0.36:
        return "top"
    if cy > 0.64:
        return "bottom"
    if cx < 0.36:
        return "left"
    if cx > 0.64:
        return "right"
    return "middle"


def _compute_visual_diff_stats(before_png: Path, after_png: Path, thr: float = 0.03) -> dict[str, Any] | None:
    a = lib.load_rgb_float(before_png)
    b = lib.load_rgb_float(after_png)
    diff = np.abs(b - a)
    mask = np.max(diff, axis=2) > thr
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    h, w = a.shape[:2]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bbox = [x1, y1, int(x2 - x1 + 1), int(y2 - y1 + 1)]
    ratio = float(mask.mean())
    mad = float(diff.mean())
    if ratio < 0.004 or ratio > 0.90:
        return None
    return {
        "changed_bbox": bbox,
        "changed_pixel_ratio": round(ratio, 4),
        "mean_abs_diff": round(mad, 4),
        "region": _classify_region(bbox, w, h),
    }


def _build_one_visual_diff(job: tuple[dict[str, Any], int]) -> dict[str, Any] | None:
    comp, idx = job
    split = comp["split"]
    before_png = lib.assets_dir_for(split, "html") / f"{comp['comp_id']}.png"
    if not before_png.is_file():
        try:
            lib.render_html_to_png(comp["full_html"], before_png, width=512, height=384)
        except Exception:
            return None

    edit_name, edit_summary, edit_css = LOCALIZED_EDITS[idx % len(LOCALIZED_EDITS)]
    tag = f"\n/* VISUAL EDIT */\n{edit_css}\n"
    sidx = comp["full_html"].lower().rfind("</style>")
    after_html = comp["full_html"][:sidx] + tag + comp["full_html"][sidx:] if sidx != -1 else comp["full_html"]
    after_png = lib.assets_dir_for(split, "image_ops") / f"diff_{comp['comp_id']}_{edit_name}.png"
    try:
        lib.render_html_to_png(after_html, after_png, width=512, height=384)
    except Exception:
        return None
    stats = _compute_visual_diff_stats(before_png, after_png)
    if stats is None:
        after_png.unlink(missing_ok=True)
        return None

    expected = {**stats, "summary": edit_summary}
    rel_before = lib.repo_rel(before_png)
    rel_after = lib.repo_rel(after_png)
    user_text = (
        "Compare Image 1 (before) and Image 2 (after), both 512x384 PNGs. "
        "Return a JSON object with exact keys: `changed_bbox` (`[x, y, width, height]` in pixels), "
        "`changed_pixel_ratio` (fraction of pixels with max channel diff > 0.03), "
        "`mean_abs_diff` (mean absolute RGB diff in [0, 1]), `region`, and `summary`."
    )
    verifier = {
        "kind": "image_visual_diff",
        "before_png": rel_before,
        "after_png": rel_after,
        "min_iou": 0.72,
        "expected": expected,
    }
    return lib.make_multimodal_row(
        row_id=f"w23_vdiff_{split}_{comp['comp_id']}_{edit_name}",
        split=split,
        family="image-ops",
        track="image-visual-diff",
        task_type=f"visual_diff_{edit_name}",
        oss_repo=comp["repo"],
        oss_license=comp["license"],
        oss_file=comp["oss_file"],
        oss_commit=comp["commit"],
        image_paths=[rel_before, rel_after],
        system_prompt=SYSTEM_VISUAL_DIFF,
        user_text=user_text,
        assistant_output=json.dumps(expected, indent=2),
        verifier=verifier,
        extra_meta={"edit_kind": edit_name},
    )


# ---------------------------------------------------------------------------
# Track 4C: image-design-tokens
# ---------------------------------------------------------------------------

SYSTEM_DESIGN_TOKENS = (
    "You are a visual design-system token extractor. Given a 512x384 UI screenshot, "
    "extract its exact pixel-grounded design tokens: image `width` and `height`, "
    "`background_hex`, primary `foreground_hex`, WCAG 2.1 `contrast_ratio`, `whitespace_ratio`, "
    "and top quantized dominant `palette` entries (`[{hex, ratio}, ...]`). Return only valid JSON."
)


def _rel_luminance(rgb: tuple[int, int, int]) -> float:
    vals = []
    for c in rgb:
        s = c / 255.0
        vals.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]


def _wcag_contrast(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1 = _rel_luminance(c1)
    l2 = _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def extract_design_tokens_from_png(png_path: Path) -> dict[str, Any]:
    with Image.open(png_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3)
    # Quantize to 8-step buckets for crisp palette clustering, then take exact mean RGB per cluster
    q = (flat // 16) * 16
    keys = (q[:, 0].astype(np.int32) << 16) | (q[:, 1].astype(np.int32) << 8) | q[:, 2].astype(np.int32)
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    total = float(len(flat))

    clusters: list[tuple[tuple[int, int, int], float]] = []
    for k, cnt in zip(uniq[order], counts[order]):
        mask = keys == k
        # Exact modal/mean RGB in this bucket
        mean_rgb = tuple(int(round(v)) for v in flat[mask].mean(axis=0))
        ratio = float(cnt) / total
        # Merge near-duplicate buckets within RGB Euclidean distance <= 28
        if any(math.sqrt(sum((a - b) ** 2 for a, b in zip(mean_rgb, prev_rgb))) <= 28.0 for prev_rgb, _ in clusters):
            continue
        clusters.append((mean_rgb, ratio))
        if len(clusters) >= 8:
            break

    bg_rgb = clusters[0][0]
    # Primary foreground: highest-frequency distinct cluster with WCAG contrast >= 2.2 against bg (fallback: max contrast)
    fg_candidates = [c for c, _ in clusters[1:] if _wcag_contrast(bg_rgb, c) >= 2.2]
    if fg_candidates:
        fg_rgb = fg_candidates[0]
    elif len(clusters) > 1:
        fg_rgb = max((c for c, _ in clusters[1:]), key=lambda c: _wcag_contrast(bg_rgb, c))
    else:
        fg_rgb = (17, 24, 39) if sum(bg_rgb) > 380 else (249, 250, 251)

    bg_arr = np.array(bg_rgb, dtype=np.float32) / 255.0
    rgb_f = flat.astype(np.float32) / 255.0
    ws_ratio = float((np.mean(np.abs(rgb_f - bg_arr[None, :]), axis=1) <= 0.04).mean())
    contrast = _wcag_contrast(bg_rgb, fg_rgb)
    palette = [{"hex": _rgb_to_hex(c), "ratio": round(r, 4)} for c, r in clusters[:5]]
    return {
        "width": int(w),
        "height": int(h),
        "background_hex": _rgb_to_hex(bg_rgb),
        "foreground_hex": _rgb_to_hex(fg_rgb),
        "contrast_ratio": round(contrast, 2),
        "whitespace_ratio": round(ws_ratio, 4),
        "palette": palette,
    }


def _build_design_token_rows(split: str, comps: list[dict[str, Any]], target_n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comp in comps:
        png = lib.assets_dir_for(split, "html") / f"{comp['comp_id']}.png"
        if not png.is_file():
            try:
                lib.render_html_to_png(comp["full_html"], png, width=512, height=384)
            except Exception:
                continue
        tokens = extract_design_tokens_from_png(png)
        if len(tokens["palette"]) < 2 or tokens["contrast_ratio"] < 1.5:
            continue
        rel_png = lib.repo_rel(png)
        user_text = (
            "Analyze this 512x384 UI screenshot and extract its visual design tokens as JSON with keys: "
            "`width`, `height`, `background_hex`, `foreground_hex`, `contrast_ratio` (WCAG 2.1), "
            "`whitespace_ratio`, and `palette` (top distinct dominant colors `[{\"hex\": \"#rrggbb\", \"ratio\": float}, ...]`)."
        )
        verifier = {
            "kind": "image_design_tokens",
            "image_png": rel_png,
            "expected": tokens,
        }
        rows.append(
            lib.make_multimodal_row(
                row_id=f"w23_tokens_{split}_{comp['comp_id']}",
                split=split,
                family="image-ops",
                track="image-design-tokens",
                task_type="design_token_extraction",
                oss_repo=comp["repo"],
                oss_license=comp["license"],
                oss_file=comp["oss_file"],
                oss_commit=comp["commit"],
                image_paths=[rel_png],
                system_prompt=SYSTEM_DESIGN_TOKENS,
                user_text=user_text,
                assistant_output=json.dumps(tokens, indent=2),
                verifier=verifier,
            )
        )
    return h2i._balanced_take(rows, target_n)


# ---------------------------------------------------------------------------
# Track 4D: image-chart-to-json (REAL OSS repository metrics rendered as charts!)
# ---------------------------------------------------------------------------

SYSTEM_CHART2JSON = (
    "You are a visual data extraction specialist. Given a rendered 512x384 bar or line chart PNG, "
    "read the chart accurately and recover the exact structured JSON dataset with keys: "
    "`title`, `chart_type` (`bar` or `line`), `x_label`, `y_label`, and `data` "
    "(`[{label: string, value: number}, ...]`). Return only valid JSON."
)


def _render_chart_html(spec: dict[str, Any]) -> str:
    """Render a crisp, high-legibility 512x384 SVG bar or line chart for real OSS metrics."""
    chart_type = spec["chart_type"]
    title = html_escape(spec["title"])
    x_label = html_escape(spec["x_label"])
    y_label = html_escape(spec["y_label"])
    pts = spec["data"]
    accent = spec.get("accent", "#2563eb")

    w, h = 512, 384
    ml, mr, mt, mb = 68, 28, 56, 76
    pw, ph = w - ml - mr, h - mt - mb
    max_val = max(float(p["value"]) for p in pts)
    # Clean ceiling tick
    step_raw = max(max_val / 4.0, 1.0)
    mag = 10 ** math.floor(math.log10(step_raw))
    step = math.ceil(step_raw / mag) * mag
    y_max = step * 4.0
    if y_max < max_val:
        y_max += step

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="30" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="{w/2:.1f}" y="{h-14}" text-anchor="middle" font-size="12" fill="#475569">{x_label}</text>',
        f'<text x="18" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 18 {mt + ph/2:.1f})">{y_label}</text>',
    ]
    # Gridlines & Y ticks
    n_ticks = 4
    for i in range(n_ticks + 1):
        val = (y_max * i) / n_ticks
        yy = mt + ph - (ph * i) / n_ticks
        svg_parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"
        svg_parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{lbl}</text>')
    # Axes
    svg_parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.5"/>')
    svg_parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#334155" stroke-width="1.5"/>')

    n = len(pts)
    slot = pw / max(n, 1)
    if chart_type == "bar":
        bw = slot * 0.56
        for i, p in enumerate(pts):
            val = float(p["value"])
            bh = (val / y_max) * ph
            bx = ml + i * slot + (slot - bw) / 2.0
            by = mt + ph - bh
            svg_parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{accent}"/>')
            v_str = f"{int(val)}" if float(val).is_integer() else f"{val:.1f}"
            svg_parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{v_str}</text>')
            svg_parts.append(f'<text x="{bx+bw/2:.1f}" y="{mt+ph+18:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html_escape(str(p["label"]))}</text>')
    else:
        coords = []
        for i, p in enumerate(pts):
            val = float(p["value"])
            cx = ml + (i + 0.5) * slot
            cy = mt + ph - (val / y_max) * ph
            coords.append((cx, cy, p["label"], val))
        poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _, _ in coords)
        svg_parts.append(f'<polyline fill="none" stroke="{accent}" stroke-width="2.8" points="{poly}"/>')
        for cx, cy, lbl, val in coords:
            svg_parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{accent}" stroke="#ffffff" stroke-width="1.5"/>')
            v_str = f"{int(val)}" if float(val).is_integer() else f"{val:.1f}"
            svg_parts.append(f'<text x="{cx:.1f}" y="{cy-9:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{v_str}</text>')
            svg_parts.append(f'<text x="{cx:.1f}" y="{mt+ph+18:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{html_escape(str(lbl))}</text>')

    svg_parts.append("</svg>")
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#fff;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;}</style>"
        "</head><body>"
        + "\n".join(svg_parts)
        + "</body></html>"
    )


def _harvest_real_oss_chart_datasets(split: str) -> list[dict[str, Any]]:
    """Compute genuine numeric datasets directly from our strictly split real OSS repositories."""
    datasets: list[dict[str, Any]] = []
    accents = ["#2563eb", "#059669", "#7c3aed", "#dc2626", "#d97706", "#0891b2"]

    if split == "train":
        svg_repos = [
            ("lucide-icons/lucide", "ISC", "icons"),
            ("feathericons/feather", "MIT", "icons"),
            ("tabler/tabler-icons", "MIT", "icons/outline"),
            ("tabler/tabler-icons", "MIT", "icons/filled"),
        ]
        css_repos = [
            ("jgthms/bulma", "MIT", ["css/bulma.css", "css/versions/bulma-no-dark-mode.css", "css/versions/bulma-no-helpers.css", "css/versions/bulma-prefixed.css", "css/bulma.min.css"]),
            ("pure-css/pure", "BSD-3-Clause", ["src/base/css/base.css", "src/buttons/css/buttons.css", "src/forms/css/forms.css", "src/menus/css/menus-core.css", "src/tables/css/tables.css"]),
            ("oxalorg/sakura", "MIT", ["css/sakura.css", "css/sakura-dark.css", "css/sakura-earthly.css", "css/sakura-ink.css", "css/sakura-vader.css"]),
        ]
        js_groups = [
            ("lukeed/clsx", "MIT", [("clsx", "lukeed/clsx", "src/index.js"), ("dset", "lukeed/dset", "src/index.js"), ("dequal", "lukeed/dequal", "src/index.js"), ("mri", "lukeed/mri", "src/index.js"), ("flru", "lukeed/flru", "src/index.js"), ("qss", "lukeed/qss", "src/index.js")]),
            ("sindresorhus/parse-ms", "MIT", [("parse-ms", "sindresorhus/parse-ms", "index.js"), ("split-1st", "sindresorhus/split-on-first", "index.js"), ("indent", "sindresorhus/indent-string", "index.js"), ("fnv1a", "sindresorhus/fnv1a", "index.js"), ("to-ms", "sindresorhus/to-milliseconds", "index.js")]),
            ("jonschlinkert/kind-of", "MIT", [("is-num", "jonschlinkert/is-number", "index.js"), ("is-plain", "jonschlinkert/is-plain-object", "is-plain-object.js"), ("repeat", "jonschlinkert/repeat-string", "index.js"), ("kind-of", "jonschlinkert/kind-of", "index.js"), ("norm-p", "jonschlinkert/normalize-path", "index.js")]),
        ]
    else:
        svg_repos = [
            ("tailwindlabs/heroicons", "MIT", "src/24/outline"),
            ("tailwindlabs/heroicons", "MIT", "src/24/solid"),
        ]
        css_repos = [
            ("kognise/water.css", "MIT", ["dist/light.css", "dist/dark.css", "dist/light.min.css", "dist/dark.min.css", "docs/style.css"]),
            ("jenil/chota", "MIT", ["src/_base.css", "src/_card.css", "src/_form.css", "src/_grid.css", "src/_nav.css", "src/_tab.css"]),
            ("kevquirk/simple.css", "MIT", ["simple.css", "simple.min.css", "simple-v1.css", "simple-v1.min.css"]),
        ]
        js_groups = [
            ("lukeed/klona", "MIT", [("klona", "lukeed/klona", "src/index.js"), ("k-lite", "lukeed/klona", "src/lite.js"), ("k-json", "lukeed/klona", "src/json.js"), ("k-full", "lukeed/klona", "src/full.js"), ("regex", "lukeed/regexparam", "src/index.js")]),
            ("sindresorhus/camelcase", "MIT", [("camel", "sindresorhus/camelcase", "index.js"), ("decamel", "sindresorhus/decamelize", "index.js"), ("esc-goat", "sindresorhus/escape-goat", "index.js"), ("mimic", "sindresorhus/mimic-function", "index.js"), ("chg-ext", "sindresorhus/change-file-extension", "index.js")]),
        ]

    # 1. Real SVG icon byte sizes & primitive counts across alphabetical letter buckets / sampled icons
    for ridx, (repo, lic, subdir) in enumerate(svg_repos):
        rdir, commit = lib.ensure_oss_repo(repo)
        svgs = sorted((rdir / subdir).glob("*.svg"))
        if len(svgs) < 12:
            continue
        # Chart A: Byte sizes of 6 real icons spaced evenly
        stride = max(1, len(svgs) // 18)
        for batch_i in range(3 if split == "train" else 2):
            slice_svgs = svgs[batch_i * 6 * stride : (batch_i + 1) * 6 * stride : stride][:6]
            if len(slice_svgs) < 5:
                continue
            pts_bytes = [{"label": p.stem[:10], "value": int(p.stat().st_size)} for p in slice_svgs]
            datasets.append(
                {
                    "id_slug": f"svg_bytes_{repo.split('/')[-1]}_{subdir.replace('/','_')}_{batch_i}",
                    "repo": repo,
                    "license": lic,
                    "commit": commit,
                    "oss_file": subdir,
                    "chart_type": "bar" if (batch_i + ridx) % 2 == 0 else "line",
                    "title": f"{repo.split('/')[-1]} ({subdir.split('/')[-1]}): SVG File Size (bytes)",
                    "x_label": "Icon",
                    "y_label": "Bytes",
                    "data": pts_bytes,
                    "accent": accents[(ridx + batch_i) % len(accents)],
                }
            )
            # Chart B: SVG path/primitive counts per icon
            pts_el = []
            for p in slice_svgs:
                try:
                    raw = re.sub(r"<!--.*?-->", "", p.read_text(errors="ignore"), flags=re.S).strip()
                    root = ET.fromstring(raw)
                    cnt = sum(1 for el in root.iter() if not el.tag.lower().endswith("svg"))
                    pts_el.append({"label": p.stem[:10], "value": int(cnt)})
                except Exception:
                    pass
            if len(pts_el) >= 5 and max(x["value"] for x in pts_el) >= 2:
                datasets.append(
                    {
                        "id_slug": f"svg_elems_{repo.split('/')[-1]}_{subdir.replace('/','_')}_{batch_i}",
                        "repo": repo,
                        "license": lic,
                        "commit": commit,
                        "oss_file": subdir,
                        "chart_type": "line" if (batch_i + ridx) % 2 == 0 else "bar",
                        "title": f"{repo.split('/')[-1]} ({subdir.split('/')[-1]}): SVG Element Count",
                        "x_label": "Icon",
                        "y_label": "Elements",
                        "data": pts_el,
                        "accent": accents[(ridx + batch_i + 2) % len(accents)],
                    }
                )

    # 2. Real CSS stylesheet rule counts & KB sizes
    for ridx, (repo, lic, css_rels) in enumerate(css_repos):
        rdir, commit = lib.ensure_oss_repo(repo)
        pts_rules = []
        pts_kb = []
        for rel in css_rels:
            fp = rdir / rel
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            lbl = Path(rel).stem.replace("bulma-", "").replace("sakura-", "")[:10]
            pts_rules.append({"label": lbl, "value": int(txt.count("{"))})
            pts_kb.append({"label": lbl, "value": round(len(txt) / 1024.0, 1)})
        if len(pts_rules) >= 4:
            datasets.append(
                {
                    "id_slug": f"css_rules_{repo.split('/')[-1]}",
                    "repo": repo,
                    "license": lic,
                    "commit": commit,
                    "oss_file": css_rels[0],
                    "chart_type": "bar",
                    "title": f"{repo.split('/')[-1]}: CSS Rule Blocks by Stylesheet",
                    "x_label": "Stylesheet",
                    "y_label": "Rule Blocks",
                    "data": pts_rules,
                    "accent": accents[(ridx + 1) % len(accents)],
                }
            )
            datasets.append(
                {
                    "id_slug": f"css_kb_{repo.split('/')[-1]}",
                    "repo": repo,
                    "license": lic,
                    "commit": commit,
                    "oss_file": css_rels[0],
                    "chart_type": "line",
                    "title": f"{repo.split('/')[-1]}: Stylesheet Size (KB)",
                    "x_label": "Stylesheet",
                    "y_label": "Size (KB)",
                    "data": pts_kb,
                    "accent": accents[(ridx + 3) % len(accents)],
                }
            )

    # 3. Real JS module source line counts & byte sizes across real OSS JS repos
    for gidx, (anchor_repo, lic, members) in enumerate(js_groups):
        _, commit = lib.ensure_oss_repo(anchor_repo)
        pts_lines = []
        pts_bytes = []
        for lbl, mrepo, mrel in members:
            mdir, _ = lib.ensure_oss_repo(mrepo)
            fp = mdir / mrel
            if fp.is_file():
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                pts_lines.append({"label": lbl, "value": int(len(txt.splitlines()))})
                pts_bytes.append({"label": lbl, "value": int(len(txt))})
        if len(pts_lines) >= 4:
            datasets.append(
                {
                    "id_slug": f"js_lines_{gidx}_{anchor_repo.split('/')[-1]}",
                    "repo": anchor_repo,
                    "license": lic,
                    "commit": commit,
                    "oss_file": members[0][2],
                    "chart_type": "bar",
                    "title": f"OSS JS Modules ({anchor_repo.split('/')[0]}): Source Lines",
                    "x_label": "Module",
                    "y_label": "Lines of Code",
                    "data": pts_lines,
                    "accent": accents[(gidx + 4) % len(accents)],
                }
            )
            datasets.append(
                {
                    "id_slug": f"js_bytes_{gidx}_{anchor_repo.split('/')[-1]}",
                    "repo": anchor_repo,
                    "license": lic,
                    "commit": commit,
                    "oss_file": members[0][2],
                    "chart_type": "line",
                    "title": f"OSS JS Modules ({anchor_repo.split('/')[0]}): Source Bytes",
                    "x_label": "Module",
                    "y_label": "Bytes",
                    "data": pts_bytes,
                    "accent": accents[(gidx + 5) % len(accents)],
                }
            )

    return datasets


def _build_one_chart_row(job: tuple[str, dict[str, Any]]) -> dict[str, Any] | None:
    split, ds = job
    slug = re.sub(r"[^a-z0-9_]+", "_", ds["id_slug"].lower()).strip("_")
    out_png = lib.assets_dir_for(split, "charts") / f"{slug}.png"
    html = _render_chart_html(ds)
    try:
        lib.render_html_to_png(html, out_png, width=512, height=384)
    except Exception:
        return None
    rel_png = lib.repo_rel(out_png)
    expected = {
        "title": ds["title"],
        "chart_type": ds["chart_type"],
        "x_label": ds["x_label"],
        "y_label": ds["y_label"],
        "data": ds["data"],
    }
    user_text = (
        "Read this 512x384 chart image and extract the exact data series as JSON with keys: "
        "`title`, `chart_type` (`\"bar\"` or `\"line\"`), `x_label`, `y_label`, and "
        "`data` (`[{\"label\": string, \"value\": number}, ...]`)."
    )
    verifier = {
        "kind": "image_chart_to_json",
        "chart_png": rel_png,
        "rel_tol": 0.02,
        "abs_tol": 0.5,
        "expected": expected,
    }
    return lib.make_multimodal_row(
        row_id=f"w23_chart_{split}_{slug}",
        split=split,
        family="image-ops",
        track="image-chart-to-json",
        task_type=f"chart_{ds['chart_type']}_to_json",
        oss_repo=ds["repo"],
        oss_license=ds["license"],
        oss_file=ds["oss_file"],
        oss_commit=ds["commit"],
        image_paths=[rel_png],
        system_prompt=SYSTEM_CHART2JSON,
        user_text=user_text,
        assistant_output=json.dumps(expected, indent=2),
        verifier=verifier,
    )


# ---------------------------------------------------------------------------
# Unified builder for Part 4
# ---------------------------------------------------------------------------

def build_image_ops(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_comps, eval_comps = h2i.harvest_oss_html_components()
    train_html_rows = lib.load_jsonl(lib.TRAIN_OUT_DIR / "part2a_image_to_html.jsonl")
    eval_html_rows = lib.load_jsonl(lib.EVAL_OUT_DIR / "part2a_image_to_html.jsonl")
    train_svg_rows = lib.load_jsonl(lib.TRAIN_OUT_DIR / "part1_image_to_svg.jsonl")
    eval_svg_rows = lib.load_jsonl(lib.EVAL_OUT_DIR / "part1_image_to_svg.jsonl")

    def _run_split(
        split: str,
        comps: list[dict[str, Any]],
        html_rows: list[dict[str, Any]],
        svg_rows: list[dict[str, Any]],
        targets: dict[str, int],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        # 4a: color grade recovery
        rows.extend(_build_color_grade_rows(split, html_rows, svg_rows, targets["grade"]))
        # 4b: visual diff
        diff_jobs = [(c, i) for i, c in enumerate(comps)]
        diff_rows = h2i._balanced_take(
            lib.run_parallel(_build_one_visual_diff, diff_jobs, max_workers=max_workers),
            targets["vdiff"],
        )
        rows.extend(diff_rows)
        # 4c: design tokens
        rows.extend(_build_design_token_rows(split, comps, targets["tokens"]))
        # 4d: chart to json
        chart_ds = _harvest_real_oss_chart_datasets(split)
        chart_rows = h2i._balanced_take(
            lib.run_parallel(_build_one_chart_row, [(split, d) for d in chart_ds], max_workers=max_workers),
            targets["chart"],
        )
        rows.extend(chart_rows)
        return rows

    train_targets = {"grade": 28, "vdiff": 24, "tokens": 24, "chart": 24}
    eval_targets = {"grade": 10, "vdiff": 8, "tokens": 8, "chart": 8}

    train_rows = lib.self_verify_rows(
        _run_split("train", train_comps, train_html_rows, train_svg_rows, train_targets),
        max_workers=max_workers,
    )
    eval_rows = lib.self_verify_rows(
        _run_split("eval", eval_comps, eval_html_rows, eval_svg_rows, eval_targets),
        max_workers=max_workers,
    )
    return train_rows, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 23 Part 4: Verifiable Image Manipulation Computations.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train_rows, eval_rows = build_image_ops(max_workers=args.workers)
    lib.save_jsonl(lib.TRAIN_OUT_DIR / "part4_image_ops.jsonl", train_rows)
    lib.save_jsonl(lib.EVAL_OUT_DIR / "part4_image_ops.jsonl", eval_rows)
    from collections import Counter
    tc = Counter(r["track"] for r in train_rows)
    ec = Counter(r["track"] for r in eval_rows)
    tp = sum(1 for r in train_rows if r["verifier"]["self_check_passed"])
    ep = sum(1 for r in eval_rows if r["verifier"]["self_check_passed"])
    print(f"[part4 image-ops] train={len(train_rows)} (pass={tp}/{len(train_rows)}) {dict(tc)}")
    print(f"[part4 image-ops] eval={len(eval_rows)} (pass={ep}/{len(eval_rows)}) {dict(ec)}")


if __name__ == "__main__":
    main()
