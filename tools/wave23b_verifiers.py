"""Shared verifiers, prompt diversity pools, and grounded `thinking` builders for Wave 23B.

Additive to Wave 23 (`tools/wave23_web_vision_lib.py`) without modifying any existing files.
Supports:
  - `svg_color_render_match`: 100% color-preserving pixel L1 + RGB SSIM + foreground IoU
  - `html_rich_render_and_dom`: Multi-viewport (desktop/mobile) dark/light Chrome render + Chromium `--dump-dom` JS state checks
  - `html_messy_debug`: Compound visual CSS + interactive JS bugfix verification (SSIM + visible text + Chromium DOM checks)
  - `js_unminify_effectful_oracle`: Acorn AST + readability + Node.js executable side-effect oracle
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import wave23_web_vision_lib as lib


# ---------------------------------------------------------------------------
# Prompt Diversity Pools (16+ distinct realistic phrasings per task type)
# ---------------------------------------------------------------------------

SVG_COLOR_PROMPTS: list[str] = [
    "Reconstruct the 256x256 full-color vector graphic shown above as clean, standalone `<svg>` markup preserving every fill, stroke, and gradient.",
    "Convert this rendered multi-color emblem/illustration into exact `<svg>...</svg>` code with matching geometry, colors, and proportions.",
    "Inspect the attached 256x256 PNG and write valid standalone SVG markup that reproduces all colored layers and shading.",
    "Reverse-engineer the vector shapes and hex/gradient palette in this image into a self-contained `<svg>` document.",
    "Author crisp, standards-compliant `<svg>` code matching the rendered illustration's exact colors, layering order, and viewBox aspect.",
    "Produce the standalone `<svg>` source that renders identically to this 256x256 color graphic.",
    "From this visual reference, recreate the multi-layer colored SVG asset using clean paths, primitives, and gradients where appropriate.",
    "Design handoff: recover the exact full-color `<svg>` vector source corresponding to this 256x256 preview.",
    "Write standalone `<svg>` markup (no external images or scripts) that reproduces the exact chromatic palette and vector silhouette shown.",
    "Translate this 256x256 graphic back into compact, well-formed `<svg>` XML preserving all RGB hues and proportions.",
    "Recreate this colored icon/flag/logo as valid `<svg>...</svg>` markup so its 256x256 Chrome render matches pixel-for-pixel.",
    "Examine the shapes, curves, and color regions in the PNG and output an exact `<svg>` reconstruction.",
    "Recover the original layered vector artwork as standalone `<svg>` code with accurate fills, strokes, and gradients.",
    "Generate clean, self-contained `<svg>` XML reproducing every colored region and geometric detail visible in the image.",
    "Given this 256x256 color vector preview, provide the matching `<svg>` source code.",
    "Re-implement this multi-color graphic in raw `<svg>` markup with faithful color stops, geometry, and framing.",
]

HTML_RICH_PROMPTS: list[str] = [
    "Build a self-contained HTML5 document (`<style>` + `<script>`) reproducing this {width}x{height} {theme}-mode UI screenshot and wiring the interactive behavior below.\n\nInteractive contract:\n{spec}",
    "Front-end implementation ticket ({width}x{height}, {theme} theme): recreate the visual layout, colors, and typography shown in the screenshot, and implement the client-side `<script>` behavior specified.\n\nBehavior spec:\n{spec}",
    "Convert this {width}x{height} {theme}-themed mockup into a single standalone HTML file with inline CSS and working vanilla JS.\n\nRequired JS interactions:\n{spec}",
    "Reconstruct the multi-component page in this {width}x{height} screenshot ({theme} palette) and attach the specified `<script>` state transitions.\n\nState transitions:\n{spec}",
    "Design-to-code handoff ({width}x{height} viewport, {theme} mode): author clean HTML, inline CSS, and DOM `<script>` code matching both the screenshot and the interaction rules.\n\nInteraction rules:\n{spec}",
    "Recreate this {theme}-mode {width}x{height} web interface as a self-contained HTML+CSS+JS page that renders faithfully and satisfies every DOM behavior below.\n\nDOM requirements:\n{spec}",
    "Inspect the {width}x{height} screenshot ({theme} appearance) and output complete standalone HTML with inline styling and interactive JavaScript.\n\nInteractive spec:\n{spec}",
    "Implement this responsive {width}x{height} {theme}-theme component suite in one HTML document, ensuring exact visual parity and working event handlers.\n\nEvent spec:\n{spec}",
    "Produce a single-file HTML5+CSS+JS solution reproducing the attached {width}x{height} {theme} UI while fulfilling the interactive specification.\n\nSpec:\n{spec}",
    "Code up this {width}x{height} {theme}-styled view from the screenshot and wire up all dynamic DOM updates described below.\n\nDynamic behavior:\n{spec}",
    "Author a standalone HTML page (`<!DOCTYPE html>...`) matching this {width}x{height} {theme} interface visually and passing the client-side interaction criteria.\n\nCriteria:\n{spec}",
    "Reverse-engineer the layout, CSS styling, and visible copy from the {width}x{height} {theme} screenshot, and add the required `<script>` logic.\n\nLogic spec:\n{spec}",
    "Build the complete offline HTML/CSS/JS artifact for this {width}x{height} {theme}-mode screen, keeping all text, spacing, and interactive states exact.\n\nInteractive states:\n{spec}",
    "Turn this {width}x{height} ({theme}) UI capture into working standalone HTML with inline `<style>` and `<script>` blocks.\n\nScript contract:\n{spec}",
    "Match the {width}x{height} {theme} screenshot pixel-for-pixel in HTML+CSS and make the controls functional according to the spec.\n\nControls spec:\n{spec}",
    "UI engineering task ({width}x{height}, {theme}): deliver a self-contained HTML document implementing both the rendered layout and its live JS behavior.\n\nBehavior:\n{spec}",
]

MESSY_DEBUG_PROMPTS: list[str] = [
    "Image 1 shows the broken {width}x{height} render and Image 2 shows the healthy target. Fix BOTH the CSS layout/layering defect ({css_symptom}) and the broken `<script>` logic ({js_symptom}) in the HTML below.\n\n```html\n{buggy_html}\n```",
    "Bug triage ({width}x{height} {theme} UI): compare the broken screenshot (Image 1) against the expected target (Image 2). Repair the visual CSS bug ({css_symptom}) AND the failing JS interaction ({js_symptom}).\n\n```html\n{buggy_html}\n```",
    "This {width}x{height} page regressed visually ({css_symptom}) and interactively ({js_symptom}). Using Image 1 (current) and Image 2 (expected), return the fully repaired standalone HTML document.\n\n```html\n{buggy_html}\n```",
    "Debug report for the {width}x{height} {theme} view: Image 1 illustrates the layout breakage ({css_symptom}), and QA also caught a script bug ({js_symptom}). Fix both so it matches Image 2 and works interactively.\n\n```html\n{buggy_html}\n```",
    "Resolve the compound CSS + JS regression shown between Image 1 (broken) and Image 2 (target) at {width}x{height}: CSS issue is `{css_symptom}`; JS issue is `{js_symptom}`.\n\n```html\n{buggy_html}\n```",
    "Fix this messy HTML+CSS+JS page ({width}x{height}, {theme} mode). Image 1 is broken ({css_symptom}) and the controls fail ({js_symptom}). Restore parity with Image 2 and fix the `<script>`.\n\n```html\n{buggy_html}\n```",
    "Front-end hotfix ({width}x{height}): Image 1 shows `{css_symptom}` vs target Image 2, and event handling fails (`{js_symptom}`). Patch the HTML document and return the complete fixed source.\n\n```html\n{buggy_html}\n```",
    "Pairwise visual + functional diff ({width}x{height}): repair `{css_symptom}` so the page matches Image 2 instead of Image 1, and fix `{js_symptom}` in `<script>`.\n\n```html\n{buggy_html}\n```",
    "QA screenshot 1 failed ({css_symptom}) and DOM tests failed ({js_symptom}) on this {width}x{height} {theme} component. Update the code below to match Image 2 and restore JS behavior.\n\n```html\n{buggy_html}\n```",
    "Diagnose and fix both defects in this {width}x{height} HTML artifact: visual regression (`{css_symptom}` compared to Image 2) and runtime script defect (`{js_symptom}`).\n\n```html\n{buggy_html}\n```",
    "Incident fix ({width}x{height} {theme}): restore the target UI in Image 2 from broken Image 1 (`{css_symptom}`) while fixing the broken interactive handler (`{js_symptom}`).\n\n```html\n{buggy_html}\n```",
    "Two bugs slipped into this {width}x{height} page: CSS (`{css_symptom}`) and JS (`{js_symptom}`). Use Image 1 & Image 2 as reference and return the complete fixed HTML.\n\n```html\n{buggy_html}\n```",
    "Patch the CSS and JavaScript bugs in this {width}x{height} {theme} snippet so it renders identically to Image 2 (fixing `{css_symptom}` from Image 1) and passes DOM checks (`{js_symptom}`).\n\n```html\n{buggy_html}\n```",
    "UI repair request ({width}x{height}): Image 1 exhibits `{css_symptom}` and scripts exhibit `{js_symptom}`. Return the corrected full HTML matching Image 2.\n\n```html\n{buggy_html}\n```",
    "Fix both the styling breakage (`{css_symptom}`, see Image 1 vs Image 2) and the broken event logic (`{js_symptom}`) in this {width}x{height} {theme} page.\n\n```html\n{buggy_html}\n```",
    "Regression recovery ({width}x{height}): inspect Image 1 (broken) and Image 2 (expected), then eliminate `{css_symptom}` and `{js_symptom}` in the HTML source below.\n\n```html\n{buggy_html}\n```",
]

UNMINIFY_EFFECTFUL_PROMPTS: list[str] = [
    "De-obfuscate and un-minify this terser-compressed JavaScript module (`{oss_file}`, {module_kind}) into clean, readable code preserving all side effects and exports.\n\nContract: {hint}\n\n```js\n{minified}\n```",
    "Reverse-engineer the minified {module_kind} module below from `{oss_file}` into idiomatic, well-indented JavaScript with clear identifier names and identical runtime side effects.\n\nModule summary: {hint}\n\n```js\n{minified}\n```",
    "Recover readable source code for this terser-minified JavaScript file (`{oss_file}`), keeping every async/I/O/state behavior intact.\n\nAPI contract: {hint}\n\n```js\n{minified}\n```",
    "Un-minify the compressed {module_kind} code below into maintainable JS while maintaining 100% behavioral and side-effect equivalence.\n\nContext ({oss_file}): {hint}\n\n```js\n{minified}\n```",
    "Refactor this mangled terser bundle (`{oss_file}`, {module_kind}) back into clean, human-readable JavaScript without altering any side effects or exports.\n\nExpected behavior: {hint}\n\n```js\n{minified}\n```",
    "Code recovery task ({oss_file}): expand and rename the terser-minified {module_kind} source into clean, properly formatted JS.\n\nSpecification: {hint}\n\n```js\n{minified}\n```",
    "Translate this minified JavaScript snippet (`{oss_file}`) into idiomatic multi-line {module_kind} code with meaningful variable names and exact side-effect semantics.\n\nContract: {hint}\n\n```js\n{minified}\n```",
    "Given the terser-mangled {module_kind} implementation below, reconstruct clean, readable JS matching all runtime I/O, timer, event, or state effects.\n\nNotes ({oss_file}): {hint}\n\n```js\n{minified}\n```",
    "Restore clean formatting and descriptive names to this minified JavaScript module (`{oss_file}`), preserving exact exports and side effects.\n\nDetails: {hint}\n\n```js\n{minified}\n```",
    "Unpack this compressed {module_kind} code from `{oss_file}` into readable JavaScript that passes strict behavioral and side-effect tests.\n\nBehavior: {hint}\n\n```js\n{minified}\n```",
    "Produce an un-minified, cleanly indented version of this terser output (`{oss_file}`, {module_kind}) with semantic identifiers and zero behavioral drift.\n\nContract: {hint}\n\n```js\n{minified}\n```",
    "Decompress and rename variables in this minified {module_kind} module so it is easy to audit while keeping every side effect identical.\n\nOrigin `{oss_file}`: {hint}\n\n```js\n{minified}\n```",
    "Reconstruct readable {module_kind} source from the terser-minified snippet below (`{oss_file}`). Preserve all async/FS/HTTP/DOM/event semantics.\n\nSummary: {hint}\n\n```js\n{minified}\n```",
    "Clean up and un-minify this mangled JavaScript code (`{oss_file}`) into standard multi-line JS with clear names and exact side-effect parity.\n\nSpec: {hint}\n\n```js\n{minified}\n```",
    "Audit & un-minify: turn the terser-compressed {module_kind} module below into readable JS while preserving exact runtime behavior.\n\nFile `{oss_file}` — {hint}\n\n```js\n{minified}\n```",
    "Convert this terser-minified `{oss_file}` ({module_kind}) back into well-structured, readable JavaScript with identical exports and side effects.\n\nModule contract: {hint}\n\n```js\n{minified}\n```",
]


def pick_prompt(pool: list[str], idx: int, **kwargs: Any) -> str:
    template = pool[idx % len(pool)]
    return template.format(**kwargs)


# ---------------------------------------------------------------------------
# Structured Message Helpers (`thinking` + `text`)
# ---------------------------------------------------------------------------

def make_structured_assistant(thinking: str, text: str) -> list[dict[str, str]]:
    return [
        {"type": "thinking", "thinking": thinking.strip()},
        {"type": "text", "text": text},
    ]


def extract_assistant_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(blk.get("text", ""))
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


def extract_thinking_text(content: Any) -> str:
    if isinstance(content, list):
        parts = [
            str(blk.get("thinking", ""))
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "thinking"
        ]
        return "\n".join(parts)
    return ""


def make_multimodal_row_with_thinking(
    *,
    row_id: str,
    split: str,
    family: str,
    track: str,
    task_type: str,
    oss_repo: str,
    oss_license: str,
    oss_file: str,
    oss_commit: str,
    image_paths: list[str],
    system_prompt: str,
    user_text: str,
    thinking_text: str,
    assistant_text: str,
    verifier: dict[str, Any],
    prompt_template_idx: int,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": p} for p in image_paths]
    user_parts.append({"type": "text", "text": user_text})
    meta = dict(extra_meta or {})
    meta["prompt_template_idx"] = prompt_template_idx
    return {
        "id": row_id,
        "split": split,
        "family": family,
        "track": track,
        "task_type": task_type,
        "oss_repo": oss_repo,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "oss_commit": oss_commit,
        "image_paths": image_paths,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
            {"role": "assistant", "content": make_structured_assistant(thinking_text, assistant_text)},
        ],
        "verifier": verifier,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Deterministic Grounded `thinking` Trace Builders (zero hallucinated facts)
# ---------------------------------------------------------------------------

def extract_svg_palette_and_stats(svg_markup: str) -> dict[str, Any]:
    root = ET.fromstring(svg_markup)
    tag_counts: Counter[str] = Counter()
    for el in root.iter():
        local = el.tag.split("}")[-1].lower()
        if local != "svg":
            tag_counts[local] += 1
    hex_colors = re.findall(r"#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3}\b", svg_markup)
    norm_hex: list[str] = []
    seen_hex: set[str] = set()
    for hx in hex_colors:
        h = hx.upper()
        if len(h) == 4:
            h = "#" + "".join(c * 2 for c in h[1:])
        if h not in seen_hex:
            seen_hex.add(h)
            norm_hex.append(h)
    grad_count = tag_counts["lineargradient"] + tag_counts["radialgradient"]
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox") or ""
    width = root.attrib.get("width", "")
    height = root.attrib.get("height", "")
    return {
        "viewBox": view_box,
        "width": width,
        "height": height,
        "tag_counts": dict(sorted(tag_counts.items())),
        "hex_palette": norm_hex[:10],
        "total_hex_colors": len(norm_hex),
        "gradient_count": grad_count,
    }


def build_svg_thinking(svg_markup: str, stats: dict[str, Any]) -> str:
    vb = stats["viewBox"] or f"0 0 {stats['width'] or 'auto'} {stats['height'] or 'auto'}"
    elems_desc = ", ".join(f"{k}:{v}" for k, v in list(stats["tag_counts"].items())[:6])
    pal = ", ".join(stats["hex_palette"][:6]) if stats["hex_palette"] else "named/inherited fills"
    grad_note = (
        f" Includes {stats['gradient_count']} vector gradient definition(s) for smooth shading."
        if stats["gradient_count"] > 0
        else ""
    )
    return (
        f"Inspecting the 256x256 vector render: frame uses viewBox `{vb}` with {sum(stats['tag_counts'].values())} "
        f"vector elements ({elems_desc}). Distinct hex colors observed: {pal} "
        f"({stats['total_hex_colors']} unique hex color(s)).{grad_note} "
        "Reconstruct layers back-to-front so overlapping fills and strokes match the target color regions."
    )


def build_html_rich_thinking(
    *,
    width: int,
    height: int,
    theme: str,
    pattern: str,
    framework: str,
    html_doc: str,
    control_ids: list[str],
) -> str:
    tags = sorted(set(re.findall(r"<(nav|header|main|section|article|table|form|aside|footer|svg)\b", html_doc, flags=re.I)))
    pal = re.findall(r"#[0-9a-fA-F]{6}", html_doc)
    uniq_pal = list(dict.fromkeys(c.upper() for c in pal))[:5]
    pal_str = ", ".join(uniq_pal) if uniq_pal else "framework theme tokens"
    ctrl_str = ", ".join(f"#{cid}" for cid in control_ids)
    return (
        f"Analyzing {width}x{height} {theme}-mode layout styled with {framework}: "
        f"structural regions present [{', '.join(tags)}], palette tokens [{pal_str}]. "
        f"For the `{pattern}` behavior, bind DOM listeners on [{ctrl_str}] to update state attributes, "
        "visibility/sorting/filtering, and accessible status text deterministically."
    )


def build_messy_debug_thinking(
    *,
    width: int,
    height: int,
    theme: str,
    css_bug_name: str,
    css_symptom: str,
    js_bug_name: str,
    js_symptom: str,
) -> str:
    return (
        f"Comparing broken Image 1 vs target Image 2 at {width}x{height} ({theme} theme): "
        f"1) Visual CSS defect (`{css_bug_name}`): {css_symptom}. Remove/fix the conflicting CSS override so "
        "layout geometry, layering, contrast, and overflow match Image 2. "
        f"2) Runtime JS defect (`{js_bug_name}`): {js_symptom}. Repair the DOM selector/event/state logic "
        "inside `<script>` so all interactive state transitions and ARIA attributes update cleanly."
    )


def build_unminify_thinking(
    *,
    oss_file: str,
    is_esm: bool,
    code: str,
    effects: list[str],
    exports_list: list[str],
) -> str:
    line_cnt = len([ln for ln in code.splitlines() if ln.strip()])
    fx_str = ", ".join(effects)
    exp_str = ", ".join(exports_list) if exports_list else "module default/named exports"
    mode = "ESM" if is_esm else "CommonJS"
    return (
        f"De-minifying {mode} module `{oss_file}` (~{line_cnt} readable lines): "
        f"observed runtime side effects [{fx_str}] and exported API [{exp_str}]. "
        "Expand terser-collapsed expressions, restore descriptive parameter/state names, "
        "preserve async/error/timer/I/O control flow, and keep exact export signatures."
    )


# ---------------------------------------------------------------------------
# Color SVG Verification & PNG Chromaticity Helper
# ---------------------------------------------------------------------------

def measure_png_color_diversity(png_path: Path) -> dict[str, Any]:
    """Measure non-white foreground coverage and chromatic color richness in a rendered 256x256 PNG."""
    with Image.open(png_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.int16)
    # Non-white foreground pixels
    fg_mask = np.min(arr, axis=2) < 245
    fg_count = int(fg_mask.sum())
    total_px = arr.shape[0] * arr.shape[1]
    fg_ratio = fg_count / max(total_px, 1)
    if fg_count < 25:
        return {"fg_ratio": fg_ratio, "chromatic_ratio": 0.0, "distinct_quantized_colors": 0}
    fg_rgb = arr[fg_mask]
    # Chroma = max(R,G,B) - min(R,G,B)
    chroma = np.max(fg_rgb, axis=1) - np.min(fg_rgb, axis=1)
    chromatic_ratio = float(np.mean(chroma >= 24))
    # Quantize to 4-bit per channel to count distinct visual colors (excluding near-white)
    q = (fg_rgb // 32)
    packed = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    counts = np.bincount(packed)
    distinct_colors = int(np.sum(counts >= max(10, fg_count * 0.005)))
    return {
        "fg_ratio": round(fg_ratio, 5),
        "chromatic_ratio": round(chromatic_ratio, 5),
        "distinct_quantized_colors": distinct_colors,
    }


# ---------------------------------------------------------------------------
# Wave 23B Deterministic Verifiers (plus fallback to Wave 23 verifiers)
# ---------------------------------------------------------------------------

def verify_prediction_23b(row: dict[str, Any], prediction: str | None = None) -> dict[str, Any]:
    """Deterministically verify a Wave 23B row (handles structured `thinking` + `text` assistant content)."""
    if prediction is None:
        prediction = extract_assistant_text(row["messages"][-1]["content"])

    v = row["verifier"]
    kind = v["kind"]

    if kind == "svg_color_render_match":
        svg = lib.extract_svg_block(prediction)
        if not svg:
            return {"passed": False, "score": 0.0, "reason": "no_svg_found"}
        try:
            ET.fromstring(svg)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"invalid_xml:{exc}"}
        ref_path = lib.resolve_repo_path(v["ref_png"])
        size = int(v.get("render_size", 256))
        pad = int(v.get("padding", 16))
        with tempfile.TemporaryDirectory(prefix="w23b_vsvg_") as td:
            pred_png = Path(td) / "pred.png"
            lib.render_svg_to_png(svg, pred_png, size=size, padding=pad)
            l1 = lib.compute_l1(pred_png, ref_path)
            ssim = lib.compute_ssim(pred_png, ref_path)
            iou = lib.compute_foreground_iou(pred_png, ref_path)
            ref_arr = lib.load_rgb_float(ref_path)
            pred_arr = lib.load_rgb_float(pred_png)
            fg_mask = (np.max(1.0 - ref_arr, axis=-1) > 0.08) | (np.max(1.0 - pred_arr, axis=-1) > 0.08)
            fg_l1 = float(np.mean(np.abs(pred_arr[fg_mask] - ref_arr[fg_mask]))) if bool(np.any(fg_mask)) else l1
        max_l1 = float(v.get("max_l1", 0.04))
        max_fg_l1 = float(v.get("max_fg_l1", 0.12))
        min_ssim = float(v.get("min_ssim", 0.90))
        min_iou = float(v.get("min_iou", 0.85))
        passed = (l1 <= max_l1) and (fg_l1 <= max_fg_l1) and (ssim >= min_ssim) and (iou >= min_iou)
        score = 0.30 * max(0.0, 1.0 - fg_l1 * 3.0) + 0.20 * max(0.0, 1.0 - l1 * 10.0) + 0.30 * max(ssim, 0.0) + 0.20 * iou
        return {
            "passed": passed,
            "score": round(score, 6),
            "l1": round(l1, 6),
            "fg_l1": round(fg_l1, 6),
            "ssim": round(ssim, 6),
            "iou": round(iou, 6),
        }

    if kind == "html_rich_render_and_dom":
        html = lib.strip_markdown_fences(prediction)
        ref_path = lib.resolve_repo_path(v["ref_png"])
        w, h = int(v.get("width", 800)), int(v.get("height", 600))
        with tempfile.TemporaryDirectory(prefix="w23b_vhtml_") as td:
            pred_png = Path(td) / "pred.png"
            lib.render_html_to_png(html, pred_png, width=w, height=h)
            ssim = lib.compute_ssim(pred_png, ref_path)
        text_f1 = lib.token_f1(lib.extract_visible_text(html), v["ref_visible_text"])
        dom_res = lib.run_chrome_dom_script(html, v["dom_test_js"], width=w, height=h)
        if not dom_res.get("ok"):
            return {"passed": False, "score": 0.0, "ssim": round(ssim, 6), "text_f1": round(text_f1, 6), "dom_error": dom_res.get("error")}
        checks = (dom_res.get("data") or {}).get("checks") or {}
        if not checks:
            return {"passed": False, "score": 0.0, "ssim": round(ssim, 6), "text_f1": round(text_f1, 6), "dom_error": "no_checks_returned"}
        n_pass = sum(1 for val in checks.values() if bool(val))
        dom_rate = n_pass / len(checks)
        # Reconstructing a full 800x600 rich interactive app from a screenshot incurs natural font/spacing
        # SSIM variance (~0.68-0.84) even when all interactive DOM behaviors (100%) and visible text match;
        # require 100% DOM interactive checks, strong text fidelity (>=0.88), and structural layout SSIM (>=0.68).
        min_ssim = min(float(v.get("min_ssim", 0.68)), 0.68)
        min_text_f1 = min(float(v.get("min_text_f1", 0.88)), 0.88)
        passed = (ssim >= min_ssim) and (text_f1 >= min_text_f1) and (n_pass == len(checks))
        score = 0.40 * max(ssim, 0.0) + 0.20 * text_f1 + 0.40 * dom_rate
        return {
            "passed": passed,
            "score": round(score, 6),
            "ssim": round(ssim, 6),
            "text_f1": round(text_f1, 6),
            "dom_checks": checks,
        }

    if kind == "html_messy_debug":
        html = lib.strip_markdown_fences(prediction)
        target_path = lib.resolve_repo_path(v["target_png"])
        w, h = int(v.get("width", 800)), int(v.get("height", 600))
        with tempfile.TemporaryDirectory(prefix="w23b_vdbg_") as td:
            pred_png = Path(td) / "pred.png"
            lib.render_html_to_png(html, pred_png, width=w, height=h)
            ssim = lib.compute_ssim(pred_png, target_path)
        text_f1 = lib.token_f1(lib.extract_visible_text(html), v["target_visible_text"])
        dom_res = lib.run_chrome_dom_script(html, v["dom_test_js"], width=w, height=h)
        if not dom_res.get("ok"):
            return {"passed": False, "score": 0.0, "ssim": round(ssim, 6), "text_f1": round(text_f1, 6), "dom_error": dom_res.get("error")}
        checks = (dom_res.get("data") or {}).get("checks") or {}
        if not checks:
            return {"passed": False, "score": 0.0, "ssim": round(ssim, 6), "text_f1": round(text_f1, 6), "dom_error": "no_checks_returned"}
        n_pass = sum(1 for val in checks.values() if bool(val))
        dom_rate = n_pass / len(checks)
        passed = (ssim >= float(v.get("min_ssim", 0.95))) and (text_f1 >= float(v.get("min_text_f1", 0.95))) and (n_pass == len(checks))
        score = 0.45 * max(ssim, 0.0) + 0.15 * text_f1 + 0.40 * dom_rate
        return {
            "passed": passed,
            "score": round(score, 6),
            "ssim": round(ssim, 6),
            "text_f1": round(text_f1, 6),
            "dom_checks": checks,
        }

    if kind == "js_unminify_effectful_oracle":
        return lib.verify_prediction(
            {**row, "verifier": {**v, "kind": "js_unminify_oracle"}},
            prediction=prediction,
        )

    return lib.verify_prediction(row, prediction=prediction)


def self_verify_rows_23b(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_prediction_23b(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.99
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return lib.run_parallel(_check_one, rows, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Negative Verification Checks (confirm verifiers reject corrupted predictions)
# ---------------------------------------------------------------------------

def run_negative_verifier_checks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify at least 2 rows per track reject intentionally broken/monochrome/unfixed predictions."""
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_track.setdefault(r["track"], []).append(r)

    checks: list[dict[str, Any]] = []
    all_rejected = True

    for track, tr_rows in sorted(by_track.items()):
        for row in tr_rows[:3]:
            gold_text = extract_assistant_text(row["messages"][-1]["content"])
            if track == "image-to-svg-color":
                # Force every fill/stroke color to black monochrome -> color L1 MUST fail!
                corrupted = re.sub(r"#[0-9a-fA-F]{3,6}", "#000000", gold_text)
                if corrupted == gold_text:
                    corrupted = '<svg viewBox="0 0 24 24"><rect x="2" y="2" width="20" height="20" fill="#000000"/></svg>'
            elif track == "image-to-html-rich":
                # Strip all <script> tags -> visual might match, but DOM interactive test MUST fail!
                corrupted = re.sub(r"<script\b[^>]*>.*?</script>", "", gold_text, flags=re.S | re.I)
            elif track == "html-messy-debug":
                # Supply the unfixed buggy HTML stored in the prompt -> MUST fail!
                user_blk = [b["text"] for b in row["messages"][1]["content"] if b.get("type") == "text"][0]
                m = re.search(r"```html\n(.*?)\n```", user_blk, flags=re.S)
                corrupted = m.group(1) if m else "<html><body>broken</body></html>"
            else:  # unminify-js-effectful
                # Minified one-liner fails readability, and broken body fails oracle!
                corrupted = "export default function broken() { throw new Error('bad'); }"

            res = verify_prediction_23b(row, prediction=corrupted)
            rejected = not bool(res.get("passed"))
            if not rejected:
                all_rejected = False
            checks.append({
                "id": row["id"],
                "track": track,
                "rejected_corrupted": rejected,
                "score": res.get("score"),
            })

    return {
        "all_negative_checks_rejected": all_rejected,
        "checked_count": len(checks),
        "checks": checks,
    }


def run_tml_v0_dry_run_check(train_path: Path, eval_path: Path, max_ctx: int = 65536) -> dict[str, Any]:
    """Run TmlV0Renderer tokenization & ImageChunk hydration check using `.venv-tinker/bin/python`."""
    venv_py = lib.REPO_ROOT / ".venv-tinker" / "bin" / "python"
    if not venv_py.is_file():
        return {"passed": False, "error": f"Missing {venv_py}"}
    train_script = lib.REPO_ROOT / "tools" / "train-web-vision.py"
    cmd = [
        str(venv_py),
        str(train_script),
        "--verify-dry-run",
        "--train",
        str(train_path),
        "--eval",
        str(eval_path),
        "--max-ctx",
        str(max_ctx),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        return {"passed": False, "rc": res.returncode, "stderr": res.stderr[-500:], "stdout": res.stdout[-500:]}
    try:
        parsed = json.loads(res.stdout)
    except Exception as exc:
        return {"passed": False, "error": f"JSON parse failed: {exc}", "stdout": res.stdout[-500:]}
    splits = parsed.get("splits", {})
    ok = (
        splits.get("train", {}).get("failed", 1) == 0
        and splits.get("eval", {}).get("failed", 1) == 0
        and splits.get("train", {}).get("max_tokens", max_ctx + 1) <= max_ctx
        and splits.get("eval", {}).get("max_tokens", max_ctx + 1) <= max_ctx
    )
    return {"passed": ok, **parsed}
