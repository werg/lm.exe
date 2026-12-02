"""Multi-Turn Visual-Feedback Tool Loop runtime (`VisualLoopEnv`) for Stage 17 RL,
Wave 25 multi-turn trajectory generation, and live multimodal evaluation.

Supports 4 real visual inspection tools backed by local deterministic renderers:
  1. `render_svg(svg_code)`    - Headless Chrome SVG render (zero clipping) + SSIM / IoU / fg_l1
  2. `render_html(html_code)`  - Headless Chrome HTML render + optional DOM script checks + SSIM / text_f1
  3. `render_3d(python_code)`  - Sandboxed PyTorch 3D CSG/SDF sphere-tracer + ISO/FRONT visual diff + occ_iou
  4. `render_pose(pose_json)`  - Vectorized 3D OSS mesh Phong rasterizer + SSIM / silhouette IoU

Every tool execution produces a real side-by-side comparison PNG
(`TARGET | CANDIDATE | 3x DIFF` heatmap) and returns an observation message
containing `{"type": "image_path", "path": ...}` + measured metrics JSON,
fully compatible with `TmlV0Renderer` (`ImageChunk` hydration).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave23_web_vision_lib as w23  # noqa: E402
import wave23b_verifiers as w23b  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402


TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

_SVG_KINDS = frozenset({"svg_render_match", "svg_color_render_match"})
_HTML_KINDS = frozenset(
    {
        "html_render_and_text",
        "html_visual_bugfix",
        "html_rich_render_and_dom",
        "html_messy_debug",
        "html_a11y_refactor",
        "html_css_unminify",
    }
)
_3D_KINDS = frozenset(
    {
        "cad_csg_multiview",
        "cad_edit_multiview",
        "sdf_program_multiview",
        "svg_extrude_3d_multiview",
    }
)
_POSE_KINDS = frozenset({"mesh_pose_rerender"})

_WAVE23B_KINDS = frozenset(
    {
        "html_messy_debug",
        "html_rich_render_and_dom",
        "js_unminify_effectful_oracle",
        "svg_color_render_match",
    }
)
_WAVE24_KINDS = frozenset(
    {
        "cad_csg_multiview",
        "cad_edit_multiview",
        "mesh_pose_rerender",
        "mesh_script_invariants",
        "sdf_program_multiview",
        "svg_extrude_3d_multiview",
    }
)

VISUAL_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "render_svg": {
        "name": "render_svg",
        "arg_key": "svg_code",
        "description": (
            "Render candidate standalone `<svg>...</svg>` markup in headless Chrome at the task resolution, "
            "compare it against the target image (`TARGET | CANDIDATE | 3x DIFF`), and return "
            "`ssim`, `iou`, `fg_l1`, `l1`, and `passed`."
        ),
    },
    "render_html": {
        "name": "render_html",
        "arg_key": "html_code",
        "description": (
            "Render candidate self-contained HTML5 (`<style>` + `<script>`) in headless Chrome at the target "
            "viewport, run any DOM interaction checks, compare against the target (`TARGET | CANDIDATE | 3x DIFF`), "
            "and return `ssim`, `text_f1`, `dom_checks`, and `passed`."
        ),
    },
    "render_3d": {
        "name": "render_3d",
        "arg_key": "python_code",
        "description": (
            "Execute candidate Python 3D CSG/SDF code (`def build_model():` or `def sdf(p):`) in the "
            "preloaded PyTorch CSG/SDF sandbox, render ISO and FRONT views side-by-side against the target "
            "(`TARGET | CANDIDATE | 3x DIFF`), and return `mean_ssim`, `novel_ssim`, `mean_iou`, `occ_iou`, and `passed`."
        ),
        "extra_note": (
            "Sandbox 3D CSG/SDF DSL (already preloaded — do NOT `import cadquery`, `trimesh`, or external packages): "
            "primitives `box(size)`, `rounded_box(size, r)`, `sphere(r)`, `cylinder(r, h)`, `cone(r1, r2, h)`, "
            "`torus(R, r)`, `capsule(r, h)`, `prism(n, r, h)`, `octahedron(r)`, `slab(z_min, z_max)`, "
            "`extrude_polygon(pts, h)`, `extrude_polyline(pts, stroke_w, h)`, `extrude_circle(cx, cy, r, h)`, "
            "`extrude_rect(x, y, w, h_rect, depth)`; booleans `union(...)`, `difference(a, b)`, `intersection(...)`, "
            "`smooth_union(a, b, k)`, `smooth_difference(a, b, k)`, `smooth_intersection(a, b, k)`; transforms "
            "`translate(obj, (x, y, z))`, `rotate(obj, (rx_deg, ry_deg, rz_deg))`, `scale(obj, s)`, `mirror(obj, axis)`, "
            "`shell(obj, thickness)`, `round_sdf(obj, r)`, `repeat_polar(obj, count, radius)`, plus `SDF`, `torch`, `np`, `math`."
        ),
    },
    "render_pose": {
        "name": "render_pose",
        "arg_key": "pose_json",
        "description": (
            "Re-render the target 3D OSS mesh at candidate rigid pose JSON (`rx_deg`, `ry_deg`, `rz_deg`, "
            "`tx`, `ty`, `tz`, `scale`), compare against the target (`TARGET | CANDIDATE | 3x DIFF`), "
            "and return `ssim`, `iou`, and `passed`."
        ),
        "extra_note": (
            "Tip: when `ssim >= 0.85` and `iou >= 0.75`, apply small incremental refinements (2–10 deg or 0.02–0.08 shift) "
            "guided by the `3x DIFF` silhouette edge rather than large jumps that overshoot."
        ),
    },
}


def format_tool_contract(tool_name: str, *, max_turns: int = 4) -> str:
    """Return a concise, consistent tool-use contract string for system/user prompts."""
    spec = VISUAL_TOOL_SPECS[tool_name]
    arg_key = spec["arg_key"]
    extra = f"\n{spec['extra_note']}" if spec.get("extra_note") else ""
    return (
        f"Visual inspection tool available (up to {max_turns - 1} render checks before your final answer):\n"
        f"- `{tool_name}({arg_key})`: {spec['description']}{extra}\n"
        "To inspect a draft, emit ONLY a tool call block:\n"
        f"{TOOL_CALL_OPEN}\n"
        f'{{"name": "{tool_name}", "arguments": {{"{arg_key}": "..."}}}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "After inspecting the returned `TARGET | CANDIDATE | 3x DIFF` comparison image and metrics, "
        "either call the tool again to verify a refinement or output ONLY the final verified answer without `<tool_call>`."
    )


def format_tool_call(tool_name: str, arguments: dict[str, Any]) -> str:
    """Serialize a tool call in the canonical `<tool_call>...</tool_call>` wire format."""
    payload = json.dumps({"name": tool_name, "arguments": arguments}, ensure_ascii=False)
    return f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}"


def _extract_text_from_message_or_str(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = [
            str(blk.get("text", ""))
            for blk in item
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(parts)
    if isinstance(item, dict):
        if "content" in item:
            return _extract_text_from_message_or_str(item["content"])
        if "text" in item:
            return str(item["text"])
    return str(item)


def parse_tool_call(tool_call_or_final: Any) -> tuple[str, dict[str, Any]] | None:
    """Parse a visual tool call from a dict, assistant message, or text string.

    Returns `(tool_name, arguments_dict)` if a tool call is present, or `None` if it is a final answer.
    """
    if isinstance(tool_call_or_final, dict):
        if "name" in tool_call_or_final and ("arguments" in tool_call_or_final or "args" in tool_call_or_final):
            name = str(tool_call_or_final["name"]).strip()
            args = tool_call_or_final.get("arguments", tool_call_or_final.get("args"))
            if isinstance(args, str):
                args = json.loads(args)
            return name, dict(args or {})
        if "tool" in tool_call_or_final and ("arguments" in tool_call_or_final or "args" in tool_call_or_final):
            name = str(tool_call_or_final["tool"]).strip()
            args = tool_call_or_final.get("arguments", tool_call_or_final.get("args"))
            if isinstance(args, str):
                args = json.loads(args)
            return name, dict(args or {})

    text = _extract_text_from_message_or_str(tool_call_or_final)
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S | re.I)
    if not m:
        m = re.search(r"<tool_call>\s*(\{.*\})\s*$", text, flags=re.S | re.I)
    if not m:
        return None
    raw = m.group(1).strip()
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw).strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or "name" not in parsed:
        raise ValueError("Tool call JSON must be an object with a 'name' field")
    name = str(parsed["name"]).strip()
    args = parsed.get("arguments", parsed.get("args", {}))
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Tool call 'arguments' must be a JSON object")
    return name, args


def tool_name_for_row(row: dict[str, Any]) -> str:
    """Return the visual-feedback tool name corresponding to a task row's verifier."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind in _SVG_KINDS:
        return "render_svg"
    if kind in _HTML_KINDS:
        return "render_html"
    if kind in _3D_KINDS:
        return "render_3d"
    if kind in _POSE_KINDS:
        return "render_pose"
    raise ValueError(f"Unsupported verifier kind for VisualLoopEnv: {kind!r}")


def _to_repo_rel_or_abs(path: Path) -> str:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _to_rgb_uint8(img: np.ndarray | Image.Image | Path | str) -> np.ndarray:
    if isinstance(img, (str, Path)):
        p = w23.resolve_repo_path(img)
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        return arr[:, :, :3].copy()
    arr_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if arr_f.ndim == 2:
        arr_f = np.stack([arr_f, arr_f, arr_f], axis=-1)
    return (arr_f[:, :, :3] * 255.0 + 0.5).astype(np.uint8)


def _abs_diff_heatmap_uint8(target_u8: np.ndarray, cand_u8: np.ndarray, amplify: float = 3.0) -> np.ndarray:
    """Compute a 3x-amplified perceptual abs-diff heatmap (dark slate=0 -> crimson -> bright yellow)."""
    tf = target_u8.astype(np.float32) / 255.0
    cf = cand_u8.astype(np.float32) / 255.0
    # Max-channel absolute diff preserves chromatic shifts clearly even when luminance matches
    mag = np.clip(np.max(np.abs(cf - tf), axis=-1) * float(amplify), 0.0, 1.0)

    # 4-stop perceptual iron/inferno-style ramp:
    # 0.00 -> (16, 18, 28)   dark slate (exact match)
    # 0.33 -> (150, 32, 110) magenta-violet (subtle diff)
    # 0.67 -> (240, 115, 25) vivid orange (moderate diff)
    # 1.00 -> (255, 248, 170) bright yellow-white (strong diff)
    stops = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [16.0, 18.0, 28.0],
            [150.0, 32.0, 110.0],
            [240.0, 115.0, 25.0],
            [255.0, 248.0, 170.0],
        ],
        dtype=np.float32,
    )
    out = np.empty(mag.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.interp(mag, stops, colors[:, c])
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _resize_u8(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    im = Image.fromarray(arr, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def _draw_label_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    tw = len(text) * 6 + 10
    draw.rectangle([x, y, x + tw, y + 16], fill=(28, 34, 46))
    draw.text((x + 5, y + 3), text, fill=(245, 247, 250))


def _top_non_bg_hex_colors(img_u8: np.ndarray, *, bg_rgb: np.ndarray, k: int = 3) -> list[str]:
    """Return up to `k` dominant non-background `#RRGGBB` colors quantized to 16-level bins."""
    diff = np.max(np.abs(img_u8.astype(np.int16) - bg_rgb.astype(np.int16)), axis=-1)
    fg = img_u8[diff > 18]
    if fg.size == 0:
        return []
    q = (fg // 16).astype(np.int32)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)[:k]
    hexes: list[str] = []
    for idx in order:
        bin_key = int(uniq[idx])
        mask = keys == bin_key
        mean_rgb = np.round(fg[mask].mean(axis=0)).astype(np.int32).clip(0, 255)
        hexes.append(f"#{mean_rgb[0]:02x}{mean_rgb[1]:02x}{mean_rgb[2]:02x}")
    return hexes


def _fg_bbox_and_centroid(img_u8: np.ndarray, *, bg_rgb: np.ndarray) -> tuple[list[float] | None, list[float] | None]:
    """Return normalized foreground `[x0, y0, x1, y1]` and `[cx, cy]` in `[0, 1]`."""
    h, w = img_u8.shape[:2]
    diff = np.max(np.abs(img_u8.astype(np.int16) - bg_rgb.astype(np.int16)), axis=-1)
    ys, xs = np.nonzero(diff > 18)
    if xs.size == 0:
        return None, None
    bbox = [
        round(float(xs.min()) / max(1, w - 1), 3),
        round(float(ys.min()) / max(1, h - 1), 3),
        round(float(xs.max()) / max(1, w - 1), 3),
        round(float(ys.max()) / max(1, h - 1), 3),
    ]
    cent = [
        round(float(xs.mean()) / max(1, w - 1), 3),
        round(float(ys.mean()) / max(1, h - 1), 3),
    ]
    return bbox, cent


def compute_visual_diagnostics(
    target_img: np.ndarray | Image.Image | Path | str,
    candidate_img: np.ndarray | Image.Image | Path | str,
    *,
    include_palette: bool = True,
) -> dict[str, Any]:
    """Compute compact, deterministic spatial & color diff diagnostics for visual refinement.

    Returns quadrant L1 error map, normalized foreground bounding boxes, centroid shift
    `(cand - target)` in `[x, y]`, and optional top-3 non-background `#RRGGBB` palette colors.
    """
    t_u8 = _to_rgb_uint8(target_img)
    c_u8 = _to_rgb_uint8(candidate_img)
    th, tw = t_u8.shape[:2]
    if c_u8.shape[:2] != (th, tw):
        c_u8 = _resize_u8(c_u8, tw, th)

    # Estimate background RGB from image corners
    corners = np.stack([t_u8[0, 0], t_u8[0, -1], t_u8[-1, 0], t_u8[-1, -1]], axis=0)
    bg_rgb = np.median(corners, axis=0).astype(np.uint8)

    abs_diff = np.abs(c_u8.astype(np.float32) - t_u8.astype(np.float32)) / 255.0
    my, mx = max(1, th // 2), max(1, tw // 2)
    quad_l1 = {
        "top_left": round(float(abs_diff[:my, :mx].mean()), 4),
        "top_right": round(float(abs_diff[:my, mx:].mean()), 4),
        "bottom_left": round(float(abs_diff[my:, :mx].mean()), 4),
        "bottom_right": round(float(abs_diff[my:, mx:].mean()), 4),
    }

    t_bbox, t_cent = _fg_bbox_and_centroid(t_u8, bg_rgb=bg_rgb)
    c_bbox, c_cent = _fg_bbox_and_centroid(c_u8, bg_rgb=bg_rgb)
    shift = (
        [round(c_cent[0] - t_cent[0], 3), round(c_cent[1] - t_cent[1], 3)]
        if (t_cent is not None and c_cent is not None)
        else None
    )
    diag: dict[str, Any] = {
        "quadrant_l1": quad_l1,
        "fg_bbox_target": t_bbox,
        "fg_bbox_cand": c_bbox,
        "centroid_shift_xy": shift,
    }
    if include_palette:
        diag["top_colors_target"] = _top_non_bg_hex_colors(t_u8, bg_rgb=bg_rgb, k=3)
        diag["top_colors_cand"] = _top_non_bg_hex_colors(c_u8, bg_rgb=bg_rgb, k=3)
    return diag


def make_comparison_png(
    target_img: np.ndarray | Image.Image | Path | str,
    candidate_img: np.ndarray | Image.Image | Path | str,
    out_path: Path,
    *,
    labels: tuple[str, str, str] = ("TARGET", "CANDIDATE", "3x DIFF"),
    amplify: float = 3.0,
    max_panel_dim: int | None = 320,
    border: int = 2,
) -> Path:
    """Create a side-by-side comparison PNG: `TARGET | CANDIDATE | 3x amplified abs-diff heatmap`."""
    t_u8 = _to_rgb_uint8(target_img)
    c_u8 = _to_rgb_uint8(candidate_img)
    th, tw = t_u8.shape[:2]
    if c_u8.shape[:2] != (th, tw):
        c_u8 = _resize_u8(c_u8, tw, th)

    d_u8 = _abs_diff_heatmap_uint8(t_u8, c_u8, amplify=amplify)

    pw, ph = tw, th
    if max_panel_dim is not None and max(pw, ph) > max_panel_dim:
        scale = float(max_panel_dim) / float(max(pw, ph))
        pw = max(32, int(round(pw * scale)))
        ph = max(32, int(round(ph * scale)))
        t_u8 = _resize_u8(t_u8, pw, ph)
        c_u8 = _resize_u8(c_u8, pw, ph)
        d_u8 = _resize_u8(d_u8, pw, ph)

    out_w = 3 * pw + 4 * border
    out_h = ph + 2 * border
    canvas = Image.new("RGB", (out_w, out_h), (205, 210, 220))
    draw = ImageDraw.Draw(canvas)
    for idx, (arr, lbl) in enumerate(zip((t_u8, c_u8, d_u8), labels)):
        x0 = border + idx * (pw + border)
        y0 = border
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y0))
        _draw_label_pill(draw, x0 + 5, y0 + 5, lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def make_multiview_comparison_png(
    view_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    amplify: float = 3.0,
    max_panel_dim: int = 256,
    border: int = 2,
) -> Path:
    """Create a multi-row comparison sheet where each row is `TARGET <VIEW> | CAND <VIEW> | 3x DIFF <VIEW>`."""
    if not view_pairs:
        raise ValueError("view_pairs must be non-empty")

    processed: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    pw = ph = None
    for vname, targ, cand in view_pairs:
        t_u8 = _to_rgb_uint8(targ)
        c_u8 = _to_rgb_uint8(cand)
        if c_u8.shape[:2] != t_u8.shape[:2]:
            c_u8 = _resize_u8(c_u8, t_u8.shape[1], t_u8.shape[0])
        d_u8 = _abs_diff_heatmap_uint8(t_u8, c_u8, amplify=amplify)
        if pw is None or ph is None:
            th, tw = t_u8.shape[:2]
            if max(tw, th) > max_panel_dim:
                sc = float(max_panel_dim) / float(max(tw, th))
                pw = max(32, int(round(tw * sc)))
                ph = max(32, int(round(th * sc)))
            else:
                pw, ph = tw, th
        t_u8 = _resize_u8(t_u8, pw, ph)
        c_u8 = _resize_u8(c_u8, pw, ph)
        d_u8 = _resize_u8(d_u8, pw, ph)
        processed.append((vname.upper(), t_u8, c_u8, d_u8))

    assert pw is not None and ph is not None
    nrows = len(processed)
    out_w = 3 * pw + 4 * border
    out_h = nrows * ph + (nrows + 1) * border
    canvas = Image.new("RGB", (out_w, out_h), (205, 210, 220))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (vtag, t_u8, c_u8, d_u8) in enumerate(processed):
        y0 = border + r_idx * (ph + border)
        row_items = (
            (t_u8, f"TARGET {vtag}"),
            (c_u8, f"CAND {vtag}"),
            (d_u8, f"3x DIFF {vtag}"),
        )
        for c_idx, (arr, lbl) in enumerate(row_items):
            x0 = border + c_idx * (pw + border)
            canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y0))
            _draw_label_pill(draw, x0 + 5, y0 + 5, lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# 4 Standalone Visual Inspection Tools
# ---------------------------------------------------------------------------

def render_svg(
    svg_code: str,
    verifier: dict[str, Any],
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Render candidate SVG via headless Chrome (`wave23_web_vision_lib.render_svg_to_png`, zero clipping),
    build a side-by-side comparison PNG (`TARGET | CANDIDATE | 3x DIFF`), and return real measured metrics.
    """
    svg = w23.extract_svg_block(svg_code)
    if not svg:
        return {"image_path": None, "ssim": 0.0, "iou": 0.0, "fg_l1": 1.0, "l1": 1.0, "score": 0.0, "passed": False, "error": "no_svg_found"}
    try:
        ET.fromstring(svg)
    except Exception as exc:
        return {"image_path": None, "ssim": 0.0, "iou": 0.0, "fg_l1": 1.0, "l1": 1.0, "score": 0.0, "passed": False, "error": f"invalid_xml:{exc}"}

    ref_path = w23.resolve_repo_path(verifier["ref_png"])
    size = int(verifier.get("render_size", 256))
    pad = int(verifier.get("padding", 16))
    kind = str(verifier.get("kind", "svg_color_render_match"))

    try:
        with tempfile.TemporaryDirectory(prefix="vloop_svg_") as td:
            cand_png = Path(td) / "cand.png"
            w23.render_svg_to_png(svg, cand_png, size=size, padding=pad)
            ssim = w23.compute_ssim(cand_png, ref_path)
            iou = w23.compute_foreground_iou(cand_png, ref_path)
            l1 = w23.compute_l1(cand_png, ref_path)
            ref_arr = w23.load_rgb_float(ref_path)
            cand_arr = w23.load_rgb_float(cand_png)
            fg_mask = (np.max(1.0 - ref_arr, axis=-1) > 0.08) | (np.max(1.0 - cand_arr, axis=-1) > 0.08)
            fg_l1 = float(np.mean(np.abs(cand_arr[fg_mask] - ref_arr[fg_mask]))) if bool(np.any(fg_mask)) else l1
            diag = compute_visual_diagnostics(ref_path, cand_png, include_palette=True)
            make_comparison_png(ref_path, cand_png, out_path, max_panel_dim=size)
    except Exception as exc:
        return {"image_path": None, "ssim": 0.0, "iou": 0.0, "fg_l1": 1.0, "l1": 1.0, "score": 0.0, "passed": False, "error": f"render_error:{exc}"}

    min_ssim = float(verifier.get("min_ssim", 0.90))
    min_iou = float(verifier.get("min_iou", 0.85))
    if kind == "svg_color_render_match" or verifier.get("color_preserving"):
        max_l1 = float(verifier.get("max_l1", 0.04))
        max_fg_l1 = float(verifier.get("max_fg_l1", 0.12))
        passed = (l1 <= max_l1) and (fg_l1 <= max_fg_l1) and (ssim >= min_ssim) and (iou >= min_iou)
        score = (
            0.30 * max(0.0, 1.0 - fg_l1 * 3.0)
            + 0.20 * max(0.0, 1.0 - l1 * 10.0)
            + 0.30 * max(ssim, 0.0)
            + 0.20 * iou
        )
    else:
        passed = (iou >= min_iou) and (ssim >= min_ssim)
        score = 0.5 * iou + 0.5 * max(ssim, 0.0)

    return {
        "image_path": _to_repo_rel_or_abs(out_path),
        "ssim": round(float(ssim), 6),
        "iou": round(float(iou), 6),
        "fg_l1": round(float(fg_l1), 6),
        "l1": round(float(l1), 6),
        "diagnostics": diag,
        "score": round(float(score), 6),
        "passed": bool(passed),
    }


def render_html(
    html_code: str,
    verifier: dict[str, Any],
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Render candidate HTML via headless Chrome, execute DOM checks if configured,
    build a side-by-side comparison PNG (`TARGET | CANDIDATE | 3x DIFF`), and return real measured metrics.
    """
    html = w23.strip_markdown_fences(html_code)
    if not html.strip():
        return {"image_path": None, "ssim": 0.0, "text_f1": 0.0, "dom_checks": {}, "score": 0.0, "passed": False, "error": "empty_html"}

    kind = str(verifier.get("kind", "html_render_and_text"))
    target_key = "target_png" if "target_png" in verifier else "ref_png"
    target_path = w23.resolve_repo_path(verifier[target_key])
    text_key = "target_visible_text" if "target_visible_text" in verifier else "ref_visible_text"
    ref_text = str(verifier.get(text_key, ""))

    w = int(verifier.get("width", 512))
    h = int(verifier.get("height", 384))

    try:
        with tempfile.TemporaryDirectory(prefix="vloop_html_") as td:
            cand_png = Path(td) / "cand.png"
            w23.render_html_to_png(html, cand_png, width=w, height=h)
            ssim = w23.compute_ssim(cand_png, target_path)
            diag = compute_visual_diagnostics(target_path, cand_png, include_palette=True)
            make_comparison_png(target_path, cand_png, out_path, max_panel_dim=320)
    except Exception as exc:
        return {"image_path": None, "ssim": 0.0, "text_f1": 0.0, "dom_checks": {}, "score": 0.0, "passed": False, "error": f"render_error:{exc}"}

    pred_txt = w23.extract_visible_text(html)
    text_f1 = w23.token_f1(pred_txt, ref_text) if ref_text else 1.0

    dom_checks: dict[str, bool] = {}
    dom_error: str | None = None
    has_dom_test = bool(verifier.get("dom_test_js"))
    if has_dom_test:
        dom_res = w23.run_chrome_dom_script(html, verifier["dom_test_js"], width=w, height=h)
        if not dom_res.get("ok"):
            dom_error = str(dom_res.get("error") or "dom_script_failed")
        else:
            raw_checks = (dom_res.get("data") or {}).get("checks") or {}
            if not raw_checks:
                dom_error = "no_checks_returned"
            else:
                dom_checks = {str(k): bool(val) for k, val in raw_checks.items()}

    if kind == "html_rich_render_and_dom":
        min_ssim = float(verifier.get("min_ssim", 0.85))
        min_text_f1 = float(verifier.get("min_text_f1", 0.92))
        if dom_error or not dom_checks:
            passed = False
            score = 0.0
        else:
            n_pass = sum(1 for val in dom_checks.values() if val)
            dom_rate = n_pass / len(dom_checks)
            passed = (ssim >= min_ssim) and (text_f1 >= min_text_f1) and (n_pass == len(dom_checks))
            score = 0.40 * max(ssim, 0.0) + 0.20 * text_f1 + 0.40 * dom_rate
    elif kind == "html_messy_debug":
        min_ssim = float(verifier.get("min_ssim", 0.95))
        min_text_f1 = float(verifier.get("min_text_f1", 0.95))
        if dom_error or not dom_checks:
            passed = False
            score = 0.0
        else:
            n_pass = sum(1 for val in dom_checks.values() if val)
            dom_rate = n_pass / len(dom_checks)
            passed = (ssim >= min_ssim) and (text_f1 >= min_text_f1) and (n_pass == len(dom_checks))
            score = 0.45 * max(ssim, 0.0) + 0.15 * text_f1 + 0.40 * dom_rate
    elif kind == "html_visual_bugfix":
        min_ssim = float(verifier.get("min_ssim", 0.98))
        passed = (ssim >= min_ssim) and (text_f1 >= 0.95)
        score = 0.70 * max(ssim, 0.0) + 0.30 * text_f1
    else:
        min_ssim = float(verifier.get("min_ssim", 0.85))
        min_text_f1 = float(verifier.get("min_text_f1", 0.92))
        dom_ok = (not has_dom_test) or (not dom_error and bool(dom_checks) and all(dom_checks.values()))
        passed = (ssim >= min_ssim) and (text_f1 >= min_text_f1) and dom_ok
        score = 0.60 * max(ssim, 0.0) + 0.40 * text_f1

    res: dict[str, Any] = {
        "image_path": _to_repo_rel_or_abs(out_path),
        "ssim": round(float(ssim), 6),
        "text_f1": round(float(text_f1), 6),
        "dom_checks": dom_checks,
        "diagnostics": diag,
        "score": round(float(score), 6),
        "passed": bool(passed),
    }
    if dom_error is not None:
        res["dom_error"] = dom_error
    return res


def _pick_iso_and_front_views(
    views_spec: list[tuple[str, float, float, float]],
) -> list[str]:
    names = [v[0] for v in views_spec]
    chosen: list[str] = []
    for target_name in ("iso", "front"):
        for n in names:
            if n.lower() == target_name and n not in chosen:
                chosen.append(n)
                break
    for n in names:
        if len(chosen) >= 2:
            break
        if n not in chosen:
            chosen.append(n)
    return chosen


def render_3d(
    python_code: str,
    verifier: dict[str, Any],
    *,
    out_path: Path,
    _cached_gt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute candidate 3D CSG/SDF Python code via `wave24_3d_lib`, render ISO+FRONT views
    side-by-side with target (`TARGET | CAND | 3x DIFF`), and return `mean_ssim`, `mean_iou`, `occ_iou`, `passed`.
    """
    kind = str(verifier.get("kind", "cad_csg_multiview"))
    if kind == "cad_edit_multiview":
        orig_code = str(verifier.get("source_code", "")).strip()
        if w24.strip_markdown_fences(python_code).strip() == orig_code:
            return {
                "image_path": None,
                "mean_ssim": 0.0,
                "novel_ssim": 0.0,
                "mean_iou": 0.0,
                "occ_iou": 0.0,
                "score": 0.0,
                "passed": False,
                "error": "unedited_copy",
            }

    try:
        pred_sdf = w24.eval_csg_sdf(python_code)
        probe = pred_sdf(torch.zeros((2, 3), dtype=torch.float32))
        if not isinstance(probe, torch.Tensor) or probe.numel() != 2 or not torch.isfinite(probe).all():
            return {
                "image_path": None,
                "mean_ssim": 0.0,
                "novel_ssim": 0.0,
                "mean_iou": 0.0,
                "occ_iou": 0.0,
                "score": 0.0,
                "passed": False,
                "error": "invalid_sdf_output",
            }
    except Exception as exc:
        return {
            "image_path": None,
            "mean_ssim": 0.0,
            "novel_ssim": 0.0,
            "mean_iou": 0.0,
            "occ_iou": 0.0,
            "score": 0.0,
            "passed": False,
            "error": f"exec_error:{type(exc).__name__}:{exc}",
        }

    views_spec: list[tuple[str, float, float, float]] = [
        (str(it[0]), float(it[1]), float(it[2]), float(it[3])) for it in verifier["eval_views"]
    ]
    render_size = int(verifier.get("render_size", 192))
    base_color = tuple(float(c) for c in verifier.get("base_color", [0.35, 0.56, 0.78]))

    if _cached_gt is not None and "gt_sdf" in _cached_gt and "gt_views" in _cached_gt:
        gt_sdf = _cached_gt["gt_sdf"]
        gt_views = _cached_gt["gt_views"]
    else:
        gt_sdf = w24.eval_csg_sdf(verifier["gt_code"])
        gt_views = w24.render_sdf_multiview(gt_sdf, views_spec, size=render_size, base_color=base_color)
        if _cached_gt is not None:
            _cached_gt["gt_sdf"] = gt_sdf
            _cached_gt["gt_views"] = gt_views

    try:
        pred_views = w24.render_sdf_multiview(pred_sdf, views_spec, size=render_size, base_color=base_color)
    except Exception as exc:
        return {
            "image_path": None,
            "mean_ssim": 0.0,
            "novel_ssim": 0.0,
            "mean_iou": 0.0,
            "occ_iou": 0.0,
            "score": 0.0,
            "passed": False,
            "error": f"render_error:{type(exc).__name__}:{exc}",
        }

    mv = w24.multiview_ssim_and_iou(pred_views, gt_views)
    occ_grid = int(verifier.get("occ_grid", 26))
    occ_bound = float(verifier.get("occ_bound", 1.35))
    occ_iou = w24.sdf_occupancy_iou(pred_sdf, gt_sdf, grid_n=occ_grid, bound=occ_bound)
    novel_key = str(verifier.get("novel_view_name", views_spec[-1][0]))
    novel_ssim = float(mv["per_view"][novel_key]["ssim"])

    extra: dict[str, Any] = {}
    chamfer_ok = True
    if kind == "sdf_program_multiview":
        if _cached_gt is not None and "gt_pts" in _cached_gt:
            pts_g = _cached_gt["gt_pts"]
        else:
            pts_g = w24.sdf_surface_points(gt_sdf, grid_n=28, bound=occ_bound)
            if _cached_gt is not None:
                _cached_gt["gt_pts"] = pts_g
        pts_p = w24.sdf_surface_points(pred_sdf, grid_n=28, bound=occ_bound)
        cd = w24.chamfer_distance_3d(pts_p, pts_g)
        extra["chamfer_3d"] = round(float(cd), 6)
        chamfer_ok = cd <= float(verifier.get("max_chamfer", 0.06))

    # Build ISO + FRONT side-by-side comparison PNG
    display_keys = _pick_iso_and_front_views(views_spec)
    view_pairs = [(vk, gt_views[vk], pred_views[vk]) for vk in display_keys]
    make_multiview_comparison_png(view_pairs, out_path, max_panel_dim=render_size)
    primary_vk = display_keys[0]
    diag = compute_visual_diagnostics(gt_views[primary_vk], pred_views[primary_vk], include_palette=False)

    min_ssim = float(verifier.get("min_ssim", 0.90))
    min_novel = float(verifier.get("min_novel_ssim", 0.88))
    min_iou = float(verifier.get("min_iou", 0.82))
    min_occ = float(verifier.get("min_occ_iou", 0.78))
    passed = (
        mv["mean_ssim"] >= min_ssim
        and novel_ssim >= min_novel
        and mv["mean_iou"] >= min_iou
        and occ_iou >= min_occ
        and chamfer_ok
    )
    score = 0.35 * max(mv["mean_ssim"], 0.0) + 0.25 * max(novel_ssim, 0.0) + 0.20 * mv["mean_iou"] + 0.20 * occ_iou
    if kind == "sdf_program_multiview" and "chamfer_3d" in extra:
        c_score = max(0.0, 1.0 - extra["chamfer_3d"] / 0.15)
        score = 0.85 * score + 0.15 * c_score

    return {
        "image_path": _to_repo_rel_or_abs(out_path),
        "mean_ssim": round(float(mv["mean_ssim"]), 6),
        "novel_ssim": round(float(novel_ssim), 6),
        "mean_iou": round(float(mv["mean_iou"]), 6),
        "occ_iou": round(float(occ_iou), 6),
        "per_view": mv["per_view"],
        "diagnostics": diag,
        "score": round(float(score), 6),
        "passed": bool(passed),
        **extra,
    }


def render_pose(
    pose_json: str | dict[str, Any],
    verifier: dict[str, Any],
    *,
    out_path: Path,
    _cached_mesh: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-render real OSS 3D mesh at predicted rigid pose via `wave24_3d_lib`,
    build side-by-side (`TARGET | CANDIDATE | 3x DIFF`) PNG, and return `ssim`, `iou`, `passed`.
    """
    try:
        pred = pose_json if isinstance(pose_json, dict) else w24.extract_json_payload(str(pose_json))
        rx = float(pred["rx_deg"])
        ry = float(pred["ry_deg"])
        rz = float(pred["rz_deg"])
        tx = float(pred["tx"])
        ty = float(pred["ty"])
        tz = float(pred["tz"])
        sc = float(pred["scale"])
        if not all(math.isfinite(val) for val in (rx, ry, rz, tx, ty, tz, sc)) or sc <= 0.0:
            raise ValueError("Non-finite pose parameter or non-positive scale")
    except Exception as exc:
        return {"image_path": None, "ssim": 0.0, "iou": 0.0, "score": 0.0, "passed": False, "error": f"pose_parse_error:{exc}"}

    if _cached_mesh is not None and "V" in _cached_mesh and "F" in _cached_mesh:
        V_base, F_base = _cached_mesh["V"], _cached_mesh["F"]
    else:
        mesh_path = w24.resolve_repo_path(verifier["mesh_obj"])
        V_base, F_base = w24.load_obj(mesh_path)
        if _cached_mesh is not None:
            _cached_mesh["V"] = V_base
            _cached_mesh["F"] = F_base

    V_pred = w24.apply_pose_to_vertices(V_base, rx_deg=rx, ry_deg=ry, rz_deg=rz, tx=tx, ty=ty, tz=tz, scale=sc)
    cam = verifier["camera"]
    size = int(verifier.get("render_size", 256))
    base_color = tuple(float(c) for c in verifier.get("base_color", [0.35, 0.56, 0.78]))
    pred_img = w24.render_mesh_view(
        V_pred,
        F_base,
        azim_deg=float(cam["azim_deg"]),
        elev_deg=float(cam["elev_deg"]),
        dist=float(cam["dist"]),
        size=size,
        base_color=base_color,
    )
    gt_path = w24.resolve_repo_path(verifier["target_png"])
    ssim = w24.compute_ssim(pred_img, gt_path)
    iou = w24.compute_silhouette_iou(pred_img, gt_path)
    diag = compute_visual_diagnostics(gt_path, pred_img, include_palette=False)
    make_comparison_png(gt_path, pred_img, out_path, max_panel_dim=size)

    passed = ssim >= float(verifier.get("min_ssim", 0.88)) and iou >= float(verifier.get("min_iou", 0.82))
    score = 0.6 * max(ssim, 0.0) + 0.4 * iou
    return {
        "image_path": _to_repo_rel_or_abs(out_path),
        "ssim": round(float(ssim), 6),
        "iou": round(float(iou), 6),
        "diagnostics": diag,
        "score": round(float(score), 6),
        "passed": bool(passed),
    }


def verify_final_answer(row: dict[str, Any], prediction: str) -> dict[str, Any]:
    """Deterministically grade a final answer string using the row's verifier."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind in _WAVE23B_KINDS:
        return w23b.verify_prediction_23b(row, prediction)
    if kind in _WAVE24_KINDS:
        return w24.verify_3d_prediction(row, prediction)
    return w23.verify_prediction(row, prediction)


# ---------------------------------------------------------------------------
# Stateful Multi-Turn Visual-Feedback Environment (`VisualLoopEnv`)
# ---------------------------------------------------------------------------

@dataclass
class VisualStepResult:
    """Result returned by `VisualLoopEnv.step(...)`."""

    done: bool
    reward: float
    passed: bool
    turn: int
    is_tool_call: bool
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)


class VisualLoopEnv:
    """Multi-turn visual-feedback tool environment for SVG, HTML, 3D CSG/SDF, and 3D Pose tasks.

    Designed for both Wave 25 trajectory generation and Stage 17 live multi-turn RL / evaluation.
    """

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | str | None = None,
        max_turns: int = 4,
        obs_role: str = "tool",
        file_prefix: str | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.row = row
        self.verifier: dict[str, Any] = dict(row["verifier"])
        self.expected_tool = tool_name_for_row(row)
        self.max_turns = int(max_turns)
        self.obs_role = str(obs_role)
        self.file_prefix = file_prefix or re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row.get("id", "task")))

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="visual_loop_")
            self.artifact_dir = Path(self._temp_dir_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self._cache_3d: dict[str, Any] = {}
        self._cache_mesh: dict[str, Any] = {}

        self.turn: int = 0
        self.done: bool = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[VisualStepResult] = []
        self._seen_tool_payloads: set[str] = set()
        self.reset()

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def __enter__(self) -> VisualLoopEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        """Reset turn state and return initial conversation prompt messages (`[system, user]`)."""
        self.turn = 0
        self.done = False
        self.history = []
        self._seen_tool_payloads = set()
        src_msgs = self.row.get("messages") or []
        if len(src_msgs) >= 2 and src_msgs[0].get("role") == "system" and src_msgs[1].get("role") == "user":
            self.messages = [dict(src_msgs[0]), dict(src_msgs[1])]
        else:
            self.messages = []
        return list(self.messages)

    def _next_diff_path(self, tool_name: str) -> Path:
        return self.artifact_dir / f"{self.file_prefix}__t{self.turn}_{tool_name}.png"

    def render_svg(self, svg_code: str, *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path("render_svg")
        return render_svg(svg_code, self.verifier, out_path=target_out)

    def render_html(self, html_code: str, *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path("render_html")
        return render_html(html_code, self.verifier, out_path=target_out)

    def render_3d(self, python_code: str, *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path("render_3d")
        return render_3d(python_code, self.verifier, out_path=target_out, _cached_gt=self._cache_3d)

    def render_pose(self, pose_json: str | dict[str, Any], *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path("render_pose")
        return render_pose(pose_json, self.verifier, out_path=target_out, _cached_mesh=self._cache_mesh)

    def _dispatch_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in VISUAL_TOOL_SPECS:
            return {
                "image_path": None,
                "passed": False,
                "score": 0.0,
                "error": f"unknown_tool:{tool_name}; expected {self.expected_tool}",
            }
        if tool_name != self.expected_tool:
            return {
                "image_path": None,
                "passed": False,
                "score": 0.0,
                "error": f"wrong_tool_for_task:{tool_name}; expected {self.expected_tool}",
            }
        if tool_name == "render_svg":
            code = arguments.get("svg_code") or arguments.get("code") or arguments.get("svg") or ""
            return self.render_svg(str(code))
        if tool_name == "render_html":
            code = arguments.get("html_code") or arguments.get("code") or arguments.get("html") or ""
            return self.render_html(str(code))
        if tool_name == "render_3d":
            code = arguments.get("python_code") or arguments.get("code") or arguments.get("python") or ""
            return self.render_3d(str(code))
        if tool_name == "render_pose":
            pose_arg = arguments.get("pose_json")
            if pose_arg is None:
                if "pose" in arguments:
                    pose_arg = arguments["pose"]
                elif "rx_deg" in arguments:
                    pose_arg = arguments
                else:
                    pose_arg = ""
            return self.render_pose(pose_arg)
        raise AssertionError(f"Unhandled tool: {tool_name}")

    def _build_assistant_message(self, tool_call_or_final: Any, thinking: str | None) -> dict[str, Any]:
        if isinstance(tool_call_or_final, dict) and tool_call_or_final.get("role") == "assistant":
            return dict(tool_call_or_final)
        if isinstance(tool_call_or_final, dict) and ("name" in tool_call_or_final or "tool" in tool_call_or_final):
            tname = str(tool_call_or_final.get("name") or tool_call_or_final.get("tool"))
            targs = tool_call_or_final.get("arguments", tool_call_or_final.get("args", {}))
            text = format_tool_call(tname, dict(targs or {}))
        elif isinstance(tool_call_or_final, list):
            return {"role": "assistant", "content": list(tool_call_or_final)}
        else:
            text = str(tool_call_or_final)

        if thinking is not None:
            return {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking.strip()},
                    {"type": "text", "text": text},
                ],
            }
        return {"role": "assistant", "content": text}

    def _build_observation_message(self, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        img_path = result.get("image_path")
        if img_path:
            parts.append({"type": "image_path", "path": str(img_path)})
        rem = max(0, self.max_turns - self.turn)
        payload = {
            "tool": tool_name,
            "turn": self.turn,
            "remaining_turns": rem,
            **{k: v for k, v in result.items() if k != "image_path"},
        }
        if img_path:
            payload["comparison_layout"] = (
                "rows=ISO,FRONT; cols=TARGET|CAND|3x_DIFF"
                if tool_name == "render_3d"
                else "cols=TARGET|CANDIDATE|3x_DIFF"
            )
        if result.get("passed"):
            payload["hint"] = "Verification SUCCEEDED! Emit your final answer now with no `<tool_call>`."
        elif rem == 1:
            payload["hint"] = "FINAL TURN NEXT: submit your best final answer directly with no `<tool_call>`."
        parts.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
        return {"role": self.obs_role, "content": parts}

    def step(
        self,
        tool_call_or_final: str | dict[str, Any] | list[dict[str, Any]],
        *,
        thinking: str | None = None,
    ) -> VisualStepResult:
        """Advance the visual-feedback environment by one assistant turn.

        - If `tool_call_or_final` invokes one of the 4 visual tools, executes the renderer,
          saves the side-by-side diff PNG, appends the assistant + tool observation messages,
          and returns `done = (turn >= max_turns)`.
        - If `tool_call_or_final` is a final answer (no `<tool_call>`), runs the deterministic
          verifier, sets `done = True`, and returns the final reward (`1.0` if passed else graded score).
        """
        if self.done:
            raise RuntimeError("VisualLoopEnv episode is already done; call reset() before stepping again.")

        self.turn += 1
        asst_msg = self._build_assistant_message(tool_call_or_final, thinking)
        self.messages.append(asst_msg)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_error: str | None = None
        try:
            parsed_call = parse_tool_call(tool_call_or_final)
        except Exception as exc:
            parse_error = f"malformed_tool_call:{exc}"

        if parse_error is not None:
            tool_res = {"image_path": None, "passed": False, "score": 0.0, "error": parse_error}
            obs_msg = self._build_observation_message(self.expected_tool, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            step_res = VisualStepResult(
                done=self.done,
                reward=0.0,
                passed=False,
                turn=self.turn,
                is_tool_call=True,
                tool_name=None,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        if parsed_call is not None:
            tool_name, arguments = parsed_call
            sig = json.dumps({"t": tool_name, "a": arguments}, sort_keys=True, ensure_ascii=False)
            is_dup = sig in self._seen_tool_payloads
            self._seen_tool_payloads.add(sig)
            tool_res = self._dispatch_tool(tool_name, arguments)
            if is_dup and not tool_res.get("passed"):
                tool_res = {
                    **tool_res,
                    "duplicate_attempt": True,
                    "warning": "Identical candidate submitted again; make a concrete change or emit your final answer.",
                }
            obs_msg = self._build_observation_message(tool_name, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            passed = bool(tool_res.get("passed"))
            reward = float(tool_res.get("score", 0.0)) if self.done else 0.0
            step_res = VisualStepResult(
                done=self.done,
                reward=reward,
                passed=passed,
                turn=self.turn,
                is_tool_call=True,
                tool_name=tool_name,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        # Final answer turn -> deterministic verification!
        final_text = _extract_text_from_message_or_str(asst_msg)
        ver = verify_final_answer(self.row, final_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 0.0))
        self.done = True
        step_res = VisualStepResult(
            done=True,
            reward=score,
            passed=passed,
            turn=self.turn,
            is_tool_call=False,
            tool_name=None,
            tool_result={},
            observation_message=None,
            metrics=ver,
            messages=list(self.messages),
        )
        self.history.append(step_res)
        return step_res
