#!/usr/bin/env python3
"""Build Wave 25: Multi-Turn Visual-Feedback Tool Loop Dataset (100% Real OSS).

Constructs genuine 2-turn and 3-turn visual-feedback refinement trajectories across all
4 visual inspection tools (`render_svg`, `render_html`, `render_3d`, `render_pose`) by
executing every intermediate draft through `VisualLoopEnv`:
  - Train (`runs/wave25-visual-loop/train.jsonl`, 120 rows = 30 per tool track)
    sourced strictly from `runs/wave23-web-vision/`, `runs/wave23b-web-vision-diverse/`,
    and `runs/wave24-3d-modeling/`.
  - Eval (`runs/wave25-visual-loop/eval.jsonl`, 40 rows = 10 per tool track)
    sourced strictly from repo-disjoint `runs/web-vision-bench-v1/` and
    `runs/3d-model-bench-v1/`.

Runs full deterministic verification & audits:
  1. 100% deterministic self-verification on every final answer
  2. Strict 0-repo-overlap audit between train and eval
  3. Negative check confirming 100% of unrefined Turn-1 drafts are rejected
  4. Local `TmlV0Renderer` multi-turn `ImageChunk` tokenization dry-run
     (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, max_ctx=65536, zero API calls)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_web_vision_lib as w23  # noqa: E402
import wave23b_verifiers as w23b  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402
from tinker_multimodal.visual_loop import (  # noqa: E402
    VisualLoopEnv,
    format_tool_call,
    format_tool_contract,
    parse_tool_call,
    tool_name_for_row,
    verify_final_answer,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
OUT_DIR = REPO_ROOT / "runs" / "wave25-visual-loop"

SYSTEM_PROMPT = (
    "You are a multimodal engineering assistant equipped with real visual inspection tools. "
    "Examine the target image(s) carefully, test your draft with the specified render tool, "
    "inspect the returned `TARGET | CANDIDATE | 3x DIFF` comparison image and measured metrics, "
    "diagnose concrete visual or behavioral discrepancies in your thinking, and iteratively "
    "refine until every visual and functional requirement matches cleanly. "
    "When calling a tool, emit ONLY `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>`. "
    "When ready to submit your final solution, emit ONLY the clean verified code/JSON with no `<tool_call>`."
)


# ---------------------------------------------------------------------------
# Helpers: source loading & repo-stratified selection
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_gold_text(row: dict[str, Any]) -> str:
    content = row["messages"][-1]["content"]
    if isinstance(content, list):
        parts = [str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_user_text(row: dict[str, Any]) -> str:
    content = row["messages"][1]["content"]
    if isinstance(content, list):
        parts = [str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(parts).strip()
    return str(content).strip()


def _round_robin_by_repo(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically pick `count` rows stratified round-robin across `oss_repo`."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_repo[str(r.get("oss_repo") or "unknown")].append(r)
    rng = random.Random(seed)
    repos = sorted(by_repo.keys())
    rng.shuffle(repos)
    for repo in repos:
        by_repo[repo].sort(key=lambda x: str(x.get("id", "")))
        rng.shuffle(by_repo[repo])

    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        progressed = False
        for repo in repos:
            if by_repo[repo]:
                selected.append(by_repo[repo].pop(0))
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    return selected


# ---------------------------------------------------------------------------
# Realistic Perturbation Engines (4 Tracks)
# ---------------------------------------------------------------------------

def _shift_hex_color(hex_str: str, mode: int) -> str:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if mode % 3 == 0:
        # Channel rotation (visible hue shift: e.g. warm yellow/red -> cool cyan/blue)
        nr, ng, nb = b, r, g
    elif mode % 3 == 1:
        # Invert chroma channels while staying saturated
        nr, ng, nb = 255 - r, int(g * 0.55), 255 - b
    else:
        # Strong cool-to-warm / luminance shift
        nr, ng, nb = min(255, int(g * 0.6 + 90)), max(0, int(b * 0.5)), max(0, int(r * 0.45))
    if abs(nr - r) + abs(ng - g) + abs(nb - b) < 80:
        nr, ng, nb = (r + 120) % 256, (g + 160) % 256, (b + 90) % 256
    return f"#{nr:02X}{ng:02X}{nb:02X}"


def _svg_viewbox_dims(svg_markup: str) -> tuple[float, float, float, float]:
    m = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', svg_markup, flags=re.I)
    if m:
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", m.group(1))]
        if len(nums) >= 4 and nums[2] > 0 and nums[3] > 0:
            return nums[0], nums[1], nums[2], nums[3]
    return 0.0, 0.0, 24.0, 24.0


def _svg_wrap_inner_transform(svg_markup: str, transform_expr: str) -> str:
    open_m = re.search(r"<svg\b[^>]*>", svg_markup, flags=re.I | re.S)
    close_idx = svg_markup.lower().rfind("</svg>")
    if not open_m or close_idx < 0:
        return svg_markup
    head = svg_markup[: open_m.end()]
    body = svg_markup[open_m.end() : close_idx]
    tail = svg_markup[close_idx:]
    return f'{head}<g transform="{transform_expr}">{body}</g>{tail}'


def _svg_perturb_colors(svg_markup: str, variant: int) -> tuple[str, str]:
    hexes = list(dict.fromkeys(re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", svg_markup)))
    if hexes:
        # Shift up to 4 dominant hex colors
        mapping = {hx: _shift_hex_color(hx, variant + i) for i, hx in enumerate(hexes[:4])}
        out = svg_markup
        for old_hx, new_hx in mapping.items():
            out = re.sub(re.escape(old_hx) + r"(?![0-9a-fA-F])", new_hx, out)
        sample_pairs = ", ".join(f"{k}->{v}" for k, v in list(mapping.items())[:2])
        return out, f"shifted fill/stroke palette ({sample_pairs})"

    # Outline / currentColor icon: change stroke color & stroke-width
    if re.search(r'stroke\s*=\s*["\']currentColor["\']', svg_markup, flags=re.I):
        out = re.sub(r'stroke\s*=\s*["\']currentColor["\']', 'stroke="#E11D48"', svg_markup, flags=re.I)
        out = re.sub(r'stroke-width\s*=\s*["\'][^"\']+["\']', 'stroke-width="3.6"', out, flags=re.I)
        return out, "wrong stroke color (#E11D48 instead of currentColor) and over-thick stroke-width (3.6)"
    if re.search(r'fill\s*=\s*["\']currentColor["\']', svg_markup, flags=re.I):
        out = re.sub(r'fill\s*=\s*["\']currentColor["\']', 'fill="#2563EB"', svg_markup, flags=re.I)
        return out, "wrong fill color (#2563EB instead of currentColor)"
    # Fallback: set root stroke/fill tint
    out = re.sub(r"<svg\b", '<svg fill="#DC2626" stroke="#DC2626"', svg_markup, count=1, flags=re.I)
    return out, "injected incorrect root color tint (#DC2626)"


def _svg_perturb_geometry(svg_markup: str, variant: int, strength: float = 1.0) -> tuple[str, str]:
    x0, y0, vw, vh = _svg_viewbox_dims(svg_markup)
    cx, cy = x0 + 0.5 * vw, y0 + 0.5 * vh
    if variant % 3 == 0:
        dx = round(vw * 0.14 * strength, 2)
        dy = round(-vh * 0.11 * strength, 2)
        sc = round(max(0.65, 1.0 - 0.18 * strength), 3)
        tx = f"translate({dx} {dy}) translate({cx:.2f} {cy:.2f}) scale({sc}) translate({-cx:.2f} {-cy:.2f})"
        desc = f"geometry offset by ({dx:+.2f}, {dy:+.2f}) and under-scaled to {sc:.2f}x"
    elif variant % 3 == 1:
        ang = round((18.0 if variant % 2 == 0 else -22.0) * strength, 1)
        dx = round(-vw * 0.08 * strength, 2)
        tx = f"translate({dx} 0) rotate({ang} {cx:.2f} {cy:.2f})"
        desc = f"unwanted {ang:+.1f} deg rotation and horizontal drift ({dx:+.2f})"
    else:
        sx = round(max(0.62, 1.0 - 0.24 * strength), 3)
        sy = round(min(1.22, 1.0 + 0.12 * strength), 3)
        dy = round(vh * 0.10 * strength, 2)
        tx = f"translate(0 {dy}) translate({cx:.2f} {cy:.2f}) scale({sx} {sy}) translate({-cx:.2f} {-cy:.2f})"
        desc = f"non-uniform aspect distortion (scaleX={sx:.2f}, scaleY={sy:.2f}) and vertical shift ({dy:+.2f})"
    return _svg_wrap_inner_transform(svg_markup, tx), desc


def build_svg_drafts(row: dict[str, Any], gold_svg: str, idx: int, three_turn: bool) -> list[tuple[str, str]]:
    """Return list of `(draft_svg, defect_desc)` turns prior to the final gold turn."""
    svg = w23.extract_svg_block(gold_svg) or gold_svg
    is_color = str(row["verifier"].get("kind", "")) == "svg_color_render_match" or bool(
        row["verifier"].get("color_preserving")
    )
    if three_turn:
        if is_color:
            # Turn 1: geometry + color defect; Turn 2: fix geometry, keep color defect
            color_only, color_desc = _svg_perturb_colors(svg, idx)
            both, geom_desc = _svg_perturb_geometry(color_only, idx, strength=1.15)
            return [
                (both, f"{geom_desc}; {color_desc}"),
                (color_only, f"remaining {color_desc}"),
            ]
        # Monochrome/outline SVG: Turn 1 large rotation+scale+shift; Turn 2 smaller translation drift
        small_shift, small_desc = _svg_perturb_geometry(svg, 0, strength=0.65)
        big_shift, big_desc = _svg_perturb_geometry(small_shift, 1, strength=1.25)
        return [
            (big_shift, f"{big_desc}; {small_desc}"),
            (small_shift, f"rotation fixed, but remaining {small_desc}"),
        ]
    # 2-turn: alternate between color-shift (for color SVGs) and geometry-shift
    if is_color and idx % 2 == 0:
        d1, desc1 = _svg_perturb_colors(svg, idx)
        return [(d1, desc1)]
    d1, desc1 = _svg_perturb_geometry(svg, idx, strength=1.0)
    return [(d1, desc1)]


# --- Track 2: HTML perturbations ---

_CSS_DEFECTS: list[tuple[str, str]] = [
    (
        "body { padding-left: 72px !important; transform: scale(0.91); transform-origin: top left; } "
        "main, section, header, article, nav, table, form { border-radius: 0 !important; }",
        "erroneous 72px left offset and 0.91x scale compression shifting layout bounds",
    ),
    (
        "html, body { background: #1e1b4b !important; color: #fde68a !important; } "
        "h1, h2, h3, p, a, button, th, td { color: #fde68a !important; }",
        "mismatched background (#1e1b4b) and foreground typography color (#fde68a)",
    ),
    (
        "body { display: flex !important; flex-direction: column-reverse !important; align-items: flex-end !important; gap: 28px !important; }",
        "inverted flex-direction (column-reverse) and right-aligned container layout",
    ),
    (
        "body { margin-top: 64px !important; letter-spacing: 2.5px !important; line-height: 2.1 !important; } "
        "button, a, .btn, [role='button'] { background: #dc2626 !important; color: #ffffff !important; }",
        "inflated top margin (64px), exaggerated line-height/letter-spacing, and mismatched red CTA accents",
    ),
]


def _html_inject_css(html: str, css_rule: str) -> str:
    tag = f"\n/* draft-style-override */\n{css_rule}\n"
    idx = html.lower().rfind("</style>")
    if idx >= 0:
        return html[:idx] + tag + html[idx:]
    hidx = html.lower().rfind("</head>")
    if hidx >= 0:
        return html[:hidx] + f"<style>{tag}</style>" + html[hidx:]
    return f"<style>{tag}</style>\n" + html


def _html_break_script(html: str) -> tuple[str, str]:
    """Break/omit interactive DOM script cleanly while keeping valid HTML."""
    m = re.search(r"<script\b[^>]*>.*?</script>", html, flags=re.S | re.I)
    if m:
        broken = html[: m.start()] + "<script>/* draft: interactive event listeners not wired yet */</script>" + html[m.end() :]
        return broken, "missing interactive DOM `<script>` event listeners and state transitions"
    return html, "missing interactive DOM script"


def _extract_prompt_buggy_html(user_text: str) -> str | None:
    m = re.search(r"```html\s*\n(.*?)\n```", user_text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def build_html_drafts(row: dict[str, Any], gold_html: str, idx: int, three_turn: bool) -> list[tuple[str, str]]:
    kind = str(row["verifier"]["kind"])
    has_dom = bool(row["verifier"].get("dom_test_js"))
    css_rule_a, css_desc_a = _CSS_DEFECTS[idx % len(_CSS_DEFECTS)]
    css_rule_b, css_desc_b = _CSS_DEFECTS[(idx + 1) % len(_CSS_DEFECTS)]

    if kind == "html_messy_debug":
        # Often has a broken prompt HTML; construct realistic partial-fix steps
        broken_script_html, js_desc = _html_break_script(gold_html)
        if three_turn:
            # Turn 1: still has CSS override AND broken script; Turn 2: fixes CSS, still missing JS handler
            both = _html_inject_css(broken_script_html, css_rule_a)
            return [
                (both, f"{css_desc_a}; {js_desc}"),
                (broken_script_html, f"visual layout fixed, but {js_desc}"),
            ]
        # 2-turn: either broken CSS+JS or broken JS alone
        if idx % 2 == 0:
            return [(_html_inject_css(broken_script_html, css_rule_a), f"{css_desc_a}; {js_desc}")]
        return [(broken_script_html, js_desc)]

    if has_dom:
        # html_rich_render_and_dom
        broken_js, js_desc = _html_break_script(gold_html)
        if three_turn:
            both = _html_inject_css(broken_js, css_rule_a)
            return [
                (both, f"{css_desc_a}; {js_desc}"),
                (broken_js, f"CSS layout now aligns with target, but {js_desc}"),
            ]
        if idx % 2 == 0:
            return [(_html_inject_css(gold_html, css_rule_a), css_desc_a)]
        return [(broken_js, js_desc)]

    # Visual-only HTML (html_render_and_text / html_visual_bugfix)
    if three_turn:
        d2 = _html_inject_css(gold_html, css_rule_b)
        d1 = _html_inject_css(d2, css_rule_a)
        return [
            (d1, f"{css_desc_a}; {css_desc_b}"),
            (d2, f"remaining {css_desc_b}"),
        ]
    return [(_html_inject_css(gold_html, css_rule_a), css_desc_a)]


# --- Track 3: 3D CSG / SDF perturbations ---

def _perturb_3d_numeric_dims(code: str, factor: float) -> tuple[str, list[str]]:
    """Scale 1-2 safe non-zero float dimensions in 3D CSG/SDF code without breaking syntax."""
    changes: list[str] = []
    # Match floats like 0.43, 1.25 (avoid integers like 0, 1, 2, axis indices, or powers)
    pat = re.compile(r"(?<![A-Za-z0-9_])(\d+\.\d+)(?![A-Za-z0-9_])")
    matches = list(pat.finditer(code))
    picked: list[tuple[int, int, str, str]] = []
    for m in matches:
        val = float(m.group(1))
        if 0.08 <= val <= 1.2:
            # Skip tiny epsilons or clamping bounds like 0.0 / 1.0 / 1e-4
            if abs(val - 1.0) < 1e-6 or abs(val - 0.5) < 1e-6:
                continue
            new_val = round(val * factor, 3)
            if abs(new_val - val) >= 0.04:
                picked.append((m.start(1), m.end(1), m.group(1), f"{new_val:.3f}"))
                if len(picked) >= 2:
                    break
    if not picked:
        # Fallback: include 0.5 or 1.0 floats
        for m in matches:
            val = float(m.group(1))
            if 0.05 <= val <= 1.5:
                new_val = round(val * factor, 3)
                picked.append((m.start(1), m.end(1), m.group(1), f"{new_val:.3f}"))
                if len(picked) >= 2:
                    break
    if not picked:
        return code, changes

    out = code
    for start, end, old_s, new_s in reversed(picked):
        out = out[:start] + new_s + out[end:]
        changes.append(f"{old_s}->{new_s}")
    return out, changes


def _wrap_3d_transform(code: str, *, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0, rz: float = 0.0, sc: float = 1.0) -> str:
    """Apply a clean spatial transform wrapper to either `build_model()` or `sdf(p)`."""
    src = w24.strip_markdown_fences(code)
    if re.search(r"^\s*def\s+build_model\s*\(", src, flags=re.M):
        renamed = re.sub(r"(\bdef\s+)build_model(\s*\()", r"\1_draft_base_model\2", src, count=1)
        body = "    m = _draft_base_model()\n"
        if abs(sc - 1.0) > 1e-4:
            body += f"    m = scale(m, {sc:.3f})\n"
        if abs(rz) > 1e-3:
            body += f"    m = rotate(m, 0.0, 0.0, {rz:.1f})\n"
        if any(abs(v) > 1e-4 for v in (tx, ty, tz)):
            body += f"    m = translate(m, ({tx:.3f}, {ty:.3f}, {tz:.3f}))\n"
        body += "    return m\n"
        return renamed.rstrip() + "\n\ndef build_model():\n" + body

    if re.search(r"^\s*def\s+sdf\s*\(", src, flags=re.M):
        renamed = re.sub(r"(\bdef\s+)sdf(\s*\()", r"\1_draft_base_sdf\2", src, count=1)
        rad = math.radians(-rz)
        c_a, s_a = math.cos(rad), math.sin(rad)
        lines = [
            renamed.rstrip(),
            "",
            "def sdf(p):",
            f"    q = p - torch.tensor([{tx:.3f}, {ty:.3f}, {tz:.3f}], dtype=p.dtype, device=p.device)",
        ]
        if abs(rz) > 1e-3:
            lines.append(
                f"    qx = q[..., 0] * {c_a:.6f} - q[..., 1] * {s_a:.6f}\n"
                f"    qy = q[..., 0] * {s_a:.6f} + q[..., 1] * {c_a:.6f}\n"
                "    q = torch.stack([qx, qy, q[..., 2]], dim=-1)"
            )
        if abs(sc - 1.0) > 1e-4:
            lines.append(f"    return _draft_base_sdf(q / {sc:.3f}) * {sc:.3f}")
        else:
            lines.append("    return _draft_base_sdf(q)")
        return "\n".join(lines) + "\n"

    return src


def build_3d_drafts(gold_code: str, idx: int, three_turn: bool) -> list[tuple[str, str]]:
    src = w24.strip_markdown_fences(gold_code)
    factor = 1.32 if idx % 2 == 0 else 0.72
    dim_code, dim_changes = _perturb_3d_numeric_dims(src, factor)
    sc_val = 0.78 if idx % 2 == 0 else 1.24
    if not dim_changes:
        dim_code = _wrap_3d_transform(src, sc=sc_val)
        dim_desc = f"uniform scale mismatch ({sc_val:.2f}x)"
    else:
        dim_desc = f"perturbed primitive dimensions ({', '.join(dim_changes)})"

    tx = 0.28 if idx % 2 == 0 else -0.26
    tz = -0.20 if idx % 3 == 0 else 0.18
    rz = 34.0 if idx % 2 == 0 else -36.0
    pos_desc = f"spatial offset ({tx:+.2f}, 0.00, {tz:+.2f}) and Z-rotation {rz:+.1f} deg"

    if three_turn:
        # Turn 2 uses a reliable scale mismatch (always visibly fails without needing heavy fallback);
        # Turn 1 stacks spatial offset + Z-rotation on top so Turn 2 strictly improves over Turn 1.
        t2_code = _wrap_3d_transform(src, sc=sc_val)
        t2_desc = f"uniform scale mismatch ({sc_val:.2f}x)"
        t1_code = _wrap_3d_transform(src, tx=tx, ty=0.0, tz=tz, rz=rz, sc=sc_val)
        return [
            (t1_code, f"{pos_desc}; {t2_desc}"),
            (t2_code, f"alignment corrected, but remaining {t2_desc}"),
        ]
    if idx % 2 == 0:
        return [(_wrap_3d_transform(src, tx=tx, ty=0.0, tz=tz, rz=rz), pos_desc)]
    return [(dim_code, dim_desc)]


# --- Track 4: 3D Pose perturbations ---

def _fmt_pose(p: dict[str, float]) -> str:
    ordered = {
        "rx_deg": round(float(p["rx_deg"]), 2),
        "ry_deg": round(float(p["ry_deg"]), 2),
        "rz_deg": round(float(p["rz_deg"]), 2),
        "tx": round(float(p["tx"]), 3),
        "ty": round(float(p["ty"]), 3),
        "tz": round(float(p["tz"]), 3),
        "scale": round(float(p["scale"]), 3),
    }
    return json.dumps(ordered, indent=2)


def build_pose_drafts(gold_pose: dict[str, Any], idx: int, three_turn: bool) -> list[tuple[str, str]]:
    gt = {k: float(gold_pose[k]) for k in ("rx_deg", "ry_deg", "rz_deg", "tx", "ty", "tz", "scale")}
    drx = 32.0 if idx % 2 == 0 else -34.0
    drz = -48.0 if idx % 3 == 0 else 44.0
    dtx = 0.16 if idx % 2 == 0 else -0.16
    dty = -0.12 if idx % 3 == 0 else 0.12
    dsc = -0.16 if gt["scale"] >= 0.85 else 0.18

    rot_err = dict(gt)
    rot_err["rx_deg"] = gt["rx_deg"] + drx
    rot_err["rz_deg"] = gt["rz_deg"] + drz
    rot_desc = f"rotation offset (rx {drx:+.0f} deg, rz {drz:+.0f} deg)"

    ts_err = dict(gt)
    ts_err["tx"] = gt["tx"] + dtx
    ts_err["ty"] = gt["ty"] + dty
    ts_err["scale"] = max(0.45, gt["scale"] + dsc)
    ts_desc = f"translation/scale error (tx {dtx:+.2f}, ty {dty:+.2f}, scale {ts_err['scale'] - gt['scale']:+.2f})"

    if three_turn:
        both = dict(rot_err)
        both["tx"] = ts_err["tx"]
        both["ty"] = ts_err["ty"]
        both["scale"] = ts_err["scale"]
        return [
            (_fmt_pose(both), f"{rot_desc}; {ts_desc}"),
            (_fmt_pose(ts_err), f"orientation corrected, but remaining {ts_desc}"),
        ]
    if idx % 2 == 0:
        return [(_fmt_pose(rot_err), rot_desc)]
    return [(_fmt_pose(ts_err), ts_desc)]


# ---------------------------------------------------------------------------
# Grounded Thinking Trace Builders (quoting exact measured metrics!)
# ---------------------------------------------------------------------------

def format_diagnostics_note(res: dict[str, Any]) -> str:
    """Summarize spatial/color diagnostics from `VisualLoopEnv` for grounded thinking traces."""
    diag = res.get("diagnostics")
    if not isinstance(diag, dict):
        return ""
    bits: list[str] = []
    ql1 = diag.get("quadrant_l1")
    if isinstance(ql1, dict) and ql1:
        worst_q, worst_v = max(ql1.items(), key=lambda kv: float(kv[1]))
        bits.append(f"peak quadrant_l1={worst_q}({float(worst_v):.4f})")
    shift = diag.get("centroid_shift_xy")
    if isinstance(shift, list) and len(shift) == 2:
        bits.append(f"centroid_shift_xy=({float(shift[0]):+.3f}, {float(shift[1]):+.3f})")
    t_cols = diag.get("top_colors_target")
    c_cols = diag.get("top_colors_cand")
    if isinstance(t_cols, list) and isinstance(c_cols, list) and (t_cols or c_cols):
        bits.append(f"palette target={t_cols[:3]} vs cand={c_cols[:3]}")
    return (" Diagnostics: " + "; ".join(bits) + ".") if bits else ""


def _summarize_metrics(tool_name: str, res: dict[str, Any]) -> str:
    if res.get("error"):
        return f"error={res['error']}"
    if tool_name == "render_svg":
        return f"ssim={res['ssim']:.4f}, iou={res['iou']:.4f}, fg_l1={res['fg_l1']:.4f}, passed={res['passed']}"
    if tool_name == "render_html":
        checks = res.get("dom_checks") or {}
        if checks:
            failed = [k for k, v in checks.items() if not v]
            passed_n = sum(1 for v in checks.values() if v)
            chk_str = f", dom_checks={passed_n}/{len(checks)} (failed: {failed})" if failed else f", dom_checks={passed_n}/{len(checks)} all pass"
        elif res.get("dom_error"):
            chk_str = f", dom_error={res['dom_error']}"
        else:
            chk_str = ""
        return f"ssim={res['ssim']:.4f}, text_f1={res['text_f1']:.4f}{chk_str}, passed={res['passed']}"
    if tool_name == "render_3d":
        ch = f", chamfer_3d={res['chamfer_3d']:.4f}" if "chamfer_3d" in res else ""
        return f"mean_ssim={res['mean_ssim']:.4f}, novel_ssim={res['novel_ssim']:.4f}, mean_iou={res['mean_iou']:.4f}, occ_iou={res['occ_iou']:.4f}{ch}, passed={res['passed']}"
    if tool_name == "render_pose":
        return f"ssim={res['ssim']:.4f}, iou={res['iou']:.4f}, passed={res['passed']}"
    return json.dumps(res)


def _turn1_thinking(tool_name: str, row: dict[str, Any]) -> str:
    repo = row.get("oss_repo", "")
    if tool_name == "render_svg":
        return (
            "Inspecting the target 256x256 vector graphic: estimate the viewBox framing, main vector layers, "
            "and fill/stroke palette. I will draft an initial standalone `<svg>` and call `render_svg` to "
            "visually compare against the target via the side-by-side 3x diff heatmap."
        )
    if tool_name == "render_html":
        w = row["verifier"].get("width", 512)
        h = row["verifier"].get("height", 384)
        dom_note = " and DOM interaction checks" if row["verifier"].get("dom_test_js") else ""
        return (
            f"Inspecting the {w}x{h} target web UI screenshot: outline the structural markup, CSS styling, "
            f"and visible copy{dom_note}. Let me render an initial HTML draft with `render_html` to inspect "
            "pixel alignment and check metrics."
        )
    if tool_name == "render_3d":
        kind = row["verifier"]["kind"]
        return (
            f"Analyzing the multi-view 3D reference ({kind}, source `{repo}`): estimate the primitive CSG/SDF "
            "composition, dimensions, and placement. I will invoke `render_3d` on an initial Python draft to "
            "inspect the ISO and FRONT side-by-side diff panels and occupancy IoU."
        )
    return (
        f"Comparing the canonical mesh reference against the posed target view (`{repo}`): estimate initial "
        "Euler rotation (`rx_deg`, `ry_deg`, `rz_deg`), translation (`tx`, `ty`, `tz`), and `scale`. "
        "Calling `render_pose` to inspect the silhouette alignment and 3x diff heatmap."
    )


def _refinement_thinking(
    tool_name: str,
    turn_idx: int,
    prev_res: dict[str, Any],
    prev_defect: str,
    next_defect: str | None,
    *,
    is_final: bool,
    earlier_res: dict[str, Any] | None = None,
) -> str:
    metrics_str = _summarize_metrics(tool_name, prev_res)
    progress = ""
    if earlier_res is not None:
        s0 = float(earlier_res.get("score", 0.0))
        s1 = float(prev_res.get("score", 0.0))
        if s1 > s0 + 0.005:
            progress = f" Score improved from {s0:.4f} to {s1:.4f}, confirming the first fix narrowed the discrepancy."
        elif abs(s1 - s0) <= 0.005:
            progress = f" Score stayed near {s1:.4f} (from {s0:.4f}), showing the remaining mismatch still dominates the error."
        else:
            progress = f" Score shifted from {s0:.4f} to {s1:.4f}, exposing the remaining discrepancy clearly in the 3x diff."

    diag_note = format_diagnostics_note(prev_res)
    if is_final:
        return (
            f"Turn {turn_idx - 1} `{tool_name}` feedback: {metrics_str}.{progress}{diag_note} "
            f"Inspecting the `TARGET | CANDIDATE | 3x DIFF` heatmap reveals the exact discrepancy: {prev_defect}. "
            "Correcting this discrepancy directly so the rendered output and all deterministic checks match the target cleanly. "
            "Returning the final verified solution now."
        )
    return (
        f"Turn {turn_idx - 1} `{tool_name}` feedback: {metrics_str}.{diag_note} "
        f"The `TARGET | CANDIDATE | 3x DIFF` heatmap highlights compound discrepancies ({prev_defect}). "
        f"First, let me fix the primary structural/alignment issue while verifying the intermediate result with `{tool_name}` "
        "before resolving any remaining detail."
    )


# ---------------------------------------------------------------------------
# Trajectory Builder for One Task Row
# ---------------------------------------------------------------------------

def _ensure_failing_draft(
    env: VisualLoopEnv,
    tool_name: str,
    arg_key: str,
    draft_code: str,
    defect_desc: str,
    gold_code: str,
    idx: int,
    step_num: int,
) -> tuple[str, str, dict[str, Any]]:
    """Run draft through env's tool; if it accidentally passes, escalate perturbation so it genuinely fails."""
    candidates: list[tuple[str, str]] = [(draft_code, defect_desc)]
    if tool_name == "render_svg":
        svg = w23.extract_svg_block(gold_code) or gold_code
        esc, esc_d = _svg_perturb_geometry(svg, idx + step_num + 1, strength=1.7)
        candidates.append((esc, esc_d))
        esc2, esc2_d = _svg_perturb_colors(esc, idx + 2)
        candidates.append((esc2, f"{esc_d}; {esc2_d}"))
    elif tool_name == "render_html":
        esc = _html_inject_css(
            gold_code,
            "html, body { background: #dc2626 !important; padding: 96px !important; transform: rotate(6deg); }",
        )
        candidates.append((esc, "severe background color (#dc2626), 96px padding, and 6-deg tilt error"))
    elif tool_name == "render_3d":
        esc = _wrap_3d_transform(w24.strip_markdown_fences(gold_code), tx=0.42, ty=-0.25, tz=0.28, rz=48.0, sc=0.72)
        candidates.append((esc, "large spatial offset (+0.42, -0.25, +0.28), +48 deg Z-rotation, and 0.72x scale error"))
    elif tool_name == "render_pose":
        gt = json.loads(gold_code)
        esc_p = dict(gt)
        esc_p["rx_deg"] = float(gt["rx_deg"]) + 45.0
        esc_p["rz_deg"] = float(gt["rz_deg"]) - 55.0
        esc_p["tx"] = float(gt["tx"]) + 0.32
        esc_p["scale"] = max(0.45, float(gt["scale"]) * 0.70)
        candidates.append((_fmt_pose(esc_p), "large pose error (rx +45 deg, rz -55 deg, tx +0.32, scale 0.70x)"))

    last_res: dict[str, Any] = {}
    last_code, last_desc = draft_code, defect_desc
    for cand_code, cand_desc in candidates:
        out_path = env.artifact_dir / f"{env.file_prefix}__t{step_num}_{tool_name}.png"
        if tool_name == "render_svg":
            res = env.render_svg(cand_code, out_path=out_path)
        elif tool_name == "render_html":
            res = env.render_html(cand_code, out_path=out_path)
        elif tool_name == "render_3d":
            res = env.render_3d(cand_code, out_path=out_path)
        else:
            res = env.render_pose(cand_code, out_path=out_path)
        last_res = res
        last_code, last_desc = cand_code, cand_desc
        if (not res.get("passed")) and res.get("image_path"):
            return cand_code, cand_desc, res
    return last_code, last_desc, last_res


def build_trajectory_row(
    src_row: dict[str, Any],
    *,
    split: str,
    track_name: str,
    idx: int,
    three_turn: bool,
    asset_dir: Path,
) -> dict[str, Any]:
    tool_name = tool_name_for_row(src_row)
    arg_key = {
        "render_svg": "svg_code",
        "render_html": "html_code",
        "render_3d": "python_code",
        "render_pose": "pose_json",
    }[tool_name]

    gold_text = _extract_gold_text(src_row)
    user_text = _extract_user_text(src_row)
    src_images = list(src_row.get("image_paths") or [])
    row_id = f"w25_{split}_{track_name.replace('visual-loop-', '')}_{idx:03d}"

    # Build initial prompt messages (Turn 0)
    turn0_user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": p} for p in src_images]
    turn0_user_parts.append(
        {
            "type": "text",
            "text": f"{user_text}\n\n{format_tool_contract(tool_name, max_turns=4)}",
        }
    )

    base_row = {
        "id": row_id,
        "verifier": json.loads(json.dumps(src_row["verifier"])),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": turn0_user_parts},
        ],
    }

    # Plan draft sequence
    if tool_name == "render_svg":
        drafts = build_svg_drafts(src_row, gold_text, idx, three_turn=three_turn)
    elif tool_name == "render_html":
        drafts = build_html_drafts(src_row, gold_text, idx, three_turn=three_turn)
    elif tool_name == "render_3d":
        drafts = build_3d_drafts(gold_text, idx, three_turn=three_turn)
    else:
        gt_pose = src_row["verifier"].get("gt_pose") or w24.extract_json_payload(gold_text)
        gold_text = _fmt_pose(gt_pose)
        drafts = build_pose_drafts(gt_pose, idx, three_turn=three_turn)

    env = VisualLoopEnv(base_row, artifact_dir=asset_dir, max_turns=4, obs_role="tool", file_prefix=row_id)

    # Validate Turn-1 (and optional Turn-2) drafts actually fail and produce real comparison PNGs
    executed_steps: list[tuple[str, str, dict[str, Any]]] = []
    for s_idx, (d_code, d_desc) in enumerate(drafts, start=1):
        actual_code, actual_desc, pre_res = _ensure_failing_draft(
            env, tool_name, arg_key, d_code, d_desc, gold_text, idx, s_idx
        )
        if pre_res.get("passed"):
            raise RuntimeError(f"{row_id}: Turn {s_idx} draft unexpectedly passed ({pre_res})")
        if not pre_res.get("image_path"):
            raise RuntimeError(f"{row_id}: Turn {s_idx} draft produced no comparison PNG ({pre_res})")
        executed_steps.append((actual_code, actual_desc, pre_res))

    # For 3-turn trajectories, ensure Turn 2 is genuinely distinct (and not worse if avoidable)
    # Now replay cleanly through VisualLoopEnv.step(...) so the exact message sequence is generated by the runtime!
    env.reset()
    all_images = list(src_images)
    turn_metrics: list[dict[str, Any]] = []
    defects_repaired: list[str] = []

    # Turn 1
    d1_code, d1_desc, _ = executed_steps[0]
    t1_think = _turn1_thinking(tool_name, src_row)
    t1_call = format_tool_call(tool_name, {arg_key: d1_code})
    step1 = env.step(t1_call, thinking=t1_think)
    if step1.passed or not step1.tool_result.get("image_path"):
        raise RuntimeError(f"{row_id}: step1 unexpectedly passed or missing image: {step1.tool_result}")
    all_images.append(str(step1.tool_result["image_path"]))
    turn_metrics.append(step1.tool_result)
    defects_repaired.append(d1_desc)

    if len(executed_steps) == 2:
        # Turn 2 (intermediate partial refinement + re-render)
        d2_code, d2_desc, _ = executed_steps[1]
        t2_think = _refinement_thinking(
            tool_name,
            turn_idx=2,
            prev_res=step1.tool_result,
            prev_defect=d1_desc,
            next_defect=d2_desc,
            is_final=False,
        )
        t2_call = format_tool_call(tool_name, {arg_key: d2_code})
        step2 = env.step(t2_call, thinking=t2_think)
        if step2.passed or not step2.tool_result.get("image_path"):
            raise RuntimeError(f"{row_id}: step2 unexpectedly passed or missing image: {step2.tool_result}")
        all_images.append(str(step2.tool_result["image_path"]))
        turn_metrics.append(step2.tool_result)
        defects_repaired.append(d2_desc)

        # Turn 3 (final verified solution)
        t3_think = _refinement_thinking(
            tool_name,
            turn_idx=3,
            prev_res=step2.tool_result,
            prev_defect=d2_desc,
            next_defect=None,
            is_final=True,
            earlier_res=step1.tool_result,
        )
        step_final = env.step(gold_text, thinking=t3_think)
        num_turns = 3
    else:
        # Turn 2 (final verified solution)
        t2_think = _refinement_thinking(
            tool_name,
            turn_idx=2,
            prev_res=step1.tool_result,
            prev_defect=d1_desc,
            next_defect=None,
            is_final=True,
        )
        step_final = env.step(gold_text, thinking=t2_think)
        num_turns = 2

    if not step_final.done or not step_final.passed:
        raise RuntimeError(f"{row_id}: final gold answer failed deterministic verifier: {step_final.metrics}")

    verifier_out = json.loads(json.dumps(src_row["verifier"]))
    verifier_out["self_check_passed"] = bool(step_final.passed)
    verifier_out["self_check_score"] = round(float(step_final.reward), 6)
    verifier_out["self_check_details"] = step_final.metrics

    return {
        "id": row_id,
        "split": split,
        "family": "wave25-visual-loop",
        "track": track_name,
        "task_type": f"multi_turn_{tool_name}",
        "oss_repo": src_row.get("oss_repo", ""),
        "oss_license": src_row.get("oss_license", ""),
        "oss_file": src_row.get("oss_file", ""),
        "oss_commit": src_row.get("oss_commit", ""),
        "image_paths": all_images,
        "messages": list(env.messages),
        "verifier": verifier_out,
        "meta": {
            "source_id": src_row.get("id", ""),
            "source_track": src_row.get("track", ""),
            "source_verifier_kind": src_row["verifier"]["kind"],
            "tool_name": tool_name,
            "num_turns": num_turns,
            "defects_repaired": defects_repaired,
            "turn1_metrics": {k: v for k, v in turn_metrics[0].items() if k != "per_view"},
            "turn2_metrics": (
                {k: v for k, v in turn_metrics[1].items() if k != "per_view"} if len(turn_metrics) > 1 else None
            ),
            "final_metrics": step_final.metrics,
        },
    }


# ---------------------------------------------------------------------------
# Source Gathering (Strictly Repo-Disjoint Train vs Eval)
# ---------------------------------------------------------------------------

def _gather_candidates(split: str) -> dict[str, list[dict[str, Any]]]:
    """Return ordered candidate pools per track with generous spares for fault tolerance."""
    if split == "train":
        w23_rows = _load_jsonl(REPO_ROOT / "runs/wave23-web-vision/train.jsonl")
        w23b_rows = _load_jsonl(REPO_ROOT / "runs/wave23b-web-vision-diverse/train.jsonl")
        w24_rows = _load_jsonl(REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl")
        seed_base = 2501
        svg_targets = (20, 10)  # color, outline
        html_targets = (14, 8, 4, 4)  # rich_dom, messy_dbg, img2html, bugfix
        cad_targets = (9, 8, 7, 6)  # cad, edit, sdf, svg3d
        pose_target = 30
    elif split == "eval":
        w23_rows = _load_jsonl(REPO_ROOT / "runs/web-vision-bench-v1/benchmark.jsonl")
        w23b_rows = _load_jsonl(REPO_ROOT / "runs/web-vision-bench-v1/diverse-eval.jsonl")
        w24_rows = _load_jsonl(REPO_ROOT / "runs/3d-model-bench-v1/benchmark.jsonl")
        seed_base = 2502
        svg_targets = (6, 4)
        html_targets = (5, 3, 1, 1)
        cad_targets = (3, 3, 2, 2)
        pose_target = 10
    else:
        raise ValueError(f"Unknown split: {split!r}")

    def by_kind(rows: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
        return [r for r in rows if (r.get("verifier") or {}).get("kind") == kind]

    # Pick targets + spares per bucket so any unexpected failure cleanly falls back
    svg_pool = (
        _round_robin_by_repo(by_kind(w23b_rows, "svg_color_render_match"), svg_targets[0] + 6, seed_base + 1)[: svg_targets[0]]
        + _round_robin_by_repo(by_kind(w23_rows, "svg_render_match"), svg_targets[1] + 4, seed_base + 2)[: svg_targets[1]]
    )
    svg_spares = [
        r
        for r in (
            _round_robin_by_repo(by_kind(w23b_rows, "svg_color_render_match"), svg_targets[0] + 8, seed_base + 1)
            + _round_robin_by_repo(by_kind(w23_rows, "svg_render_match"), svg_targets[1] + 6, seed_base + 2)
        )
        if r["id"] not in {x["id"] for x in svg_pool}
    ]

    html_pool = (
        _round_robin_by_repo(by_kind(w23b_rows, "html_rich_render_and_dom"), html_targets[0] + 4, seed_base + 3)[: html_targets[0]]
        + _round_robin_by_repo(by_kind(w23b_rows, "html_messy_debug"), html_targets[1] + 4, seed_base + 4)[: html_targets[1]]
        + _round_robin_by_repo(by_kind(w23_rows, "html_render_and_text"), html_targets[2] + 4, seed_base + 5)[: html_targets[2]]
        + _round_robin_by_repo(by_kind(w23_rows, "html_visual_bugfix"), html_targets[3] + 4, seed_base + 6)[: html_targets[3]]
    )
    html_spares = [
        r
        for r in (
            _round_robin_by_repo(by_kind(w23b_rows, "html_rich_render_and_dom"), html_targets[0] + 6, seed_base + 3)
            + _round_robin_by_repo(by_kind(w23_rows, "html_render_and_text"), html_targets[2] + 6, seed_base + 5)
        )
        if r["id"] not in {x["id"] for x in html_pool}
    ]

    cad_pool = (
        _round_robin_by_repo(by_kind(w24_rows, "cad_csg_multiview"), cad_targets[0] + 4, seed_base + 7)[: cad_targets[0]]
        + _round_robin_by_repo(by_kind(w24_rows, "cad_edit_multiview"), cad_targets[1] + 4, seed_base + 8)[: cad_targets[1]]
        + _round_robin_by_repo(by_kind(w24_rows, "sdf_program_multiview"), cad_targets[2] + 4, seed_base + 9)[: cad_targets[2]]
        + _round_robin_by_repo(by_kind(w24_rows, "svg_extrude_3d_multiview"), cad_targets[3] + 4, seed_base + 10)[: cad_targets[3]]
    )
    cad_spares = [
        r
        for r in (
            _round_robin_by_repo(by_kind(w24_rows, "cad_csg_multiview"), cad_targets[0] + 6, seed_base + 7)
            + _round_robin_by_repo(by_kind(w24_rows, "sdf_program_multiview"), cad_targets[2] + 6, seed_base + 9)
        )
        if r["id"] not in {x["id"] for x in cad_pool}
    ]

    pose_all = _round_robin_by_repo(by_kind(w24_rows, "mesh_pose_rerender"), pose_target + 6, seed_base + 11)
    pose_pool = pose_all[:pose_target]
    pose_spares = pose_all[pose_target:]

    return {
        "visual-loop-svg": (svg_pool, svg_spares),
        "visual-loop-html": (html_pool, html_spares),
        "visual-loop-3d": (cad_pool, cad_spares),
        "visual-loop-pose": (pose_pool, pose_spares),
    }


def _build_split(split: str, *, max_workers: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    pools = _gather_candidates(split)
    asset_base = OUT_DIR / "assets" / split
    asset_base.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, int, dict[str, Any], bool, Path]] = []
    spares_by_track: dict[str, list[dict[str, Any]]] = {}

    for track_name, (primary, spares) in pools.items():
        spares_by_track[track_name] = list(spares)
        sub_dir = asset_base / track_name.replace("visual-loop-", "")
        sub_dir.mkdir(parents=True, exist_ok=True)
        for idx, src_row in enumerate(primary):
            # ~1/3 of trajectories are 3-turn multi-step visual refinements; ~2/3 are crisp 2-turn refinements
            three_turn = (idx % 3 == 0)
            jobs.append((track_name, idx, src_row, three_turn, sub_dir))

    rows_out: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _run_job(job: tuple[str, int, dict[str, Any], bool, Path]) -> tuple[str, int, dict[str, Any] | None, str | None]:
        track_name, idx, src_row, three_turn, sub_dir = job
        try:
            built = build_trajectory_row(
                src_row,
                split=split,
                track_name=track_name,
                idx=idx,
                three_turn=three_turn,
                asset_dir=sub_dir,
            )
            return track_name, idx, built, None
        except Exception as exc:
            return track_name, idx, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            track_name, idx, built, err = fut.result()
            if built is not None:
                rows_out.append(built)
            else:
                errors.append({"split": split, "track": track_name, "idx": str(idx), "error": str(err)})
                # Try a spare candidate cleanly so target count stays intact
                sub_dir = asset_base / track_name.replace("visual-loop-", "")
                while spares_by_track.get(track_name):
                    spare = spares_by_track[track_name].pop(0)
                    try:
                        built_spare = build_trajectory_row(
                            spare,
                            split=split,
                            track_name=track_name,
                            idx=idx,
                            three_turn=(idx % 3 == 0),
                            asset_dir=sub_dir,
                        )
                        rows_out.append(built_spare)
                        break
                    except Exception as exc2:
                        errors.append(
                            {
                                "split": split,
                                "track": track_name,
                                "idx": f"{idx}_spare",
                                "error": f"{type(exc2).__name__}: {exc2}",
                            }
                        )

    rows_out.sort(key=lambda r: (r["track"], r["id"]))
    return rows_out, errors


# ---------------------------------------------------------------------------
# Audits: Negative Turn-1 Check, 0-Repo-Overlap, Final Self-Verification,
# and Local `TmlV0Renderer` Multi-Turn ImageChunk Tokenization Dry-Run
# ---------------------------------------------------------------------------

def _extract_turn1_draft(row: dict[str, Any]) -> str:
    msg = row["messages"][2]
    parsed = parse_tool_call(msg)
    if parsed is None:
        raise ValueError(f"Row {row['id']} Turn 1 has no <tool_call>")
    _tname, args = parsed
    for k in ("svg_code", "html_code", "python_code", "pose_json"):
        if k in args:
            val = args[k]
            return json.dumps(val) if isinstance(val, dict) else str(val)
    raise ValueError(f"Row {row['id']} Turn 1 tool args missing code/json: {list(args.keys())}")


def _run_negative_turn1_checks(rows: list[dict[str, Any]], *, max_workers: int = 6) -> dict[str, Any]:
    """Verify that 100% of unrefined Turn-1 drafts are rejected by the deterministic final verifier."""
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        draft = _extract_turn1_draft(row)
        ver = verify_final_answer(row, draft)
        return {
            "id": row["id"],
            "track": row["track"],
            "rejected": not bool(ver.get("passed")),
            "turn1_score": round(float(ver.get("score", 0.0)), 6),
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_check_one, r) for r in rows]
        for fut in as_completed(futs):
            results.append(fut.result())

    rejected_count = sum(1 for x in results if x["rejected"])
    leaks = [x for x in results if not x["rejected"]]
    return {
        "total_checked": len(results),
        "rejected_count": rejected_count,
        "all_rejected": rejected_count == len(results),
        "leaks": leaks[:10],
    }


def _run_tml_v0_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Verify 100% of multi-turn multimodal rows hydrate & tokenize cleanly via `TmlV0Renderer` (zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        abs_p = w23.resolve_repo_path(blk["path"])
                        with Image.open(abs_p) as im:
                            rgb = im.convert("RGB")
                        parts.append({"type": "image", "image": rgb})
                    else:
                        parts.append(blk)
                new_content: Any = parts
            else:
                new_content = content
            out.append({"role": role, "content": new_content, "trainable": role == "assistant"})
        return out

    summary: dict[str, Any] = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
    all_ok = True
    overall_max = 0

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        image_chunk_counts: list[int] = []
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_img_chunks = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_img_chunks = max(row_img_chunks, n_img)
                    if n_img < 2:
                        raise ValueError(f"Expected >=2 multi-turn ImageChunks, got {n_img}")
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if float((weights > 0).sum().item()) <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
                image_chunk_counts.append(row_img_chunks)
                overall_max = max(overall_max, row_max)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        ls = sorted(lengths)
        p95 = ls[int(0.95 * (len(ls) - 1))] if ls else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "min_image_chunks": min(image_chunk_counts) if image_chunk_counts else 0,
            "max_image_chunks": max(image_chunk_counts) if image_chunk_counts else 0,
            "sample_failures": failed[:5],
        }

    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


def _summarize_split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    track_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()
    repos: set[str] = set()
    missing_imgs: list[str] = []

    for r in rows:
        tr = str(r["track"])
        track_counts[tr] += 1
        if r["verifier"].get("self_check_passed"):
            track_pass[tr] += 1
        turn_counts[int(r["meta"]["num_turns"])] += 1
        if r.get("oss_repo"):
            repos.add(str(r["oss_repo"]))
        for p in r.get("image_paths") or []:
            if not w23.resolve_repo_path(p).is_file():
                missing_imgs.append(p)

    per_track = {
        tr: {
            "count": track_counts[tr],
            "passed": track_pass[tr],
            "pass_rate": round(track_pass[tr] / max(track_counts[tr], 1), 4),
        }
        for tr in sorted(track_counts.keys())
    }
    return {
        "total": len(rows),
        "passed": sum(track_pass.values()),
        "pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 4),
        "per_track": per_track,
        "turn_distribution": {str(k): v for k, v in sorted(turn_counts.items())},
        "unique_oss_repos": len(repos),
        "oss_repos": sorted(repos),
        "missing_images": len(missing_imgs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit Wave 25 multi-turn visual-feedback dataset.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker threads for rendering/verification.")
    parser.add_argument("--max-ctx", type=int, default=65536, help="Max token context for TmlV0Renderer dry-run.")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer tokenization dry-run.")
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Wave 25] Building train trajectories (target 120 rows across 4 tool tracks)...", flush=True)
    train_rows, train_errs = _build_split("train", max_workers=args.workers)
    train_path = OUT_DIR / "train.jsonl"
    _save_jsonl(train_path, train_rows)
    print(f"[Wave 25] Built train: {len(train_rows)} rows (skipped/recovered errors: {len(train_errs)})", flush=True)

    print("[Wave 25] Building eval trajectories (target 40 rows across 4 tool tracks, repo-disjoint)...", flush=True)
    eval_rows, eval_errs = _build_split("eval", max_workers=args.workers)
    eval_path = OUT_DIR / "eval.jsonl"
    _save_jsonl(eval_path, eval_rows)
    print(f"[Wave 25] Built eval: {len(eval_rows)} rows (skipped/recovered errors: {len(eval_errs)})", flush=True)

    print("[Wave 25] Running 100% negative verification checks (rejecting unrefined Turn-1 drafts)...", flush=True)
    neg_train = _run_negative_turn1_checks(train_rows, max_workers=args.workers)
    neg_eval = _run_negative_turn1_checks(eval_rows, max_workers=args.workers)

    train_stats = _summarize_split_stats(train_rows)
    eval_stats = _summarize_split_stats(eval_rows)
    repo_overlap = sorted(set(train_stats["oss_repos"]) & set(eval_stats["oss_repos"]))

    dry_run: dict[str, Any] | None = None
    if not args.skip_dry_run:
        print("[Wave 25] Running local TmlV0Renderer multi-turn ImageChunk tokenization dry-run (zero API calls)...", flush=True)
        dry_run = _run_tml_v0_dry_run(train_rows, eval_rows, max_ctx=args.max_ctx)

    audit = {
        "wave": "wave25-visual-loop",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "train": train_stats,
        "eval": eval_stats,
        "repo_disjointness": {
            "train_repos": len(train_stats["oss_repos"]),
            "eval_repos": len(eval_stats["oss_repos"]),
            "overlap_count": len(repo_overlap),
            "overlap_repos": repo_overlap,
            "clean": len(repo_overlap) == 0,
        },
        "negative_turn1_checks": {
            "train": neg_train,
            "eval": neg_eval,
            "all_rejected": bool(neg_train["all_rejected"] and neg_eval["all_rejected"]),
        },
        "tml_v0_dry_run": dry_run,
        "build_errors": {"train": train_errs, "eval": eval_errs},
    }

    audit_path = OUT_DIR / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("\n=== Wave 25 Audit Summary ===", flush=True)
    print(f"Train: {train_stats['passed']}/{train_stats['total']} ({train_stats['pass_rate']*100:.1f}%) | turns={train_stats['turn_distribution']} | repos={train_stats['unique_oss_repos']}")
    print(f"Eval : {eval_stats['passed']}/{eval_stats['total']} ({eval_stats['pass_rate']*100:.1f}%) | turns={eval_stats['turn_distribution']} | repos={eval_stats['unique_oss_repos']}")
    print(f"Repo overlap: {len(repo_overlap)} (clean={audit['repo_disjointness']['clean']})")
    print(
        f"Negative Turn-1 drafts rejected: train={neg_train['rejected_count']}/{neg_train['total_checked']}, "
        f"eval={neg_eval['rejected_count']}/{neg_eval['total_checked']} (all_rejected={audit['negative_turn1_checks']['all_rejected']})"
    )
    if dry_run is not None:
        print(
            f"TmlV0Renderer dry-run: all_ok={dry_run['all_ok']} | "
            f"train_max_tok={dry_run['splits']['train']['max_tokens']} | "
            f"eval_max_tok={dry_run['splits']['eval']['max_tokens']} | "
            f"overall_max={dry_run['overall_max_tokens']} (<= {args.max_ctx})"
        )

    ok = (
        train_stats["passed"] == train_stats["total"]
        and eval_stats["passed"] == eval_stats["total"]
        and train_stats["missing_images"] == 0
        and eval_stats["missing_images"] == 0
        and audit["repo_disjointness"]["clean"]
        and audit["negative_turn1_checks"]["all_rejected"]
        and (dry_run is None or dry_run["all_ok"])
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
