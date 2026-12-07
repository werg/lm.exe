"""Track S3-A: Live Headless Chrome Multi-File OSS Visual / SVG / Canvas / 3D / UI Debugging (`BrowserUiLoopEnv`).

Every single task in this module:
  - Ephemerally shallow-clones (`--depth 50`) a REAL multi-file permissive OSS JS/SVG/Canvas/3D/UI
    repository (`>= 10` files, MIT/ISC/BSD) into `_work/` and `shutil.rmtree`s it immediately.
  - Checks out the REAL upstream parent commit (`oss_parent_commit`) of a genuine upstream bugfix
    commit (`oss_commit`), with ZERO synthetic bugs and ZERO `// BUG:` comments.
  - Mounts a multi-state interactive HTML/SVG/Canvas workbench (`index.html`) that imports the
    REAL upstream multi-file ES module(s) directly in headless Chrome (`BrowserUiLoopEnv`) across
    2-3 clickable interactive UI states.
  - Captures `target_png` LIVE from `oss_commit` (child) in headless Chrome, and verifies LIVE:
      1. Unmodified `oss_parent_commit` (driving the same UI clicks) FAILS (`neg_plan` -> REJECT).
      2. Teacher (`repo.read` -> `repo.edit` applying the exact upstream git fix -> `ui.reload`
         -> driving multi-state UI interactions -> submit) PASSES 100% of `dom_checks`,
         `require_no_console_errors`, AND `visual_ssim >= 0.96`.
"""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
from typing import Any

from stage6_stretch_polyglot.track_s1_miner import (
    _compute_minimal_replace_ops,
    _export_git_tree,
    _git_out,
    _git_show_bytes,
    _slug_id,
)
from tinker_multimodal.ui_interaction_env import BrowserUiLoopEnv

from .common import (
    LINEAGE,
    OUT_DIR,
    REPO_ROOT,
    SKIP_PACK_DIRS,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    dir_has_bug_comment,
    file_map_has_bug_comment,
    load_excluded_repos,
    load_jsonl_checkpoint,
    low_ram_env,
    make_work_tempdir,
    normalize_repo_canon,
    pack_file_map_gz_b64,
)

TRACK = "stage6_stretch_visual_web_3d"
SUBTRACK = "browser_multifile_visual_debug"


@dataclass(frozen=True)
class BrowserVisualSpec:
    slug: str
    fix_sha_prefix: str
    domain_tag: str
    title: str
    goal: str
    src_files: tuple[str, ...]
    keep_prefixes: tuple[str, ...]  # empty => keep all clean text files up to max_files
    harness_html: str
    ui_steps: tuple[dict[str, Any], ...]  # clickable states to drive in Chrome
    dom_checks: tuple[dict[str, Any], ...]
    min_ssim: float = 0.96
    width: int = 900
    height: int = 640
    max_files: int = 120


def _base_css() -> str:
    return """
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; padding: 16px; background: #0f172a; color: #e2e8f0; }
    h1 { margin: 0 0 8px 0; font-size: 18px; color: #f8fafc; }
    .toolbar { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    button { background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
    button.active { background: #2563eb; border-color: #60a5fa; color: #ffffff; }
    .stage { display: grid; grid-template-columns: 440px 1fr; gap: 14px; align-items: start; }
    .panel { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; }
    svg, canvas { background: #0b1120; border: 1px solid #334155; border-radius: 6px; display: block; }
    pre { margin: 8px 0 0 0; font-size: 12px; color: #cbd5e1; white-space: pre-wrap; word-break: break-all; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; background: #334155; }
    """


def _specs() -> list[BrowserVisualSpec]:
    css = _base_css()
    return [
        # 1. d3/d3-path: SVG arc rounding with near-coincident endpoints
        BrowserVisualSpec(
            slug="d3/d3-path",
            fix_sha_prefix="d8e2789963",
            domain_tag="svg_path",
            title="d3-path SVG Arc Rounding Inspector",
            goal=(
                "In this real multi-file `d3/d3-path` repository, `pathRound(digits).arc(...)` "
                "produces a collapsed empty SVG arc when start and end angles become coincident after rounding. "
                "Inspect the visual SVG preview and `src/path.js`, fix `src/path.js` so near-coincident rounded "
                "full arcs split cleanly into two semicircular SVG arcs, reload, verify States 1 and 2 via clicks, and submit."
            ),
            src_files=("src/path.js",),
            keep_prefixes=(),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>d3-path SVG Arc Workbench</title><style>{css}</style></head>
<body>
  <h1>d3-path SVG Arc Rounding Workbench</h1>
  <div class="toolbar">
    <button id="btn-standard" class="active">State 1: Standard Arc</button>
    <button id="btn-coincident">State 2: Rounded Near-Full Arc</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="320" viewBox="0 0 400 320">
        <path id="arc-path" fill="none" stroke="#38bdf8" stroke-width="8" stroke-linecap="round"></path>
      </svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">standard</div>
      <div id="arc-count" style="margin-top:8px;">arcs: 0</div>
      <pre id="path-d"></pre>
    </div>
  </div>
  <script type="module">
    import {{ pathRound }} from "./src/index.js";
    const pathEl = document.getElementById("arc-path");
    const dEl = document.getElementById("path-d");
    const lbl = document.getElementById("state-label");
    const cnt = document.getElementById("arc-count");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      const p = pathRound(1);
      if (mode === "standard") {{
        document.getElementById("btn-standard").classList.add("active");
        p.arc(200, 160, 110, 0, Math.PI * 1.25);
      }} else {{
        document.getElementById("btn-coincident").classList.add("active");
        p.arc(200, 160, 110, -1.5707963267948966, 4.712383653719071);
      }}
      const d = p.toString();
      pathEl.setAttribute("d", d);
      dEl.textContent = d;
      lbl.textContent = mode;
      const aCount = (d.match(/A/g) || []).length;
      const bbox = pathEl.getBBox();
      cnt.textContent = `arcs:${{aCount}} width:${{Math.round(bbox.width)}} height:${{Math.round(bbox.height)}}`;
      window.__state = {{ mode, d, aCount, width: Math.round(bbox.width), height: Math.round(bbox.height) }};
    }}
    document.getElementById("btn-standard").onclick = () => render("standard");
    document.getElementById("btn-coincident").onclick = () => render("coincident");
    render("standard");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-coincident"}, "thinking": "Switch to State 2 (Rounded Near-Full Arc) to verify the split semicircular SVG arcs render visibly."},
            ),
            dom_checks=(
                {"name": "state_coincident", "selector": "#state-label", "text_equals": "coincident"},
                {"name": "two_svg_arcs", "js": "window.__state && window.__state.aCount === 2 && window.__state.width >= 200 && window.__state.height >= 200"},
            ),
        ),

        # 2. d3/d3-hierarchy: SVG circle packing encloseBasis3 floating point error
        BrowserVisualSpec(
            slug="d3/d3-hierarchy",
            fix_sha_prefix="a071e702d5",
            domain_tag="svg_hierarchy",
            title="d3-hierarchy SVG Circle Packing Inspector",
            goal=(
                "In this real multi-file `d3/d3-hierarchy` repository, `packEnclose` suffers a floating-point "
                "cancellation error in `src/pack/enclose.js` (`encloseBasis3`) when `A` is tiny (~1e-16), causing the "
                "enclosing SVG circle to explode or become invalid. Inspect `src/pack/enclose.js`, apply the numerical "
                "stability guard, reload, click to the tricky 3-circle preset, verify the rendered SVG enclosure, and submit."
            ),
            src_files=("src/pack/enclose.js",),
            keep_prefixes=(),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>d3-hierarchy Circle Pack</title><style>{css}</style></head>
<body>
  <h1>d3-hierarchy SVG Circle Packing Workbench</h1>
  <div class="toolbar">
    <button id="btn-basic" class="active">State 1: Basic Trio</button>
    <button id="btn-tricky">State 2: Near-Collinear Trio (#188)</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="320" viewBox="0 0 100 100">
        <circle id="outer" fill="rgba(56,189,248,0.18)" stroke="#38bdf8" stroke-width="1.2"></circle>
        <g id="inner-group"></g>
      </svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">basic</div>
      <pre id="metrics"></pre>
    </div>
  </div>
  <script type="module">
    import {{ packEnclose }} from "./src/index.js";
    const outer = document.getElementById("outer");
    const grp = document.getElementById("inner-group");
    const lbl = document.getElementById("state-label");
    const met = document.getElementById("metrics");

    const PRESETS = {{
      basic: [{{x: 35, y: 45, r: 10}}, {{x: 58, y: 42, r: 12}}, {{x: 46, y: 63, r: 9}}],
      tricky: [{{x: 14.5, y: 48.5, r: 7.585}}, {{x: 9.5, y: 79.5, r: 2.585}}, {{x: 15.5, y: 73.5, r: 8.585}}],
    }};
    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "basic" ? "btn-basic" : "btn-tricky").classList.add("active");
      const circles = PRESETS[mode];
      const enc = packEnclose(circles);
      lbl.textContent = mode;
      grp.innerHTML = "";
      for (const c of circles) {{
        const el = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        el.setAttribute("cx", c.x); el.setAttribute("cy", c.y); el.setAttribute("r", c.r);
        el.setAttribute("fill", "#f59e0b"); el.setAttribute("fill-opacity", "0.75");
        grp.appendChild(el);
      }}
      const ok = enc && Number.isFinite(enc.r) && enc.r > 0 && enc.r < 100;
      if (ok) {{
        outer.setAttribute("cx", enc.x); outer.setAttribute("cy", enc.y); outer.setAttribute("r", enc.r);
      }} else {{
        outer.setAttribute("cx", 50); outer.setAttribute("cy", 50); outer.setAttribute("r", 0);
      }}
      met.textContent = JSON.stringify({{ mode, enc }}, null, 2);
      window.__pack = {{ mode, enc }};
    }}
    document.getElementById("btn-basic").onclick = () => render("basic");
    document.getElementById("btn-tricky").onclick = () => render("tricky");
    render("basic");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-tricky"}, "thinking": "Switch to State 2 (Near-Collinear Trio #188) to verify the enclosing SVG circle radius and center."},
            ),
            dom_checks=(
                {"name": "state_tricky", "selector": "#state-label", "text_equals": "tricky"},
                {"name": "enclose_radius_exact", "js": "window.__pack && window.__pack.enc && Math.abs(window.__pack.enc.r - 20.790781637717107) < 1e-6 && Math.abs(window.__pack.enc.x - 12.80193548387092) < 1e-6"},
            ),
        ),

        # 3. d3/d3-format: Multi-file 3-file zero precision fix rendered on SVG chart axis
        BrowserVisualSpec(
            slug="d3/d3-format",
            fix_sha_prefix="932d0c18b5",
            domain_tag="svg_chart_axis",
            title="d3-format SVG Axis Tick Precision Inspector",
            goal=(
                "In this real multi-file `d3/d3-format` repository, formatting zero (`0`) with significant-digit "
                "specifiers (`.2r`, `.3s`) produces incorrect tick labels due to bugs across `src/formatDecimal.js`, "
                "`src/formatPrefixAuto.js`, and `src/locale.js`. Inspect those files, apply the multi-file fix, "
                "reload, switch to the Significant/SI Zero Ticks state, verify the rendered SVG axis ticks, and submit."
            ),
            src_files=("src/formatDecimal.js", "src/formatPrefixAuto.js", "src/locale.js"),
            keep_prefixes=(),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>d3-format Axis Ticks</title><style>{css}</style></head>
<body>
  <h1>d3-format SVG Chart Axis Workbench</h1>
  <div class="toolbar">
    <button id="btn-fixed" class="active">State 1: Fixed Axis</button>
    <button id="btn-sig">State 2: Significant & SI Zero Ticks</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="320" viewBox="0 0 400 320"></svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">fixed</div>
      <pre id="ticks-out"></pre>
    </div>
  </div>
  <script type="module">
    import {{ format }} from "./src/index.js";
    const svg = document.getElementById("viz");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("ticks-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "fixed" ? "btn-fixed" : "btn-sig").classList.add("active");
      lbl.textContent = mode;
      const rows = mode === "fixed"
        ? [[".2f", 0], [".2f", 12.5], [".2f", 100]]
        : [[".2r", 0], [".3r", 0], [".2s", 0], [".3s", 0], [".2s", 1500]];
      const labels = rows.map(([spec, v]) => `${{spec}}(${{v}}) = ${{format(spec)(v)}}`);
      svg.innerHTML = "";
      labels.forEach((txt, i) => {{
        const y = 50 + i * 50;
        const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        bar.setAttribute("x", "24"); bar.setAttribute("y", String(y - 22));
        bar.setAttribute("width", String(160 + i * 35)); bar.setAttribute("height", "32");
        bar.setAttribute("rx", "4"); bar.setAttribute("fill", "#1d4ed8");
        svg.appendChild(bar);
        const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
        t.setAttribute("x", "36"); t.setAttribute("y", String(y));
        t.setAttribute("fill", "#f8fafc"); t.setAttribute("font-size", "15");
        t.textContent = txt;
        svg.appendChild(t);
      }});
      const vals = rows.map(([spec, v]) => format(spec)(v));
      out.textContent = JSON.stringify({{ mode, vals }}, null, 2);
      window.__fmt = {{ mode, vals }};
    }}
    document.getElementById("btn-fixed").onclick = () => render("fixed");
    document.getElementById("btn-sig").onclick = () => render("sig");
    render("fixed");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-sig"}, "thinking": "Switch to State 2 (Significant & SI Zero Ticks) to verify formatted SVG axis labels for zero."},
            ),
            dom_checks=(
                {"name": "state_sig", "selector": "#state-label", "text_equals": "sig"},
                {"name": "zero_precision_ticks", "js": "window.__fmt && JSON.stringify(window.__fmt.vals) === JSON.stringify(['0','0','0.0','0.00','1.5k'])"},
            ),
        ),

        # 4. d3/d3-array: nice() rounding error rendered on SVG domain ruler
        BrowserVisualSpec(
            slug="d3/d3-array",
            fix_sha_prefix="24c015e4d8",
            domain_tag="svg_scale_domain",
            title="d3-array SVG Nice Domain Ruler",
            goal=(
                "In this real multi-file `d3/d3-array` repository, `nice(start, stop, count)` in `src/nice.js` "
                "has a floating-point rounding error for small steps (e.g. `nice(0.9299999999999999, 1.07, 5000)` "
                "and negative mirrored intervals). Inspect `src/nice.js`, apply the exact fix, reload, switch to "
                "State 2 (Small-Step Domains), verify the SVG domain ticks, and submit."
            ),
            src_files=("src/nice.js",),
            keep_prefixes=("src/", "package.json", "LICENSE"),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>d3-array Nice Domain</title><style>{css}</style></head>
<body>
  <h1>d3-array SVG Nice Domain Workbench</h1>
  <div class="toolbar">
    <button id="btn-coarse" class="active">State 1: Coarse Domain</button>
    <button id="btn-fine">State 2: Small-Step Domains (#283)</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="300" viewBox="0 0 400 300"></svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">coarse</div>
      <pre id="domain-out"></pre>
    </div>
  </div>
  <script type="module">
    import nice from "./src/nice.js";
    const svg = document.getElementById("viz");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("domain-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "coarse" ? "btn-coarse" : "btn-fine").classList.add("active");
      lbl.textContent = mode;
      const cases = mode === "coarse"
        ? [[0.132, 0.876, 5], [132, 876, 1]]
        : [[0.9299999999999999, 1.07, 5000], [-1.07, -0.9299999999999999, 5000]];
      const results = cases.map(([a, b, n]) => nice(a, b, n));
      svg.innerHTML = "";
      results.forEach((pair, idx) => {{
        const y = 90 + idx * 110;
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", "40"); line.setAttribute("x2", "360");
        line.setAttribute("y1", String(y)); line.setAttribute("y2", String(y));
        line.setAttribute("stroke", "#38bdf8"); line.setAttribute("stroke-width", "4");
        svg.appendChild(line);
        const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
        t.setAttribute("x", "40"); t.setAttribute("y", String(y - 16));
        t.setAttribute("fill", "#f8fafc"); t.setAttribute("font-size", "14");
        t.textContent = `[${{pair[0]}}, ${{pair[1]}}]`;
        svg.appendChild(t);
      }});
      out.textContent = JSON.stringify({{ mode, results }}, null, 2);
      window.__nice = {{ mode, results }};
    }}
    document.getElementById("btn-coarse").onclick = () => render("coarse");
    document.getElementById("btn-fine").onclick = () => render("fine");
    render("coarse");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-fine"}, "thinking": "Switch to State 2 (Small-Step Domains #283) to verify exact nice bounds."},
            ),
            dom_checks=(
                {"name": "state_fine", "selector": "#state-label", "text_equals": "fine"},
                {"name": "nice_bounds_exact", "js": "window.__nice && JSON.stringify(window.__nice.results) === JSON.stringify([[0.92998,1.07],[-1.07,-0.92998]])"},
            ),
        ),

        # 5. d3/d3-quadtree: Spatial SVG quadtree mixed NaN points bug
        BrowserVisualSpec(
            slug="d3/d3-quadtree",
            fix_sha_prefix="133b0defe8",
            domain_tag="svg_quadtree",
            title="d3-quadtree SVG Spatial Index Visualizer",
            goal=(
                "In this real multi-file `d3/d3-quadtree` repository, `quadtree().addAll(data)` in `src/add.js` "
                "mishandles batches mixing valid points with `NaN` coordinates, corrupting tree size and bounds. "
                "Inspect `src/add.js`, fix `addAll` so invalid coordinates are cleanly skipped, reload, switch to "
                "State 2 (Mixed Valid + NaN Batch), verify the rendered SVG quadtree points and extent, and submit."
            ),
            src_files=("src/add.js",),
            keep_prefixes=(),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>d3-quadtree Spatial SVG</title><style>{css}</style></head>
<body>
  <h1>d3-quadtree SVG Spatial Index Workbench</h1>
  <div class="toolbar">
    <button id="btn-clean" class="active">State 1: Clean Batch</button>
    <button id="btn-mixed">State 2: Mixed Valid + NaN Batch (#52)</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="320" viewBox="-20 -20 240 240"></svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">clean</div>
      <pre id="qt-out"></pre>
    </div>
  </div>
  <script type="module">
    import {{ quadtree }} from "./src/index.js";
    const svg = document.getElementById("viz");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("qt-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "clean" ? "btn-clean" : "btn-mixed").classList.add("active");
      lbl.textContent = mode;
      const pts = mode === "clean"
        ? [[20, 30], [120, 40], [80, 150], [170, 160]]
        : [[NaN, 50], [20, 20], [NaN, 100], [180, 180], [90, NaN]];
      const q = quadtree().addAll(pts);
      svg.innerHTML = "";
      q.visit((node, x0, y0, x1, y1) => {{
        const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        r.setAttribute("x", x0); r.setAttribute("y", y0);
        r.setAttribute("width", Math.max(0, x1 - x0)); r.setAttribute("height", Math.max(0, y1 - y0));
        r.setAttribute("fill", "none"); r.setAttribute("stroke", "#38bdf8"); r.setAttribute("stroke-width", "1.5");
        svg.appendChild(r);
      }});
      for (const p of q.data()) {{
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("cx", p[0]); c.setAttribute("cy", p[1]); c.setAttribute("r", "6");
        c.setAttribute("fill", "#f59e0b");
        svg.appendChild(c);
      }}
      const info = {{ mode, size: q.size(), data: q.data(), extent: q.extent() }};
      out.textContent = JSON.stringify(info, null, 2);
      window.__qt = info;
    }}
    document.getElementById("btn-clean").onclick = () => render("clean");
    document.getElementById("btn-mixed").onclick = () => render("mixed");
    render("clean");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-mixed"}, "thinking": "Switch to State 2 (Mixed Valid + NaN Batch #52) to verify size=2 and exact valid points."},
            ),
            dom_checks=(
                {"name": "state_mixed", "selector": "#state-label", "text_equals": "mixed"},
                {"name": "quadtree_size_and_pts", "js": "window.__qt && window.__qt.size === 2 && JSON.stringify(window.__qt.data) === JSON.stringify([[20,20],[180,180]])"},
            ),
        ),

        # 6. toji/gl-matrix: 3D mat4.getRotation & decompose under non-uniform scale
        BrowserVisualSpec(
            slug="toji/gl-matrix",
            fix_sha_prefix="b94d592319",
            domain_tag="3d_canvas_mat4",
            title="gl-matrix 3D Non-Uniform Scale Decomposition Viewport",
            goal=(
                "In this real multi-file `toji/gl-matrix` 3D math repository, `mat4.getRotation` and `mat4.decompose` "
                "in `src/mat4.js` divide matrix entries by the wrong column scale factors under non-uniform scaling, "
                "corrupting the extracted 3D quaternion and rendered wireframe orientation. Inspect `src/mat4.js`, "
                "fix column normalization in `getRotation` and `decompose`, reload, click State 2 (Non-Uniform Scale), "
                "verify the 3D Canvas wireframe projection and extracted quaternion, and submit."
            ),
            src_files=("src/mat4.js",),
            keep_prefixes=("src/", "package.json", "LICENSE.md"),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>gl-matrix 3D Viewport</title><style>{css}</style></head>
<body>
  <h1>gl-matrix 3D Wireframe Decomposition Viewport</h1>
  <div class="toolbar">
    <button id="btn-uniform" class="active">State 1: Uniform Scale (2,2,2)</button>
    <button id="btn-nonuniform">State 2: Non-Uniform Scale (2,3,4)</button>
  </div>
  <div class="stage">
    <div class="panel">
      <canvas id="cv" width="400" height="320"></canvas>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">uniform</div>
      <pre id="mat-out"></pre>
    </div>
  </div>
  <script type="module">
    import * as mat4 from "./src/mat4.js";
    import * as quat from "./src/quat.js";
    import * as vec3 from "./src/vec3.js";
    const cv = document.getElementById("cv");
    const ctx = cv.getContext("2d");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("mat-out");

    const CUBE = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
    const EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];

    function drawCube(q, color) {{
      const rm = mat4.create();
      mat4.fromQuat(rm, q);
      const pts = CUBE.map(p => {{
        const v = vec3.transformMat4(vec3.create(), p, rm);
        const z = v[2] + 4.5;
        return [200 + (v[0] / z) * 260, 160 - (v[1] / z) * 260];
      }});
      ctx.strokeStyle = color; ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (const [a, b] of EDGES) {{
        ctx.moveTo(pts[a][0], pts[a][1]);
        ctx.lineTo(pts[b][0], pts[b][1]);
      }}
      ctx.stroke();
    }}

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "uniform" ? "btn-uniform" : "btn-nonuniform").classList.add("active");
      lbl.textContent = mode;
      const axis = vec3.normalize(vec3.create(), [1, 5, 2]);
      const qOrig = quat.setAxisAngle(quat.create(), axis, 0.78972);
      const scale = mode === "uniform" ? [2, 2, 2] : [2, 3, 4];
      const m = mat4.fromRotationTranslationScale(mat4.create(), qOrig, [5, 6, 7], scale);
      const qExt = mat4.getRotation(quat.create(), m);
      const qDec = quat.create(), tDec = vec3.create(), sDec = vec3.create();
      mat4.decompose(qDec, tDec, sDec, m);

      ctx.fillStyle = "#0b1120"; ctx.fillRect(0, 0, 400, 320);
      drawCube(qOrig, "#475569");
      drawCube(qExt, "#38bdf8");
      const errRot = Math.max(...[0,1,2,3].map(i => Math.abs(Math.abs(qExt[i]) - Math.abs(qOrig[i]))));
      const errDec = Math.max(...[0,1,2,3].map(i => Math.abs(Math.abs(qDec[i]) - Math.abs(qOrig[i]))));
      const info = {{ mode, errRot: +errRot.toFixed(6), errDec: +errDec.toFixed(6), qExt: Array.from(qExt).map(x => +x.toFixed(5)) }};
      out.textContent = JSON.stringify(info, null, 2);
      window.__gl = info;
    }}
    document.getElementById("btn-uniform").onclick = () => render("uniform");
    document.getElementById("btn-nonuniform").onclick = () => render("nonuniform");
    render("uniform");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-nonuniform"}, "thinking": "Switch to State 2 (Non-Uniform Scale 2,3,4) to verify extracted 3D quaternion matches original rotation."},
            ),
            dom_checks=(
                {"name": "state_nonuniform", "selector": "#state-label", "text_equals": "nonuniform"},
                {"name": "rotation_error_near_zero", "js": "window.__gl && window.__gl.errRot < 1e-4 && window.__gl.errDec < 1e-4"},
            ),
        ),

        # 7. toji/gl-matrix: 3D vec3.slerp NaN for parallel inputs
        BrowserVisualSpec(
            slug="toji/gl-matrix",
            fix_sha_prefix="b5ac527370",
            domain_tag="3d_svg_vec3_slerp",
            title="gl-matrix 3D Vector Slerp Arc Visualizer",
            goal=(
                "In this real multi-file `toji/gl-matrix` repository, `vec3.slerp` in `src/vec3.js` divides by "
                "`Math.sin(angle)` without guarding near-zero angles, producing `NaN` vectors when interpolating "
                "between parallel 3D vectors. Inspect `src/vec3.js`, guard small `sinTotal` with linear fallback, "
                "reload, switch to State 2 (Parallel Vectors), verify the rendered SVG trajectory and finite values, and submit."
            ),
            src_files=("src/vec3.js",),
            keep_prefixes=("src/", "package.json", "LICENSE.md"),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>gl-matrix vec3.slerp</title><style>{css}</style></head>
<body>
  <h1>gl-matrix 3D Vector Slerp Workbench</h1>
  <div class="toolbar">
    <button id="btn-ortho" class="active">State 1: Orthogonal Vectors</button>
    <button id="btn-parallel">State 2: Parallel Vectors</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="320" viewBox="-140 -140 280 280"></svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">ortho</div>
      <pre id="vec-out"></pre>
    </div>
  </div>
  <script type="module">
    import * as vec3 from "./src/vec3.js";
    const svg = document.getElementById("viz");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("vec-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "ortho" ? "btn-ortho" : "btn-parallel").classList.add("active");
      lbl.textContent = mode;
      const a = mode === "ortho" ? [1, 0, 0] : [0, 0, 1];
      const b = mode === "ortho" ? [0, 1, 0] : [0, 0, 1];
      const samples = [0, 0.25, 0.5, 0.75, 1].map(t => Array.from(vec3.slerp(vec3.create(), a, b, t)));
      const mid = samples[2];
      const allFinite = samples.every(v => v.every(Number.isFinite));
      svg.innerHTML = "";
      samples.forEach((v, i) => {{
        if (!v.every(Number.isFinite)) return;
        const x = v[0] * 100 + v[2] * 45;
        const y = -v[1] * 100 - v[2] * 35;
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", "0"); line.setAttribute("y1", "0");
        line.setAttribute("x2", String(x)); line.setAttribute("y2", String(y));
        line.setAttribute("stroke", i === 2 ? "#f59e0b" : "#38bdf8");
        line.setAttribute("stroke-width", i === 2 ? "4" : "2");
        svg.appendChild(line);
      }});
      const info = {{ mode, allFinite, mid }};
      out.textContent = JSON.stringify(info, null, 2);
      window.__slerp = info;
    }}
    document.getElementById("btn-ortho").onclick = () => render("ortho");
    document.getElementById("btn-parallel").onclick = () => render("parallel");
    render("ortho");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-parallel"}, "thinking": "Switch to State 2 (Parallel Vectors) to verify vec3.slerp yields [0,0,1] without NaN."},
            ),
            dom_checks=(
                {"name": "state_parallel", "selector": "#state-label", "text_equals": "parallel"},
                {"name": "slerp_finite_unit", "js": "window.__slerp && window.__slerp.allFinite && Math.abs(window.__slerp.mid[2] - 1) < 1e-6 && Math.abs(window.__slerp.mid[0]) < 1e-6"},
            ),
        ),

        # 8. Evercoder/culori: W3C hard-light & overlay blend modes visual swatch matrix
        BrowserVisualSpec(
            slug="Evercoder/culori",
            fix_sha_prefix="435a1fc2ca",
            domain_tag="visual_color_blend",
            title="culori W3C Color Blend Mode Swatch Matrix",
            goal=(
                "In this real multi-file `Evercoder/culori` color library, `hard-light` and `overlay` blend modes "
                "in `src/blend.js` collapse mid-tone and highlight channels (`>= 0.5`) to black (`0`) because the "
                "Screen branch uses an incorrect algebraic expansion. Inspect `src/blend.js`, fix both `hard-light` "
                "and `overlay`, reload, switch to State 2 (Hard-Light & Overlay Matrix), verify the rendered RGB swatches, and submit."
            ),
            src_files=("src/blend.js",),
            keep_prefixes=("src/", "package.json", "LICENSE"),
            max_files=350,
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>culori Blend Matrix</title><style>{css}
    .grid {{ display: grid; grid-template-columns: repeat(2, 180px); gap: 12px; }}
    .swatch {{ height: 110px; border-radius: 8px; border: 1px solid #475569; padding: 8px; font-size: 12px; font-weight: 600; color: #fff; text-shadow: 0 1px 2px #000; }}
    </style></head>
<body>
  <h1>culori W3C Compositing Blend Matrix</h1>
  <div class="toolbar">
    <button id="btn-mul" class="active">State 1: Multiply & Screen</button>
    <button id="btn-hl">State 2: Hard-Light & Overlay (#271)</button>
  </div>
  <div class="stage">
    <div class="panel"><div id="grid" class="grid"></div></div>
    <div class="panel">
      <div id="state-label" class="badge">mul</div>
      <pre id="blend-out"></pre>
    </div>
  </div>
  <script type="module">
    import blend from "./src/blend.js";
    import {{ useMode, modeRgb }} from "./src/index.js";
    useMode(modeRgb);
    const grid = document.getElementById("grid");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("blend-out");

    function toCss(c) {{
      return `rgb(${{Math.round((c.r||0)*255)}}, ${{Math.round((c.g||0)*255)}}, ${{Math.round((c.b||0)*255)}})`;
    }}
    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "mul" ? "btn-mul" : "btn-hl").classList.add("active");
      lbl.textContent = mode;
      const specs = mode === "mul"
        ? [
            ["multiply", {{mode:"rgb",r:0.5,g:0.5,b:0.5}}, {{mode:"rgb",r:0.5,g:0.5,b:0.5}}],
            ["screen",   {{mode:"rgb",r:0.5,g:0.5,b:0.5}}, {{mode:"rgb",r:0.5,g:0.5,b:0.5}}],
          ]
        : [
            ["hard-light", {{mode:"rgb",r:0.5,g:0.5,b:0.5}}, {{mode:"rgb",r:0.5,g:0.5,b:0.5}}],
            ["hard-light", {{mode:"rgb",r:0.4,g:0.6,b:0.8}}, {{mode:"rgb",r:0.75,g:0.75,b:0.75}}],
            ["overlay",    {{mode:"rgb",r:0.5,g:0.5,b:0.5}}, {{mode:"rgb",r:0.5,g:0.5,b:0.5}}],
            ["overlay",    {{mode:"rgb",r:0.75,g:0.75,b:0.75}}, {{mode:"rgb",r:0.4,g:0.6,b:0.8}}],
          ];
      grid.innerHTML = "";
      const results = [];
      for (const [op, a, b] of specs) {{
        const c = blend([a, b], op);
        results.push({{ op, r: +c.r.toFixed(4), g: +c.g.toFixed(4), b: +c.b.toFixed(4) }});
        const div = document.createElement("div");
        div.className = "swatch";
        div.style.background = toCss(c);
        div.textContent = `${{op}}: ${{toCss(c)}}`;
        grid.appendChild(div);
      }}
      out.textContent = JSON.stringify({{ mode, results }}, null, 2);
      window.__blend = {{ mode, results }};
    }}
    document.getElementById("btn-mul").onclick = () => render("mul");
    document.getElementById("btn-hl").onclick = () => render("hl");
    render("mul");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-hl"}, "thinking": "Switch to State 2 (Hard-Light & Overlay Matrix #271) to inspect blended mid-tone swatches."},
            ),
            dom_checks=(
                {"name": "state_hl", "selector": "#state-label", "text_equals": "hl"},
                {"name": "hardlight_and_overlay_correct", "js": "window.__blend && window.__blend.results.length === 4 && Math.abs(window.__blend.results[0].r - 0.5) < 1e-4 && Math.abs(window.__blend.results[1].r - 0.7) < 1e-4 && Math.abs(window.__blend.results[2].r - 0.5) < 1e-4 && Math.abs(window.__blend.results[3].r - 0.7) < 1e-4"},
            ),
        ),

        # 9. Evercoder/culori: Modern CSS HSL negative saturation clamping
        BrowserVisualSpec(
            slug="Evercoder/culori",
            fix_sha_prefix="664966ccf9",
            domain_tag="visual_css_hsl",
            title="culori CSS Color 4 HSL Saturation Inspector",
            goal=(
                "In this real multi-file `Evercoder/culori` color library, `parse('hsl(0 -100% 50%)')` in "
                "`src/hsl/parseHsl.js` fails to clamp negative saturation values to `0`, corrupting parsed HSL "
                "saturation and rendered swatches. Inspect `src/hsl/parseHsl.js`, clamp negative saturation to `0`, "
                "reload, switch to State 2 (Negative Saturation Inputs), verify the parsed HSL values and swatches, and submit."
            ),
            src_files=("src/hsl/parseHsl.js",),
            keep_prefixes=("src/", "package.json", "LICENSE"),
            max_files=350,
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>culori HSL Parser</title><style>{css}
    .swatch-row {{ display: flex; gap: 12px; }}
    .swatch {{ width: 170px; height: 130px; border-radius: 8px; border: 1px solid #475569; padding: 10px; color: #fff; font-size: 12px; font-weight: 600; }}
    </style></head>
<body>
  <h1>culori CSS Color 4 HSL Parser Workbench</h1>
  <div class="toolbar">
    <button id="btn-pos" class="active">State 1: Standard HSL</button>
    <button id="btn-neg">State 2: Negative Saturation HSL</button>
  </div>
  <div class="stage">
    <div class="panel"><div id="swatches" class="swatch-row"></div></div>
    <div class="panel">
      <div id="state-label" class="badge">pos</div>
      <pre id="hsl-out"></pre>
    </div>
  </div>
  <script type="module">
    import {{ parse, formatHex }} from "./src/index.js";
    const box = document.getElementById("swatches");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("hsl-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "pos" ? "btn-pos" : "btn-neg").classList.add("active");
      lbl.textContent = mode;
      const inputs = mode === "pos"
        ? ["hsl(210 80% 50%)", "hsl(140 60% 45%)"]
        : ["hsl(0 -100% 50%)", "hsl(0 -100 50)"];
      box.innerHTML = "";
      const parsed = inputs.map(s => {{
        const c = parse(s);
        const hex = c ? formatHex(c) : "#000000";
        const d = document.createElement("div");
        d.className = "swatch"; d.style.background = hex;
        d.textContent = `${{s}} -> s=${{c ? c.s : "null"}} (${{hex}})`;
        box.appendChild(d);
        return {{ input: s, parsed: c, hex }};
      }});
      out.textContent = JSON.stringify({{ mode, parsed }}, null, 2);
      window.__hsl = {{ mode, parsed }};
    }}
    document.getElementById("btn-pos").onclick = () => render("pos");
    document.getElementById("btn-neg").onclick = () => render("neg");
    render("pos");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-neg"}, "thinking": "Switch to State 2 (Negative Saturation HSL) to verify saturation clamps to 0 and renders neutral gray #808080."},
            ),
            dom_checks=(
                {"name": "state_neg", "selector": "#state-label", "text_equals": "neg"},
                {"name": "hsl_sat_clamped", "js": "window.__hsl && window.__hsl.parsed.length === 2 && window.__hsl.parsed.every(x => x.parsed && x.parsed.s === 0 && x.hex === '#808080')"},
            ),
        ),

        # 10. mourner/suncalc: SVG lunar phase sky chart fix near ecliptic nodes
        BrowserVisualSpec(
            slug="mourner/suncalc",
            fix_sha_prefix="7d1170792c",
            domain_tag="svg_astronomy",
            title="suncalc SVG Lunar Phase Observatory",
            goal=(
                "In this real multi-file `mourner/suncalc` repository, `getMoonIllumination` in `index.js` computes "
                "lunar phase from right-ascension differences rather than ecliptic longitude elongation, yielding "
                "inaccurate phase/waxing values near conjunction/opposition nodes. Inspect `index.js`, update "
                "`sunCoords`, `moonCoords`, and `getMoonIllumination` to use ecliptic longitude, reload, click "
                "State 2 (Node Syzygy Dates), verify the SVG moon phase widget and computed phases, and submit."
            ),
            src_files=("index.js",),
            keep_prefixes=(),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>suncalc Lunar Phase SVG</title><style>{css}</style></head>
<body>
  <h1>suncalc SVG Lunar Phase Observatory</h1>
  <div class="toolbar">
    <button id="btn-quarter" class="active">State 1: Quarter Moon</button>
    <button id="btn-nodes">State 2: Node Syzygy Dates (#190)</button>
  </div>
  <div class="stage">
    <div class="panel">
      <svg id="viz" width="400" height="300" viewBox="0 0 400 300"></svg>
    </div>
    <div class="panel">
      <div id="state-label" class="badge">quarter</div>
      <pre id="moon-out"></pre>
    </div>
  </div>
  <script type="module">
    import {{ getMoonIllumination }} from "./index.js";
    const svg = document.getElementById("viz");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("moon-out");

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "quarter" ? "btn-quarter" : "btn-nodes").classList.add("active");
      lbl.textContent = mode;
      const dates = mode === "quarter"
        ? ["2024-01-18T03:52:00Z", "2024-02-02T23:18:00Z"]
        : ["2024-04-08T18:21:00Z", "2024-03-25T07:00:00Z", "2024-06-22T01:08:00Z"];
      const res = dates.map(iso => {{
        const m = getMoonIllumination(new Date(iso));
        return {{ iso, phase: +m.phase.toFixed(4), fraction: +m.fraction.toFixed(4) }};
      }});
      svg.innerHTML = "";
      res.forEach((r, idx) => {{
        const cx = 80 + idx * 120;
        const bg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        bg.setAttribute("cx", cx); bg.setAttribute("cy", 130); bg.setAttribute("r", 42);
        bg.setAttribute("fill", "#1e293b"); bg.setAttribute("stroke", "#94a3b8"); bg.setAttribute("stroke-width", "2");
        svg.appendChild(bg);
        const lit = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        lit.setAttribute("cx", cx); lit.setAttribute("cy", 130); lit.setAttribute("r", String(Math.max(4, Math.round(r.fraction * 40))));
        lit.setAttribute("fill", "#fde047");
        svg.appendChild(lit);
        const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
        t.setAttribute("x", cx - 40); t.setAttribute("y", 205);
        t.setAttribute("fill", "#f8fafc"); t.setAttribute("font-size", "12");
        t.textContent = `p=${{r.phase}}`;
        svg.appendChild(t);
      }});
      out.textContent = JSON.stringify({{ mode, res }}, null, 2);
      window.__moon = {{ mode, res }};
    }}
    document.getElementById("btn-quarter").onclick = () => render("quarter");
    document.getElementById("btn-nodes").onclick = () => render("nodes");
    render("quarter");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-nodes"}, "thinking": "Switch to State 2 (Node Syzygy Dates #190) to verify ecliptic-longitude lunar phases near new/full moon."},
            ),
            dom_checks=(
                {"name": "state_nodes", "selector": "#state-label", "text_equals": "nodes"},
                {"name": "syzygy_phases_accurate", "js": "window.__moon && window.__moon.res.length === 3 && (window.__moon.res[0].phase < 0.005 || window.__moon.res[0].phase > 0.995) && Math.abs(window.__moon.res[1].phase - 0.5) < 0.005 && Math.abs(window.__moon.res[2].phase - 0.5) < 0.005"},
            ),
        ),

        # 11. vanjs-org/van: Reactive DOM list cleanup on array truncation in VanX
        BrowserVisualSpec(
            slug="vanjs-org/van",
            fix_sha_prefix="915f0e2c47",
            domain_tag="reactive_dom_ui",
            title="VanJS / VanX Reactive List Truncation UI",
            goal=(
                "In this real multi-file `vanjs-org/van` reactive UI framework repository, truncating a reactive "
                "array in `x/src/van-x.js` (setting `items.length = k`) fails to remove stale DOM nodes for deleted "
                "elements. Inspect `x/src/van-x.js`, fix reactive array truncation cleanup, reload, click "
                "`Truncate to 2` and verify the live DOM list renders exactly 2 items, and submit."
            ),
            src_files=("x/src/van-x.js",),
            keep_prefixes=("src/", "x/src/", "x/package.json", "package.json", "LICENSE"),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>VanX Reactive List UI</title><style>{css}
    ul {{ list-style: none; padding: 0; margin: 0; }}
    li {{ padding: 8px 12px; margin-bottom: 6px; background: #0f172a; border: 1px solid #334155; border-radius: 6px; }}
    </style></head>
<body>
  <h1>VanX Reactive DOM List Truncation Workbench</h1>
  <div class="toolbar">
    <button id="btn-add">Add Item</button>
    <button id="btn-trunc">Truncate to 2</button>
    <button id="btn-clear">Truncate to 0</button>
  </div>
  <div class="stage">
    <div class="panel"><div id="mount"></div></div>
    <div class="panel">
      <div id="state-label" class="badge">init</div>
      <pre id="list-out"></pre>
    </div>
  </div>
  <script type="importmap">{{"imports":{{"vanjs-core":"./src/van.js"}}}}</script>
  <script type="module">
    import van from "./src/van.js";
    import * as vanX from "./x/src/van-x.js";
    const {{ ul, li }} = van.tags;
    const items = vanX.reactive(["Alpha", "Beta", "Gamma", "Delta"]);
    const mount = document.getElementById("mount");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("list-out");
    van.add(mount, vanX.list(ul, items, v => li({{ class: "row-item" }}, v)));

    function sync(action) {{
      lbl.textContent = action;
      const domItems = Array.from(document.querySelectorAll("li.row-item")).map(el => el.textContent);
      out.textContent = JSON.stringify({{ action, len: items.length, domCount: domItems.length, domItems }}, null, 2);
      window.__vanx = {{ action, len: items.length, domCount: domItems.length, domItems }};
    }}
    document.getElementById("btn-add").onclick = () => {{ items.push("Item-" + (items.length + 1)); sync("added"); }};
    document.getElementById("btn-trunc").onclick = () => {{ items.length = 2; sync("truncated_2"); }};
    document.getElementById("btn-clear").onclick = () => {{ items.length = 0; sync("truncated_0"); }};
    sync("init");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-add"}, "thinking": "Add a fifth item to the reactive list first."},
                {"tool": "ui.click", "args": {"selector": "#btn-trunc"}, "thinking": "Truncate the reactive array to length 2 and inspect whether stale DOM nodes are removed."},
            ),
            dom_checks=(
                {"name": "state_truncated", "selector": "#state-label", "text_equals": "truncated_2"},
                {"name": "dom_list_cleaned", "selector": "li.row-item", "count": 2},
                {"name": "dom_items_exact", "js": "window.__vanx && window.__vanx.domCount === 2 && JSON.stringify(window.__vanx.domItems) === JSON.stringify(['Alpha','Beta'])"},
            ),
        ),

        # 12. jonobr1/two.js: SVG interpreter display:none / visibility:hidden fix
        BrowserVisualSpec(
            slug="jonobr1/two.js",
            fix_sha_prefix="4619bd815f",
            domain_tag="svg_interpreter",
            title="two.js SVG Visibility & Display Interpreter",
            goal=(
                "In this real multi-file `jonobr1/two.js` 2D SVG/Canvas engine repository, `applySvgAttributes` in "
                "`src/utils/interpret-svg.js` inverted its `typeof` checks for `display: none` and `visibility: hidden` "
                "and leaked parent `display` into child styles, leaving hidden imported SVG shapes visible. Inspect "
                "`src/utils/interpret-svg.js`, fix visibility & display inheritance, reload, click State 2 "
                "(Hidden Elements Scene), verify hidden shapes are marked invisible in the interpreted Two.js scene, and submit."
            ),
            src_files=("src/utils/interpret-svg.js",),
            keep_prefixes=("src/", "package.json", "LICENSE"),
            harness_html=f"""<!doctype html>
<html><head><meta charset="utf-8"><title>two.js SVG Interpreter</title><style>{css}</style></head>
<body>
  <h1>two.js SVG Visibility & Display Workbench</h1>
  <div class="toolbar">
    <button id="btn-visible" class="active">State 1: Visible Shapes</button>
    <button id="btn-hidden">State 2: display=none & visibility=hidden (#878)</button>
  </div>
  <div class="stage">
    <div class="panel"><div id="stage-box" style="width:400px;height:280px;background:#0b1120;border:1px solid #334155;border-radius:6px;"></div></div>
    <div class="panel">
      <div id="state-label" class="badge">visible</div>
      <pre id="two-out"></pre>
    </div>
  </div>
  <script type="module">
    import Two from "./src/two.js";
    const box = document.getElementById("stage-box");
    const lbl = document.getElementById("state-label");
    const out = document.getElementById("two-out");
    const parser = new DOMParser();

    const SCENES = {{
      visible: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 280">
        <rect id="r1" x="40" y="60" width="120" height="120" fill="#38bdf8"/>
        <circle id="c1" cx="280" cy="120" r="60" fill="#f59e0b"/>
      </svg>`,
      hidden: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 280">
        <rect id="vis-rect" x="30" y="70" width="100" height="100" fill="#22c55e"/>
        <rect id="disp-none" x="150" y="70" width="100" height="100" fill="#ef4444" display="none"/>
        <circle id="vis-hidden" cx="320" cy="120" r="45" fill="#f97316" visibility="hidden"/>
        <g id="hid-grp" display="none"><rect id="child-in-hid" x="150" y="190" width="80" height="50" fill="#a855f7"/></g>
      </svg>`,
    }};

    function collectVis(node, map) {{
      if (node.id) map[node.id] = Boolean(node.visible);
      if (node.children) for (const ch of node.children) collectVis(ch, map);
    }}

    function render(mode) {{
      document.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      document.getElementById(mode === "visible" ? "btn-visible" : "btn-hidden").classList.add("active");
      lbl.textContent = mode;
      box.innerHTML = "";
      const two = new Two({{ type: Two.Types.svg, width: 400, height: 280 }}).appendTo(box);
      const doc = parser.parseFromString(SCENES[mode], "image/svg+xml");
      const group = two.interpret(doc.documentElement);
      two.update();
      const visMap = {{}};
      collectVis(group, visMap);
      const info = {{ mode, visMap }};
      out.textContent = JSON.stringify(info, null, 2);
      window.__two = info;
    }}
    document.getElementById("btn-visible").onclick = () => render("visible");
    document.getElementById("btn-hidden").onclick = () => render("hidden");
    render("visible");
  </script>
</body></html>""",
            ui_steps=(
                {"tool": "ui.click", "args": {"selector": "#btn-hidden"}, "thinking": "Switch to State 2 (display=none & visibility=hidden #878) to verify hidden SVG elements are not visible."},
            ),
            dom_checks=(
                {"name": "state_hidden", "selector": "#state-label", "text_equals": "hidden"},
                {"name": "visibility_flags_exact", "js": "window.__two && window.__two.visMap['vis-rect'] === true && window.__two.visMap['disp-none'] === false && window.__two.visMap['vis-hidden'] === false && window.__two.visMap['hid-grp'] === false && window.__two.visMap['child-in-hid'] === true"},
            ),
        ),
    ]


def _collect_repo_text_files(
    ws_dir: Path,
    *,
    keep_prefixes: tuple[str, ...],
    protect_files: set[str],
    max_files: int = 120,
    max_file_bytes: int = 220_000,
) -> dict[str, str]:
    out: dict[str, str] = {}
    candidates: list[tuple[int, str, Path]] = []
    for root, dirs, filenames in os.walk(ws_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_PACK_DIRS)
        for fn in sorted(filenames):
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(ws_dir).as_posix()
            if rel not in protect_files and keep_prefixes:
                if not any(rel == pref or rel.startswith(pref) for pref in keep_prefixes):
                    continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz > max_file_bytes:
                continue
            prio = 0 if rel in protect_files else (1 if rel.startswith(("src/", "x/src/", "lib/")) else 2)
            candidates.append((prio, rel, p))

    candidates.sort(key=lambda x: (x[0], x[1]))
    for _prio, rel, p in candidates:
        if len(out) >= max_files and rel not in protect_files:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        out[rel] = raw.decode("utf-8", errors="replace")
    return out


def _build_browser_plans(
    spec: BrowserVisualSpec,
    old_src_map: dict[str, str],
    new_src_map: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_plan: list[dict[str, Any]] = []
    # 1. Drive UI first to reproduce the visual/DOM defect live
    for st in spec.ui_steps:
        gold_plan.append({
            "thinking": f"Reproduce the reported defect in the live browser workbench: {st['thinking']}",
            "tool": st["tool"],
            "args": dict(st["args"]),
        })

    # 2. Read the faulty source file(s) around the changed hunk
    for sf in spec.src_files:
        old_lines = old_src_map[sf].splitlines()
        new_lines = new_src_map[sf].splitlines()
        sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
        start_line = 1
        for tag, i1, _i2, _, _ in sm.get_opcodes():
            if tag != "equal":
                start_line = max(1, i1 - 15)
                break
        gold_plan.append({
            "thinking": f"Inspect `{sf}` around line {start_line} to diagnose the root cause.",
            "tool": "repo.read",
            "args": {"path": sf, "start_line": start_line, "max_lines": 100},
        })

    # 3. Apply surgical upstream fix via repo.edit
    for sf in spec.src_files:
        ops = _compute_minimal_replace_ops(sf, old_src_map[sf], new_src_map[sf])
        if len(ops) == 1:
            gold_plan.append({
                "thinking": f"Apply the minimal fix in `{sf}` via `repo.edit`.",
                "tool": "repo.edit",
                "args": {"path": sf, "old_str": ops[0]["old"], "new_str": ops[0]["new"]},
            })
        else:
            gold_plan.append({
                "thinking": f"Apply the surgical fix hunks in `{sf}` via `repo.edit`.",
                "tool": "repo.edit",
                "args": {
                    "edits": [{"path": sf, "old_str": o["old"], "new_str": o["new"]} for o in ops],
                },
            })

    # 4. Reload browser with cache disabled and re-drive interactive states
    gold_plan.append({
        "thinking": "Reload the live browser workbench with cache disabled to test the patched ES module.",
        "tool": "ui.reload",
        "args": {},
    })
    for st in spec.ui_steps:
        gold_plan.append({
            "thinking": st["thinking"],
            "tool": st["tool"],
            "args": dict(st["args"]),
        })
    gold_plan.append({
        "thinking": "All multi-state DOM, visual, and console checks pass cleanly. Emit concise final confirmation.",
        "submit": f"Fixed `{', '.join(spec.src_files)}` in `{spec.slug}` and verified the updated multi-state visual/DOM output in headless Chrome.",
    })

    # Negative control: drive exact same UI steps WITHOUT fixing the source file -> must REJECT!
    neg_plan: list[dict[str, Any]] = []
    for st in spec.ui_steps:
        neg_plan.append({
            "thinking": "Negative control: drive interactive state on unmodified parent commit.",
            "tool": st["tool"],
            "args": dict(st["args"]),
        })
    neg_plan.append({
        "thinking": "Negative control: submit unmodified parent checkout.",
        "submit": "No source edits applied (negative control).",
    })
    return gold_plan, neg_plan


def mine_track_s3_browser_sequential(
    *,
    out_dir: Path = OUT_DIR,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Strictly sequential (--workers 1) live Chrome CDP S3-A builder with immediate repo & browser cleanup."""
    ckpts_dir = out_dir / "checkpoints"
    targets_dir = out_dir / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpts_dir / "track_s3_browser.jsonl"

    existing = load_jsonl_checkpoint(ckpt_path) if resume else []
    done_ids = {str((r.get("row") or {}).get("id") or "") for r in existing}
    excl = load_excluded_repos(own_out_dir=out_dir)

    specs = _specs()
    print(f"[S3-A Browser] Starting sequential live Chrome builder: {len(existing)} resumed, {len(specs)} specs.", flush=True)

    # Group specs by slug so each repo is cloned AT MOST ONCE and removed immediately
    by_slug: dict[str, list[BrowserVisualSpec]] = {}
    for sp in specs:
        by_slug.setdefault(sp.slug, []).append(sp)

    env = low_ram_env()
    for slug, slug_specs in by_slug.items():
        if normalize_repo_canon(slug) in excl:
            print(f"  [S3-A] SKIP excluded repo {slug}", flush=True)
            continue
        pending = [
            sp for sp in slug_specs
            if f"s6vh-s3a-browser-{_slug_id(sp.slug)}-{sp.fix_sha_prefix[:10]}" not in done_ids
        ]
        if not pending:
            continue

        t0 = time.monotonic()
        try:
            with clone_repo_ephemeral(slug, depth=50, timeout_s=60, out_dir=out_dir) as (repo_dir, prov):
                for sp in pending:
                    task_id = f"s6vh-s3a-browser-{_slug_id(sp.slug)}-{sp.fix_sha_prefix[:10]}"
                    try:
                        fix_sha = _git_out(repo_dir, ["rev-parse", sp.fix_sha_prefix]).strip()
                        parent_sha = _git_out(repo_dir, ["rev-parse", f"{fix_sha}^1"]).strip()
                        subject = _git_out(repo_dir, ["log", "-1", "--format=%s", fix_sha]).strip()

                        old_src_map = {
                            sf: _git_show_bytes(repo_dir, parent_sha, sf).decode("utf-8")
                            for sf in sp.src_files
                        }
                        new_src_map = {
                            sf: _git_show_bytes(repo_dir, fix_sha, sf).decode("utf-8")
                            for sf in sp.src_files
                        }

                        with make_work_tempdir("s3a_ws_", out_dir=out_dir) as td:
                            ws = td / "repo"
                            ws.mkdir()
                            _export_git_tree(repo_dir, parent_sha, ws)
                            fmap_parent = _collect_repo_text_files(
                                ws,
                                keep_prefixes=sp.keep_prefixes,
                                protect_files=set(sp.src_files),
                                max_files=sp.max_files,
                            )
                            fmap_parent["index.html"] = sp.harness_html
                            bh = file_map_has_bug_comment(fmap_parent)
                            if bh is not None:
                                raise RuntimeError(f"BUG comment found in {bh}")
                            if len(fmap_parent) < 8:
                                raise RuntimeError(f"Too few files ({len(fmap_parent)})")

                            fmap_child = dict(fmap_parent)
                            for sf, txt in new_src_map.items():
                                fmap_child[sf] = txt

                            # Step 1: Capture authoritative target_png LIVE from child (fix_sha) in Chrome!
                            child_gz, _, _, _ = pack_file_map_gz_b64(fmap_child)
                            probe_child_row = {
                                "schema": "lm-exe-browser-ui/v1",
                                "id": f"{task_id}_child_probe",
                                "goal": sp.goal,
                                "verifier": {
                                    "kind": "browser_ui_debug",
                                    "entry_path": "index.html",
                                    "width": sp.width,
                                    "height": sp.height,
                                    "allow_edits": False,
                                    "require_no_console_errors": True,
                                    "workspace_files_gz_b64": child_gz,
                                    "dom_checks": list(sp.dom_checks),
                                },
                                "messages": [{"role": "user", "content": sp.goal}],
                            }
                            target_png_path = targets_dir / f"{task_id}.png"
                            with make_work_tempdir("s3a_child_", out_dir=out_dir) as art_td:
                                with BrowserUiLoopEnv(
                                    probe_child_row,
                                    artifact_dir=art_td,
                                    max_turns=len(sp.ui_steps) + 2,
                                    image_part_type="image_path",
                                ) as cenv:
                                    for st in sp.ui_steps:
                                        tc = f"<tool_call>\n{json.dumps({'name': st['tool'], 'arguments': st['args']}, separators=(',', ':'))}\n</tool_call>"
                                        cenv.step(tc)
                                    cres = cenv.step("Child reference state verified.")
                                    if not cres.passed:
                                        raise RuntimeError(f"Child reference FAILED live DOM checks: {cres.metrics}")
                                    final_shot = Path(cres.metrics["final_screenshot"])
                                    if not final_shot.is_absolute():
                                        final_shot = REPO_ROOT / final_shot
                                    shutil.copy2(final_shot, target_png_path)

                            # Step 2: Pack parent workspace + verify parent FAILS and gold PASSES!
                            parent_gz, parent_sha256, fcount, total_bytes = pack_file_map_gz_b64(fmap_parent)
                            target_rel = target_png_path.relative_to(REPO_ROOT).as_posix()
                            gold_plan, neg_plan = _build_browser_plans(sp, old_src_map, new_src_map)

                            prompt_text = (
                                f"You are debugging a real multi-file permissive OSS repository (`{sp.slug}`, "
                                f"{fcount} files, {total_bytes // 1024} KB) inside a live headless Chrome browser.\n\n"
                                f"{sp.goal}\n\n"
                                f"Upstream issue summary: {subject}"
                            )
                            row: dict[str, Any] = {
                                "schema": "lm-exe-browser-ui/v1",
                                "id": task_id,
                                "split": "pending",
                                "track": TRACK,
                                "subtrack": SUBTRACK,
                                "domain": sp.domain_tag,
                                "operator": "browser_ui_debug",
                                "engine_family": "browser_ui_loop",
                                "env_type": "BrowserUiLoopEnv",
                                "lineage": LINEAGE,
                                "language": "javascript",
                                "source_language": "javascript",
                                "oss_repo": prov["repo"],
                                "oss_commit": fix_sha,
                                "oss_parent_commit": parent_sha,
                                "oss_license": prov["license"],
                                "file_count": fcount,
                                "workspace_bytes": total_bytes,
                                "edited_file_count": len(sp.src_files),
                                "provenance": [
                                    {
                                        "repo": prov["repo"],
                                        "slug": sp.slug,
                                        "revision": fix_sha,
                                        "parent_revision": parent_sha,
                                        "license": prov["license"],
                                        "commit_subject": subject,
                                        "src_files": list(sp.src_files),
                                    }
                                ],
                                "goal": sp.goal,
                                "prompt": prompt_text,
                                "messages": [{"role": "user", "content": prompt_text}],
                                "verifier": {
                                    "kind": "browser_ui_debug",
                                    "entry_path": "index.html",
                                    "width": sp.width,
                                    "height": sp.height,
                                    "allow_edits": True,
                                    "require_no_console_errors": True,
                                    "workspace_files_gz_b64": parent_gz,
                                    "workspace_sha256": parent_sha256,
                                    "dom_checks": list(sp.dom_checks),
                                    "target_png": target_rel,
                                    "min_ssim": sp.min_ssim,
                                },
                            }

                            # Quick live smoke verification right now before checkpointing
                            from .common import run_env_episode_local
                            nr = run_env_episode_local(
                                BrowserUiLoopEnv, row, neg_plan, expect_pass=False, max_turns=10, out_dir=out_dir
                            )
                            gr = run_env_episode_local(
                                BrowserUiLoopEnv, row, gold_plan, expect_pass=True, max_turns=16, out_dir=out_dir
                            )
                            rec = {
                                "row": row,
                                "gold_plan": gold_plan,
                                "neg_plan": neg_plan,
                                "mine_receipt": {
                                    "gold_passed": True,
                                    "gold_ssim": gr["metrics"].get("ssim"),
                                    "neg_passed": False,
                                    "neg_failed_checks": nr["metrics"].get("failed_checks"),
                                    "neg_ssim": nr["metrics"].get("ssim"),
                                },
                            }
                            append_jsonl_checkpoint(ckpt_path, rec)
                            done_ids.add(task_id)
                            print(
                                f"  [S3-A] + BUILT {task_id} ({fcount} files, gold_ssim={gr['metrics'].get('ssim')}, "
                                f"neg_failed={nr['metrics'].get('failed_checks')}, {round(time.monotonic() - t0, 1)}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        print(f"  [S3-A] - SKIP {task_id}: {exc}", flush=True)
        except Exception as exc:
            print(f"  [S3-A] - ERR cloning {slug}: {exc}", flush=True)

    return load_jsonl_checkpoint(ckpt_path)
