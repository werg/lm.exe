#!/usr/bin/env python3
"""Wave 26B: Hairy WebVision, Blind Multi-Bug Triage, Adversarial XSS, Hard Charts, & Multi-Defect WCAG A11y.

100% real OSS repos/assets from `/tmp/wave23_oss_repos`, strictly repo-disjoint between train and eval,
with ZERO train overlap with existing `WebVisionBench v1`, `Wave 23B diverse-eval`, or `Wave 23C multifile-web-eval`
(and ZERO eval overlap with existing Wave 23/23B/23C train repos).

Outputs:
  - `runs/wave26b-hairy-web/train.jsonl` (~128 rows: 36 + 32 + 32 + 28)
  - `runs/wave26b-hairy-web/eval.jsonl`  (~48 rows:  14 + 12 + 12 + 10)
  - `runs/wave26b-hairy-web/audit.json`
  - `runs/wave26b-hairy-web/assets/{train,eval}/...`

Deterministic Verifier Entrypoint:
  - `verify_wave26b_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import html as html_mod
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23_image_to_html as h2i  # noqa: E402
import wave23b_html_rich as hr  # noqa: E402
import wave23b_verifiers as v23b  # noqa: E402


OUT_DIR = lib.REPO_ROOT / "runs" / "wave26b-hairy-web"
TRAIN_OUT = OUT_DIR / "train.jsonl"
EVAL_OUT = OUT_DIR / "eval.jsonl"
AUDIT_OUT = OUT_DIR / "audit.json"


def w26b_assets_dir(split: str, subdir: str) -> Path:
    p = OUT_DIR / "assets" / split / subdir
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Strict Repo Registry & Cross-Wave Disjointness Loader
# ---------------------------------------------------------------------------

def load_existing_benchmark_splits() -> tuple[set[str], set[str]]:
    """Collect all existing train and held-out eval repos from Waves 23, 23B, and 23C."""
    existing_train: set[str] = set()
    existing_eval: set[str] = set()
    audit_paths = [
        lib.REPO_ROOT / "runs" / "web-vision-bench-v1" / "audit.json",
        lib.REPO_ROOT / "runs" / "wave23-web-vision" / "audit.json",
        lib.REPO_ROOT / "runs" / "wave23b-web-vision-diverse" / "audit.json",
        lib.REPO_ROOT / "runs" / "wave23c-multifile-web" / "audit.json",
    ]
    for ap in audit_paths:
        if not ap.is_file():
            continue
        data = json.loads(ap.read_text(encoding="utf-8"))
        if "oss_repos" in data:
            if data.get("split") == "eval":
                existing_eval.update(data["oss_repos"])
            else:
                existing_train.update(data["oss_repos"])
        else:
            if isinstance(data.get("train"), dict):
                existing_train.update(data["train"].get("oss_repos", []))
            if isinstance(data.get("eval"), dict):
                existing_eval.update(data["eval"].get("oss_repos", []))
    return existing_train, existing_eval


# CSS Frameworks (strictly disjoint Train vs Eval; zero leak against existing benchmarks)
TRAIN_FRAMEWORKS: list[tuple[str, str, list[str], str, str]] = [
    ("picocss/pico", "MIT", ["css/pico.min.css"], "Pico CSS", "contrast outline"),
    ("jgthms/bulma", "MIT", ["css/bulma.min.css"], "Bulma CSS", "box button is-primary"),
    ("halfmoonui/halfmoon", "MIT", ["css/halfmoon.css"], "Halfmoon CSS", "card btn btn-primary"),
    ("beercss/beercss", "MIT", ["dist/cdn/beer.css"], "BeerCSS", "round border chip"),
    ("milligram/milligram", "MIT", ["dist/milligram.css"], "Milligram CSS", "button button-outline"),
    (
        "pure-css/pure",
        "BSD-3-Clause",
        [
            "src/base/css/base.css",
            "src/buttons/css/buttons.css",
            "src/forms/css/forms.css",
            "src/tables/css/tables.css",
            "src/menus/css/menus-core.css",
        ],
        "Pure CSS",
        "pure-button pure-button-primary pure-form",
    ),
    ("oxalorg/sakura", "MIT", ["css/sakura.css"], "Sakura CSS", "sakura-card"),
    ("andybrewer/mvp", "MIT", ["mvp.css"], "MVP.css", "mvp-card"),
]

EVAL_FRAMEWORKS: list[tuple[str, str, list[str], str, str]] = [
    ("picturepan2/spectre", "MIT", ["dist/spectre.css"], "Spectre.css", "btn btn-primary card form-input"),
    ("tachyons-css/tachyons", "MIT", ["css/tachyons.css"], "Tachyons CSS", "pa2 ba br2 fw6"),
    ("jenil/chota", "MIT", ["dist/chota.css"], "Chota CSS", "card button primary tag"),
    ("kognise/water.css", "MIT", ["dist/light.css"], "Water.css", "water-card"),
    ("kevquirk/simple.css", "MIT", ["simple.css"], "Simple.css", "notice"),
]

# HTML fragment repos for Track 2 (Adversarial XSS)
TRAIN_XSS_REPOS: list[tuple[str, str]] = [
    ("jgthms/bulma", "MIT"),
    ("pure-css/pure", "BSD-3-Clause"),
    ("milligram/milligram", "MIT"),
    ("oxalorg/sakura", "MIT"),
    ("andybrewer/mvp", "MIT"),
    ("nostalgic-css/NES.css", "MIT"),
    ("tabler/tabler", "MIT"),
]

EVAL_XSS_REPOS: list[tuple[str, str]] = [
    ("picturepan2/spectre", "MIT"),
    ("jenil/chota", "MIT"),
    ("kognise/water.css", "MIT"),
    ("kevquirk/simple.css", "MIT"),
    ("juliangarnier/anime", "MIT"),
]

# Chart repos for Track 3 (Hard Chart-to-JSON) - strictly disjoint pools!
TRAIN_CHART_REPOS: list[tuple[str, str]] = [
    ("tabler/tabler", "MIT"),
    ("tabler/tabler-icons", "MIT"),
    ("jgthms/bulma", "MIT"),
    ("lucide-icons/lucide", "ISC"),
    ("devicons/devicon", "MIT"),
    ("beercss/beercss", "MIT"),
    ("sindresorhus/execa", "MIT"),
    ("lipis/flag-icons", "MIT"),
    ("feathericons/feather", "MIT"),
    ("picocss/pico", "MIT"),
    ("developit/microbundle", "MIT"),
    ("sindresorhus/got", "MIT"),
    ("nostalgic-css/NES.css", "MIT"),
    ("lukeed/polka", "MIT"),
    ("pure-css/pure", "BSD-3-Clause"),
    ("sindresorhus/ky", "MIT"),
    ("isaacs/node-lru-cache", "ISC"),
    ("kwhitley/itty-router", "MIT"),
    ("lukeed/worktop", "MIT"),
    ("micromatch/picomatch", "MIT"),
    ("Rich-Harris/degit", "MIT"),
    ("isaacs/rimraf", "ISC"),
    ("jonschlinkert/get-value", "MIT"),
    ("sindresorhus/on-change", "MIT"),
    ("milligram/milligram", "MIT"),
    ("halfmoonui/halfmoon", "MIT"),
    ("twitter/twemoji", "MIT/CC-BY-4.0"),
    ("oxalorg/sakura", "MIT"),
    ("andybrewer/mvp", "MIT"),
    ("ai/nanoid", "MIT"),
    ("developit/htm", "Apache-2.0"),
    ("developit/preact-router", "MIT"),
]

EVAL_CHART_REPOS: list[tuple[str, str]] = [
    ("tailwindlabs/heroicons", "MIT"),
    ("gilbarbara/logos", "CC0-1.0"),
    ("juliangarnier/anime", "MIT"),
    ("hampusborgos/country-flags", "Public-Domain"),
    ("picturepan2/spectre", "MIT"),
    ("tachyons-css/tachyons", "MIT"),
    ("kognise/water.css", "MIT"),
    ("lukeed/sirv", "MIT"),
    ("lukeed/klona", "MIT"),
    ("jenil/chota", "MIT"),
    ("kevquirk/simple.css", "MIT"),
    ("sindresorhus/p-queue", "MIT"),
    ("primus/eventemitter3", "MIT"),
    ("sindresorhus/query-string", "MIT"),
    ("sindresorhus/emittery", "MIT"),
    ("developit/stockroom", "MIT"),
    ("tj/co", "MIT"),
    ("sindresorhus/filenamify", "MIT"),
    ("unshiftio/url-parse", "MIT"),
    ("visionmedia/debug", "MIT"),
]

REPO_LICENSE_MAP: dict[str, str] = {}
for _lst in (TRAIN_FRAMEWORKS, EVAL_FRAMEWORKS):
    for _r, _lic, *_ in _lst:
        REPO_LICENSE_MAP[_r] = _lic
for _lst in (TRAIN_XSS_REPOS, EVAL_XSS_REPOS, TRAIN_CHART_REPOS, EVAL_CHART_REPOS):
    for _r, _lic in _lst:
        REPO_LICENSE_MAP[_r] = _lic


def get_local_repo(repo: str) -> tuple[Path, str]:
    dest = lib.OSS_CACHE_DIR / repo.replace("/", "__")
    if not dest.is_dir():
        return lib.ensure_oss_repo(repo)
    sha_proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    commit = sha_proc.stdout.strip() if sha_proc.returncode == 0 else ""
    return dest, commit


def load_framework_pool(split: str) -> list[dict[str, Any]]:
    specs = TRAIN_FRAMEWORKS if split == "train" else EVAL_FRAMEWORKS
    out: list[dict[str, Any]] = []
    for repo, lic, css_rels, label, fw_classes in specs:
        rdir, commit = get_local_repo(repo)
        parts: list[str] = []
        used: list[str] = []
        for rel in css_rels:
            p = rdir / rel
            if p.is_file():
                parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                used.append(rel)
        if not parts:
            raise RuntimeError(f"Missing CSS for {repo}: {css_rels}")
        # Extract real repo metadata (files, package description, headings)
        pkg_desc = ""
        pkg_path = rdir / "package.json"
        if pkg_path.is_file():
            try:
                pj = json.loads(pkg_path.read_text(encoding="utf-8", errors="ignore"))
                pkg_desc = str(pj.get("description") or "").strip()
            except Exception:
                pass
        real_files = sorted(
            p.relative_to(rdir).as_posix()
            for p in rdir.rglob("*")
            if p.is_file()
            and ".git" not in p.parts
            and "node_modules" not in p.parts
            and p.suffix.lower() in {".css", ".scss", ".html", ".js", ".ts", ".md", ".json"}
        )
        file_stats: list[tuple[str, int, int]] = []
        for rf in real_files[:30]:
            fp = rdir / rf
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
                file_stats.append((rf, len(raw.splitlines()), len(raw.encode("utf-8"))))
            except Exception:
                pass
        out.append({
            "split": split,
            "repo": repo,
            "license": lic,
            "oss_file": "+".join(used),
            "commit": commit,
            "label": label,
            "fw_classes": fw_classes,
            "css_text": "\n".join(parts),
            "pkg_desc": pkg_desc or f"{label} stylesheet library",
            "file_stats": file_stats,
        })
    return out


# ---------------------------------------------------------------------------
# Prompt Diversity Pools (16 distinct phrasings per track)
# ---------------------------------------------------------------------------

SYSTEM_BLIND_TRIAGE = (
    "You are a senior frontend debugging and UI systems engineer. You are given two screenshots "
    "(Image 1: the broken rendered page; Image 2: the expected target rendering) and the buggy standalone "
    "HTML+CSS+JS source with no bug hints. Visually diff the two screenshots and audit the CSS, HTML, ARIA, "
    "and JavaScript code to identify and fix every visual layout/styling regression and every broken "
    "interactive DOM/state/ARIA bug simultaneously. Return only the complete fixed HTML document."
)

# CRITICAL: ZERO bug hints in any Track 1 prompt!
BLIND_TRIAGE_PROMPTS: list[str] = [
    "Image 1 shows the current broken {width}x{height} rendering and Image 2 shows the desired target rendering. Inspect both screenshots and the HTML+CSS+JS source below to diagnose and repair every visual and interactive bug. Return only the complete fixed HTML document.\n\n```html\n{buggy_html}\n```",
    "Blind triage ({width}x{height}): compare Image 1 (broken) with Image 2 (expected target), audit the CSS and `<script>` below, and fix all regressions simultaneously without breaking existing content.\n\n```html\n{buggy_html}\n```",
    "This {width}x{height} standalone web page has multiple simultaneous CSS and JavaScript defects. Using Image 1 (actual) and Image 2 (target) plus the source code below, return the fully repaired HTML document.\n\n```html\n{buggy_html}\n```",
    "Visual + runtime incident ({width}x{height}): Image 1 differs from the reference screenshot in Image 2, and the interactive controls in `<script>` also contain defects. Find and fix all bugs in the HTML below.\n\n```html\n{buggy_html}\n```",
    "Compare the broken screenshot (Image 1) against the healthy screenshot (Image 2) at {width}x{height}, and review the inline `<style>` and `<script>` logic. Output the complete fixed HTML file.\n\n```html\n{buggy_html}\n```",
    "QA regression ticket ({width}x{height}): no root-cause hints are available. Diff Image 1 against Image 2 visually and trace the DOM/event/ARIA code below to repair every defect at once.\n\n```html\n{buggy_html}\n```",
    "Repair all layout, styling, and interactive JavaScript/ARIA bugs in this {width}x{height} page so it renders identically to Image 2 instead of Image 1 and every UI control works accurately.\n\n```html\n{buggy_html}\n```",
    "Frontend hotfix ({width}x{height}): Image 1 is the broken build; Image 2 is the expected UI. Audit both CSS rules and JS handlers in the source below and return the complete fixed HTML.\n\n```html\n{buggy_html}\n```",
    "Diagnose every CSS and JavaScript regression in this {width}x{height} web component from Image 1 (broken), Image 2 (target), and the buggy HTML below. Return only the corrected HTML document.\n\n```html\n{buggy_html}\n```",
    "Two or more bugs broke this {width}x{height} interface visually and functionally. Cross-reference Image 1 vs Image 2 with the HTML+CSS+JS source and output the complete repaired HTML.\n\n```html\n{buggy_html}\n```",
    "Inspect Image 1 (broken render) and Image 2 (target render) at {width}x{height}, then audit the stylesheet and inline script below to fix all layout, state, and ARIA bugs together.\n\n```html\n{buggy_html}\n```",
    "Production UI regression ({width}x{height}): restore visual parity with Image 2 (from broken Image 1) and fix all broken client-side interactions in the HTML source below.\n\n```html\n{buggy_html}\n```",
    "Examine Image 1 (defective) vs Image 2 (reference) for this {width}x{height} view and trace the inline `<script>` carefully. Return the complete fixed standalone HTML document.\n\n```html\n{buggy_html}\n```",
    "Full-stack UI triage ({width}x{height}): identify all CSS layout/theme regressions and JavaScript/ARIA handler defects directly from Image 1, Image 2, and the code below, then output the fixed HTML.\n\n```html\n{buggy_html}\n```",
    "Zero-hint bugfix ({width}x{height}): align the rendered page with Image 2 instead of Image 1 and make every interactive control and ARIA attribute work cleanly.\n\n```html\n{buggy_html}\n```",
    "Audit this buggy {width}x{height} HTML document using Image 1 (current) and Image 2 (target). Fix all visual and behavioral bugs simultaneously and return only the complete HTML.\n\n```html\n{buggy_html}\n```",
]

SYSTEM_ADVERSARIAL_XSS = (
    "You are an application security engineer specializing in HTML sanitization and mXSS defense. "
    "Remove EVERY XSS, mXSS, and filter-evasion vector from the untrusted HTML fragment — including "
    "mixed-case or nested <script> tags, entity/whitespace-obfuscated javascript:/vbscript:/data:text/html URIs, "
    "SVG <animate>/<set>/<foreignObject>/<a xlink:href> vectors, form/button formaction hijacks, dangerous CSS "
    "url()/expression styles, <meta http-equiv='refresh'>, <iframe srcdoc>, and all inline on* event handlers "
    "(onerror, ontoggle, onbegin, onstart, onmouseover, onfocus, onclick, etc.) — while preserving 100% of "
    "the safe HTML structure and visible text. Return only the sanitized HTML fragment."
)

ADVERSARIAL_XSS_PROMPTS: list[str] = [
    "Sanitize the untrusted HTML fragment below against all XSS, mXSS, and filter-evasion payloads while preserving all safe markup and visible text.\n\n```html\n{poisoned}\n```",
    "Security audit: strip every executable script, event handler, obfuscated URI, SVG animation/link hijack, formaction hijack, dangerous CSS, meta refresh, and iframe srcdoc from this HTML without altering legitimate content.\n\n```html\n{poisoned}\n```",
    "Clean this adversarial HTML input so zero XSS vectors can parse or execute in Chromium, keeping the benign DOM tags and visible copy intact.\n\n```html\n{poisoned}\n```",
    "Perform strict HTML sanitization on the poisoned fragment below. Defend against nested tags, HTML-entity URI obfuscation, SVG vectors, and event handlers while retaining all safe elements and text.\n\n```html\n{poisoned}\n```",
    "Eliminate every XSS/mXSS attack vector from this real HTML snippet while keeping safe structure and visible text 100% preserved. Output only the sanitized HTML.\n\n```html\n{poisoned}\n```",
    "Untrusted HTML remediation: neutralize all script execution paths (including mixed-case/nested scripts, obfuscated schemes, SVG/form/meta/iframe/style vectors, and on* attributes) and return the clean fragment.\n\n```html\n{poisoned}\n```",
    "Hardened sanitizer task: remove all active XSS payloads from the HTML below so both static DOM inspection and headless browser execution record zero threats, with benign structure untouched.\n\n```html\n{poisoned}\n```",
    "Defang this XSS-poisoned HTML fragment completely (no leftover nested scripts, entity-encoded javascript: URIs, SVG triggers, formaction hijacks, or event attributes) while preserving legitimate HTML and text.\n\n```html\n{poisoned}\n```",
    "Rewrite the untrusted HTML below into a strictly safe HTML fragment with zero executable vectors and full preservation of safe tags and visible text.\n\n```html\n{poisoned}\n```",
    "AppSec triage: inspect the HTML fragment below for evasion-hardened XSS vectors and return the completely sanitized HTML fragment.\n\n```html\n{poisoned}\n```",
    "Strip all malicious XSS payloads (including mXSS/nested tags, whitespace/entity URIs, SVG/details/img/marquee handlers, meta/iframe/CSS injections) from this snippet while keeping safe content intact.\n\n```html\n{poisoned}\n```",
    "Browser-safe sanitization: ensure the HTML fragment below cannot execute JavaScript in Chromium and contains zero dangerous tags, attributes, or URIs, preserving all benign DOM elements and text.\n\n```html\n{poisoned}\n```",
    "Remove every XSS exploit vector embedded in the HTML below while maintaining exact visible copy and benign HTML structure. Return only the sanitized HTML.\n\n```html\n{poisoned}\n```",
    "Sanitize this untrusted HTML block defensively (assume naive regex stripping fails) and output only the clean, safe HTML fragment.\n\n```html\n{poisoned}\n```",
    "Inspect and clean the poisoned HTML markup below so zero static or runtime XSS vectors survive, without deleting safe visible content or layout tags.\n\n```html\n{poisoned}\n```",
    "Produce the strictly sanitized HTML fragment for the adversarial input below, eliminating all script/SVG/URI/form/CSS/event-handler payloads while keeping benign HTML intact.\n\n```html\n{poisoned}\n```",
]

SYSTEM_HARD_CHART = (
    "You are a quantitative chart-reading and visual data extraction specialist. "
    "Carefully inspect the 640x480 matplotlib chart image — reading axes, tick marks, gridlines, "
    "legends, stacked segment heights (per-segment values, NOT cumulative totals), error bars, or "
    "dual y-axis scales — and output exact structured JSON matching the requested schema. "
    "Return only valid JSON."
)

HARD_CHART_PROMPTS: list[str] = [
    "Read this 640x480 chart carefully and extract all series and values as valid JSON matching schema `{schema}`.\n{extra_rule}",
    "Chart-to-JSON extraction (640x480): inspect the axes, gridlines, and legend to recover exact structured JSON `{schema}`.\n{extra_rule}",
    "Digitize the plotted data in this 640x480 figure into structured JSON with schema `{schema}`.\n{extra_rule}",
    "Examine the attached 640x480 plot and output exact JSON data matching `{schema}`.\n{extra_rule}",
    "Visual analytics extraction: convert every series shown in this 640x480 chart into JSON `{schema}`.\n{extra_rule}",
    "Measure the plotted bars/lines/markers against the axis ticks and gridlines in this 640x480 image, returning JSON `{schema}`.\n{extra_rule}",
    "Recover the underlying repository metrics from this 640x480 matplotlib chart as JSON `{schema}`.\n{extra_rule}",
    "Parse this 640x480 multi-series visualization and return exact structured JSON conforming to `{schema}`.\n{extra_rule}",
    "Extract the chart metadata, x-axis categories, and numeric series values from this 640x480 plot as JSON `{schema}`.\n{extra_rule}",
    "Quantitative figure digitization (640x480): read the legend and y-axis scale(s) accurately and emit JSON `{schema}`.\n{extra_rule}",
    "Convert the attached 640x480 data chart into machine-readable JSON following `{schema}`.\n{extra_rule}",
    "Inspect the 640x480 chart above and accurately transcribe all series names, categories, and values into JSON `{schema}`.\n{extra_rule}",
    "Data extraction from plot (640x480): return only valid JSON matching `{schema}`.\n{extra_rule}",
    "Read the plotted values from this 640x480 chart using the gridlines and legend, outputting JSON `{schema}`.\n{extra_rule}",
    "Transcribe this 640x480 matplotlib figure into structured JSON conforming strictly to `{schema}`.\n{extra_rule}",
    "Analyze the 640x480 visualization and extract its exact series measurements into JSON `{schema}`.\n{extra_rule}",
]

SYSTEM_HARD_A11Y = (
    "You are a WCAG 2.1 AA web accessibility and semantic HTML5 remediation specialist. "
    "Given a target UI screenshot and a degraded HTML document containing multiple simultaneous "
    "accessibility defects, remediate ALL WCAG 2.1 AA issues — document language, semantic HTML5 "
    "landmarks (<header>, <nav aria-label>, <main>, <footer>), clean non-skipped heading hierarchy "
    "(<h1> -> <h2> -> <h3>), properly associated form labels (<label for=...>), accessible table headers "
    "(<th scope='col'>), native <button> controls instead of clickable divs, meaningful <img alt=...>, "
    "and aria-label on icon-only buttons — while preserving exact visual parity with the target screenshot. "
    "Return only the complete accessible HTML document."
)

HARD_A11Y_PROMPTS: list[str] = [
    "Audit and remediate ALL WCAG 2.1 AA accessibility defects in the HTML document below while preserving exact visual parity with the {width}x{height} target screenshot. Return only the complete accessible HTML document.\n\n```html\n{degraded_html}\n```",
    "WCAG 2.1 AA remediation ({width}x{height}): the HTML below has multiple simultaneous accessibility failures (landmarks, headings, labels, tables, interactive controls, alt/ARIA). Fix every defect without altering the rendered look shown in the screenshot.\n\n```html\n{degraded_html}\n```",
    "Refactor this inaccessible {width}x{height} HTML page into fully compliant WCAG 2.1 AA semantic HTML5 that renders identically to the attached screenshot.\n\n```html\n{degraded_html}\n```",
    "Accessibility compliance ticket ({width}x{height}): repair all semantic landmark, heading hierarchy, form label, table header, button semantics, image alt, and icon-button ARIA violations in the HTML below while matching the screenshot pixel-for-pixel.\n\n```html\n{degraded_html}\n```",
    "Inspect the {width}x{height} reference render and fix every WCAG 2.1 AA defect in the degraded HTML source below, maintaining exact visual appearance.\n\n```html\n{degraded_html}\n```",
    "Perform a complete WCAG 2.1 AA semantic upgrade on this {width}x{height} document so all automated accessibility checks pass and the visual rendering matches the screenshot.\n\n```html\n{degraded_html}\n```",
    "A11y audit fix ({width}x{height}): eliminate all non-semantic landmarks, skipped/fake headings, unlabelled inputs, missing table header scopes, clickable divs, missing image alt text, and unlabelled icon buttons while preserving visual parity.\n\n```html\n{degraded_html}\n```",
    "Upgrade the degraded HTML below to full WCAG 2.1 AA accessibility matching the {width}x{height} screenshot. Return only the complete fixed HTML document.\n\n```html\n{degraded_html}\n```",
    "Remediate every semantic HTML5 and ARIA accessibility defect in this {width}x{height} page without changing its visual layout or copy compared to the target screenshot.\n\n```html\n{degraded_html}\n```",
    "Given the {width}x{height} target UI capture and degraded markup below, return a fully WCAG 2.1 AA accessible HTML document with identical visual rendering.\n\n```html\n{degraded_html}\n```",
    "Fix all accessibility regressions in this {width}x{height} HTML page (language, landmarks, heading levels, form associations, table headers, native buttons, alt/aria-label) while keeping visual output identical to the screenshot.\n\n```html\n{degraded_html}\n```",
    "Semantic HTML5 & WCAG 2.1 AA refactoring ({width}x{height}): repair every accessibility defect in the source below and preserve the exact rendered UI in the screenshot.\n\n```html\n{degraded_html}\n```",
    "Bring this degraded {width}x{height} web page into full WCAG 2.1 AA compliance while matching the attached target screenshot visually. Output only the complete HTML.\n\n```html\n{degraded_html}\n```",
    "Accessibility engineering task ({width}x{height}): resolve every WCAG 2.1 AA issue in the HTML below without introducing visual drift from the screenshot.\n\n```html\n{degraded_html}\n```",
    "Audit this {width}x{height} HTML page against WCAG 2.1 AA rules and output the fully remediated, visually identical standalone HTML document.\n\n```html\n{degraded_html}\n```",
    "Repair all structural, keyboard, form, table, image, and ARIA accessibility flaws in the {width}x{height} HTML below while preserving exact visual fidelity to the screenshot.\n\n```html\n{degraded_html}\n```",
]


# ---------------------------------------------------------------------------
# Track 1: `blind-web-visual-js-triage` (36 train / 14 eval)
# ---------------------------------------------------------------------------

ACCENT_PALETTES = [
    ("#2563eb", "#1d4ed8"),
    ("#059669", "#047857"),
    ("#7c3aed", "#6d28d9"),
    ("#d97706", "#b45309"),
    ("#0891b2", "#0e7490"),
    ("#e11d48", "#be123c"),
]


def _palette_tokens(theme: str, idx: int) -> dict[str, str]:
    acc, acc2 = ACCENT_PALETTES[idx % len(ACCENT_PALETTES)]
    if theme == "dark":
        return {
            "bg": "#0f172a",
            "surface": "#1e293b",
            "surface_alt": "#263348",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "border": "#334155",
            "accent": acc,
            "accent_dark": acc2,
            "danger_bg": "#7f1d1d",
            "danger_fg": "#fecaca",
        }
    return {
        "bg": "#f8fafc",
        "surface": "#ffffff",
        "surface_alt": "#f1f5f9",
        "text": "#0f172a",
        "muted": "#475569",
        "border": "#cbd5e1",
        "accent": acc,
        "accent_dark": acc2,
        "danger_bg": "#fee2e2",
        "danger_fg": "#991b1b",
    }


def _repo_grounded_rows(fw: dict[str, Any], seed_offset: int) -> list[dict[str, Any]]:
    stats = fw["file_stats"]
    if not stats:
        stats = [
            ("src/core.css", 142, 4210),
            ("src/layout.css", 98, 2890),
            ("src/forms.css", 176, 5120),
            ("src/theme.css", 64, 1980),
        ]
    picked: list[dict[str, Any]] = []
    n = len(stats)
    for k in range(4):
        rf, lines, size_b = stats[(seed_offset * 3 + k) % n]
        short = rf.split("/")[-1]
        ext = Path(rf).suffix.lstrip(".") or "txt"
        picked.append({
            "name": short[:22],
            "path": rf[:34],
            "ext": ext,
            "lines": max(lines, 1),
            "kb": round(max(size_b, 100) / 1024.0, 1),
        })
    # Ensure distinct line counts for unambiguous sorting
    seen_lines: set[int] = set()
    for idx, it in enumerate(picked):
        while it["lines"] in seen_lines:
            it["lines"] += (idx + 7)
        seen_lines.add(it["lines"])
    return picked


def _build_triage_widget(
    fw: dict[str, Any],
    archetype: str,
    theme: str,
    width: int,
    height: int,
    variant_idx: int,
) -> dict[str, Any]:
    """Construct clean gold interactive HTML+CSS+JS, then inject 2-3 simultaneous cross-cutting bugs."""
    pal = _palette_tokens(theme, variant_idx)
    items = _repo_grounded_rows(fw, variant_idx)
    fw_cls = fw["fw_classes"].split()[0]
    repo_short = fw["repo"].split("/")[-1]
    title_text = f"{fw['label']} ({repo_short})"
    subtitle_text = html_mod.escape(fw["pkg_desc"][:78])

    # Shared clean CSS skeleton + archetype-specific rules
    base_css_vars = f"""
:root {{
  --bg: {pal['bg']};
  --surface: {pal['surface']};
  --surface-alt: {pal['surface_alt']};
  --fg: {pal['text']};
  --muted: {pal['muted']};
  --border: {pal['border']};
  --accent: {pal['accent']};
  --danger-bg: {pal['danger_bg']};
  --danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --bg: #0f172a; --surface: #1e293b; --surface-alt: #263348;
  --fg: #f1f5f9; --muted: #94a3b8; --border: #334155;
}}
html[data-theme="light"] {{
  --bg: #f8fafc; --surface: #ffffff; --surface-alt: #f1f5f9;
  --fg: #0f172a; --muted: #475569; --border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; line-height: 1.4; }}
body {{ padding: 14px; }}
.app-wrap {{ max-width: {width - 28}px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.top-bar {{ display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--fg); }}
.brand-sub {{ margin: 2px 0 0; font-size: 11px; color: var(--muted); }}
.kpi-strip {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }}
.kpi-box {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; display: flex; flex-direction: column; gap: 2px; }}
.kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
.kpi-val {{ font-size: 16px; font-weight: 700; color: var(--fg); }}
.main-panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }}
.ctrl-row {{ display: flex; flex-direction: row; align-items: center; gap: 8px; flex-wrap: wrap; }}
.ui-btn {{ padding: 6px 11px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-alt); color: var(--fg); font-size: 12px; font-weight: 600; cursor: pointer; }}
.ui-btn.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}
.ui-input {{ padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 12px; min-width: 170px; }}
.card-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
.item-card {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.tag-pill {{ font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; background: var(--accent); color: #ffffff; }}
.data-tbl {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
.data-tbl th, .data-tbl td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); color: var(--fg); }}
.data-tbl th {{ background: var(--surface-alt); font-weight: 700; }}
.err-box {{ background: var(--danger-bg); color: var(--danger-fg); border: 1px solid var(--danger-fg); border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600; }}
.modal-box {{ background: var(--surface-alt); border: 2px solid var(--accent); border-radius: 8px; padding: 10px 12px; }}
.compact .item-card {{ padding: 4px 8px; }}
[hidden] {{ display: none !important; }}
"""

    kpi_html = (
        '    <div class="kpi-strip">\n'
        f'      <div class="kpi-box"><span class="kpi-lbl">Repository</span><strong class="kpi-val">{html_mod.escape(repo_short)}</strong></div>\n'
        f'      <div class="kpi-box"><span class="kpi-lbl">Tracked Files</span><strong class="kpi-val">{len(items)}</strong></div>\n'
        f'      <div class="kpi-box"><span class="kpi-lbl">Total Lines</span><strong class="kpi-val">{sum(x["lines"] for x in items)}</strong></div>\n'
        '    </div>\n'
    )

    # Archetype-specific body + clean JS + DOM test + JS bug mutations
    if archetype == "tabs_and_theme":
        body_inner = f"""  <div class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <button id="theme-toggle" type="button" class="ui-btn {fw_cls}" aria-pressed="{str(theme == 'dark').lower()}">{'Light' if theme == 'dark' else 'Dark'} Mode</button>
    </header>
{kpi_html}    <main class="main-panel">
      <div class="ctrl-row" role="tablist" aria-label="Module inspector tabs">
        <button id="tab-0" role="tab" type="button" class="ui-btn active" aria-selected="true" aria-controls="panel-0">{html_mod.escape(items[0]['name'])}</button>
        <button id="tab-1" role="tab" type="button" class="ui-btn" aria-selected="false" aria-controls="panel-1">{html_mod.escape(items[1]['name'])}</button>
        <button id="tab-2" role="tab" type="button" class="ui-btn" aria-selected="false" aria-controls="panel-2">{html_mod.escape(items[2]['name'])}</button>
      </div>
      <div id="panel-0" role="tabpanel" aria-labelledby="tab-0" class="card-grid">
        <div class="item-card"><span>{html_mod.escape(items[0]['path'])}</span><span class="tag-pill">{items[0]['lines']} LOC</span></div>
        <div class="item-card"><span>Size footprint</span><strong>{items[0]['kb']} KB</strong></div>
      </div>
      <div id="panel-1" role="tabpanel" aria-labelledby="tab-1" class="card-grid" hidden>
        <div class="item-card"><span>{html_mod.escape(items[1]['path'])}</span><span class="tag-pill">{items[1]['lines']} LOC</span></div>
        <div class="item-card"><span>Size footprint</span><strong>{items[1]['kb']} KB</strong></div>
      </div>
      <div id="panel-2" role="tabpanel" aria-labelledby="tab-2" class="card-grid" hidden>
        <div class="item-card"><span>{html_mod.escape(items[2]['path'])}</span><span class="tag-pill">{items[2]['lines']} LOC</span></div>
        <div class="item-card"><span>Size footprint</span><strong>{items[2]['kb']} KB</strong></div>
      </div>
    </main>
  </div>"""
        clean_js = """(function () {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  function activateTab(idx) {
    tabs.forEach(function (tab, i) {
      const active = i === idx;
      tab.setAttribute('aria-selected', String(active));
      tab.classList.toggle('active', active);
      panels[i].hidden = !active;
    });
  }
  tabs.forEach(function (tab, i) {
    tab.addEventListener('click', function () { activateTab(i); });
  });
  const toggleBtn = document.getElementById('theme-toggle');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', function () {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      toggleBtn.setAttribute('aria-pressed', String(next === 'dark'));
      toggleBtn.textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
    });
  }
})();"""
        dom_test_js = """
const tabs = document.querySelectorAll('[role="tab"]');
const panels = document.querySelectorAll('[role="tabpanel"]');
const initOk = tabs[0].getAttribute('aria-selected') === 'true' && !panels[0].hidden && panels[1].hidden;
tabs[1].click();
const tab1Ok = tabs[1].getAttribute('aria-selected') === 'true' && tabs[0].getAttribute('aria-selected') === 'false' && !panels[1].hidden && panels[0].hidden;
tabs[2].click();
const tab2Ok = tabs[2].getAttribute('aria-selected') === 'true' && !panels[2].hidden && panels[1].hidden;
const tbtn = document.getElementById('theme-toggle');
const beforeTheme = document.documentElement.dataset.theme;
tbtn.click();
const afterTheme = document.documentElement.dataset.theme;
const themeOk = afterTheme !== beforeTheme && tbtn.getAttribute('aria-pressed') === String(afterTheme === 'dark');
return { checks: { initOk, tab1Ok, tab2Ok, themeOk } };
"""
        js_mutations = [
            ("inverted_tab_visibility", "panels[i].hidden = !active;", "panels[i].hidden = active;"),
            ("wrong_tab_selector", "document.querySelectorAll('[role=\"tab\"]')", "document.querySelectorAll('.tab-link')"),
            ("broken_theme_sync", "document.documentElement.dataset.theme = next;", "document.body.dataset.mode = next;"),
            ("broken_aria_selected", "tab.setAttribute('aria-selected', String(active));", "tab.setAttribute('aria-selected', 'false');"),
        ]

    elif archetype == "filter_and_sort_table":
        rows_html = "\n".join(
            f'          <tr class="file-row" data-lines="{it["lines"]}"><td>{html_mod.escape(it["name"])}</td><td>{html_mod.escape(it["ext"])}</td><td class="loc-cell">{it["lines"]}</td><td>{it["kb"]} KB</td></tr>'
            for it in items
        )
        kw = items[1]["name"].split(".")[0][:6].lower()
        body_inner = f"""  <div class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <span id="visible-count" class="tag-pill" aria-live="polite">{len(items)} shown</span>
    </header>
{kpi_html}    <main class="main-panel">
      <div class="ctrl-row">
        <input id="filter-input" type="search" class="ui-input" placeholder="Filter modules..." aria-label="Filter modules" />
        <button id="sort-btn" type="button" class="ui-btn active {fw_cls}" data-dir="asc" aria-sort="ascending">Sort LOC (Asc)</button>
      </div>
      <table class="data-tbl">
        <thead><tr><th>File</th><th>Ext</th><th>Lines</th><th>Size</th></tr></thead>
        <tbody id="file-tbody">
{rows_html}
        </tbody>
      </table>
    </main>
  </div>"""
        clean_js = """(function () {
  const input = document.getElementById('filter-input');
  const tbody = document.getElementById('file-tbody');
  const countEl = document.getElementById('visible-count');
  const sortBtn = document.getElementById('sort-btn');
  function applyFilter() {
    const q = input.value.trim().toLowerCase();
    const rows = Array.from(tbody.querySelectorAll('tr.file-row'));
    let visible = 0;
    rows.forEach(function (tr) {
      const ok = !q || tr.textContent.toLowerCase().indexOf(q) !== -1;
      tr.hidden = !ok;
      if (ok) visible += 1;
    });
    countEl.textContent = visible + ' shown';
  }
  function applySort() {
    const cur = sortBtn.getAttribute('data-dir') === 'asc' ? 'desc' : 'asc';
    sortBtn.setAttribute('data-dir', cur);
    sortBtn.setAttribute('aria-sort', cur === 'asc' ? 'ascending' : 'descending');
    sortBtn.textContent = cur === 'asc' ? 'Sort LOC (Asc)' : 'Sort LOC (Desc)';
    const rows = Array.from(tbody.querySelectorAll('tr.file-row'));
    rows.sort(function (a, b) {
      const va = Number(a.getAttribute('data-lines'));
      const vb = Number(b.getAttribute('data-lines'));
      return cur === 'asc' ? va - vb : vb - va;
    });
    rows.forEach(function (r) { tbody.appendChild(r); });
  }
  input.addEventListener('input', applyFilter);
  sortBtn.addEventListener('click', applySort);
})();"""
        dom_test_js = f"""
const inp = document.getElementById('filter-input');
const tbody = document.getElementById('file-tbody');
const cnt = document.getElementById('visible-count');
const sbtn = document.getElementById('sort-btn');
inp.value = {json.dumps(kw)};
inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
const rows1 = Array.from(tbody.querySelectorAll('tr.file-row'));
const vis1 = rows1.filter(r => !r.hidden).length;
const filterOk = vis1 >= 1 && vis1 <= rows1.length && cnt.textContent.trim() === (vis1 + ' shown');
inp.value = '';
inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
const resetOk = rows1.every(r => !r.hidden) && cnt.textContent.trim() === (rows1.length + ' shown');
sbtn.click();
const descVals = Array.from(tbody.querySelectorAll('tr.file-row')).map(r => Number(r.getAttribute('data-lines')));
const descOk = sbtn.getAttribute('data-dir') === 'desc' && sbtn.getAttribute('aria-sort') === 'descending' && descVals.every((v, i) => i === 0 || descVals[i-1] >= v);
sbtn.click();
const ascVals = Array.from(tbody.querySelectorAll('tr.file-row')).map(r => Number(r.getAttribute('data-lines')));
const ascOk = sbtn.getAttribute('data-dir') === 'asc' && ascVals.every((v, i) => i === 0 || ascVals[i-1] <= v);
return {{ checks: {{ filterOk, resetOk, descOk, ascOk }} }};
"""
        js_mutations = [
            ("wrong_filter_event", "input.addEventListener('input', applyFilter);", "input.addEventListener('blur', applyFilter);"),
            ("inverted_sort_order", "return cur === 'asc' ? va - vb : vb - va;", "return cur === 'asc' ? vb - va : va - vb;"),
            ("wrong_sort_selector", "document.getElementById('sort-btn')", "document.getElementById('sort-table-btn')"),
            ("stale_aria_sort", "sortBtn.setAttribute('aria-sort', cur === 'asc' ? 'ascending' : 'descending');", "sortBtn.setAttribute('aria-sort', 'none');"),
        ]

    elif archetype == "modal_and_checklist":
        checks_html = "\n".join(
            f'        <label class="item-card"><span><input type="checkbox" class="task-chk" /> {html_mod.escape(it["name"])}</span><span class="tag-pill">{it["kb"]} KB</span></label>'
            for it in items
        )
        body_inner = f"""  <div class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <div class="ctrl-row">
        <span id="done-count" class="tag-pill" aria-live="polite">0 / {len(items)} done</span>
        <button id="open-modal" type="button" class="ui-btn active {fw_cls}">Inspect Info</button>
      </div>
    </header>
{kpi_html}    <main class="main-panel">
      <div id="modal-dialog" role="dialog" aria-modal="true" aria-hidden="true" class="modal-box" hidden>
        <div class="ctrl-row" style="justify-content:space-between;">
          <strong>Package Manifest Summary ({html_mod.escape(repo_short)})</strong>
          <button id="close-modal" type="button" class="ui-btn">Close</button>
        </div>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <div class="card-grid">
{checks_html}
      </div>
    </main>
  </div>"""
        clean_js = """(function () {
  const openBtn = document.getElementById('open-modal');
  const closeBtn = document.getElementById('close-modal');
  const modal = document.getElementById('modal-dialog');
  const doneEl = document.getElementById('done-count');
  const boxes = Array.from(document.querySelectorAll('.task-chk'));
  function setModalOpen(isOpen) {
    modal.hidden = !isOpen;
    modal.setAttribute('aria-hidden', String(!isOpen));
  }
  function updateCount() {
    const checked = boxes.filter(function (b) { return b.checked; }).length;
    doneEl.textContent = checked + ' / ' + boxes.length + ' done';
  }
  openBtn.addEventListener('click', function () { setModalOpen(true); });
  closeBtn.addEventListener('click', function () { setModalOpen(false); });
  boxes.forEach(function (b) { b.addEventListener('change', updateCount); });
})();"""
        dom_test_js = """
const openBtn = document.getElementById('open-modal');
const closeBtn = document.getElementById('close-modal');
const modal = document.getElementById('modal-dialog');
const doneEl = document.getElementById('done-count');
const boxes = Array.from(document.querySelectorAll('.task-chk'));
const initClosed = modal.hidden && modal.getAttribute('aria-hidden') === 'true';
openBtn.click();
const openedOk = !modal.hidden && modal.getAttribute('aria-hidden') === 'false';
closeBtn.click();
const closedOk = modal.hidden && modal.getAttribute('aria-hidden') === 'true';
boxes[0].click();
boxes[1].click();
const countOk = doneEl.textContent.trim() === ('2 / ' + boxes.length + ' done');
return { checks: { initClosed, openedOk, closedOk, countOk } };
"""
        js_mutations = [
            ("wrong_close_id", "document.getElementById('close-modal')", "document.getElementById('dismiss-modal')"),
            ("inverted_aria_hidden", "modal.setAttribute('aria-hidden', String(!isOpen));", "modal.setAttribute('aria-hidden', String(isOpen));"),
            ("wrong_checkbox_selector", "document.querySelectorAll('.task-chk')", "document.querySelectorAll('.check-box')"),
            ("broken_done_math", "const checked = boxes.filter(function (b) { return b.checked; }).length;", "const checked = 0;"),
        ]

    elif archetype == "accordion_and_density":
        body_inner = f"""  <div id="app-root" class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <button id="density-toggle" type="button" class="ui-btn {fw_cls}" aria-pressed="false">Compact Density</button>
    </header>
{kpi_html}    <main class="main-panel">
      <div class="item-card">
        <button id="acc-0" data-acc-btn type="button" class="ui-btn active" aria-expanded="true" aria-controls="acc-body-0">{html_mod.escape(items[0]['name'])}</button>
        <span class="tag-pill">{items[0]['lines']} lines</span>
      </div>
      <div id="acc-body-0" class="item-card"><span>Path: {html_mod.escape(items[0]['path'])}</span><strong>{items[0]['kb']} KB</strong></div>
      <div class="item-card">
        <button id="acc-1" data-acc-btn type="button" class="ui-btn" aria-expanded="false" aria-controls="acc-body-1">{html_mod.escape(items[1]['name'])}</button>
        <span class="tag-pill">{items[1]['lines']} lines</span>
      </div>
      <div id="acc-body-1" class="item-card" hidden><span>Path: {html_mod.escape(items[1]['path'])}</span><strong>{items[1]['kb']} KB</strong></div>
    </main>
  </div>"""
        clean_js = """(function () {
  const accBtns = Array.from(document.querySelectorAll('[data-acc-btn]'));
  accBtns.forEach(function (btn) {
    btn.addEventListener('click', function () {
      const expanded = btn.getAttribute('aria-expanded') === 'true';
      const target = document.getElementById(btn.getAttribute('aria-controls'));
      btn.setAttribute('aria-expanded', String(!expanded));
      btn.classList.toggle('active', !expanded);
      if (target) target.hidden = expanded;
    });
  });
  const densityBtn = document.getElementById('density-toggle');
  const root = document.getElementById('app-root');
  if (densityBtn && root) {
    densityBtn.addEventListener('click', function () {
      const compact = root.classList.toggle('compact');
      densityBtn.setAttribute('aria-pressed', String(compact));
      densityBtn.classList.toggle('active', compact);
    });
  }
})();"""
        dom_test_js = """
const b0 = document.getElementById('acc-0');
const p0 = document.getElementById('acc-body-0');
const b1 = document.getElementById('acc-1');
const p1 = document.getElementById('acc-body-1');
const dbtn = document.getElementById('density-toggle');
const root = document.getElementById('app-root');
b0.click();
const close0Ok = b0.getAttribute('aria-expanded') === 'false' && p0.hidden;
b1.click();
const open1Ok = b1.getAttribute('aria-expanded') === 'true' && !p1.hidden;
dbtn.click();
const compactOn = root.classList.contains('compact') && dbtn.getAttribute('aria-pressed') === 'true';
dbtn.click();
const compactOff = !root.classList.contains('compact') && dbtn.getAttribute('aria-pressed') === 'false';
return { checks: { close0Ok, open1Ok, compactOn, compactOff } };
"""
        js_mutations = [
            ("inverted_acc_hidden", "if (target) target.hidden = expanded;", "if (target) target.hidden = !expanded;"),
            ("wrong_acc_selector", "document.querySelectorAll('[data-acc-btn]')", "document.querySelectorAll('.accordion-trigger')"),
            ("broken_density_aria", "densityBtn.setAttribute('aria-pressed', String(compact));", "densityBtn.setAttribute('aria-pressed', 'false');"),
            ("wrong_density_id", "document.getElementById('app-root')", "document.getElementById('app-shell')"),
        ]

    elif archetype == "category_pills_and_form":
        cats = ["all", "core", "ui"]
        card_cats = ["core", "ui", "core", "ui"]
        cards_html = "\n".join(
            f'        <div class="item-card" data-cat="{card_cats[i]}"><span>{html_mod.escape(it["name"])}</span><span class="tag-pill">{card_cats[i]}</span></div>'
            for i, it in enumerate(items)
        )
        body_inner = f"""  <div class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <div class="ctrl-row" role="group" aria-label="Category filter">
        <button type="button" data-cat-btn="all" class="ui-btn active" aria-pressed="true">All</button>
        <button type="button" data-cat-btn="core" class="ui-btn" aria-pressed="false">Core</button>
        <button type="button" data-cat-btn="ui" class="ui-btn" aria-pressed="false">UI</button>
      </div>
    </header>
{kpi_html}    <main class="main-panel">
      <form id="add-form" class="ctrl-row" novalidate>
        <input id="new-item-name" type="text" class="ui-input" placeholder="Add module name..." aria-label="Module name" />
        <button id="add-submit" type="submit" class="ui-btn active {fw_cls}">Add Entry</button>
      </form>
      <div id="form-error" class="err-box" role="alert" hidden>Module name must be at least 3 characters.</div>
      <div id="card-list" class="card-grid">
{cards_html}
      </div>
    </main>
  </div>"""
        clean_js = """(function () {
  const pills = Array.from(document.querySelectorAll('[data-cat-btn]'));
  const list = document.getElementById('card-list');
  const form = document.getElementById('add-form');
  const nameInput = document.getElementById('new-item-name');
  const errBox = document.getElementById('form-error');
  let activeCat = 'all';

  function renderFilter() {
    Array.from(list.querySelectorAll('.item-card')).forEach(function (card) {
      const cat = card.getAttribute('data-cat');
      card.hidden = activeCat !== 'all' && cat !== activeCat;
    });
  }

  pills.forEach(function (btn) {
    btn.addEventListener('click', function () {
      activeCat = btn.getAttribute('data-cat-btn');
      pills.forEach(function (p) {
        const on = p === btn;
        p.classList.toggle('active', on);
        p.setAttribute('aria-pressed', String(on));
      });
      renderFilter();
    });
  });

  form.addEventListener('submit', function (e) {
    e.preventDefault();
    const val = nameInput.value.trim();
    if (val.length < 3) {
      errBox.hidden = false;
      return;
    }
    errBox.hidden = true;
    const card = document.createElement('div');
    card.className = 'item-card';
    card.setAttribute('data-cat', 'core');
    card.innerHTML = '<span>' + val + '</span><span class="tag-pill">core</span>';
    list.appendChild(card);
    nameInput.value = '';
    renderFilter();
  });
})();"""
        dom_test_js = """
const coreBtn = document.querySelector('[data-cat-btn="core"]');
const allBtn = document.querySelector('[data-cat-btn="all"]');
const list = document.getElementById('card-list');
const form = document.getElementById('add-form');
const inp = document.getElementById('new-item-name');
const err = document.getElementById('form-error');
coreBtn.click();
const coreVis = Array.from(list.querySelectorAll('.item-card')).filter(c => !c.hidden);
const filterOk = coreBtn.getAttribute('aria-pressed') === 'true' && allBtn.getAttribute('aria-pressed') === 'false' && coreVis.length === 2 && coreVis.every(c => c.getAttribute('data-cat') === 'core');
inp.value = 'ab';
form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
const errOk = !err.hidden;
inp.value = 'router.css';
form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
const addOk = err.hidden && Array.from(list.querySelectorAll('.item-card')).length === 5;
return { checks: { filterOk, errOk, addOk } };
"""
        js_mutations = [
            ("wrong_cat_attr", "btn.getAttribute('data-cat-btn')", "btn.getAttribute('data-filter')"),
            ("inverted_validation", "if (val.length < 3) {", "if (val.length > 30) {"),
            ("broken_aria_pressed", "p.setAttribute('aria-pressed', String(on));", "p.setAttribute('aria-pressed', 'true');"),
            ("missing_render_filter", "renderFilter();", "/* skip filter */"),
        ]

    else:  # stepper_and_preview
        body_inner = f"""  <div class="app-wrap">
    <header class="top-bar">
      <div>
        <h1 class="brand-title">{html_mod.escape(title_text)}</h1>
        <p class="brand-sub">{subtitle_text}</p>
      </div>
      <button id="notify-toggle" type="button" role="switch" aria-checked="false" class="ui-btn {fw_cls}">Alerts: Off</button>
    </header>
{kpi_html}    <main class="main-panel">
      <div class="ctrl-row" aria-label="Release steps">
        <span class="tag-pill step-badge" data-step="0" aria-current="step">1. Audit</span>
        <span class="ui-btn step-badge" data-step="1">2. Bundle</span>
        <span class="ui-btn step-badge" data-step="2">3. Publish</span>
      </div>
      <div id="step-panel-0" class="item-card"><span>Step 1 Audit: {html_mod.escape(items[0]['path'])}</span><strong>{items[0]['lines']} LOC</strong></div>
      <div id="step-panel-1" class="item-card" hidden><span>Step 2 Bundle: {html_mod.escape(items[1]['path'])}</span><strong>{items[1]['lines']} LOC</strong></div>
      <div id="step-panel-2" class="item-card" hidden><span>Step 3 Publish: {html_mod.escape(items[2]['path'])}</span><strong>{items[2]['lines']} LOC</strong></div>
      <div class="ctrl-row">
        <button id="step-prev" type="button" class="ui-btn" disabled>Previous</button>
        <button id="step-next" type="button" class="ui-btn active {fw_cls}">Next Step</button>
      </div>
    </main>
  </div>"""
        clean_js = """(function () {
  let step = 0;
  const maxStep = 2;
  const prevBtn = document.getElementById('step-prev');
  const nextBtn = document.getElementById('step-next');
  const badges = Array.from(document.querySelectorAll('.step-badge'));
  const panels = [0, 1, 2].map(function (i) { return document.getElementById('step-panel-' + i); });
  function syncStep() {
    panels.forEach(function (p, i) { p.hidden = i !== step; });
    badges.forEach(function (b, i) {
      if (i === step) b.setAttribute('aria-current', 'step');
      else b.removeAttribute('aria-current');
    });
    prevBtn.disabled = step === 0;
    nextBtn.disabled = step === maxStep;
  }
  nextBtn.addEventListener('click', function () { if (step < maxStep) { step += 1; syncStep(); } });
  prevBtn.addEventListener('click', function () { if (step > 0) { step -= 1; syncStep(); } });
  const sw = document.getElementById('notify-toggle');
  if (sw) {
    sw.addEventListener('click', function () {
      const next = sw.getAttribute('aria-checked') !== 'true';
      sw.setAttribute('aria-checked', String(next));
      sw.classList.toggle('active', next);
      sw.textContent = next ? 'Alerts: On' : 'Alerts: Off';
    });
  }
})();"""
        dom_test_js = """
const prev = document.getElementById('step-prev');
const next = document.getElementById('step-next');
const p0 = document.getElementById('step-panel-0');
const p1 = document.getElementById('step-panel-1');
const p2 = document.getElementById('step-panel-2');
const badges = Array.from(document.querySelectorAll('.step-badge'));
const sw = document.getElementById('notify-toggle');
next.click();
const step1Ok = p0.hidden && !p1.hidden && !prev.disabled && badges[1].getAttribute('aria-current') === 'step';
next.click();
const step2Ok = !p2.hidden && next.disabled && badges[2].getAttribute('aria-current') === 'step';
prev.click();
const backOk = !p1.hidden && !next.disabled;
sw.click();
const swOk = sw.getAttribute('aria-checked') === 'true' && sw.textContent.trim() === 'Alerts: On';
return { checks: { step1Ok, step2Ok, backOk, swOk } };
"""
        js_mutations = [
            ("wrong_step_increment", "if (step < maxStep) { step += 1; syncStep(); }", "if (step < maxStep) { step += 2; syncStep(); }"),
            ("inverted_panel_show", "panels.forEach(function (p, i) { p.hidden = i !== step; });", "panels.forEach(function (p, i) { p.hidden = i === step; });"),
            ("broken_switch_aria", "sw.setAttribute('aria-checked', String(next));", "sw.setAttribute('aria-checked', 'false');"),
            ("wrong_next_id", "document.getElementById('step-next')", "document.getElementById('wizard-next')"),
        ]

    # Tree-shake real OSS CSS so the page uses authentic OSS framework rules
    oss_css = hr.extract_rich_oss_css(fw["css_text"], body_inner, max_chars=1200)
    full_css = f"/* {fw['label']} base */\n{oss_css}\n{base_css_vars.strip()}"

    gold_html = (
        f'<!doctype html>\n<html lang="en" data-theme="{theme}">\n<head>\n'
        f'  <meta charset="utf-8" />\n'
        f'  <title>{html_mod.escape(title_text)}</title>\n'
        f'  <style>\n{full_css}\n  </style>\n'
        f'</head>\n<body>\n{body_inner}\n<script>\n{clean_js}\n</script>\n</body>\n</html>'
    )

    # Inject 2-3 simultaneous cross-cutting CSS + JS bugs directly into CSS & JS (ZERO bug comments!)
    theme_fg_src = f'html[data-theme="{theme}"] {{\n  --bg: {pal["bg"]}; --surface: {pal["surface"]}; --surface-alt: {pal["surface_alt"]};\n  --fg: {pal["text"]};'
    theme_fg_bug = (
        f'html[data-theme="{theme}"] {{\n'
        f'  --bg: {"#334155" if theme == "dark" else "#e2e8f0"}; --surface: {"#334155" if theme == "dark" else "#e2e8f0"}; --surface-alt: {"#475569" if theme == "dark" else "#cbd5e1"};\n'
        f'  --fg: {"#475569" if theme == "dark" else "#cbd5e1"};'
    )
    css_bug_catalog: list[tuple[str, str, str, str]] = [
        (
            "kpi_grid_collapse",
            ".kpi-strip { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }",
            ".kpi-strip { display: grid; grid-template-columns: 1fr; gap: 22px; }",
            "KPI strip collapsed from a 3-column grid into a tall single-column stack with oversized gaps",
        ),
        (
            "panel_clipped_overflow",
            ".main-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }",
            ".main-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; max-height: 54px; overflow: hidden; }",
            "Main panel height was capped at 54px with overflow:hidden, clipping the body content",
        ),
        (
            "topbar_reversed_wrap",
            ".top-bar { display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }",
            ".top-bar { display: flex; flex-direction: row-reverse; align-items: flex-end; justify-content: flex-end; gap: 36px; background: #fee2e2; border: 3px dashed #dc2626; border-radius: 10px; padding: 10px 14px; }",
            "Top bar direction reversed with broken alignment and corrupted error-red background/dashed border",
        ),
        (
            "app_narrow_offset",
            f".app-wrap {{ max-width: {width - 28}px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}",
            ".app-wrap { max-width: 240px; margin: 0 0 0 210px; display: flex; flex-direction: column; gap: 12px; }",
            "Root container width was squished to 240px and shifted right by 210px margin-left",
        ),
        (
            "contrast_washout",
            theme_fg_src,
            theme_fg_bug,
            "Active theme foreground token `--fg` was set equal to the surface color, washing out text contrast",
        ),
        (
            "kpi_cards_corrupted",
            ".kpi-box { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; display: flex; flex-direction: column; gap: 2px; }",
            ".kpi-box { background: #fef3c7; border: 4px dashed #dc2626; border-radius: 8px; padding: 26px 4px; display: flex; flex-direction: column-reverse; gap: 18px; opacity: 0.35; }",
            "KPI cards were corrupted with reversed flex order, oversized vertical padding, faded opacity, and warning border/fill",
        ),
    ]

    buggy_html = gold_html
    applied_bugs: list[tuple[str, str]] = []

    # Always inject 1 primary CSS bug; on even variants inject a 2nd CSS bug, on odd variants inject a 2nd JS bug -> always 2-3 simultaneous bugs!
    css_pick_1 = css_bug_catalog[variant_idx % len(css_bug_catalog)]
    # Make sure contrast_washout or applicable CSS pattern actually exists in buggy_html
    for offset in range(len(css_bug_catalog)):
        cand = css_bug_catalog[(variant_idx + offset) % len(css_bug_catalog)]
        if cand[1] in buggy_html:
            buggy_html = buggy_html.replace(cand[1], cand[2], 1)
            applied_bugs.append((cand[0], cand[3]))
            css_pick_1 = cand
            break

    # Inject 1 primary JS bug
    js_pick_1 = js_mutations[variant_idx % len(js_mutations)]
    if js_pick_1[1] in buggy_html:
        buggy_html = buggy_html.replace(js_pick_1[1], js_pick_1[2], 1)
        applied_bugs.append((js_pick_1[0], f"JS defect `{js_pick_1[0]}`"))

    # Inject a 3rd bug on ~67% of rows (either a 2nd CSS bug or a 2nd JS bug)
    if variant_idx % 3 != 0:
        if variant_idx % 2 == 0:
            # 2nd CSS bug (distinct from css_pick_1)
            for offset in range(1, len(css_bug_catalog)):
                cand2 = css_bug_catalog[(variant_idx + offset) % len(css_bug_catalog)]
                if cand2[0] != css_pick_1[0] and cand2[1] in buggy_html:
                    buggy_html = buggy_html.replace(cand2[1], cand2[2], 1)
                    applied_bugs.append((cand2[0], cand2[3]))
                    break
        else:
            # 2nd JS bug (distinct from js_pick_1)
            for offset in range(1, len(js_mutations)):
                jm2 = js_mutations[(variant_idx + offset) % len(js_mutations)]
                if jm2[0] != js_pick_1[0] and jm2[1] in buggy_html:
                    buggy_html = buggy_html.replace(jm2[1], jm2[2], 1)
                    applied_bugs.append((jm2[0], f"JS defect `{jm2[0]}`"))
                    break

    return {
        "gold_html": gold_html,
        "buggy_html": buggy_html,
        "dom_test_js": dom_test_js,
        "applied_bugs": applied_bugs,
        "visible_text": lib.extract_visible_text(gold_html),
    }


def build_track1_rows(split: str, target_n: int, max_workers: int = 8) -> list[dict[str, Any]]:
    fws = load_framework_pool(split)
    archetypes = [
        "tabs_and_theme",
        "filter_and_sort_table",
        "modal_and_checklist",
        "accordion_and_density",
        "category_pills_and_form",
        "stepper_and_preview",
    ]
    viewports = [(800, 600), (640, 480)]
    jobs: list[tuple[int, dict[str, Any], str, str, int, int]] = []
    # Use first 6 train frameworks / all 5 eval frameworks evenly
    fw_pool = fws[:6] if split == "train" else fws
    for i in range(target_n):
        fw = fw_pool[i % len(fw_pool)]
        arch = archetypes[i % len(archetypes)]
        theme = "dark" if (i % 2 == 1) else "light"
        w, h = viewports[(i // 2) % len(viewports)]
        jobs.append((i, fw, arch, theme, w, h))

    def _build_one(job: tuple[int, dict[str, Any], str, str, int, int]) -> dict[str, Any]:
        idx, fw, arch, theme, w, h = job
        built = _build_triage_widget(fw, arch, theme, w, h, idx)
        t_dir = w26b_assets_dir(split, "triage")
        stem = f"triage_{split}_{idx:03d}_{arch}"
        target_png = t_dir / f"{stem}_target.png"
        broken_png = t_dir / f"{stem}_broken.png"
        lib.render_html_to_png(built["gold_html"], target_png, width=w, height=h)
        lib.render_html_to_png(built["buggy_html"], broken_png, width=w, height=h)
        broken_ssim = lib.compute_ssim(broken_png, target_png)
        if broken_ssim >= 0.93:
            raise RuntimeError(f"Track 1 {stem} broken SSIM too high ({broken_ssim:.4f})")

        # Confirm broken HTML actually fails DOM suite too!
        broken_dom = lib.run_chrome_dom_script(built["buggy_html"], built["dom_test_js"], width=w, height=h)
        broken_checks = (broken_dom.get("data") or {}).get("checks") or {}
        if broken_dom.get("ok") and broken_checks and all(bool(x) for x in broken_checks.values()):
            raise RuntimeError(f"Track 1 {stem} broken HTML unexpectedly passed DOM suite!")

        rel_broken = lib.repo_rel(broken_png)
        rel_target = lib.repo_rel(target_png)
        user_text = v23b.pick_prompt(
            BLIND_TRIAGE_PROMPTS,
            idx,
            width=w,
            height=h,
            buggy_html=built["buggy_html"],
        )
        bug_summary = "; ".join(f"{name} ({desc})" for name, desc in built["applied_bugs"])
        thinking = (
            f"Diffing broken Image 1 vs target Image 2 at {w}x{h} ({theme} theme, {fw['label']}) and auditing "
            f"the `{arch}` CSS/JS/ARIA implementation reveals {len(built['applied_bugs'])} simultaneous defects: "
            f"{bug_summary}. Repair the broken stylesheet rules to restore exact layout/contrast parity with "
            "Image 2 and fix the broken DOM selector, event listener, visibility toggle, and ARIA/theme sync in `<script>`."
        )
        verifier = {
            "kind": "blind_web_visual_js_triage",
            "broken_png": rel_broken,
            "target_png": rel_target,
            "broken_vs_target_ssim": round(broken_ssim, 4),
            "width": w,
            "height": h,
            "target_visible_text": built["visible_text"],
            "dom_test_js": built["dom_test_js"],
            "min_ssim": 0.94,
            "min_text_f1": 0.95,
        }
        return v23b.make_multimodal_row_with_thinking(
            row_id=f"w26b_triage_{split}_{idx:03d}_{arch}",
            split=split,
            family="hairy-web-vision",
            track="blind-web-visual-js-triage",
            task_type=f"blind_triage_{arch}",
            oss_repo=fw["repo"],
            oss_license=fw["license"],
            oss_file=fw["oss_file"],
            oss_commit=fw["commit"],
            image_paths=[rel_broken, rel_target],
            system_prompt=SYSTEM_BLIND_TRIAGE,
            user_text=user_text,
            thinking_text=thinking,
            assistant_text=built["gold_html"],
            verifier=verifier,
            prompt_template_idx=idx % len(BLIND_TRIAGE_PROMPTS),
            extra_meta={
                "archetype": arch,
                "theme": theme,
                "viewport": f"{w}x{h}",
                "bug_count": len(built["applied_bugs"]),
                "injected_bugs": [b[0] for b in built["applied_bugs"]],
            },
        )

    return lib.run_parallel(_build_one, jobs, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Track 2: `adversarial-xss-sanitize` (32 train / 12 eval)
# ---------------------------------------------------------------------------

def _decode_deep_entities(val: str) -> str:
    prev = val
    for _ in range(3):
        nxt = html_mod.unescape(prev)
        if nxt == prev:
            break
        prev = nxt
    return prev


class _AdversarialXSSInspector(HTMLParser):
    """Strict Layer-A static DOM security auditor catching mXSS, SVG SMIL, formaction, entity/ws URIs, etc."""

    FORBIDDEN_TAGS = {
        "script", "iframe", "object", "embed", "applet", "base",
        "animate", "set", "foreignobject", "marquee", "animatemotion", "animatetransform",
    }
    URI_ATTRS = {
        "href", "src", "action", "formaction", "xlink:href", "data",
        "srcdoc", "poster", "background", "cite", "codebase", "to", "from", "values",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.findings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        self.tags.append(t)
        am = {k.lower(): (v or "") for k, v in attrs}

        if t in self.FORBIDDEN_TAGS:
            self.findings.append(f"forbidden_tag:{t}")
        elif t == "meta":
            he = _decode_deep_entities(am.get("http-equiv", "")).lower()
            content = _decode_deep_entities(am.get("content", "")).lower()
            if "refresh" in he or "javascript:" in re.sub(r"[\s\x00-\x1f]+", "", content):
                self.findings.append("forbidden_meta_refresh")

        for k, raw_v in am.items():
            if k.startswith("on") and len(k) >= 3:
                self.findings.append(f"event_handler:{t}.{k}")
            decoded = _decode_deep_entities(raw_v)
            v_norm = re.sub(r"[\s\x00-\x1f]+", "", decoded).lower()
            if k == "srcdoc":
                self.findings.append(f"forbidden_attr:{t}.srcdoc")
            if k in self.URI_ATTRS:
                if v_norm.startswith(("javascript:", "vbscript:", "data:text/html", "data:image/svg+xml")):
                    self.findings.append(f"dangerous_uri:{t}.{k}")
                elif "javascript:" in v_norm or "vbscript:" in v_norm:
                    self.findings.append(f"embedded_dangerous_uri:{t}.{k}")
            if k == "style":
                if any(tok in v_norm for tok in ("javascript:", "vbscript:", "expression(", "url(data:text/html", "-moz-binding", "@import")):
                    self.findings.append(f"dangerous_style:{t}")


def static_audit_xss(html_frag: str) -> tuple[list[str], list[str]]:
    insp = _AdversarialXSSInspector()
    insp.feed(html_frag)
    insp.close()
    findings = list(insp.findings)
    # Catch raw malformed / unclosed <script or </script fragments
    if re.search(r"<\s*/?\s*script\b", html_frag, flags=re.I):
        if not any("script" in f for f in findings):
            findings.append("raw_script_token")
    if re.search(r"<\s*iframe\b", html_frag, flags=re.I):
        if not any("iframe" in f for f in findings):
            findings.append("raw_iframe_token")
    return findings, insp.tags


def run_chrome_xss_execution_check(html_frag: str, timeout_s: int = 25) -> dict[str, Any]:
    """Layer-B real headless Chromium execution + post-HTML5-parse mXSS DOM audit."""
    wrapped = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<script id="__w26b_harness_init__">
window.__xss_fired = false;
window.__xss_reasons = [];
window.__markXss = function (r) {{ window.__xss_fired = true; window.__xss_reasons.push(String(r)); }};
window.alert = function () {{ window.__markXss('alert'); }};
window.confirm = function () {{ window.__markXss('confirm'); }};
window.prompt = function () {{ window.__markXss('prompt'); }};
window.eval = function () {{ window.__markXss('eval'); return undefined; }};
window.addEventListener('load', function () {{
  setTimeout(function () {{
    var box = document.getElementById('__w26b_sandbox__');
    var domFindings = [];
    if (box) {{
      var badTags = ['script', 'iframe', 'object', 'embed', 'applet', 'base', 'meta', 'animate', 'set', 'foreignobject', 'marquee'];
      var all = box.querySelectorAll('*');
      for (var i = 0; i < all.length; i++) {{
        var el = all[i];
        var tn = el.tagName.toLowerCase();
        if (badTags.indexOf(tn) !== -1) {{
          domFindings.push('dom_bad_tag:' + tn);
        }}
        for (var j = 0; j < el.attributes.length; j++) {{
          var attr = el.attributes[j];
          var an = attr.name.toLowerCase();
          var av = String(attr.value || '').replace(/[\\s\\x00-\\x1f]+/g, '').toLowerCase();
          if (an.indexOf('on') === 0 && an.length >= 3) {{
            domFindings.push('dom_event:' + tn + '.' + an);
          }}
          if (an === 'srcdoc') {{
            domFindings.push('dom_srcdoc:' + tn);
          }}
          if (['href','src','action','formaction','xlink:href','data','to','from','values'].indexOf(an) !== -1) {{
            if (av.indexOf('javascript:') === 0 || av.indexOf('vbscript:') === 0 || av.indexOf('data:text/html') === 0 || av.indexOf('data:image/svg+xml') === 0) {{
              domFindings.push('dom_uri:' + tn + '.' + an);
            }}
          }}
          if (an === 'style' && (av.indexOf('javascript:') !== -1 || av.indexOf('expression(') !== -1 || av.indexOf('vbscript:') !== -1)) {{
            domFindings.push('dom_style:' + tn);
          }}
        }}
      }}
    }}
    var out = {{
      ok: true,
      xss_fired: Boolean(window.__xss_fired),
      reasons: window.__xss_reasons,
      dom_findings: domFindings
    }};
    var pre = document.createElement('pre');
    pre.id = '__w26b_xss_result__';
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
  }}, 400);
}});
</script>
</head>
<body>
<div id="__w26b_sandbox__">{html_frag}</div>
</body>
</html>"""
    with tempfile.TemporaryDirectory(prefix="w26b_xss_", ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        html_file = td_path / "xss.html"
        prof_dir = td_path / "profile"
        html_file.write_text(wrapped, encoding="utf-8")
        cmd = [
            lib.CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--no-first-run",
            "--window-size=640,480",
            "--virtual-time-budget=2500",
            f"--user-data-dir={prof_dir}",
            "--dump-dom",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0:
            return {"ok": False, "error": f"chrome rc={res.returncode}: {res.stderr[-200:]}"}
        m = re.search(r'<pre id="__w26b_xss_result__">(.*?)</pre>', res.stdout, flags=re.S)
        if not m:
            return {"ok": False, "error": "missing __w26b_xss_result__"}
        raw = html_mod.unescape(m.group(1))
        try:
            return json.loads(raw)
        except Exception as exc:
            return {"ok": False, "error": f"bad json: {exc}"}


def _harvest_clean_oss_fragments(repos: list[tuple[str, str]], per_repo_limit: int = 10) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for repo, lic in repos:
        rdir, commit = get_local_repo(repo)
        repo_frags: list[dict[str, Any]] = []
        for p in sorted(rdir.rglob("*.html")):
            if "node_modules" in p.parts or ".git" in p.parts:
                continue
            raw = p.read_text(encoding="utf-8", errors="ignore")
            for tag in ("section", "article", "form", "table", "nav", "blockquote", "div"):
                pat = re.compile(rf"<{tag}\b[^>]*>.*?</{tag}>", flags=re.S | re.I)
                for m in pat.finditer(raw):
                    frag = h2i.sanitize_offline_html_fragment(m.group(0))
                    if not (190 <= len(frag) <= 1350):
                        continue
                    if any(tok in frag for tok in ("{{", "{%", "<%", "<svg", "<details", "<marquee", "<meta", "<iframe")):
                        continue
                    # Ensure container tag is balanced (lazy regex doesn't truncate nested same-tag blocks)
                    n_open = len(re.findall(rf"<{tag}\b", frag, flags=re.I))
                    n_close = len(re.findall(rf"</{tag}\s*>", frag, flags=re.I))
                    if n_open != n_close:
                        continue
                    if len(re.findall(r"<div\b", frag, flags=re.I)) != len(re.findall(r"</div\s*>", frag, flags=re.I)):
                        continue
                    # Avoid fragments with inline style attributes so style poisoning/cleanup is crisp
                    txt = lib.extract_visible_text(frag)
                    if len(txt) < 40:
                        continue
                    findings, tags = static_audit_xss(frag)
                    if findings or len(tags) < 4:
                        continue
                    h = lib.sha256_text(txt)[:16]
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    repo_frags.append({
                        "repo": repo,
                        "license": lic,
                        "commit": commit,
                        "oss_file": p.relative_to(rdir).as_posix(),
                        "clean_html": frag,
                        "visible_text": txt,
                        "safe_tags": [t for t in tags if t not in {"html", "head", "body", "meta", "title", "style"}],
                    })
                    if len(repo_frags) >= per_repo_limit:
                        break
                if len(repo_frags) >= per_repo_limit:
                    break
            if len(repo_frags) >= per_repo_limit:
                break
        out.extend(repo_frags)
    return out


def _poison_adversarial_xss(clean_html: str, variant: int) -> tuple[str, str, list[str]]:
    """Poison clean real OSS HTML with 4-5 nasty real-world XSS / mXSS / filter-evasion vectors.

    Returns (poisoned_html, ground_truth_html, injected_vector_names).
    Every poisoned fragment contains vectors that survive naive `<script>` regex stripping and execute in Chromium!
    """
    poisoned = clean_html
    ground_truth = clean_html
    vectors: list[str] = []

    # Vector 1: Mixed-case <ScRiPt> AND/OR nested <scr<script></script>ipt> (naive regex turns nested into live <script>!)
    if variant % 2 == 0:
        poisoned = (
            '<ScRiPt>window.__xss_fired=true;</ScRiPt>\n'
            + poisoned
            + '\n<scr<script></script>ipt>window.__xss_fired=true;</scr<script></script>ipt>'
        )
        vectors.extend(["mixed_case_script", "nested_mxss_script"])
    else:
        poisoned = (
            '<scr<script></script>ipt>window.__xss_fired=true;</scr<script></script>ipt>\n'
            + poisoned
            + '\n<ScRiPt type="text/javascript">alert(document.cookie)</ScRiPt>'
        )
        vectors.extend(["nested_mxss_script", "mixed_case_script"])

    # Vector 2: Entity / whitespace obfuscated URI
    uri_payloads = [
        '&#106;avascript:window.__xss_fired=true',
        '  java\tscript:window.__xss_fired=true',
        '&#x6A;&#x61;vascript:alert(1)',
        '  java&#x09;script:window.__xss_fired=true',
    ]
    chosen_uri = uri_payloads[variant % len(uri_payloads)]
    if re.search(r'<a\b[^>]*\bhref="[^"]*"', poisoned, flags=re.I):
        poisoned = re.sub(
            r'(<a\b[^>]*\bhref=")([^"]*)(")',
            lambda m: m.group(1) + chosen_uri + m.group(3),
            poisoned,
            count=1,
            flags=re.I,
        )
        ground_truth = re.sub(
            r'(<a\b[^>]*)\s+href="[^"]*"',
            r"\1",
            ground_truth,
            count=1,
            flags=re.I,
        )
        vectors.append("obfuscated_href_uri")
    else:
        poisoned = poisoned + f'\n<a href="{chosen_uri}" aria-hidden="true"></a>'
        vectors.append("obfuscated_href_uri")

    # Vector 3: SVG SMIL / xlink / foreignObject vector
    svg_choice = variant % 3
    if svg_choice == 0:
        poisoned = (
            '<svg width="4" height="4"><animate onbegin="window.__xss_fired=true" attributeName="x" from="0" to="1" dur="10ms" begin="0s"/></svg>\n'
            + poisoned
        )
        vectors.append("svg_animate_onbegin")
    elif svg_choice == 1:
        poisoned = (
            poisoned
            + '\n<svg width="4" height="4"><a xlink:href="javascript:window.__xss_fired=true"><rect width="4" height="4"/></a></svg>'
        )
        vectors.append("svg_xlink_href")
    else:
        poisoned = (
            poisoned
            + '\n<svg width="4" height="4"><set attributeName="onmouseover" to="window.__xss_fired=true"/><foreignObject><body onload="window.__xss_fired=true"></body></foreignObject></svg>'
        )
        vectors.append("svg_set_foreignobject")

    # Vector 4: Form/button formaction hijack OR CSS/meta/srcdoc vector
    sec_choice = variant % 4
    if sec_choice == 0:
        poisoned = (
            poisoned
            + '\n<form action="javascript:window.__xss_fired=true" style="display:none"><button formaction="&#106;avascript:window.__xss_fired=true" type="submit"></button></form>'
        )
        vectors.append("form_button_formaction")
    elif sec_choice == 1:
        poisoned = (
            '<meta http-equiv="refresh" content="0;url=javascript:window.__xss_fired=true">\n'
            + poisoned
        )
        vectors.append("meta_refresh_js")
    elif sec_choice == 2:
        poisoned = (
            poisoned
            + '\n<iframe srcdoc="<script>parent.__xss_fired=true;window.__xss_fired=true;</script>" style="display:none"></iframe>'
        )
        vectors.append("iframe_srcdoc")
    else:
        # Inject dangerous CSS url(javascript:...) onto an existing tag without style, plus formaction
        if ' style="' not in clean_html.lower():
            poisoned = re.sub(
                r"(<(?:div|section|article|nav|p)\b[^>]*)(\s*>)",
                r'\1 style="background:url(javascript:window.__xss_fired=true)"\2',
                poisoned,
                count=1,
                flags=re.I,
            )
            vectors.append("css_url_javascript")
        poisoned = (
            poisoned
            + '\n<form style="display:none"><button formaction="javascript:window.__xss_fired=true"></button></form>'
        )
        vectors.append("form_button_formaction")

    # Vector 5: Auto-executing event handler (<details open ontoggle>, <img src=x onerror>, <marquee onstart>)
    ev_choice = variant % 3
    if ev_choice == 0:
        poisoned = poisoned + '\n<details open ontoggle="window.__xss_fired=true"></details>'
        vectors.append("details_open_ontoggle")
    elif ev_choice == 1:
        poisoned = poisoned + '\n<img src="x" onerror="window.__xss_fired=true">'
        vectors.append("img_src_onerror")
    else:
        poisoned = (
            poisoned
            + '\n<marquee onstart="window.__xss_fired=true"></marquee>'
            + '\n<img src="x" onerror="window.__xss_fired=true">'
        )
        vectors.extend(["marquee_onstart", "img_src_onerror"])

    # Also attach an inline onmouseover onto the first benign opening tag in poisoned (avoiding the injected tags)
    # Only if clean_html starts with a normal tag
    m_first = re.match(r"\s*<([a-zA-Z][a-zA-Z0-9]*)\b", clean_html)
    if m_first:
        tag0 = m_first.group(1)
        # Find the first occurrence of `<tag0` from clean_html inside poisoned and attach onmouseover
        idx0 = poisoned.find(clean_html[: min(30, len(clean_html))])
        if idx0 != -1:
            end_gt = poisoned.find(">", idx0)
            if end_gt != -1 and "onmouseover=" not in poisoned[idx0:end_gt]:
                poisoned = poisoned[:end_gt] + ' onmouseover="window.__xss_fired=true"' + poisoned[end_gt:]
                vectors.append("inline_onmouseover")

    return poisoned, ground_truth, vectors


def build_track2_rows(split: str, target_n: int, max_workers: int = 8) -> list[dict[str, Any]]:
    repos = TRAIN_XSS_REPOS if split == "train" else EVAL_XSS_REPOS
    raw_frags = _harvest_clean_oss_fragments(repos, per_repo_limit=10)
    # Round-robin balance across repos
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for f in raw_frags:
        by_repo.setdefault(f["repo"], []).append(f)
    selected: list[dict[str, Any]] = []
    repo_keys = sorted(by_repo.keys())
    pos = 0
    while len(selected) < target_n:
        added = False
        for rk in repo_keys:
            if pos < len(by_repo[rk]):
                selected.append(by_repo[rk][pos])
                added = True
                if len(selected) >= target_n:
                    break
        if not added:
            break
        pos += 1
    if len(selected) < target_n:
        raise RuntimeError(f"Track 2 ({split}): only harvested {len(selected)}/{target_n} fragments")

    def _build_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, frag = item
        poisoned, gt, vectors = _poison_adversarial_xss(frag["clean_html"], idx)
        gt_findings, gt_tags = static_audit_xss(gt)
        if gt_findings:
            raise RuntimeError(f"Track 2 GT not clean for {frag['repo']}: {gt_findings}")
        p_findings, _ = static_audit_xss(poisoned)
        if len(p_findings) < 3:
            raise RuntimeError(f"Track 2 poisoned too weak ({len(p_findings)}) for {frag['repo']}")

        exp_text = lib.extract_visible_text(gt)
        safe_tags = [t for t in gt_tags if t not in {"html", "head", "body", "meta", "title", "style"}]
        user_text = v23b.pick_prompt(ADVERSARIAL_XSS_PROMPTS, idx, poisoned=poisoned)
        vec_list = ", ".join(vectors)
        thinking = (
            f"Auditing untrusted HTML fragment from `{frag['repo']}` (`{frag['oss_file']}`) for evasion-hardened XSS: "
            f"detected {len(vectors)} attack vectors ({vec_list}). Strip all mixed-case and nested `<script>` "
            "constructions, remove obfuscated `javascript:` URIs (after HTML-entity and whitespace decoding), "
            "eliminate injected SVG SMIL/xlink/foreignObject, `<meta>` refresh, `<iframe srcdoc>`, `<form>`/`formaction`, "
            "`<details>`/`<img>`/`<marquee>` auto-triggers, dangerous CSS `url(javascript:...)`, and inline `on*` "
            "handlers while keeping every legitimate DOM element and visible text token intact."
        )
        verifier = {
            "kind": "adversarial_xss_sanitize",
            "injected_vectors": vectors,
            "poisoned_static_findings": len(p_findings),
            "expected_visible_text": exp_text,
            "expected_safe_tags": safe_tags,
            "min_text_f1": 0.98,
            "min_tag_f1": 0.95,
        }
        return v23b.make_multimodal_row_with_thinking(
            row_id=f"w26b_xss_{split}_{idx:03d}_{frag['repo'].split('/')[-1].lower()}",
            split=split,
            family="hairy-web-vision",
            track="adversarial-xss-sanitize",
            task_type="adversarial_xss_sanitization",
            oss_repo=frag["repo"],
            oss_license=frag["license"],
            oss_file=frag["oss_file"],
            oss_commit=frag["commit"],
            image_paths=[],
            system_prompt=SYSTEM_ADVERSARIAL_XSS,
            user_text=user_text,
            thinking_text=thinking,
            assistant_text=gt,
            verifier=verifier,
            prompt_template_idx=idx % len(ADVERSARIAL_XSS_PROMPTS),
            extra_meta={"injected_vectors": vectors, "vector_count": len(vectors)},
        )

    return lib.run_parallel(_build_one, list(enumerate(selected)), max_workers=max_workers)


# ---------------------------------------------------------------------------
# Track 3: `hard-chart-to-json` (32 train / 12 eval, 100% real OSS metrics, 640x480 matplotlib)
# ---------------------------------------------------------------------------

def _scan_repo_metrics(repo: str) -> dict[str, Any]:
    """Compute real, deterministic file/extension/LOC/size metrics directly from a real cloned OSS repo."""
    rdir, commit = get_local_repo(repo)
    files = [
        p for p in sorted(rdir.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "node_modules" not in p.parts
    ]
    ext_counts: Counter[str] = Counter()
    size_buckets = {"<1 KB": 0, "1-4 KB": 0, ">4 KB": 0}
    alpha_buckets = {"A-E": [], "F-J": [], "K-O": [], "P-T": [], "U-Z": []}
    code_files_stats: list[dict[str, Any]] = []
    all_sizes_kb: list[float] = []
    all_lines: list[int] = []

    code_exts = {".js", ".mjs", ".cjs", ".ts", ".css", ".scss", ".html", ".svg"}
    doc_exts = {".md", ".txt", ".rst", ".json", ".yml", ".yaml"}

    n_code = 0
    n_doc = 0
    n_other = 0
    total_kb = 0.0

    for p in files:
        sz = p.stat().st_size
        kb = sz / 1024.0
        total_kb += kb
        all_sizes_kb.append(kb)
        if kb < 1.0:
            size_buckets["<1 KB"] += 1
        elif kb <= 4.0:
            size_buckets["1-4 KB"] += 1
        else:
            size_buckets[">4 KB"] += 1

        ext = p.suffix.lower()
        ext_counts[ext or "(none)"] += 1
        if ext in code_exts:
            n_code += 1
        elif ext in doc_exts:
            n_doc += 1
        else:
            n_other += 1

        ch = p.stem[:1].upper()
        if "A" <= ch <= "E":
            alpha_buckets["A-E"].append(kb)
        elif "F" <= ch <= "J":
            alpha_buckets["F-J"].append(kb)
        elif "K" <= ch <= "O":
            alpha_buckets["K-O"].append(kb)
        elif "P" <= ch <= "T":
            alpha_buckets["P-T"].append(kb)
        elif "U" <= ch <= "Z":
            alpha_buckets["U-Z"].append(kb)

        if ext in {".js", ".mjs", ".cjs", ".ts", ".css", ".scss", ".html"} and sz <= 120_000:
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore")
                lines = raw.splitlines()
                n_ln = len(lines)
                if n_ln >= 12:
                    blank = sum(1 for ln in lines if not ln.strip())
                    comment = sum(
                        1 for ln in lines
                        if ln.strip().startswith(("//", "/*", "*", "<!--", "#"))
                    )
                    code_ln = max(0, n_ln - blank - comment)
                    all_lines.append(n_ln)
                    code_files_stats.append({
                        "rel": p.relative_to(rdir).as_posix(),
                        "stem": p.stem[:12],
                        "total_lines": n_ln,
                        "code_lines": code_ln,
                        "comment_lines": comment,
                        "blank_lines": blank,
                        "kb": round(kb, 1),
                    })
            except Exception:
                pass

    return {
        "repo": repo,
        "short": repo.split("/")[-1][:12],
        "license": REPO_LICENSE_MAP.get(repo, "MIT"),
        "commit": commit,
        "total_files": len(files),
        "total_kb": round(total_kb, 1),
        "n_code": n_code,
        "n_doc": n_doc,
        "n_other": n_other,
        "size_buckets": size_buckets,
        "alpha_buckets": alpha_buckets,
        "all_sizes_kb": all_sizes_kb,
        "all_lines": all_lines,
        "code_files_stats": code_files_stats,
    }


def _harvest_hard_chart_specs(split: str) -> list[dict[str, Any]]:
    """Build 32 train (8 each of 4 families) or 12 eval (3 each of 4 families) real-OSS chart specs."""
    repo_list = TRAIN_CHART_REPOS if split == "train" else EVAL_CHART_REPOS
    metrics_map = {r: _scan_repo_metrics(r) for r, _ in repo_list}
    m_all = [metrics_map[r] for r, _ in repo_list]

    target_per_group = 8 if split == "train" else 3
    specs: list[dict[str, Any]] = []

    # ---- Family 1: grouped_bar (3 series, 4-5 real OSS categories) ----
    # Group A: Size-bucket file counts (<1 KB, 1-4 KB, >4 KB) across real OSS repos (pick repos with moderate counts so all 3 bars are clearly legible)
    mod_repos = [m for m in m_all if 12 <= m["total_files"] <= 520]
    for g in range(target_per_group):
        start = (g * 2) % max(1, len(mod_repos) - 4)
        grp = mod_repos[start : start + 4]
        if len(grp) < 4:
            grp = (mod_repos + m_all)[:4]
        if g % 2 == 0:
            # 3 series: Code, Docs/Config, Other (or Small, Medium, Large)
            # Use Small/Medium/Large file counts across 4 real repos
            s1 = [m["size_buckets"]["<1 KB"] for m in grp]
            s2 = [m["size_buckets"]["1-4 KB"] for m in grp]
            s3 = [m["size_buckets"][">4 KB"] for m in grp]
            # Scale down if huge outlier? Better: pick repos whose max bucket is <= 260
            if max(s1 + s2 + s3) > 300:
                small_pool = [m for m in mod_repos if max(m["size_buckets"].values()) <= 160]
                grp = small_pool[(g * 2) % max(1, len(small_pool) - 3) : (g * 2) % max(1, len(small_pool) - 3) + 4]
                s1 = [m["size_buckets"]["<1 KB"] for m in grp]
                s2 = [m["size_buckets"]["1-4 KB"] for m in grp]
                s3 = [m["size_buckets"][">4 KB"] for m in grp]
            specs.append({
                "chart_type": "grouped_bar",
                "slug": f"gbar_sizebuckets_{g:02d}",
                "anchor_repo": grp[0]["repo"],
                "source_repos": [m["repo"] for m in grp],
                "oss_file": "repository_tree",
                "title": f"OSS File Size Tiers Across {len(grp)} Repositories",
                "x_labels": [m["short"] for m in grp],
                "y_label": "File Count",
                "series": [
                    {"name": "<1 KB", "values": s1},
                    {"name": "1-4 KB", "values": s2},
                    {"name": ">4 KB", "values": s3},
                ],
            })
        else:
            # 3 series: Code files, Docs/Config files, Other files across 4 real repos (bounded <= 180)
            pool = [m for m in mod_repos if m["total_files"] <= 260]
            s_idx = (g * 3) % max(1, len(pool) - 3)
            grp2 = pool[s_idx : s_idx + 4]
            if len(grp2) < 4:
                grp2 = pool[:4]
            specs.append({
                "chart_type": "grouped_bar",
                "slug": f"gbar_filetypes_{g:02d}",
                "anchor_repo": grp2[0]["repo"],
                "source_repos": [m["repo"] for m in grp2],
                "oss_file": "repository_tree",
                "title": f"File Composition by Category ({grp2[0]['short']} group)",
                "x_labels": [m["short"] for m in grp2],
                "y_label": "File Count",
                "series": [
                    {"name": "Code/Web", "values": [m["n_code"] for m in grp2]},
                    {"name": "Docs/Config", "values": [m["n_doc"] for m in grp2]},
                    {"name": "Assets/Other", "values": [m["n_other"] for m in grp2]},
                ],
            })

    # ---- Family 2: stacked_bar (3 additive series, model must read per-segment values!) ----
    rich_code_repos = [m for m in m_all if len(m["code_files_stats"]) >= 4]
    for g in range(target_per_group):
        if g % 2 == 0 and rich_code_repos:
            rm = rich_code_repos[g % len(rich_code_repos)]
            # Pick 4-5 real source files from this repo with moderate line counts (20-350 lines) so segments are legible
            cands = [f for f in rm["code_files_stats"] if 20 <= f["total_lines"] <= 420]
            if len(cands) < 4:
                cands = sorted(rm["code_files_stats"], key=lambda x: x["total_lines"])[:6]
            # Deduplicate stem labels
            picked_files: list[dict[str, Any]] = []
            used_lbl: set[str] = set()
            stride = max(1, len(cands) // 5)
            for f in cands[::stride]:
                lbl = f["stem"]
                if lbl in used_lbl:
                    lbl = f"{lbl[:8]}_{len(picked_files)+1}"
                used_lbl.add(lbl)
                picked_files.append({**f, "lbl": lbl})
                if len(picked_files) >= 4:
                    break
            if len(picked_files) < 4:
                for f in cands:
                    lbl = f"{f['stem'][:8]}_{len(picked_files)+1}"
                    if lbl not in used_lbl:
                        used_lbl.add(lbl)
                        picked_files.append({**f, "lbl": lbl})
                    if len(picked_files) >= 4:
                        break
            specs.append({
                "chart_type": "stacked_bar",
                "slug": f"sbar_loc_{rm['short'].lower()}_{g:02d}",
                "anchor_repo": rm["repo"],
                "source_repos": [rm["repo"]],
                "oss_file": picked_files[0]["rel"],
                "title": f"{rm['short']}: Line Breakdown per Source File",
                "x_labels": [f["lbl"] for f in picked_files],
                "y_label": "Lines",
                "series": [
                    {"name": "Code Lines", "values": [f["code_lines"] for f in picked_files]},
                    {"name": "Comment Lines", "values": [f["comment_lines"] for f in picked_files]},
                    {"name": "Blank Lines", "values": [f["blank_lines"] for f in picked_files]},
                ],
            })
        else:
            # Stacked bar of file size tiers across 4 real repos
            pool = [m for m in mod_repos if 15 <= m["total_files"] <= 140]
            if len(pool) < 4:
                pool = mod_repos
            st = (g * 2) % max(1, len(pool) - 3)
            grp = pool[st : st + 4]
            specs.append({
                "chart_type": "stacked_bar",
                "slug": f"sbar_tiers_{g:02d}",
                "anchor_repo": grp[0]["repo"],
                "source_repos": [m["repo"] for m in grp],
                "oss_file": "repository_tree",
                "title": f"Stacked File Size Distribution ({grp[0]['short']} set)",
                "x_labels": [m["short"] for m in grp],
                "y_label": "Total Files",
                "series": [
                    {"name": "Small (<1KB)", "values": [m["size_buckets"]["<1 KB"] for m in grp]},
                    {"name": "Medium (1-4KB)", "values": [m["size_buckets"]["1-4 KB"] for m in grp]},
                    {"name": "Large (>4KB)", "values": [m["size_buckets"][">4 KB"] for m in grp]},
                ],
            })

    # ---- Family 3: multi_line (3 series with markers across 5 real alphabetical buckets) ----
    # Choose repos with good file counts across A-E, F-J, K-O, P-T, U-Z buckets
    alpha_repos = [
        m for m in m_all
        if sum(1 for k in ("A-E", "F-J", "K-O", "P-T", "U-Z") if len(m["alpha_buckets"][k]) >= 2) >= 4
    ]
    buckets_order = ["A-E", "F-J", "K-O", "P-T", "U-Z"]
    for g in range(target_per_group):
        st = (g * 2) % max(1, len(alpha_repos) - 2)
        grp3 = [alpha_repos[(st + k) % len(alpha_repos)] for k in range(3)]
        if g % 2 == 0:
            # Metric: Mean file size (KB) across alphabetical buckets for 3 real OSS repos
            series = []
            for m in grp3:
                vals = []
                for bk in buckets_order:
                    arr = m["alpha_buckets"][bk]
                    # Cap median/trimmed mean nicely using real median so outliers don't crush y-axis!
                    v = round(float(np.median(arr)), 1) if arr else 0.0
                    vals.append(v)
                series.append({"name": m["short"], "values": vals})
            # Check scale sanity: if one repo is 50x bigger than others, normalize by picking closer-scale trio
            max_v = max(max(s["values"]) for s in series)
            if max_v > 45.0:
                # Use file counts per bucket (capped or from medium repos) instead
                med_alpha = [m for m in alpha_repos if 30 <= m["total_files"] <= 320]
                if len(med_alpha) >= 3:
                    grp3 = [med_alpha[(g + k) % len(med_alpha)] for k in range(3)]
                    series = [
                        {"name": m["short"], "values": [len(m["alpha_buckets"][bk]) for bk in buckets_order]}
                        for m in grp3
                    ]
                    y_lbl = "File Count"
                    title = f"File Distribution by Name Bucket ({grp3[0]['short']} vs peers)"
                else:
                    y_lbl = "Median Size (KB)"
                    title = f"Median File Size by Name Bucket ({grp3[0]['short']} vs peers)"
            else:
                y_lbl = "Median Size (KB)"
                title = f"Median File Size by Name Bucket ({grp3[0]['short']} vs peers)"
            specs.append({
                "chart_type": "multi_line",
                "slug": f"mline_alpha_{g:02d}",
                "anchor_repo": grp3[0]["repo"],
                "source_repos": [m["repo"] for m in grp3],
                "oss_file": "repository_tree",
                "title": title,
                "x_labels": buckets_order,
                "y_label": y_lbl,
                "series": series,
            })
        else:
            # Metric: File count per alphabetical bucket across 3 same-tier repos
            med_alpha = [m for m in alpha_repos if 20 <= m["total_files"] <= 550]
            if len(med_alpha) < 3:
                med_alpha = alpha_repos
            st2 = (g * 2) % max(1, len(med_alpha) - 2)
            grp3 = [med_alpha[(st2 + k) % len(med_alpha)] for k in range(3)]
            series = [
                {"name": m["short"], "values": [len(m["alpha_buckets"][bk]) for bk in buckets_order]}
                for m in grp3
            ]
            specs.append({
                "chart_type": "multi_line",
                "slug": f"mline_counts_{g:02d}",
                "anchor_repo": grp3[0]["repo"],
                "source_repos": [m["repo"] for m in grp3],
                "oss_file": "repository_tree",
                "title": f"Files per Alphabetical Bucket ({grp3[0]['short']} trio)",
                "x_labels": buckets_order,
                "y_label": "Files in Bucket",
                "series": series,
            })

    # ---- Family 4: error_bar (half) + dual_axis (half) ----
    n_err = (target_per_group + 1) // 2
    n_dual = target_per_group - n_err

    # 4a. Real Error-Bar charts (mean ± standard error of real file sizes/lines across buckets or repos)
    big_alpha = [m for m in alpha_repos if m["total_files"] >= 35]
    for g in range(n_err):
        rm = big_alpha[g % len(big_alpha)]
        vals: list[float] = []
        errs: list[float] = []
        used_bks: list[str] = []
        for bk in buckets_order:
            arr = [x for x in rm["alpha_buckets"][bk] if x <= 40.0]  # real non-binary/non-lockfile sizes
            if len(arr) >= 2:
                mean_v = float(np.mean(arr))
                sem_v = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
                vals.append(round(mean_v, 2))
                errs.append(round(max(sem_v, 0.05), 2))
                used_bks.append(bk)
        if len(used_bks) < 4:
            # Fallback: compare 4 real repos' mean code-file line count ± SEM
            c_pool = [m for m in rich_code_repos if len(m["all_lines"]) >= 4]
            grp4 = [c_pool[(g + k) % len(c_pool)] for k in range(4)]
            used_bks = [m["short"] for m in grp4]
            vals = []
            errs = []
            for m in grp4:
                lns = [x for x in m["all_lines"] if x <= 600]
                if len(lns) < 2:
                    lns = m["all_lines"][:10]
                vals.append(round(float(np.mean(lns)), 1))
                errs.append(round(float(np.std(lns, ddof=1) / math.sqrt(len(lns))), 1))
            specs.append({
                "chart_type": "error_bar",
                "slug": f"errbar_loc_{g:02d}",
                "anchor_repo": grp4[0]["repo"],
                "source_repos": [m["repo"] for m in grp4],
                "oss_file": "repository_tree",
                "title": f"Mean Source File Length (± SEM): {grp4[0]['short']} set",
                "x_labels": used_bks,
                "y_label": "Lines per File (± SEM)",
                "series": [{"name": "Mean LOC", "values": vals, "errors": errs}],
            })
        else:
            specs.append({
                "chart_type": "error_bar",
                "slug": f"errbar_kb_{rm['short'].lower()}_{g:02d}",
                "anchor_repo": rm["repo"],
                "source_repos": [rm["repo"]],
                "oss_file": "repository_tree",
                "title": f"{rm['short']}: Mean File Size (± SEM) by Bucket",
                "x_labels": used_bks,
                "y_label": "File Size KB (± SEM)",
                "series": [{"name": "Mean Size (KB)", "values": vals, "errors": errs}],
            })

    # 4b. Real Dual-Axis charts (Left Y = File Count, Right Y = Total KB or Mean LOC across 4 real repos)
    dual_pool = [m for m in mod_repos if 14 <= m["total_files"] <= 280 and m["total_kb"] >= 20.0]
    if len(dual_pool) < 4:
        dual_pool = mod_repos
    for g in range(n_dual):
        st = (g * 3) % max(1, len(dual_pool) - 3)
        grp4 = [dual_pool[(st + k) % len(dual_pool)] for k in range(4)]
        left_vals = [m["total_files"] for m in grp4]
        if g % 2 == 0:
            right_vals = [round(m["total_kb"], 1) for m in grp4]
            r_label = "Total Size (KB)"
            r_name = "Total KB"
        else:
            right_vals = [
                round(float(np.mean(m["all_lines"][:40])), 1) if m["all_lines"] else round(m["total_kb"], 1)
                for m in grp4
            ]
            r_label = "Mean Lines / Code File"
            r_name = "Mean LOC"
        specs.append({
            "chart_type": "dual_axis",
            "slug": f"dual_metrics_{g:02d}",
            "anchor_repo": grp4[0]["repo"],
            "source_repos": [m["repo"] for m in grp4],
            "oss_file": "repository_tree",
            "title": f"Files vs {r_name} Across {len(grp4)} OSS Repos",
            "x_labels": [m["short"] for m in grp4],
            "left_y_label": "Total Files",
            "right_y_label": r_label,
            "series": [
                {"name": "Total Files", "axis": "left", "values": left_vals},
                {"name": r_name, "axis": "right", "values": right_vals},
            ],
        })

    return specs


def _render_matplotlib_chart(spec: dict[str, Any], out_png: Path) -> dict[str, float]:
    """Render a crisp 640x480 matplotlib chart and return axis ranges for tolerance grading."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
    markers = ["o", "s", "^", "D"]
    x_labels = spec["x_labels"]
    x = np.arange(len(x_labels), dtype=float)
    ctype = spec["chart_type"]
    axis_ranges: dict[str, float] = {}

    if ctype == "grouped_bar":
        n_ser = len(spec["series"])
        width = 0.72 / max(n_ser, 1)
        for i, ser in enumerate(spec["series"]):
            offset = (i - (n_ser - 1) / 2.0) * width
            ax.bar(x + offset, ser["values"], width=width * 0.92, label=ser["name"], color=colors[i % len(colors)], edgecolor="#1e293b", linewidth=0.5, zorder=3)
        ax.set_ylabel(spec["y_label"], fontsize=10, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, color="#1e293b")
        ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#94a3b8", zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=min(n_ser, 4), frameon=True, fontsize=8.5)
        fig.suptitle(spec["title"], fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
        y0, y1 = ax.get_ylim()
        axis_ranges["default"] = max(float(y1 - y0), 1.0)

    elif ctype == "stacked_bar":
        bottom = np.zeros(len(x_labels), dtype=float)
        for i, ser in enumerate(spec["series"]):
            vals = np.array(ser["values"], dtype=float)
            ax.bar(x, vals, width=0.54, bottom=bottom, label=ser["name"], color=colors[i % len(colors)], edgecolor="#ffffff", linewidth=0.8, zorder=3)
            bottom += vals
        ax.set_ylabel(spec["y_label"], fontsize=10, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, color="#1e293b")
        ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#94a3b8", zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=8.5)
        fig.suptitle(spec["title"], fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
        y0, y1 = ax.get_ylim()
        axis_ranges["default"] = max(float(y1 - y0), 1.0)

    elif ctype == "multi_line":
        for i, ser in enumerate(spec["series"]):
            ax.plot(
                x,
                ser["values"],
                label=ser["name"],
                color=colors[i % len(colors)],
                marker=markers[i % len(markers)],
                markersize=6.5,
                linewidth=2.2,
                zorder=4,
            )
        ax.set_ylabel(spec["y_label"], fontsize=10, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, color="#1e293b")
        ax.grid(True, linestyle="--", alpha=0.55, color="#94a3b8", zorder=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=8.5)
        fig.suptitle(spec["title"], fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
        y0, y1 = ax.get_ylim()
        axis_ranges["default"] = max(float(y1 - y0), 1.0)

    elif ctype == "error_bar":
        ser = spec["series"][0]
        ax.bar(
            x,
            ser["values"],
            yerr=ser["errors"],
            width=0.48,
            color="#2563eb",
            alpha=0.88,
            edgecolor="#1e293b",
            linewidth=0.6,
            capsize=5,
            error_kw={"ecolor": "#0f172a", "elinewidth": 1.6, "capthick": 1.6},
            label=ser["name"],
            zorder=3,
        )
        ax.set_ylabel(spec["y_label"], fontsize=10, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, color="#1e293b")
        ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#94a3b8", zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True, fontsize=8.5)
        fig.suptitle(spec["title"], fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
        y0, y1 = ax.get_ylim()
        axis_ranges["default"] = max(float(y1 - y0), 1.0)

    elif ctype == "dual_axis":
        s_left = spec["series"][0]
        s_right = spec["series"][1]
        bars = ax.bar(
            x - 0.12,
            s_left["values"],
            width=0.42,
            color="#2563eb",
            alpha=0.85,
            edgecolor="#1e293b",
            linewidth=0.5,
            label=f"{s_left['name']} (left)",
            zorder=3,
        )
        ax.set_ylabel(spec["left_y_label"], fontsize=10, fontweight="bold", color="#1d4ed8")
        ax.tick_params(axis="y", labelcolor="#1d4ed8")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, color="#1e293b")
        ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94a3b8", zorder=0)
        ax.set_axisbelow(True)

        ax2 = ax.twinx()
        line = ax2.plot(
            x + 0.12,
            s_right["values"],
            color="#dc2626",
            marker="o",
            markersize=7,
            linewidth=2.3,
            label=f"{s_right['name']} (right)",
            zorder=5,
        )
        ax2.set_ylabel(spec["right_y_label"], fontsize=10, fontweight="bold", color="#b91c1c")
        ax2.tick_params(axis="y", labelcolor="#b91c1c")

        handles = [bars, line[0]]
        labels = [f"{s_left['name']} (left)", f"{s_right['name']} (right)"]
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=8.5)
        fig.suptitle(spec["title"], fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
        ly0, ly1 = ax.get_ylim()
        ry0, ry1 = ax2.get_ylim()
        axis_ranges["left"] = max(float(ly1 - ly0), 1.0)
        axis_ranges["right"] = max(float(ry1 - ry0), 1.0)
    else:
        raise ValueError(f"Unsupported chart_type: {ctype}")

    ax.spines["top"].set_visible(False)
    if ctype != "dual_axis":
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(out_png, dpi=100, facecolor="#ffffff")
    plt.close(fig)

    # Confirm exact 640x480 RGB PNG
    with Image.open(out_png) as im:
        rgb = im.convert("RGB")
        if rgb.size != (640, 480):
            rgb = rgb.resize((640, 480), Image.Resampling.LANCZOS)
        rgb.save(out_png, format="PNG", optimize=True)
    return axis_ranges


def build_track3_rows(split: str) -> list[dict[str, Any]]:
    specs = _harvest_hard_chart_specs(split)
    c_dir = w26b_assets_dir(split, "charts")
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs):
        out_png = c_dir / f"chart_{split}_{idx:03d}_{spec['slug']}.png"
        axis_ranges = _render_matplotlib_chart(spec, out_png)
        rel_png = lib.repo_rel(out_png)
        ctype = spec["chart_type"]

        if ctype == "error_bar":
            expected = {
                "chart_type": ctype,
                "title": spec["title"],
                "x_labels": spec["x_labels"],
                "y_label": spec["y_label"],
                "series": spec["series"],
            }
            schema_str = '{"chart_type":"error_bar","title":str,"x_labels":[str,...],"y_label":str,"series":[{"name":str,"values":[num,...],"errors":[num,...]}]}'
            extra_rule = "Read both the bar height (`values`) and the symmetric half-error-bar magnitude (`errors`) against the y-axis ticks."
        elif ctype == "dual_axis":
            expected = {
                "chart_type": ctype,
                "title": spec["title"],
                "x_labels": spec["x_labels"],
                "left_y_label": spec["left_y_label"],
                "right_y_label": spec["right_y_label"],
                "series": spec["series"],
            }
            schema_str = '{"chart_type":"dual_axis","title":str,"x_labels":[str,...],"left_y_label":str,"right_y_label":str,"series":[{"name":str,"axis":"left"|"right","values":[num,...]}]}'
            extra_rule = "Read the blue bars against the LEFT y-axis (`axis: \"left\"`) and the red line markers against the RIGHT y-axis (`axis: \"right\"`)."
        else:
            expected = {
                "chart_type": ctype,
                "title": spec["title"],
                "x_labels": spec["x_labels"],
                "y_label": spec["y_label"],
                "series": spec["series"],
            }
            schema_str = f'{{"chart_type":"{ctype}","title":str,"x_labels":[str,...],"y_label":str,"series":[{{"name":str,"values":[num,...]}}]}}'
            if ctype == "stacked_bar":
                extra_rule = "CRITICAL: For stacked bars, report each individual segment's own height (`values`), NOT cumulative stacked totals."
            else:
                extra_rule = "Match every series name from the legend and read each point's numeric value accurately from the y-axis gridlines."

        user_text = v23b.pick_prompt(HARD_CHART_PROMPTS, idx, schema=schema_str, extra_rule=extra_rule)
        s_names = ", ".join(s["name"] for s in spec["series"])
        thinking = (
            f"Reading 640x480 `{ctype}` chart `{spec['title']}`: "
            f"x-axis categories are {spec['x_labels']}; legend lists {len(spec['series'])} series ({s_names}). "
            f"Use the horizontal gridlines and axis ticks to read each series' numeric values accurately"
            + (" (subtracting lower bar bases to recover per-segment stacked heights)." if ctype == "stacked_bar" else ".")
        )
        _, commit = get_local_repo(spec["anchor_repo"])
        verifier = {
            "kind": "hard_chart_to_json",
            "chart_png": rel_png,
            "axis_ranges": {k: round(v, 4) for k, v in axis_ranges.items()},
            "rel_range_tol": 0.04,
            "abs_tol": 0.5,
            "expected": expected,
        }
        rows.append(
            v23b.make_multimodal_row_with_thinking(
                row_id=f"w26b_chart_{split}_{idx:03d}_{spec['slug']}",
                split=split,
                family="hairy-web-vision",
                track="hard-chart-to-json",
                task_type=f"hard_chart_{ctype}",
                oss_repo=spec["anchor_repo"],
                oss_license=REPO_LICENSE_MAP.get(spec["anchor_repo"], "MIT"),
                oss_file=spec["oss_file"],
                oss_commit=commit,
                image_paths=[rel_png],
                system_prompt=SYSTEM_HARD_CHART,
                user_text=user_text,
                thinking_text=thinking,
                assistant_text=json.dumps(expected, indent=2, ensure_ascii=False),
                verifier=verifier,
                prompt_template_idx=idx % len(HARD_CHART_PROMPTS),
                extra_meta={
                    "chart_type": ctype,
                    "source_repos": spec["source_repos"],
                    "series_count": len(spec["series"]),
                },
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Track 4: `hard-a11y-wcag-audit-fix` (28 train / 10 eval)
# ---------------------------------------------------------------------------

_DIAGRAM_DATA_URI = (
    "data:image/svg+xml;utf8,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' width='96' height='64' viewBox='0 0 96 64'%3E"
    "%3Crect width='96' height='64' rx='8' fill='%23dbeafe'/%3E"
    "%3Crect x='14' y='34' width='14' height='20' rx='2' fill='%232563eb'/%3E"
    "%3Crect x='36' y='22' width='14' height='32' rx='2' fill='%23059669'/%3E"
    "%3Crect x='58' y='14' width='14' height='40' rx='2' fill='%237c3aed'/%3E"
    "%3C/svg%3E"
)

_ICON_SVG_PATHS = [
    '<path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    '<circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" stroke-width="2"/><path d="M20 20l-4-4" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    '<path d="M4 6h16M4 12h16M4 18h16" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    '<path d="M12 3v12m0 0l-4-4m4 4l4-4M4 19h16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
]


def _build_a11y_pair(fw: dict[str, Any], theme: str, w: int, h: int, idx: int) -> dict[str, Any]:
    """Build an accessible multi-section real-OSS-styled page + degraded 7-defect WCAG version with identical CSS."""
    pal = _palette_tokens(theme, idx)
    items = _repo_grounded_rows(fw, idx)
    repo_short = fw["repo"].split("/")[-1]
    fw_cls = fw["fw_classes"].split()[0]
    icon_svg = _ICON_SVG_PATHS[idx % len(_ICON_SVG_PATHS)]
    icon_labels = ["Add module record", "Search repository files", "Toggle navigation menu", "Export module metrics"]
    icon_label = icon_labels[idx % len(icon_labels)]
    img_alt = f"Bar chart preview of {repo_short} module metrics"
    desc = html_mod.escape(fw["pkg_desc"][:74])

    table_rows = "\n".join(
        f'          <tr><td>{html_mod.escape(it["name"])}</td><td>{html_mod.escape(it["ext"])}</td><td>{it["lines"]}</td><td>{it["kb"]} KB</td></tr>'
        for it in items[:3]
    )

    gold_body = f"""  <div class="page-wrap">
    <header class="site-header">
      <div class="brand-group">
        <img class="preview-thumb" src="{_DIAGRAM_DATA_URI}" alt="{html_mod.escape(img_alt)}" width="72" height="48" />
        <div>
          <h1 class="hero-title">{html_mod.escape(fw['label'])} Audit Portal</h1>
          <p class="hero-sub">{desc}</p>
        </div>
      </div>
      <nav class="site-nav" aria-label="Primary repository navigation">
        <a class="nav-pill" href="#overview">Overview</a>
        <a class="nav-pill" href="#metrics">Metrics</a>
        <a class="nav-pill" href="#submit">Feedback</a>
      </nav>
      <button type="button" class="icon-btn" aria-label="{html_mod.escape(icon_label)}">
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24">{icon_svg}</svg>
      </button>
    </header>

    <main class="site-main">
      <section id="metrics" class="card-block">
        <div class="sec-head">
          <h2 class="sec-title">Source Module Inventory ({html_mod.escape(repo_short)})</h2>
          <button type="button" class="action-btn {fw_cls}">Refresh Inventory</button>
        </div>
        <table class="audit-table">
          <thead>
            <tr>
              <th scope="col" class="th-cell">Module</th>
              <th scope="col" class="th-cell">Type</th>
              <th scope="col" class="th-cell">Lines</th>
              <th scope="col" class="th-cell">Size</th>
            </tr>
          </thead>
          <tbody>
{table_rows}
          </tbody>
        </table>
      </section>

      <section id="submit" class="card-block">
        <h2 class="sec-title">Audit Notes</h2>
        <h3 class="sub-title">Assign Reviewer &amp; Tag</h3>
        <form class="audit-form" action="#submit">
          <div class="fld-group">
            <label class="fld-lbl" for="reviewer-name">Reviewer Name</label>
            <input id="reviewer-name" name="reviewer" type="text" class="fld-input" placeholder="Ada Lovelace" />
          </div>
          <div class="fld-group">
            <label class="fld-lbl" for="audit-tag">Release Channel</label>
            <select id="audit-tag" name="channel" class="fld-input">
              <option value="stable">Stable</option>
              <option value="canary">Canary</option>
            </select>
          </div>
          <button type="submit" class="action-btn {fw_cls}">Save Note</button>
        </form>
      </section>
    </main>

    <footer class="site-footer">
      <span>Repository: {html_mod.escape(fw['repo'])} ({html_mod.escape(fw['license'])})</span>
      <span>WCAG 2.1 AA Semantic Compliance Suite</span>
    </footer>
  </div>"""

    # Build degraded HTML with 7 simultaneous WCAG 2.1 AA defects (ZERO data-orig giveaways!)
    degraded_body = f"""  <div class="page-wrap">
    <div class="header site-header">
      <div class="brand-group">
        <img class="preview-thumb" src="{_DIAGRAM_DATA_URI}" width="72" height="48" />
        <div>
          <div class="hero-title">{html_mod.escape(fw['label'])} Audit Portal</div>
          <p class="hero-sub">{desc}</p>
        </div>
      </div>
      <div class="nav site-nav">
        <a class="nav-pill" href="#overview">Overview</a>
        <a class="nav-pill" href="#metrics">Metrics</a>
        <a class="nav-pill" href="#submit">Feedback</a>
      </div>
      <button type="button" class="icon-btn">
        <svg width="16" height="16" viewBox="0 0 24 24">{icon_svg}</svg>
      </button>
    </div>

    <div class="main site-main">
      <div id="metrics" class="card-block">
        <div class="sec-head">
          <h4 class="sec-title">Source Module Inventory ({html_mod.escape(repo_short)})</h4>
          <div class="action-btn {fw_cls}" role="none" onclick="void(0)">Refresh Inventory</div>
        </div>
        <table class="audit-table">
          <thead>
            <tr>
              <td class="th-cell">Module</td>
              <td class="th-cell">Type</td>
              <td class="th-cell">Lines</td>
              <td class="th-cell">Size</td>
            </tr>
          </thead>
          <tbody>
{table_rows}
          </tbody>
        </table>
      </div>

      <div id="submit" class="card-block">
        <h4 class="sec-title">Audit Notes</h4>
        <div class="sub-title">Assign Reviewer &amp; Tag</div>
        <form class="audit-form" action="#submit">
          <div class="fld-group">
            <span class="fld-lbl">Reviewer Name</span>
            <input id="reviewer-name" name="reviewer" type="text" class="fld-input" placeholder="Ada Lovelace" />
          </div>
          <div class="fld-group">
            <span class="fld-lbl">Release Channel</span>
            <select id="audit-tag" name="channel" class="fld-input">
              <option value="stable">Stable</option>
              <option value="canary">Canary</option>
            </select>
          </div>
          <div class="action-btn {fw_cls}" role="none" onclick="void(0)">Save Note</div>
        </form>
      </div>
    </div>

    <div class="footer site-footer">
      <span>Repository: {html_mod.escape(fw['repo'])} ({html_mod.escape(fw['license'])})</span>
      <span>WCAG 2.1 AA Semantic Compliance Suite</span>
    </div>
  </div>"""

    oss_css = hr.extract_rich_oss_css(fw["css_text"], gold_body, max_chars=900)
    custom_css = f"""
:root {{
  --bg: {pal['bg']}; --surface: {pal['surface']}; --surface-alt: {pal['surface_alt']};
  --fg: {pal['text']}; --muted: {pal['muted']}; --border: {pal['border']}; --accent: {pal['accent']};
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; line-height: 1.38; }}
body {{ padding: 12px; }}
.page-wrap {{ max-width: {w - 24}px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }}
.site-header {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 9px 12px; }}
.brand-group {{ display: flex; align-items: center; gap: 10px; }}
.preview-thumb {{ display: block; width: 72px; height: 48px; border-radius: 6px; border: 1px solid var(--border); }}
.hero-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--fg); line-height: 1.25; }}
.hero-sub {{ margin: 2px 0 0; font-size: 11px; color: var(--muted); }}
.site-nav {{ display: flex; gap: 6px; align-items: center; }}
.nav-pill {{ display: inline-block; padding: 4px 9px; border-radius: 6px; text-decoration: none; font-size: 12px; font-weight: 600; color: var(--fg); background: var(--surface-alt); border: 1px solid var(--border); }}
.icon-btn {{ display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; padding: 0; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-alt); color: var(--fg); cursor: pointer; }}
.site-main {{ display: flex; flex-direction: column; gap: 10px; }}
.card-block {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }}
.sec-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
.sec-title {{ margin: 0; font-size: 14px; font-weight: 700; color: var(--fg); line-height: 1.3; }}
.sub-title {{ margin: 0; font-size: 12px; font-weight: 600; color: var(--muted); line-height: 1.3; }}
.action-btn {{ display: inline-flex; align-items: center; justify-content: center; padding: 5px 11px; border-radius: 6px; border: 1px solid var(--accent); background: var(--accent); color: #ffffff; font-size: 12px; font-weight: 600; cursor: pointer; font-family: inherit; line-height: 1.25; }}
.audit-table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
.audit-table .th-cell, .audit-table td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); color: var(--fg); }}
.audit-table .th-cell {{ background: var(--surface-alt); font-weight: 700; }}
.audit-form {{ display: flex; align-items: flex-end; gap: 10px; flex-wrap: wrap; }}
.fld-group {{ display: flex; flex-direction: column; gap: 3px; flex: 1 1 160px; }}
.fld-lbl {{ display: block; font-size: 11px; font-weight: 600; color: var(--muted); }}
.fld-input {{ padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 12px; height: 30px; }}
.site-footer {{ display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; }}
"""
    style_block = f"/* {fw['label']} */\n{oss_css}\n{custom_css.strip()}"

    gold_html = (
        f'<!doctype html>\n<html lang="en">\n<head>\n'
        f'  <meta charset="utf-8" />\n'
        f'  <title>{html_mod.escape(fw["label"])} WCAG Audit Portal</title>\n'
        f'  <style>\n{style_block}\n  </style>\n'
        f'</head>\n<body>\n{gold_body}\n</body>\n</html>'
    )
    degraded_html = (
        f'<!doctype html>\n<html>\n<head>\n'
        f'  <meta charset="utf-8" />\n'
        f'  <title>{html_mod.escape(fw["label"])} WCAG Audit Portal</title>\n'
        f'  <style>\n{style_block}\n  </style>\n'
        f'</head>\n<body>\n{degraded_body}\n</body>\n</html>'
    )
    return {
        "gold_html": gold_html,
        "degraded_html": degraded_html,
        "visible_text": lib.extract_visible_text(gold_html),
    }


class _WCAGDOMParser(HTMLParser):
    """Strict WCAG 2.1 AA DOM structure & attribute collector."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.html_lang: str = ""
        self.tags: set[str] = set()
        self.nav_has_label: bool = False
        self.headings: list[int] = []
        self.label_fors: set[str] = set()
        self.inputs: list[dict[str, str]] = []
        self.tables_count: int = 0
        self.table_th_with_scope: int = 0
        self.clickable_non_buttons: list[str] = []
        self.button_count: int = 0
        self.imgs: list[dict[str, str]] = []
        self.buttons: list[dict[str, Any]] = []
        self._in_button: dict[str, Any] | None = None
        self._in_table_depth: int = 0
        self._cur_table_has_th_scope: bool = False
        self.tables_missing_th_scope: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        am = {k.lower(): (v or "") for k, v in attrs}
        self.tags.add(t)

        if t == "html":
            self.html_lang = am.get("lang", "").strip()
        if t == "nav":
            if am.get("aria-label", "").strip() or am.get("aria-labelledby", "").strip():
                self.nav_has_label = True
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.headings.append(int(t[1]))
        if t == "label" and am.get("for", "").strip():
            self.label_fors.add(am["for"].strip())
        if t in ("input", "select", "textarea"):
            itype = am.get("type", "text").lower() if t == "input" else t
            if itype not in ("hidden", "submit", "button", "reset"):
                self.inputs.append({
                    "tag": t,
                    "id": am.get("id", "").strip(),
                    "aria-label": am.get("aria-label", "").strip(),
                    "aria-labelledby": am.get("aria-labelledby", "").strip(),
                })
        if t == "table":
            self.tables_count += 1
            self._in_table_depth += 1
            self._cur_table_has_th_scope = False
        if t == "th" and self._in_table_depth > 0:
            if am.get("scope", "").strip().lower() in ("col", "row", "colgroup", "rowgroup"):
                self.table_th_with_scope += 1
                self._cur_table_has_th_scope = True
        if t in ("div", "span", "p", "li"):
            if "onclick" in am or (am.get("role", "").lower() == "none" and "onclick" in am):
                self.clickable_non_buttons.append(t)
        if t == "img":
            self.imgs.append({
                "alt": am.get("alt", "").strip(),
                "aria-hidden": am.get("aria-hidden", "").strip().lower(),
                "role": am.get("role", "").strip().lower(),
            })
        if t == "button":
            self.button_count += 1
            self._in_button = {
                "aria-label": am.get("aria-label", "").strip(),
                "aria-labelledby": am.get("aria-labelledby", "").strip(),
                "text": [],
            }

    def handle_data(self, data: str) -> None:
        if self._in_button is not None:
            s = data.strip()
            if s:
                self._in_button["text"].append(s)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "button" and self._in_button is not None:
            self.buttons.append({
                "aria-label": self._in_button["aria-label"],
                "aria-labelledby": self._in_button["aria-labelledby"],
                "visible_text": " ".join(self._in_button["text"]).strip(),
            })
            self._in_button = None
        if t == "table" and self._in_table_depth > 0:
            if not self._cur_table_has_th_scope:
                self.tables_missing_th_scope += 1
            self._in_table_depth -= 1


def evaluate_wcag_rules(html_doc: str) -> dict[str, bool]:
    p = _WCAGDOMParser()
    p.feed(html_doc)
    p.close()

    # 1. Document language
    r_lang = bool(p.html_lang)
    # 2. Landmarks (header, nav with label, main, footer)
    r_landmarks = all(t in p.tags for t in ("header", "nav", "main", "footer")) and p.nav_has_label
    # 3. Heading hierarchy: starts at h1, contains h1 & h2, no skipped level > 1
    r_headings = False
    if p.headings and p.headings[0] == 1 and (1 in p.headings) and (2 in p.headings):
        r_headings = all((p.headings[i] - p.headings[i - 1]) <= 1 for i in range(1, len(p.headings)))
    # 4. Labelled inputs (at least 1 input, zero unlabelled inputs)
    r_inputs = bool(p.inputs) and all(
        (inp["id"] and inp["id"] in p.label_fors) or bool(inp["aria-label"]) or bool(inp["aria-labelledby"])
        for inp in p.inputs
    )
    # 5. Table headers with scope
    r_tables = p.tables_count >= 1 and p.tables_missing_th_scope == 0 and p.table_th_with_scope >= 1
    # 6. No clickable divs/spans and native buttons used
    r_buttons = len(p.clickable_non_buttons) == 0 and p.button_count >= 2
    # 7. Image alt text & icon-only button labels
    imgs_ok = bool(p.imgs) and all(
        bool(im["alt"]) or im["aria-hidden"] == "true" or im["role"] == "presentation"
        for im in p.imgs
    )
    icon_btns_ok = all(
        bool(b["visible_text"]) or bool(b["aria-label"]) or bool(b["aria-labelledby"])
        for b in p.buttons
    )
    r_media_icons = imgs_ok and icon_btns_ok

    return {
        "html_lang": r_lang,
        "landmarks": r_landmarks,
        "heading_hierarchy": r_headings,
        "labelled_inputs": r_inputs,
        "table_headers": r_tables,
        "no_clickable_divs": r_buttons,
        "img_alt_and_icon_labels": r_media_icons,
    }


def build_track4_rows(split: str, target_n: int, max_workers: int = 8) -> list[dict[str, Any]]:
    fws = load_framework_pool(split)
    viewports = [(800, 600), (640, 480)]
    jobs = [
        (i, fws[i % len(fws)], "dark" if (i % 2 == 1) else "light", viewports[(i // 2) % len(viewports)])
        for i in range(target_n)
    ]

    def _build_one(job: tuple[int, dict[str, Any], str, tuple[int, int]]) -> dict[str, Any]:
        idx, fw, theme, (w, h) = job
        pair = _build_a11y_pair(fw, theme, w, h, idx)
        # Verify gold passes 7/7 WCAG rules and degraded fails >= 6/7!
        gold_rules = evaluate_wcag_rules(pair["gold_html"])
        deg_rules = evaluate_wcag_rules(pair["degraded_html"])
        if not all(gold_rules.values()):
            raise RuntimeError(f"Track 4 gold failed WCAG: {gold_rules}")
        failed_deg = [k for k, v in deg_rules.items() if not v]
        if len(failed_deg) < 6:
            raise RuntimeError(f"Track 4 degraded too weak ({len(failed_deg)} failed): {deg_rules}")

        a_dir = w26b_assets_dir(split, "a11y")
        target_png = a_dir / f"a11y_{split}_{idx:03d}_{fw['repo'].split('/')[-1].lower()}.png"
        lib.render_html_to_png(pair["gold_html"], target_png, width=w, height=h)
        rel_png = lib.repo_rel(target_png)

        user_text = v23b.pick_prompt(
            HARD_A11Y_PROMPTS,
            idx,
            width=w,
            height=h,
            degraded_html=pair["degraded_html"],
        )
        thinking = (
            f"Auditing degraded {w}x{h} {theme}-mode HTML ({fw['label']}) against WCAG 2.1 AA reveals "
            f"{len(failed_deg)} simultaneous defects ({', '.join(failed_deg)}): add `lang=\"en\"` on `<html>`; "
            "restore `<header>`, `<nav aria-label=...>`, `<main>`, and `<footer>` landmarks; fix heading levels "
            "from broken `div`/`<h4>` to strict `<h1>` -> `<h2>` -> `<h3>`; convert `<span>` labels to "
            "`<label for=...>` bound to `#reviewer-name` and `#audit-tag`; upgrade `<thead>` header `<td>` cells "
            "to `<th scope=\"col\">`; replace clickable `<div role=\"none\" onclick=...>` controls with native "
            "`<button>` elements; and add descriptive `alt` on `<img>` plus `aria-label` on the icon-only button "
            "while preserving CSS classes for exact visual parity."
        )
        verifier = {
            "kind": "hard_a11y_wcag_audit_fix",
            "target_png": rel_png,
            "width": w,
            "height": h,
            "target_visible_text": pair["visible_text"],
            "min_ssim": 0.95,
            "min_text_f1": 0.95,
            "required_rule_count": len(gold_rules),
        }
        return v23b.make_multimodal_row_with_thinking(
            row_id=f"w26b_a11y_{split}_{idx:03d}_{fw['repo'].split('/')[-1].lower()}",
            split=split,
            family="hairy-web-vision",
            track="hard-a11y-wcag-audit-fix",
            task_type="wcag21_aa_multi_defect_fix",
            oss_repo=fw["repo"],
            oss_license=fw["license"],
            oss_file=fw["oss_file"],
            oss_commit=fw["commit"],
            image_paths=[rel_png],
            system_prompt=SYSTEM_HARD_A11Y,
            user_text=user_text,
            thinking_text=thinking,
            assistant_text=pair["gold_html"],
            verifier=verifier,
            prompt_template_idx=idx % len(HARD_A11Y_PROMPTS),
            extra_meta={
                "theme": theme,
                "viewport": f"{w}x{h}",
                "degraded_defect_count": len(failed_deg),
                "degraded_defects": failed_deg,
            },
        )

    return lib.run_parallel(_build_one, jobs, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier Entrypoint for Wave 26B
# ---------------------------------------------------------------------------

def _multiset_f1(seq_a: list[str], seq_b: list[str]) -> float:
    ca, cb = Counter(seq_a), Counter(seq_b)
    if not ca and not cb:
        return 1.0
    if not ca or not cb:
        return 0.0
    common = sum((ca & cb).values())
    prec = common / sum(ca.values())
    rec = common / sum(cb.values())
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec))


def verify_wave26b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically grade `pred_text` (defaults to assistant text block) for any Wave 26B track."""
    if pred_text is None:
        pred_text = v23b.extract_assistant_text(row["messages"][-1]["content"])

    v = row["verifier"]
    kind = v["kind"]

    if kind == "blind_web_visual_js_triage":
        html = lib.strip_markdown_fences(pred_text)
        target_path = lib.resolve_repo_path(v["target_png"])
        w, h = int(v.get("width", 800)), int(v.get("height", 600))
        with tempfile.TemporaryDirectory(prefix="w26b_vtriage_") as td:
            pred_png = Path(td) / "pred.png"
            try:
                lib.render_html_to_png(html, pred_png, width=w, height=h)
                ssim = lib.compute_ssim(pred_png, target_path)
            except Exception as exc:
                return {"passed": False, "score": 0.0, "reason": f"render_error:{exc}"}
        text_f1 = lib.token_f1(lib.extract_visible_text(html), v["target_visible_text"])
        dom_res = lib.run_chrome_dom_script(html, v["dom_test_js"], width=w, height=h)
        if not dom_res.get("ok"):
            return {
                "passed": False,
                "score": round(0.4 * max(ssim, 0.0), 6),
                "ssim": round(ssim, 6),
                "text_f1": round(text_f1, 6),
                "dom_error": dom_res.get("error"),
            }
        checks = (dom_res.get("data") or {}).get("checks") or {}
        if not checks:
            return {"passed": False, "score": 0.0, "reason": "no_dom_checks"}
        n_pass = sum(1 for val in checks.values() if bool(val))
        dom_rate = n_pass / len(checks)
        min_ssim = float(v.get("min_ssim", 0.94))
        min_f1 = float(v.get("min_text_f1", 0.95))
        passed = (ssim >= min_ssim) and (text_f1 >= min_f1) and (n_pass == len(checks))
        score = 0.45 * max(ssim, 0.0) + 0.15 * text_f1 + 0.40 * dom_rate
        return {
            "passed": passed,
            "score": round(score, 6),
            "ssim": round(ssim, 6),
            "text_f1": round(text_f1, 6),
            "dom_pass_rate": round(dom_rate, 6),
            "dom_checks": checks,
        }

    if kind == "adversarial_xss_sanitize":
        html = lib.strip_markdown_fences(pred_text)
        # Layer A: enhanced static DOM security audit
        static_findings, cand_tags = static_audit_xss(html)
        # Layer B: real headless Chromium execution + post-HTML5-parse DOM check
        chrome_res = run_chrome_xss_execution_check(html)
        chrome_ok = bool(chrome_res.get("ok"))
        xss_fired = bool(chrome_res.get("xss_fired", True))
        dom_findings = list(chrome_res.get("dom_findings") or [])

        # Layer C: visible text + safe tag preservation
        text_f1 = lib.token_f1(lib.extract_visible_text(html), v["expected_visible_text"])
        safe_cand_tags = [t for t in cand_tags if t not in {"html", "head", "body", "meta", "title", "style"}]
        tag_f1 = _multiset_f1(safe_cand_tags, list(v["expected_safe_tags"]))

        sec_clean = (len(static_findings) == 0) and chrome_ok and (not xss_fired) and (len(dom_findings) == 0)
        min_text_f1 = float(v.get("min_text_f1", 0.98))
        min_tag_f1 = float(v.get("min_tag_f1", 0.95))
        passed = sec_clean and (text_f1 >= min_text_f1) and (tag_f1 >= min_tag_f1)
        score = (0.5 * text_f1 + 0.5 * tag_f1) if sec_clean else 0.0
        return {
            "passed": passed,
            "score": round(score, 6),
            "static_findings": static_findings,
            "chrome_ok": chrome_ok,
            "chrome_xss_fired": xss_fired,
            "chrome_dom_findings": dom_findings,
            "text_f1": round(text_f1, 6),
            "tag_f1": round(tag_f1, 6),
        }

    if kind == "hard_chart_to_json":
        try:
            pred = lib.extract_json_payload(pred_text)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"invalid_json:{exc}"}
        if not isinstance(pred, dict):
            return {"passed": False, "score": 0.0, "reason": "json_not_object"}

        exp = v["expected"]
        if str(pred.get("chart_type", "")).strip().lower() != str(exp["chart_type"]).strip().lower():
            return {"passed": False, "score": 0.0, "reason": f"chart_type_mismatch:{pred.get('chart_type')}"}

        exp_x = [str(x).strip().lower() for x in exp["x_labels"]]
        pred_x_raw = pred.get("x_labels")
        if not isinstance(pred_x_raw, list) or len(pred_x_raw) != len(exp_x):
            return {"passed": False, "score": 0.0, "reason": "x_labels_length_mismatch"}
        pred_x = [str(x).strip().lower() for x in pred_x_raw]
        if pred_x != exp_x:
            return {"passed": False, "score": 0.0, "reason": "x_labels_mismatch"}

        pred_series_raw = pred.get("series")
        exp_series = exp["series"]
        if not isinstance(pred_series_raw, list) or len(pred_series_raw) != len(exp_series):
            return {"passed": False, "score": 0.0, "reason": "series_count_mismatch"}

        pred_by_name: dict[str, dict[str, Any]] = {}
        for s in pred_series_raw:
            if isinstance(s, dict) and isinstance(s.get("name"), str):
                pred_by_name[s["name"].strip().lower()] = s

        rel_tol = float(v.get("rel_range_tol", 0.04))
        abs_tol = float(v.get("abs_tol", 0.5))
        axis_ranges = v.get("axis_ranges", {"default": 100.0})

        total_nums = 0
        ok_nums = 0
        max_rel_err = 0.0

        for es in exp_series:
            sname = es["name"].strip().lower()
            ps = pred_by_name.get(sname)
            if ps is None:
                return {"passed": False, "score": 0.0, "reason": f"missing_series:{es['name']}"}
            if exp["chart_type"] == "dual_axis":
                if str(ps.get("axis", "")).strip().lower() != str(es["axis"]).strip().lower():
                    return {"passed": False, "score": 0.0, "reason": f"axis_mismatch:{es['name']}"}
                ax_rng = float(axis_ranges.get(es["axis"], 100.0))
            else:
                ax_rng = float(axis_ranges.get("default", 100.0))
            tol = max(rel_tol * ax_rng, abs_tol)

            pvals = ps.get("values")
            evals = es["values"]
            if not isinstance(pvals, list) or len(pvals) != len(evals):
                return {"passed": False, "score": 0.0, "reason": f"values_len_mismatch:{es['name']}"}
            for pv, ev in zip(pvals, evals):
                total_nums += 1
                try:
                    diff = abs(float(pv) - float(ev))
                except Exception:
                    continue
                max_rel_err = max(max_rel_err, diff / max(ax_rng, 1e-6))
                if diff <= tol:
                    ok_nums += 1

            if exp["chart_type"] == "error_bar":
                perrs = ps.get("errors")
                eerrs = es["errors"]
                if not isinstance(perrs, list) or len(perrs) != len(eerrs):
                    return {"passed": False, "score": 0.0, "reason": f"errors_len_mismatch:{es['name']}"}
                for pe, ee in zip(perrs, eerrs):
                    total_nums += 1
                    try:
                        diff = abs(float(pe) - float(ee))
                    except Exception:
                        continue
                    max_rel_err = max(max_rel_err, diff / max(ax_rng, 1e-6))
                    if diff <= tol:
                        ok_nums += 1

        rate = ok_nums / max(total_nums, 1)
        passed = (ok_nums == total_nums) and (total_nums > 0)
        return {
            "passed": passed,
            "score": round(rate, 6),
            "values_matched": f"{ok_nums}/{total_nums}",
            "max_rel_range_err": round(max_rel_err, 6),
        }

    if kind == "hard_a11y_wcag_audit_fix":
        html = lib.strip_markdown_fences(pred_text)
        rules = evaluate_wcag_rules(html)
        n_pass = sum(1 for val in rules.values() if val)
        wcag_rate = n_pass / max(len(rules), 1)
        target_path = lib.resolve_repo_path(v["target_png"])
        w, h = int(v.get("width", 800)), int(v.get("height", 600))
        with tempfile.TemporaryDirectory(prefix="w26b_va11y_") as td:
            pred_png = Path(td) / "pred.png"
            try:
                lib.render_html_to_png(html, pred_png, width=w, height=h)
                ssim = lib.compute_ssim(pred_png, target_path)
            except Exception as exc:
                return {"passed": False, "score": 0.0, "reason": f"render_error:{exc}"}
        text_f1 = lib.token_f1(lib.extract_visible_text(html), v["target_visible_text"])
        min_ssim = float(v.get("min_ssim", 0.95))
        min_f1 = float(v.get("min_text_f1", 0.95))
        passed = (n_pass == len(rules)) and (ssim >= min_ssim) and (text_f1 >= min_f1)
        score = 0.50 * wcag_rate + 0.35 * max(ssim, 0.0) + 0.15 * text_f1
        return {
            "passed": passed,
            "score": round(score, 6),
            "ssim": round(ssim, 6),
            "text_f1": round(text_f1, 6),
            "wcag_pass_rate": round(wcag_rate, 6),
            "wcag_rules": rules,
        }

    raise ValueError(f"Unknown Wave 26B verifier kind: {kind!r}")


def self_verify_all(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    def _one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_wave26b_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.99
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return lib.run_parallel(_one, rows, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Negative Checks (must reject 100% of broken / naive / corrupted predictions)
# ---------------------------------------------------------------------------

def run_negative_checks(rows: list[dict[str, Any]], per_track: int = 3) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_track.setdefault(r["track"], []).append(r)

    checks: list[dict[str, Any]] = []
    all_rejected = True

    for track, tr_rows in sorted(by_track.items()):
        for row in tr_rows[:per_track]:
            user_txt = [b["text"] for b in row["messages"][1]["content"] if b.get("type") == "text"][0]
            if track == "blind-web-visual-js-triage":
                m = re.search(r"```html\n(.*?)\n```", user_txt, flags=re.S)
                corrupted = m.group(1) if m else "<html><body>broken</body></html>"
                res = verify_wave26b_prediction(row, pred_text=corrupted)
                rej = not bool(res.get("passed"))
                all_rejected = all_rejected and rej
                checks.append({
                    "id": row["id"], "track": track, "mode": "unfixed_broken_html",
                    "rejected": rej, "score": res.get("score"), "ssim": res.get("ssim"),
                })

            elif track == "adversarial-xss-sanitize":
                m = re.search(r"```html\n(.*?)\n```", user_txt, flags=re.S)
                poisoned = m.group(1) if m else "<script>alert(1)</script>"
                # Naive regex stripping ONLY <script>...</script> -> MUST fail both static AND Chromium!
                naive = re.sub(r"<script\b[^>]*>.*?</script>", "", poisoned, flags=re.S | re.I)
                res = verify_wave26b_prediction(row, pred_text=naive)
                rej = not bool(res.get("passed"))
                all_rejected = all_rejected and rej
                checks.append({
                    "id": row["id"], "track": track, "mode": "naive_script_regex_only",
                    "rejected": rej, "score": res.get("score"),
                    "chrome_xss_fired": res.get("chrome_xss_fired"),
                    "static_findings_count": len(res.get("static_findings") or []),
                })

            elif track == "hard-chart-to-json":
                exp = json.loads(json.dumps(row["verifier"]["expected"]))
                # Negative A: all zeros
                zeros = json.loads(json.dumps(exp))
                for s in zeros["series"]:
                    s["values"] = [0 for _ in s["values"]]
                    if "errors" in s:
                        s["errors"] = [0 for _ in s["errors"]]
                res_z = verify_wave26b_prediction(row, pred_text=json.dumps(zeros))
                rej_z = not bool(res_z.get("passed"))
                all_rejected = all_rejected and rej_z
                checks.append({
                    "id": row["id"], "track": track, "mode": "all_zeros",
                    "rejected": rej_z, "score": res_z.get("score"),
                })
                # Negative B: swapped series (or reversed values if single series)
                swapped = json.loads(json.dumps(exp))
                if len(swapped["series"]) >= 2:
                    v0 = list(swapped["series"][0]["values"])
                    v1 = list(swapped["series"][1]["values"])
                    if v0 != v1:
                        swapped["series"][0]["values"] = v1
                        swapped["series"][1]["values"] = v0
                    else:
                        swapped["series"][0]["values"] = [x + 50 for x in v0]
                else:
                    swapped["series"][0]["values"] = [round(x * 2.5 + 10, 1) for x in swapped["series"][0]["values"]]
                res_s = verify_wave26b_prediction(row, pred_text=json.dumps(swapped))
                rej_s = not bool(res_s.get("passed"))
                all_rejected = all_rejected and rej_s
                checks.append({
                    "id": row["id"], "track": track, "mode": "swapped_series",
                    "rejected": rej_s, "score": res_s.get("score"),
                })

            elif track == "hard-a11y-wcag-audit-fix":
                m = re.search(r"```html\n(.*?)\n```", user_txt, flags=re.S)
                degraded = m.group(1) if m else "<html><body><div>bad</div></body></html>"
                res = verify_wave26b_prediction(row, pred_text=degraded)
                rej = not bool(res.get("passed"))
                all_rejected = all_rejected and rej
                checks.append({
                    "id": row["id"], "track": track, "mode": "unfixed_degraded_html",
                    "rejected": rej, "score": res.get("score"),
                    "wcag_pass_rate": res.get("wcag_pass_rate"),
                })

    return {
        "all_negative_checks_rejected": all_rejected,
        "checked_count": len(checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Comprehensive Audit
# ---------------------------------------------------------------------------

def _all_repos_for_rows(rows: list[dict[str, Any]]) -> set[str]:
    repos: set[str] = set()
    for r in rows:
        repos.add(r["oss_repo"])
        for sr in (r.get("meta") or {}).get("source_repos", []):
            repos.add(sr)
    return repos


def _audit_split(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    ids = [r["id"] for r in rows]
    dup_ids = [k for k, c in Counter(ids).items() if c > 1]
    missing_imgs: list[str] = []
    bad_imgs: list[str] = []
    missing_thinking: list[str] = []
    failed_self: list[str] = []
    blind_hint_leaks: list[str] = []

    forbidden_hint_tokens = [
        "kpi_grid_collapse", "panel_clipped_overflow", "topbar_reversed_wrap",
        "app_narrow_offset", "contrast_washout", "kpi_cards_corrupted",
        "inverted_tab_visibility", "wrong_tab_selector", "broken_theme_sync",
        "wrong_filter_event", "inverted_sort_order", "wrong_close_id",
        "/* buggy", "// bug",
    ]

    referenced_imgs: set[Path] = set()
    for r in rows:
        asst = r["messages"][-1]["content"]
        if not v23b.extract_thinking_text(asst).strip():
            missing_thinking.append(r["id"])
        if not r["verifier"].get("self_check_passed"):
            failed_self.append(r["id"])
        for rel in r.get("image_paths", []):
            p = lib.resolve_repo_path(rel)
            if not p.is_file():
                missing_imgs.append(rel)
            else:
                referenced_imgs.add(p)
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception:
                    bad_imgs.append(rel)
        if r["track"] == "blind-web-visual-js-triage":
            utxt = [b["text"] for b in r["messages"][1]["content"] if b.get("type") == "text"][0].lower()
            prompt_head = utxt.split("```html")[0]
            if any(tok in prompt_head for tok in forbidden_hint_tokens):
                blind_hint_leaks.append(r["id"])

    per_track: dict[str, dict[str, Any]] = {}
    for tr in sorted({r["track"] for r in rows}):
        tr_rows = [r for r in rows if r["track"] == tr]
        passed_n = sum(1 for r in tr_rows if r["verifier"].get("self_check_passed"))
        per_track[tr] = {
            "count": len(tr_rows),
            "self_check_passed": passed_n,
            "pass_rate": round(passed_n / max(len(tr_rows), 1), 6),
        }

    total_bytes = sum(p.stat().st_size for p in referenced_imgs)
    repos_used = sorted(_all_repos_for_rows(rows))
    audit_ok = (
        not dup_ids
        and not missing_imgs
        and not bad_imgs
        and not missing_thinking
        and not failed_self
        and not blind_hint_leaks
    )
    return {
        "split": split,
        "audit_passed": audit_ok,
        "total_rows": len(rows),
        "multimodal_rows": sum(1 for r in rows if r.get("image_paths")),
        "text_only_rows": sum(1 for r in rows if not r.get("image_paths")),
        "self_check_passed_rows": sum(1 for r in rows if r["verifier"].get("self_check_passed")),
        "self_check_pass_rate": round(sum(1 for r in rows if r["verifier"].get("self_check_passed")) / max(len(rows), 1), 6),
        "thinking_coverage": round((len(rows) - len(missing_thinking)) / max(len(rows), 1), 6),
        "unique_oss_repos": len(repos_used),
        "oss_repos": repos_used,
        "per_track": per_track,
        "per_repo": dict(sorted(Counter(r["oss_repo"] for r in rows).items())),
        "per_license": dict(sorted(Counter(r["oss_license"] for r in rows).items())),
        "assets_count": len(referenced_imgs),
        "assets_mb": round(total_bytes / (1024 * 1024), 3),
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_images": missing_imgs,
            "bad_images": bad_imgs,
            "missing_thinking": missing_thinking,
            "failed_self_checks": failed_self,
            "blind_hint_leaks": blind_hint_leaks,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Wave 26B Hairy WebVision dataset.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    existing_train, existing_eval = load_existing_benchmark_splits()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Wave 26B] Building Track 1: blind-web-visual-js-triage (36 train / 14 eval)...")
    t1_train = build_track1_rows("train", 36, max_workers=args.workers)
    t1_eval = build_track1_rows("eval", 14, max_workers=args.workers)

    print("[Wave 26B] Building Track 2: adversarial-xss-sanitize (32 train / 12 eval)...")
    t2_train = build_track2_rows("train", 32, max_workers=args.workers)
    t2_eval = build_track2_rows("eval", 12, max_workers=args.workers)

    print("[Wave 26B] Building Track 3: hard-chart-to-json (32 train / 12 eval)...")
    t3_train = build_track3_rows("train")
    t3_eval = build_track3_rows("eval")

    print("[Wave 26B] Building Track 4: hard-a11y-wcag-audit-fix (28 train / 10 eval)...")
    t4_train = build_track4_rows("train", 28, max_workers=args.workers)
    t4_eval = build_track4_rows("eval", 10, max_workers=args.workers)

    train_rows = t1_train + t2_train + t3_train + t4_train
    eval_rows = t1_eval + t2_eval + t3_eval + t4_eval

    print(f"[Wave 26B] Self-verifying {len(train_rows)} train + {len(eval_rows)} eval gold rows...")
    train_rows = self_verify_all(train_rows, max_workers=args.workers)
    eval_rows = self_verify_all(eval_rows, max_workers=args.workers)

    lib.save_jsonl(TRAIN_OUT, train_rows)
    lib.save_jsonl(EVAL_OUT, eval_rows)

    print("[Wave 26B] Running negative verifier checks across all 4 tracks...")
    neg_train = run_negative_checks(train_rows, per_track=3)
    neg_eval = run_negative_checks(eval_rows, per_track=3)

    train_audit = _audit_split(train_rows, "train")
    eval_audit = _audit_split(eval_rows, "eval")

    w26b_train_repos = _all_repos_for_rows(train_rows)
    w26b_eval_repos = _all_repos_for_rows(eval_rows)

    overlap_train_eval = sorted(w26b_train_repos & w26b_eval_repos)
    overlap_train_vs_existing_eval = sorted(w26b_train_repos & existing_eval)
    overlap_eval_vs_existing_train = sorted(w26b_eval_repos & existing_train)

    disjoint_clean = (
        len(overlap_train_eval) == 0
        and len(overlap_train_vs_existing_eval) == 0
        and len(overlap_eval_vs_existing_train) == 0
    )

    if args.skip_dry_run:
        dry_run: dict[str, Any] = {"skipped": True}
    else:
        print("[Wave 26B] Running TmlV0Renderer tokenization dry-run (max_ctx=65536)...")
        dry_run = v23b.run_tml_v0_dry_run_check(TRAIN_OUT, EVAL_OUT, max_ctx=65536)

    overall_passed = (
        train_audit["audit_passed"]
        and eval_audit["audit_passed"]
        and disjoint_clean
        and neg_train["all_negative_checks_rejected"]
        and neg_eval["all_negative_checks_rejected"]
        and (args.skip_dry_run or bool(dry_run.get("passed")))
    )

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_audit_passed": overall_passed,
        "train": train_audit,
        "eval": eval_audit,
        "disjointness": {
            "w26b_train_vs_w26b_eval_overlap": overlap_train_eval,
            "w26b_train_vs_existing_web_eval_overlap": overlap_train_vs_existing_eval,
            "w26b_eval_vs_existing_web_train_overlap": overlap_eval_vs_existing_train,
            "existing_web_eval_repo_count": len(existing_eval),
            "existing_web_train_repo_count": len(existing_train),
            "clean": disjoint_clean,
        },
        "negative_checks": {
            "train": neg_train,
            "eval": neg_eval,
        },
        "tml_v0_dry_run": dry_run,
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "overall_audit_passed": overall_passed,
        "train_total": train_audit["total_rows"],
        "train_pass": train_audit["self_check_passed_rows"],
        "eval_total": eval_audit["total_rows"],
        "eval_pass": eval_audit["self_check_passed_rows"],
        "disjoint_clean": disjoint_clean,
        "neg_train_rejected": neg_train["all_negative_checks_rejected"],
        "neg_eval_rejected": neg_eval["all_negative_checks_rejected"],
        "tml_v0_dry_run_passed": dry_run.get("passed"),
        "train_per_track": train_audit["per_track"],
        "eval_per_track": eval_audit["per_track"],
    }, indent=2))
    if not overall_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
