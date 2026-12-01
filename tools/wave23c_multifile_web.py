#!/usr/bin/env python3
"""Wave 23C: Multi-File Stateful Web Apps (`multifile-web-build` & `multifile-web-bugfix`).

Generates strictly OSS-backed, repo-disjoint 4-file stateful web app datasets:
  - `runs/wave23c-multifile-web/train.jsonl` (72 rows: 36 build + 36 bugfix)
  - `runs/web-vision-bench-v1/multifile-web-eval.jsonl` (28 rows: 14 build + 14 bugfix)
  - `runs/wave23c-multifile-web/audit.json`

Every task workspace consists of 4 separate files:
  - `index.html` (references `styles.css`, `api.js`, `app.js`)
  - `styles.css` (real tree-shaken MIT/BSD OSS CSS framework + dark/light + responsive layout)
  - `api.js` (mocked `window.fetch` transport for GET/POST/DELETE backed by localStorage)
  - `app.js` (hash router `#/overview` / `#/items` / `#/settings`, optimistic UI + error rollback,
              `window.localStorage` persistence across reload, theme & settings persistence)

Verification (`verify_multifile_web_prediction(row, pred_text)`) writes the 4 files into a temp
directory, serves them over an ephemeral-port local `http.server` (`127.0.0.1:0`), renders in
headless Chrome (`chrome_h_pad=128`, zero clipping) for SSIM + visible text F1, and executes a
2-pass headless Chromium DOM + `window.fetch` + `location.hash` + simulated reload
`window.localStorage` verification suite.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import http.server
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23b_html_rich as hr  # noqa: E402
import wave23b_verifiers as v23b  # noqa: E402


TRAIN_DIR = lib.REPO_ROOT / "runs" / "wave23c-multifile-web"
TRAIN_OUT = TRAIN_DIR / "train.jsonl"
EVAL_OUT = lib.EVAL_OUT_DIR / "multifile-web-eval.jsonl"
AUDIT_OUT = TRAIN_DIR / "audit.json"

SYSTEM_MULTIFILE_BUILD = (
    "You are a senior front-end systems engineer. Given a UI screenshot and a multi-file web app "
    "specification, return a valid JSON object `{\"files\": {\"index.html\": ..., \"styles.css\": ..., "
    "\"api.js\": ..., \"app.js\": ...}}` implementing the complete 4-file stateful web application "
    "with external stylesheet/script links, `window.localStorage` persistence across reload, "
    "`location.hash` routing, mocked `window.fetch` (GET/POST/DELETE) with optimistic UI and error "
    "banners, and responsive dark/light styling. Return only the JSON object."
)

SYSTEM_MULTIFILE_BUGFIX = (
    "You are a senior full-stack front-end debugging engineer. Given the target working UI screenshot, "
    "a broken 4-file web app JSON bundle (`index.html`, `styles.css`, `api.js`, `app.js`), and a "
    "failing behavior report, repair all cross-file CSS selector, `window.fetch` error-handling, "
    "`window.localStorage` serialization, and `location.hash` router defects. Return only a JSON patch "
    "`{\"files\": {<modified_filename>: <fixed_content>, ...}}` containing the modified file(s) "
    "(unmodified files are preserved automatically, or you may include all 4 files)."
)

MULTIFILE_BUILD_PROMPTS: list[str] = [
    "Build a 4-file stateful web app (`index.html`, `styles.css`, `api.js`, `app.js`) matching the attached {width}x{height} {theme}-mode screenshot (styled with {fw_label}) and fulfilling the contract below. Output JSON `{{\"files\": ...}}`.\n\nContract:\n{spec}",
    "Front-end architecture task ({width}x{height}, {theme} theme, {fw_label}): reproduce the rendered UI as 4 separate files (`index.html`, `styles.css`, `api.js`, `app.js`) inside `{{\"files\": {{...}}}}` with working localStorage reload persistence, hash routing, and optimistic fetch CRUD.\n\nSpec:\n{spec}",
    "Convert this {width}x{height} {theme} screenshot into a modular 4-file web application (`index.html`, `styles.css`, `api.js`, `app.js`) returning JSON `{{\"files\": ...}}`.\n\nBehavioral contract:\n{spec}",
    "Multi-file SPA implementation ({width}x{height}, {theme} mode): inspect the screenshot and generate `index.html`, `styles.css`, `api.js`, and `app.js` in `{{\"files\": ...}}` satisfying all visual, routing, fetch, and reload requirements.\n\nRequirements:\n{spec}",
    "Design-to-code handoff ({width}x{height} {theme} viewport): author separate `index.html`, `styles.css` ({fw_label}), `api.js`, and `app.js` files as `{{\"files\": ...}}` matching the screenshot and stateful behavior below.\n\nBehavior spec:\n{spec}",
    "Recreate this {theme}-mode {width}x{height} web app cleanly across 4 files (`index.html`, `styles.css`, `api.js`, `app.js`). Return `{{\"files\": ...}}` JSON.\n\nState & API spec:\n{spec}",
    "Implement the {width}x{height} {theme} interface shown above as a decoupled 4-file workspace (`index.html`, `styles.css`, `api.js`, `app.js`) with mocked `window.fetch`, optimistic UI rollback, hash navigation, and localStorage persistence.\n\nContract:\n{spec}",
    "Engineer a clean 4-file bundle `{{\"files\": {{\"index.html\": ..., \"styles.css\": ..., \"api.js\": ..., \"app.js\": ...}}}}` matching this {width}x{height} {theme} UI ({fw_label}) and every interactive rule below.\n\nRules:\n{spec}",
    "Reverse-engineer the {width}x{height} {theme} UI screenshot into a working 4-file SPA (`index.html`, `styles.css`, `api.js`, `app.js`) returned as JSON `{{\"files\": ...}}`.\n\nSpecification:\n{spec}",
    "Deliver a production-structured 4-file web client (`index.html`, `styles.css`, `api.js`, `app.js`) for this {width}x{height} {theme} screenshot using {fw_label} styles and stateful browser APIs.\n\nContract:\n{spec}",
    "Build the offline-capable 4-file web application (`{{\"files\": ...}}`) corresponding to this {width}x{height} {theme} render, wiring hash routes, optimistic CRUD over `window.fetch`, error banners, and reload persistence.\n\nDetails:\n{spec}",
    "From this {width}x{height} {theme} screenshot, produce `{{\"files\": {{\"index.html\": ..., \"styles.css\": ..., \"api.js\": ..., \"app.js\": ...}}}}` with strict file separation and full client-side state persistence.\n\nInteractive spec:\n{spec}",
    "Author a 4-file front-end bundle (`index.html`, `styles.css`, `api.js`, `app.js`) that renders identically to this {width}x{height} {theme} UI and passes all fetch, hash-router, and localStorage checks.\n\nChecks:\n{spec}",
    "UI systems ticket ({width}x{height}, {theme}, {fw_label}): generate the 4-file JSON bundle `{{\"files\": ...}}` implementing both exact visual parity and stateful browser behaviors below.\n\nContract:\n{spec}",
    "Turn the {width}x{height} {theme} preview into 4 clean linked files (`index.html`, `styles.css`, `api.js`, `app.js`) packaged as `{{\"files\": ...}}`.\n\nRequired behaviors:\n{spec}",
    "Implement this {width}x{height} {theme} application across `index.html`, `styles.css`, `api.js`, and `app.js` (JSON `{{\"files\": ...}}`), ensuring dark/light switching, hash routing, fetch error rollback, and reload persistence.\n\nSpec:\n{spec}",
]

MULTIFILE_BUGFIX_PROMPTS: list[str] = [
    "Fix the broken 4-file web app below ({width}x{height} {theme} mode, {fw_label}) so it matches the target screenshot and passes all failing behaviors. Return a JSON patch `{{\"files\": {{<modified_filename>: <fixed_content>, ...}}}}` containing ONLY the modified file(s) (unmodified files are kept automatically).\n\nFailing behavior report:\n{bug_report}\n\nBroken files:\n```json\n{broken_json}\n```",
    "Multi-file bug triage ({width}x{height}, {theme}): compare the broken 4-file workspace against the target working UI screenshot and resolve every CSS selector, fetch, localStorage, and hash-router defect listed. Return `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nReport:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Regression hotfix ({width}x{height} {theme}, {fw_label}): inspect the target screenshot and repair all cross-file defects across `index.html`, `styles.css`, `api.js`, and `app.js`. Output `{{\"files\": {{...}}}}` containing ONLY the changed file(s).\n\nFailures:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "This 4-file SPA regressed visually and behaviorally at {width}x{height} ({theme}). Using the target screenshot and failure report below, return a JSON patch `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nFailure report:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Debug the multi-file codebase below ({width}x{height} {theme} UI). Align layout/theme styling with the target screenshot and fix the broken stateful JS logic. Output `{{\"files\": {{...}}}}` containing ONLY the modified file(s).\n\nQA findings:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Repair this broken 4-file application (`index.html`, `styles.css`, `api.js`, `app.js`) for {width}x{height} {theme} mode so it visually matches the target screenshot and passes browser checks. Return `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nDefects:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Front-end incident fix ({width}x{height}, {theme}): cross-file regressions broke styling and client state. Patch the affected file(s) in `{{\"files\": {{...}}}}` (omit unchanged files) to match the target screenshot and satisfy the behavior report.\n\nReport:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Patch all visual and runtime regressions in the 4-file JSON bundle below ({width}x{height} {theme}, {fw_label}). Return a JSON patch `{{\"files\": {{...}}}}` containing ONLY the modified file(s).\n\nFailing checks:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Resolve the multi-file CSS and JavaScript bugs preventing this {width}x{height} {theme} app from matching the target screenshot and passing reload/fetch/routing tests. Output `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nIssues:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Bugfix request ({width}x{height} {theme}): restore target UI parity (see screenshot) and fix the broken `api.js` / `app.js` / `styles.css` interactions reported below. Return `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nFailing report:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Audit and repair this broken 4-file web bundle ({width}x{height}, {theme} mode). Ensure visual parity with the target screenshot and full recovery of localStorage, fetch, and hash routing. Output `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nReport:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Diagnose the cross-file regressions in this {width}x{height} {theme} workspace and return a JSON patch `{{\"files\": {{...}}}}` with ONLY the modified file(s) matching the healthy screenshot.\n\nDiagnostics:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Stabilize this broken {width}x{height} {theme} SPA ({fw_label}): fix the selector mismatch in `styles.css` and the state/API/router defects in `api.js` and `app.js`. Return `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nFailure log:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Restore working UI and stateful behavior to this broken 4-file app ({width}x{height} {theme}). Use the target screenshot as visual ground truth and return `{{\"files\": {{...}}}}` with ONLY the modified file(s).\n\nFailures:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Multi-file repair ({width}x{height} {theme}): return a clean `{{\"files\": {{...}}}}` JSON patch containing ONLY the modified file(s) fixing all CSS, fetch error-handling, localStorage, and hash-routing regressions.\n\nQA report:\n{bug_report}\n\n```json\n{broken_json}\n```",
    "Fix the broken 4-file codebase below so its rendered {width}x{height} {theme} UI matches the attached target screenshot and all stateful browser assertions pass. Return `{{\"files\": {{...}}}}` containing ONLY the modified file(s).\n\nReport:\n{bug_report}\n\n```json\n{broken_json}\n```",
]


# ---------------------------------------------------------------------------
# Strictly Disjoint Real OSS CSS Frameworks (Train vs Eval, 0 cross-wave leak)
# ---------------------------------------------------------------------------

TRAIN_FRAMEWORK_SPECS: list[tuple[str, str, list[str], str, str]] = [
    ("picocss/pico", "MIT", ["css/pico.min.css"], "Pico CSS", "contrast outline"),
    ("jgthms/bulma", "MIT", ["css/bulma.min.css"], "Bulma CSS", "box button is-primary"),
    ("halfmoonui/halfmoon", "MIT", ["css/halfmoon.css"], "Halfmoon CSS", "card btn btn-primary"),
    ("beercss/beercss", "MIT", ["dist/cdn/beer.css"], "BeerCSS", "round border chip"),
    (
        "pure-css/pure",
        "BSD-3-Clause",
        [
            "src/base/css/base.css",
            "src/buttons/css/buttons.css",
            "src/forms/css/forms.css",
            "src/tables/css/tables.css",
            "src/menus/css/menus-core.css",
            "src/menus/css/menus-horizontal.css",
        ],
        "Pure CSS",
        "pure-button pure-button-primary pure-form",
    ),
]

EVAL_FRAMEWORK_SPECS: list[tuple[str, str, list[str], str, str]] = [
    ("picturepan2/spectre", "MIT", ["dist/spectre.css"], "Spectre.css", "btn btn-primary card form-input"),
    ("tachyons-css/tachyons", "MIT", ["css/tachyons.css"], "Tachyons CSS", "pa2 ba br2 fw6"),
    ("jenil/chota", "MIT", ["dist/chota.css"], "Chota CSS", "card button primary tag"),
    ("kevquirk/simple.css", "MIT", ["simple.css"], "Simple.css", "notice"),
]

# Extended 18-framework real OSS CSS kit for Wave 27A+ WebRepoEnv (strictly disjoint
# from ALL held-out eval benchmarks including spectre, tachyons, chota, water.css, simple.css, beercss).
EXTENDED_TRAIN_FRAMEWORK_SPECS: list[tuple[str, str, list[str], str, str]] = [
    ("picocss/pico", "MIT", ["css/pico.min.css"], "Pico CSS", "contrast outline"),
    ("jgthms/bulma", "MIT", ["css/bulma.min.css"], "Bulma CSS", "box button is-primary"),
    ("halfmoonui/halfmoon", "MIT", ["css/halfmoon.css"], "Halfmoon CSS", "card btn btn-primary"),
    (
        "pure-css/pure",
        "BSD-3-Clause",
        [
            "src/base/css/base.css",
            "src/buttons/css/buttons.css",
            "src/forms/css/forms.css",
            "src/tables/css/tables.css",
            "src/menus/css/menus-core.css",
            "src/menus/css/menus-horizontal.css",
        ],
        "Pure CSS",
        "pure-button pure-button-primary pure-form",
    ),
    ("milligram/milligram", "MIT", ["dist/milligram.css"], "Milligram CSS", "button button-outline"),
    ("andybrewer/mvp", "MIT", ["mvp.css"], "MVP.css", "card"),
    ("oxalorg/sakura", "MIT", ["css/normalize.css", "css/sakura.css"], "Sakura CSS", "button"),
    ("xz/new.css", "MIT", ["new.css"], "new.css", "button"),
    ("louismerlin/concrete.css", "MIT", ["concrete.css"], "Concrete.css", "button"),
    (
        "lowlighter/matcha",
        "MIT",
        ["app/mod.css", "styles/@root/mod.css", "styles/@layouts/mod.css"],
        "Matcha CSS",
        "default accent",
    ),
    ("emareg/classlesscss", "MIT", ["docs/classless.css"], "Classless.css", "card"),
    ("Spiderpig86/Cirrus", "MIT", ["dist/cirrus.min.css"], "Cirrus UI", "btn-info card u-flex"),
    ("dhg/Skeleton", "MIT", ["css/normalize.css", "css/skeleton.css"], "Skeleton CSS", "button button-primary"),
    ("franciscop/picnic", "MIT", ["picnic.css"], "Picnic CSS", "button card label"),
    ("mblode/marx", "MIT", ["css/marx.css"], "Marx CSS", "button"),
    ("vinibiavatti1/TuiCss", "MIT", ["dist/tuicss.css"], "TuiCss", "tui-window tui-button"),
    ("vladocar/Basic.css", "MIT", ["css/basic.css"], "Basic.css", "card"),
    ("edwardtufte/tufte-css", "MIT", ["tufte.css"], "Tufte CSS", "sans"),
]

EXTENDED_EVAL_FRAMEWORK_SPECS: list[tuple[str, str, list[str], str, str]] = [
    ("Chalarangelo/mini.css", "MIT", ["dist/mini-default.css"], "mini.css", "card button primary"),
    ("kbrsh/wing", "MIT", ["dist/wing.css"], "Wing CSS", "btn cards"),
    ("jdan/98.css", "MIT", ["style.css"], "98.css", "window title-bar"),
    ("susam/spcss", "MIT", ["sp.css"], "SPCSS", "button"),
]


def _load_framework_specs(
    specs_by_split: dict[str, list[tuple[str, str, list[str], str, str]]],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in specs_by_split}
    for split, specs in specs_by_split.items():
        for repo, lic, css_rels, label, fw_classes in specs:
            repo_dir, commit = lib.ensure_oss_repo(repo)
            parts: list[str] = []
            used_files: list[str] = []
            for rel in css_rels:
                p = repo_dir / rel
                if p.is_file():
                    parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                    used_files.append(rel)
            if not parts:
                raise RuntimeError(f"No CSS files found for {repo}: {css_rels}")
            out[split].append({
                "split": split,
                "repo": repo,
                "license": lic,
                "oss_file": "+".join(used_files),
                "commit": commit,
                "label": label,
                "fw_classes": fw_classes,
                "css_text": "\n".join(parts),
            })
    return out


def load_frameworks() -> dict[str, list[dict[str, Any]]]:
    return _load_framework_specs({"train": TRAIN_FRAMEWORK_SPECS, "eval": EVAL_FRAMEWORK_SPECS})


def load_extended_frameworks() -> dict[str, list[dict[str, Any]]]:
    """Load the broadened 18-train + 4-eval real OSS CSS framework catalog."""
    return _load_framework_specs({
        "train": EXTENDED_TRAIN_FRAMEWORK_SPECS,
        "eval": EXTENDED_EVAL_FRAMEWORK_SPECS,
    })


# ---------------------------------------------------------------------------
# 6 Realistic Stateful App Domains + Viewports
# ---------------------------------------------------------------------------

DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "incident_desk",
        "brand": "IncidentDesk",
        "subtitle": "On-Call Triage & SLA Queue",
        "storage_prefix": "w23c_incident",
        "item_noun": "Incident",
        "default_label": "Primary On-Call",
        "tags": ["sev1", "sev2", "sev3"],
        "kpis": [("Open", "14", "active"), ("MTTR", "24m", "-6m"), ("SLA", "99.4%", "ok")],
        "seed_items": [
            {"id": "inc-101", "title": "Gateway 502 spike in us-east", "tag": "sev1"},
            {"id": "inc-102", "title": "Auth token cache stale reads", "tag": "sev2"},
            {"id": "inc-103", "title": "Webhook retry queue backlog", "tag": "sev3"},
        ],
    },
    {
        "slug": "flag_control",
        "brand": "FlagControl",
        "subtitle": "Progressive Rollout Console",
        "storage_prefix": "w23c_flag",
        "item_noun": "Feature Flag",
        "default_label": "Prod Canary",
        "tags": ["prod", "staging", "beta"],
        "kpis": [("Flags", "32", "live"), ("Canary", "25%", "rollout"), ("Errors", "0.02%", "low")],
        "seed_items": [
            {"id": "flg-201", "title": "Enable streaming JSON parser", "tag": "prod"},
            {"id": "flg-202", "title": "Adaptive batch scheduler v2", "tag": "staging"},
            {"id": "flg-203", "title": "Compact table virtualization", "tag": "beta"},
        ],
    },
    {
        "slug": "pipe_runner",
        "brand": "PipeRunner",
        "subtitle": "ETL & Verification Jobs",
        "storage_prefix": "w23c_pipe",
        "item_noun": "Job",
        "default_label": "Worker Pool A",
        "tags": ["ingest", "verify", "export"],
        "kpis": [("Queued", "9", "jobs"), ("Throughput", "420/m", "+9%"), ("Workers", "12", "online")],
        "seed_items": [
            {"id": "job-301", "title": "Sync OSS CSS manifests", "tag": "ingest"},
            {"id": "job-302", "title": "Run Chromium SSIM checks", "tag": "verify"},
            {"id": "job-303", "title": "Compact shard snapshots", "tag": "export"},
        ],
    },
    {
        "slug": "key_vault",
        "brand": "KeyVault",
        "subtitle": "Scoped Service Tokens",
        "storage_prefix": "w23c_vault",
        "item_noun": "Token",
        "default_label": "CI Deployer",
        "tags": ["read", "write", "admin"],
        "kpis": [("Active Keys", "18", "rotated"), ("Expiring", "2", "7d"), ("Audits", "100%", "signed")],
        "seed_items": [
            {"id": "key-401", "title": "Artifact upload signer", "tag": "write"},
            {"id": "key-402", "title": "Metrics scraper bearer", "tag": "read"},
            {"id": "key-403", "title": "Release promotion token", "tag": "admin"},
        ],
    },
    {
        "slug": "ship_gate",
        "brand": "ShipGate",
        "subtitle": "Release Readiness Tracker",
        "storage_prefix": "w23c_ship",
        "item_noun": "Gate Check",
        "default_label": "Release v2.4",
        "tags": ["security", "perf", "docs"],
        "kpis": [("Checks", "11/12", "ready"), ("Regressions", "0", "clean"), ("Signoffs", "4", "done")],
        "seed_items": [
            {"id": "chk-501", "title": "Verify SBOM license allowlist", "tag": "security"},
            {"id": "chk-502", "title": "P99 cold-start under 180ms", "tag": "perf"},
            {"id": "chk-503", "title": "Publish migration changelog", "tag": "docs"},
        ],
    },
    {
        "slug": "serve_mesh",
        "brand": "ServeMesh",
        "subtitle": "Inference Endpoint Registry",
        "storage_prefix": "w23c_mesh",
        "item_noun": "Endpoint",
        "default_label": "US-West Cluster",
        "tags": ["gpu", "cpu", "edge"],
        "kpis": [("Healthy", "16", "nodes"), ("P95", "41ms", "-3ms"), ("Cache", "91%", "warm")],
        "seed_items": [
            {"id": "ep-601", "title": "Vision encoder pool", "tag": "gpu"},
            {"id": "ep-602", "title": "Tokenizer preflight svc", "tag": "cpu"},
            {"id": "ep-603", "title": "Static asset edge proxy", "tag": "edge"},
        ],
    },
]

VIEWPORTS: list[tuple[int, int, str]] = [
    (800, 600, "desktop"),
    (640, 480, "tablet"),
    (375, 667, "mobile"),
]

ACCENTS: list[str] = ["#2563eb", "#059669", "#7c3aed", "#d97706"]


# ---------------------------------------------------------------------------
# 4-File Web App Generator
# ---------------------------------------------------------------------------

def _theme_palette(theme: str, accent_idx: int) -> dict[str, str]:
    accent = ACCENTS[accent_idx % len(ACCENTS)]
    if theme == "dark":
        return {
            "bg": "#0f172a",
            "surface": "#1e293b",
            "surface_alt": "#263348",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "border": "#334155",
            "accent": accent,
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
        "accent": accent,
        "danger_bg": "#fee2e2",
        "danger_fg": "#991b1b",
    }


def build_clean_app_files(
    *,
    fw: dict[str, Any],
    domain: dict[str, Any],
    theme: str,
    width: int,
    height: int,
    default_route: str,
    accent_idx: int,
) -> dict[str, str]:
    """Construct 4 clean, separate, production-style files (`index.html`, `styles.css`, `api.js`, `app.js`)."""
    pal = _theme_palette(theme, accent_idx)
    is_mobile = width <= 420
    fw_cls = fw["fw_classes"]
    prefix = domain["storage_prefix"]
    seed_json = json.dumps(domain["seed_items"])
    tags_options = "\n".join(f'              <option value="{t}">{t}</option>' for t in domain["tags"])
    kpis_html = "\n".join(
        f'          <article class="kpi-card {fw_cls.split()[0]}">\n'
        f'            <span class="kpi-label">{lbl}</span>\n'
        f'            <strong class="kpi-value">{val}</strong>\n'
        f'            <small class="kpi-note">{note}</small>\n'
        f'          </article>'
        for lbl, val, note in domain["kpis"]
    )
    overview_hidden = "" if default_route == "#/overview" else " hidden"
    items_hidden = "" if default_route == "#/items" else " hidden"
    nav_ov_cls = "nav-link active" if default_route == "#/overview" else "nav-link"
    nav_it_cls = "nav-link active" if default_route == "#/items" else "nav-link"

    index_html = f"""<!doctype html>
<html lang="en" data-theme="{theme}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{domain['brand']} - {domain['subtitle']}</title>
  <link rel="stylesheet" href="vendor.css" />
  <link rel="stylesheet" href="styles.css" />
</head>
<body>
  <div id="app-shell" class="app-shell">
    <header class="topbar">
      <div class="brand-block">
        <h1 class="brand-title">{domain['brand']}</h1>
        <p class="brand-sub">{domain['subtitle']}</p>
      </div>
      <nav class="nav-links" aria-label="Primary navigation">
        <a id="nav-overview" class="{nav_ov_cls}" href="#/overview">Overview</a>
        <a id="nav-items" class="{nav_it_cls}" href="#/items">{domain['item_noun']}s</a>
        <a id="nav-settings" class="nav-link" href="#/settings">Settings</a>
      </nav>
      <div class="topbar-actions">
        <button id="theme-toggle" type="button" class="btn-secondary {fw_cls}" aria-pressed="{str(theme == 'dark').lower()}">{ 'Light' if theme == 'dark' else 'Dark' } Mode</button>
      </div>
    </header>

    <div id="error-banner" class="error-banner" role="alert" hidden>
      <span id="error-text"></span>
      <button id="error-dismiss" type="button" class="btn-dismiss">Dismiss</button>
    </div>

    <main class="main-stack">
      <section id="view-overview" class="route-view panel"{overview_hidden}>
        <div class="panel-head">
          <h2>System Overview</h2>
          <span class="badge">Count: <strong id="overview-count">{len(domain['seed_items'])}</strong></span>
        </div>
        <div class="kpi-grid">
{kpis_html}
        </div>
        <p class="muted-copy">Workspace profile: <strong id="profile-badge">{domain['default_label']}</strong>. Switch to {domain['item_noun']}s or Settings via hash navigation.</p>
      </section>

      <section id="view-items" class="route-view panel"{items_hidden}>
        <div class="panel-head">
          <h2>{domain['item_noun']} Queue (<span id="item-count">{len(domain['seed_items'])}</span>)</h2>
          <div class="toolbar-row">
            <input id="item-search" class="text-input" type="search" placeholder="Filter {domain['item_noun'].lower()}s..." aria-label="Filter items" />
            <button id="refresh-btn" type="button" class="btn-secondary {fw_cls}">Refresh</button>
          </div>
        </div>
        <form id="item-form" class="item-form">
          <input id="item-title" class="text-input" type="text" placeholder="New {domain['item_noun'].lower()} title" required />
          <select id="item-tag" class="select-input" aria-label="Tag">
{tags_options}
          </select>
          <button id="item-submit" type="submit" class="btn-primary {fw_cls}">Add {domain['item_noun']}</button>
        </form>
        <ul id="item-list" class="item-list" aria-live="polite"></ul>
      </section>

      <section id="view-settings" class="route-view panel" hidden>
        <div class="panel-head">
          <h2>Workspace Settings</h2>
        </div>
        <form id="settings-form" class="settings-form">
          <label class="field-label" for="setting-label">Workspace Label</label>
          <input id="setting-label" class="text-input" type="text" value="{domain['default_label']}" />
          <label class="check-row" for="setting-compact">
            <input id="setting-compact" type="checkbox" />
            <span>Compact row density</span>
          </label>
          <div class="toolbar-row">
            <button id="settings-save" type="submit" class="btn-primary {fw_cls}">Save Settings</button>
            <span id="settings-status" class="muted-copy"></span>
          </div>
        </form>
      </section>
    </main>
  </div>
  <script src="api.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""

    oss_css = hr.extract_rich_oss_css(fw["css_text"], index_html, max_chars=1800)
    grid_cols = "1fr" if is_mobile else "repeat(3, minmax(0, 1fr))"
    pad = "10px" if is_mobile else "18px"

    custom_css = f"""
/* {fw['label']} layout & theme variables */
:root {{
  --app-bg: {pal['bg']};
  --app-surface: {pal['surface']};
  --app-surface-alt: {pal['surface_alt']};
  --app-text: {pal['text']};
  --app-muted: {pal['muted']};
  --app-border: {pal['border']};
  --app-accent: {pal['accent']};
  --app-danger-bg: {pal['danger_bg']};
  --app-danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --app-bg: #0f172a;
  --app-surface: #1e293b;
  --app-surface-alt: #263348;
  --app-text: #f1f5f9;
  --app-muted: #94a3b8;
  --app-border: #334155;
  --app-danger-bg: #7f1d1d;
  --app-danger-fg: #fecaca;
}}
html[data-theme="light"] {{
  --app-bg: #f8fafc;
  --app-surface: #ffffff;
  --app-surface-alt: #f1f5f9;
  --app-text: #0f172a;
  --app-muted: #475569;
  --app-border: #cbd5e1;
  --app-danger-bg: #fee2e2;
  --app-danger-fg: #991b1b;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  background: var(--app-bg);
  color: var(--app-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: {'13px' if is_mobile else '14px'};
  line-height: 1.4;
}}
body {{ padding: {pad}; }}
.app-shell {{ max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.topbar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px; padding: 10px 14px;
}}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--app-text); }}
.brand-sub {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.nav-links {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.nav-link {{
  display: inline-block; padding: 5px 10px; border-radius: 6px; text-decoration: none;
  color: var(--app-text); background: var(--app-surface-alt); border: 1px solid var(--app-border);
  font-size: 12px; font-weight: 600;
}}
.nav-link.active {{ background: var(--app-accent); color: #ffffff; border-color: var(--app-accent); }}
.panel {{
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
}}
.route-view[hidden], #error-banner[hidden] {{ display: none !important; }}
.panel-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.panel-head h2 {{ margin: 0; font-size: 15px; color: var(--app-text); }}
.kpi-grid {{ display: grid; grid-template-columns: {grid_cols}; gap: 10px; }}
.kpi-card {{
  background: var(--app-surface-alt); border: 1px solid var(--app-border); border-radius: 8px;
  padding: 10px; display: flex; flex-direction: column; gap: 2px;
}}
.kpi-label {{ font-size: 11px; color: var(--app-muted); text-transform: uppercase; }}
.kpi-value {{ font-size: 18px; font-weight: 700; color: var(--app-text); }}
.kpi-note {{ font-size: 11px; color: var(--app-accent); font-weight: 600; }}
.toolbar-row, .item-form {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
.settings-form {{ display: flex; flex-direction: column; gap: 10px; max-width: 420px; }}
.text-input, .select-input {{
  padding: 6px 10px; border-radius: 6px; border: 1px solid var(--app-border);
  background: var(--app-bg); color: var(--app-text); font-size: 13px; min-height: 32px;
}}
.text-input {{ flex: 1 1 160px; }}
.btn-primary, .btn-secondary, .btn-dismiss, .item-delete {{
  padding: 6px 11px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--app-border); background: var(--app-surface-alt); color: var(--app-text);
  min-height: 32px; line-height: 1.2;
}}
.btn-primary {{ background: var(--app-accent); color: #ffffff; border-color: var(--app-accent); }}
.item-list {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }}
.item-row {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 10px; border-radius: 8px; background: var(--app-surface-alt); border: 1px solid var(--app-border);
}}
.item-row.optimistic {{ opacity: 0.65; border-style: dashed; }}
.app-shell.compact-mode .item-row {{ padding: 4px 8px; }}
.item-main {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.item-tag {{
  font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px;
  background: var(--app-accent); color: #ffffff;
}}
.error-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; border-radius: 8px; background: var(--app-danger-bg); color: var(--app-danger-fg);
  border: 1px solid var(--app-danger-fg); font-size: 13px; font-weight: 600;
}}
.muted-copy {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.badge {{ font-size: 12px; color: var(--app-muted); }}
.check-row {{ display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--app-text); }}
@media (max-width: 520px) {{
  .kpi-grid {{ grid-template-columns: 1fr; }}
  .topbar {{ flex-direction: column; align-items: flex-start; }}
}}
"""
    styles_css = custom_css.strip() + "\n"
    vendor_css = oss_css.strip() + "\n"

    api_js = f"""(function () {{
  "use strict";
  const DB_KEY = "{prefix}_api_db";
  const SEED_ITEMS = {seed_json};

  function readDb() {{
    try {{
      const raw = window.localStorage.getItem(DB_KEY);
      if (raw) {{
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.items)) {{
          return parsed;
        }}
      }}
    }} catch (_err) {{}}
    const initial = {{
      items: SEED_ITEMS.map(function (it) {{ return Object.assign({{}}, it); }}),
      settings: {{ label: "{domain['default_label']}", compact: false }}
    }};
    writeDb(initial);
    return initial;
  }}

  function writeDb(db) {{
    window.localStorage.setItem(DB_KEY, JSON.stringify(db));
  }}

  function jsonResponse(payload, status) {{
    return new Response(JSON.stringify(payload), {{
      status: status || 200,
      headers: {{ "Content-Type": "application/json" }}
    }});
  }}

  const prevFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;
  window.fetch = async function (input, init) {{
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || "GET").toUpperCase();
    if (!url.startsWith("/api/")) {{
      return prevFetch ? prevFetch(input, init) : jsonResponse({{ error: "not_found" }}, 404);
    }}
    const db = readDb();
    if (url === "/api/items" && method === "GET") {{
      return jsonResponse({{ items: db.items }});
    }}
    if (url === "/api/items" && method === "POST") {{
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      const created = {{
        id: "srv-" + Date.now().toString(36) + "-" + Math.floor(Math.random() * 1000),
        title: String(body.title || "").trim(),
        tag: String(body.tag || "default")
      }};
      db.items.unshift(created);
      writeDb(db);
      return jsonResponse({{ item: created }}, 201);
    }}
    if (url.startsWith("/api/items/") && method === "DELETE") {{
      const targetId = decodeURIComponent(url.slice("/api/items/".length));
      db.items = db.items.filter(function (it) {{ return it.id !== targetId; }});
      writeDb(db);
      return jsonResponse({{ deleted: targetId }}, 200);
    }}
    if (url === "/api/settings" && method === "POST") {{
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      db.settings = {{
        label: String(body.label || ""),
        compact: Boolean(body.compact)
      }};
      writeDb(db);
      return jsonResponse({{ settings: db.settings }}, 200);
    }}
    return jsonResponse({{ error: "unsupported_route" }}, 404);
  }};

  async function requestJson(url, options) {{
    const res = await window.fetch(url, options);
    const data = await res.json().catch(function () {{ return {{}}; }});
    if (!res.ok) {{
      throw new Error(data.error || ("HTTP " + res.status));
    }}
    return data;
  }}

  window.AppApi = {{
    listItems: function () {{
      return requestJson("/api/items", {{ method: "GET" }});
    }},
    createItem: function (payload) {{
      return requestJson("/api/items", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
    }},
    deleteItem: function (id) {{
      return requestJson("/api/items/" + encodeURIComponent(id), {{ method: "DELETE" }});
    }},
    saveSettings: function (settings) {{
      return requestJson("/api/settings", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(settings)
      }});
    }}
  }};
}})();
"""

    app_js = f"""(function () {{
  "use strict";
  const STATE_KEY = "{prefix}_ui_state";
  const DEFAULT_ROUTE = "{default_route}";
  const ROUTES = ["#/overview", "#/items", "#/settings"];

  let state = {{
    theme: "{theme}",
    route: DEFAULT_ROUTE,
    search: "",
    label: "{domain['default_label']}",
    compact: false,
    items: []
  }};

  function loadPersistedState() {{
    try {{
      const raw = window.localStorage.getItem(STATE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved && typeof saved === "object") {{
        if (saved.theme === "dark" || saved.theme === "light") state.theme = saved.theme;
        if (typeof saved.search === "string") state.search = saved.search;
        if (typeof saved.label === "string") state.label = saved.label;
        if (typeof saved.compact === "boolean") state.compact = saved.compact;
        if (Array.isArray(saved.items)) state.items = saved.items;
        if (ROUTES.indexOf(saved.route) !== -1) state.route = saved.route;
      }}
    }} catch (_err) {{}}
  }}

  function savePersistedState() {{
    try {{
      window.localStorage.setItem(STATE_KEY, JSON.stringify(state));
    }} catch (_err) {{}}
  }}

  function showError(msg) {{
    const banner = document.getElementById("error-banner");
    const txt = document.getElementById("error-text");
    if (txt) txt.textContent = msg;
    if (banner) banner.hidden = false;
  }}

  function hideError() {{
    const banner = document.getElementById("error-banner");
    if (banner) banner.hidden = true;
  }}

  function applyThemeAndPrefs() {{
    document.documentElement.dataset.theme = state.theme;
    const toggle = document.getElementById("theme-toggle");
    if (toggle) {{
      toggle.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
      toggle.setAttribute("aria-pressed", String(state.theme === "dark"));
    }}
    const shell = document.getElementById("app-shell");
    if (shell) shell.classList.toggle("compact-mode", Boolean(state.compact));
    const lblInput = document.getElementById("setting-label");
    if (lblInput) lblInput.value = state.label;
    const cmpInput = document.getElementById("setting-compact");
    if (cmpInput) cmpInput.checked = Boolean(state.compact);
    const badge = document.getElementById("profile-badge");
    if (badge) badge.textContent = state.label;
    const searchEl = document.getElementById("item-search");
    if (searchEl && searchEl.value !== state.search) searchEl.value = state.search;
  }}

  function syncRoute() {{
    const h = window.location.hash;
    const activeRoute = ROUTES.indexOf(h) !== -1 ? h : state.route;
    if (window.location.hash !== activeRoute) {{
      window.location.hash = activeRoute;
    }}
    state.route = activeRoute;
    const map = {{
      "#/overview": ["view-overview", "nav-overview"],
      "#/items": ["view-items", "nav-items"],
      "#/settings": ["view-settings", "nav-settings"]
    }};
    Object.keys(map).forEach(function (rt) {{
      const pair = map[rt];
      const view = document.getElementById(pair[0]);
      const nav = document.getElementById(pair[1]);
      const isActive = rt === activeRoute;
      if (view) view.hidden = !isActive;
      if (nav) nav.classList.toggle("active", isActive);
    }});
    savePersistedState();
  }}

  function renderItems() {{
    const list = document.getElementById("item-list");
    const countEl = document.getElementById("item-count");
    const ovCountEl = document.getElementById("overview-count");
    if (countEl) countEl.textContent = String(state.items.length);
    if (ovCountEl) ovCountEl.textContent = String(state.items.length);
    if (!list) return;
    list.innerHTML = "";
    const q = state.search.trim().toLowerCase();
    const visible = state.items.filter(function (it) {{
      if (!q) return true;
      return it.title.toLowerCase().indexOf(q) !== -1 || it.tag.toLowerCase().indexOf(q) !== -1;
    }});
    visible.forEach(function (it) {{
      const li = document.createElement("li");
      li.className = "item-row" + (it.optimistic ? " optimistic" : "");
      li.setAttribute("data-item-id", it.id);
      const main = document.createElement("div");
      main.className = "item-main";
      const tag = document.createElement("span");
      tag.className = "item-tag";
      tag.textContent = it.tag;
      const title = document.createElement("span");
      title.className = "item-title";
      title.textContent = it.title;
      main.appendChild(tag);
      main.appendChild(title);
      const del = document.createElement("button");
      del.type = "button";
      del.className = "item-delete";
      del.textContent = "Delete";
      del.addEventListener("click", function () {{
        handleDelete(it.id);
      }});
      li.appendChild(main);
      li.appendChild(del);
      list.appendChild(li);
    }});
  }}

  async function refreshFromServer() {{
    try {{
      const data = await window.AppApi.listItems();
      state.items = Array.isArray(data.items) ? data.items : [];
      savePersistedState();
      renderItems();
    }} catch (err) {{
      showError("Load failed: " + (err && err.message ? err.message : "unknown"));
    }}
  }}

  async function handleCreate(title, tag) {{
    hideError();
    const tempId = "opt-" + Date.now().toString(36);
    const optimisticItem = {{ id: tempId, title: title, tag: tag, optimistic: true }};
    state.items.unshift(optimisticItem);
    renderItems();
    try {{
      const res = await window.AppApi.createItem({{ title: title, tag: tag }});
      const idx = state.items.findIndex(function (it) {{ return it.id === tempId; }});
      if (idx !== -1 && res && res.item) {{
        state.items[idx] = res.item;
      }}
      savePersistedState();
      renderItems();
    }} catch (err) {{
      state.items = state.items.filter(function (it) {{ return it.id !== tempId; }});
      savePersistedState();
      renderItems();
      showError("Create failed: " + (err && err.message ? err.message : "network error"));
    }}
  }}

  async function handleDelete(id) {{
    hideError();
    const prevItems = state.items.slice();
    state.items = state.items.filter(function (it) {{ return it.id !== id; }});
    renderItems();
    try {{
      await window.AppApi.deleteItem(id);
      savePersistedState();
    }} catch (err) {{
      state.items = prevItems;
      savePersistedState();
      renderItems();
      showError("Delete failed: " + (err && err.message ? err.message : "network error"));
    }}
  }}

  function bindEvents() {{
    window.addEventListener("hashchange", syncRoute);
    const toggle = document.getElementById("theme-toggle");
    if (toggle) {{
      toggle.addEventListener("click", function () {{
        state.theme = state.theme === "dark" ? "light" : "dark";
        applyThemeAndPrefs();
        savePersistedState();
      }});
    }}
    const dismiss = document.getElementById("error-dismiss");
    if (dismiss) dismiss.addEventListener("click", hideError);
    const refreshBtn = document.getElementById("refresh-btn");
    if (refreshBtn) refreshBtn.addEventListener("click", refreshFromServer);
    const searchEl = document.getElementById("item-search");
    if (searchEl) {{
      searchEl.addEventListener("input", function (e) {{
        state.search = e.target.value;
        savePersistedState();
        renderItems();
      }});
    }}
    const form = document.getElementById("item-form");
    if (form) {{
      form.addEventListener("submit", function (e) {{
        e.preventDefault();
        const titleEl = document.getElementById("item-title");
        const tagEl = document.getElementById("item-tag");
        const title = titleEl ? titleEl.value.trim() : "";
        const tag = tagEl ? tagEl.value : "default";
        if (!title) return;
        if (titleEl) titleEl.value = "";
        handleCreate(title, tag);
      }});
    }}
    const settingsForm = document.getElementById("settings-form");
    if (settingsForm) {{
      settingsForm.addEventListener("submit", async function (e) {{
        e.preventDefault();
        hideError();
        const lblEl = document.getElementById("setting-label");
        const cmpEl = document.getElementById("setting-compact");
        const statusEl = document.getElementById("settings-status");
        const nextLabel = lblEl ? lblEl.value.trim() : state.label;
        const nextCompact = cmpEl ? Boolean(cmpEl.checked) : false;
        try {{
          await window.AppApi.saveSettings({{ label: nextLabel, compact: nextCompact }});
          state.label = nextLabel;
          state.compact = nextCompact;
          applyThemeAndPrefs();
          savePersistedState();
          if (statusEl) statusEl.textContent = "Saved";
        }} catch (err) {{
          showError("Settings save failed: " + (err && err.message ? err.message : "error"));
        }}
      }});
    }}
  }}

  document.addEventListener("DOMContentLoaded", function () {{
    loadPersistedState();
    applyThemeAndPrefs();
    renderItems();
    syncRoute();
    bindEvents();
    refreshFromServer();
  }});
}})();
"""

    return {
        "index.html": index_html,
        "styles.css": styles_css,
        "api.js": api_js,
        "app.js": app_js,
        "_vendor_css": vendor_css,
    }


# ---------------------------------------------------------------------------
# Compound Cross-File Bug Injection (`multifile-web-bugfix`)
# ---------------------------------------------------------------------------

BUG_ARCHETYPES: list[str] = [
    "selector_and_fetch_error",
    "theme_selector_and_localstorage",
    "view_visibility_and_hash_router",
    "nav_layout_and_compound_state",
]


def inject_multifile_bug(
    files: dict[str, str],
    bug_kind: str,
    domain: dict[str, Any],
) -> tuple[dict[str, str], str]:
    """Create a realistic broken 4-file bundle with both visual CSS and runtime JS/state bugs."""
    broken = dict(files)
    css = broken["styles.css"]
    api = broken["api.js"]
    app = broken["app.js"]

    if bug_kind == "selector_and_fetch_error":
        css = css.replace(".kpi-grid {", ".kpi-strip-legacy {")
        css = css.replace(".item-row {", ".item-entry-old {")
        css = css.replace("#error-banner[hidden] { display: none !important; }", "/* hidden rule removed */")
        api = api.replace(
            'if (!res.ok) {\n      throw new Error(data.error || ("HTTP " + res.status));\n    }',
            "/* missing !res.ok check */",
        )
        app = app.replace(
            'state.items = state.items.filter(function (it) { return it.id !== tempId; });\n      savePersistedState();\n      renderItems();\n      showError("Create failed: " + (err && err.message ? err.message : "network error"));',
            "/* optimistic rollback & error banner missing */",
        )
        report = (
            "1) Cross-file CSS selector break: `styles.css` defines `.kpi-strip-legacy` and `.item-entry-old` "
            "instead of `.kpi-grid` / `.item-row` used by `index.html` and `app.js`, breaking grid/list layout.\n"
            "2) Broken `fetch` error handling: `api.js` ignores non-2xx HTTP responses and `app.js` fails to roll back "
            "optimistic items or reveal `#error-banner` when `POST /api/items` fails."
        )
    elif bug_kind == "theme_selector_and_localstorage":
        css = css.replace('html[data-theme="dark"]', 'html[data-color-mode="dark"]')
        css = css.replace('html[data-theme="light"]', 'html[data-color-mode="light"]')
        css = css.replace(".panel {", ".panel-card-old {")
        app = app.replace(
            "window.localStorage.setItem(STATE_KEY, JSON.stringify(state));",
            "window.localStorage.setItem(STATE_KEY, state);",
        )
        app = app.replace(
            "const raw = window.localStorage.getItem(STATE_KEY);",
            'const raw = window.localStorage.getItem("stale_legacy_key");',
        )
        report = (
            "1) Cross-file CSS selector break: `styles.css` targets `html[data-color-mode=...]` and `.panel-card-old` "
            "instead of `html[data-theme=...]` and `.panel` set by `index.html` and `app.js`.\n"
            "2) Stale `localStorage` serialization bug: `app.js` stores raw `state` without `JSON.stringify` "
            "(writing `\"[object Object]\"`) and reads from `\"stale_legacy_key\"`, losing theme, items, and settings across reload."
        )
    elif bug_kind == "view_visibility_and_hash_router":
        css = css.replace(
            ".route-view[hidden], #error-banner[hidden] { display: none !important; }",
            ".route-view { display: flex !important; }",
        )
        app = app.replace('window.addEventListener("hashchange", syncRoute);', 'document.addEventListener("hashchange", syncRoute);')
        app = app.replace("const h = window.location.hash;", "const h = window.location.pathname;")
        app = app.replace("if (view) view.hidden = !isActive;", "/* view visibility toggle broken */")
        report = (
            "1) Cross-file CSS selector break: `.route-view { display: flex !important; }` in `styles.css` overrides "
            "the `[hidden]` attribute on inactive route sections so all views render stacked.\n"
            "2) Broken hash router sync: `app.js` attaches `hashchange` to `document` instead of `window`, reads "
            "`window.location.pathname` instead of `window.location.hash`, and fails to toggle `view.hidden`."
        )
    else:  # nav_layout_and_compound_state
        css = css.replace(".nav-link.active {", ".nav-item.is-selected {")
        css = css.replace(".topbar {", ".topbar-broken {")
        api = api.replace(
            'deleteItem: function (id) {\n      return requestJson("/api/items/" + encodeURIComponent(id), { method: "DELETE" });\n    },',
            'deleteItem: function (id) {\n      return requestJson("/api/items/" + encodeURIComponent(id), { method: "GET" });\n    },',
        )
        app = app.replace("window.localStorage.setItem(STATE_KEY, JSON.stringify(state));", "/* persistence dropped */")
        report = (
            "1) Cross-file CSS selector break: `styles.css` uses `.topbar-broken` and `.nav-item.is-selected` "
            "instead of `.topbar` and `.nav-link.active`, breaking header layout and active route highlighting.\n"
            "2) Broken `fetch` & `localStorage` state: `api.js` `deleteItem()` sends `GET` instead of `DELETE`, and "
            "`app.js` drops `localStorage.setItem(...)` persistence across page reload."
        )

    broken["styles.css"] = css
    broken["api.js"] = api
    broken["app.js"] = app
    return broken, report


# ---------------------------------------------------------------------------
# Ephemeral HTTP Server + Multi-Pass Headless Chromium Verifier
# ---------------------------------------------------------------------------

class _QuietDirHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, directory: str, **kwargs: Any) -> None:
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _start_ephemeral_server(root_dir: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    def _handler(*args: Any, **kwargs: Any) -> _QuietDirHandler:
        return _QuietDirHandler(*args, directory=str(root_dir), **kwargs)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port


def render_multifile_dir_to_png(
    app_dir: Path,
    out_path: Path,
    *,
    width: int,
    height: int,
    virtual_time_ms: int = 1200,
    timeout_s: int = 25,
) -> Path:
    """Serve `app_dir` over ephemeral HTTP and capture exact `(width, height)` PNG without Chrome clipping."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    srv, port = _start_ephemeral_server(app_dir)
    try:
        with tempfile.TemporaryDirectory(prefix="w23c_render_") as td:
            td_path = Path(td)
            profile_dir = td_path / "profile"
            raw_png = td_path / "shot.png"
            chrome_h_pad = 128
            cmd = [
                lib.CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                "--metrics-recording-only",
                "--no-first-run",
                "--force-device-scale-factor=1",
                "--font-render-hinting=none",
                f"--window-size={width},{height + chrome_h_pad}",
                "--hide-scrollbars",
                f"--virtual-time-budget={virtual_time_ms}",
                f"--user-data-dir={profile_dir}",
                f"--screenshot={raw_png}",
                f"http://127.0.0.1:{port}/index.html",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if res.returncode != 0 or not raw_png.is_file():
                raise RuntimeError(f"Chrome render failed (rc={res.returncode}): {res.stderr[-300:]}")
            with Image.open(raw_png) as im:
                rgb = im.convert("RGB")
                if rgb.size[0] >= width and rgb.size[1] >= height:
                    rgb = rgb.crop((0, 0, width, height))
                elif rgb.size != (width, height):
                    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
                rgb.save(out_path, format="PNG", optimize=True)
    finally:
        srv.shutdown()
        srv.server_close()
    return out_path


def _run_chrome_dump_url(
    url: str,
    profile_dir: Path,
    *,
    width: int,
    height: int,
    virtual_time_ms: int = 2000,
    timeout_s: int = 25,
) -> dict[str, Any]:
    cmd = [
        lib.CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--no-first-run",
        f"--window-size={width},{height + 128}",
        f"--virtual-time-budget={virtual_time_ms}",
        f"--user-data-dir={profile_dir}",
        "--dump-dom",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0:
        return {"ok": False, "error": f"chrome rc={res.returncode}: {res.stderr[-250:]}"}
    matches = re.findall(r'<pre id="__w23c_result__">(.*?)</pre>', res.stdout, flags=re.S)
    if not matches:
        return {"ok": False, "error": "missing __w23c_result__ in dumped DOM"}
    raw_json = (
        matches[-1]
        .replace("&quot;", '"')
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
    )
    try:
        return json.loads(raw_json)
    except Exception as exc:
        return {"ok": False, "error": f"bad json from DOM: {exc}"}


def _inject_test_harness(index_html: str, test_js: str) -> str:
    early_hook = """
<script>
(function() {
  window.__w23cConsoleErrors = [];
  function pushErr(msg) {
    try {
      var s = String(msg || "").trim();
      if (s && window.__w23cConsoleErrors.length < 25) {
        window.__w23cConsoleErrors.push(s.slice(0, 400));
      }
    } catch (_e) {}
  }
  var origErr = console.error ? console.error.bind(console) : null;
  console.error = function() {
    var parts = [];
    for (var i = 0; i < arguments.length; i++) {
      parts.push(typeof arguments[i] === "string" ? arguments[i] : String(arguments[i]));
    }
    pushErr("console.error: " + parts.join(" "));
    if (origErr) return origErr.apply(console, arguments);
  };
  window.addEventListener("error", function(ev) {
    var loc = ev && ev.filename ? (" @" + ev.filename.split("/").pop() + ":" + ev.lineno + ":" + ev.colno) : "";
    pushErr("UncaughtError: " + (ev && ev.message ? ev.message : String(ev)) + loc);
  });
  window.addEventListener("unhandledrejection", function(ev) {
    var reason = ev && ev.reason ? (ev.reason.message || String(ev.reason)) : "unknown";
    pushErr("UnhandledRejection: " + reason);
  });
})();
</script>
"""
    harness = f"""
<script>
(function() {{
  async function __w23cRun() {{
    var out = {{ ok: false, error: null, data: null, console_errors: [] }};
    try {{
      out.data = await (async function() {{
        {test_js}
      }})();
      out.ok = true;
    }} catch (err) {{
      out.error = String(err && err.stack ? err.stack : err);
    }}
    out.console_errors = Array.isArray(window.__w23cConsoleErrors) ? window.__w23cConsoleErrors.slice() : [];
    var el = document.createElement('pre');
    el.id = '__w23c_result__';
    el.textContent = JSON.stringify(out);
    document.body.appendChild(el);
  }}
  if (document.readyState === 'loading') {{
    document.addEventListener('DOMContentLoaded', function() {{ setTimeout(__w23cRun, 40); }});
  }} else {{
    setTimeout(__w23cRun, 40);
  }}
}})();
</script>
"""
    out_html = index_html
    head_m = re.search(r"<head\b[^>]*>", out_html, flags=re.I)
    if head_m:
        out_html = out_html[: head_m.end()] + early_hook + out_html[head_m.end() :]
    else:
        out_html = early_hook + out_html
    if "</body>" in out_html.lower():
        idx = out_html.lower().rfind("</body>")
        return out_html[:idx] + harness + out_html[idx:]
    return out_html + harness


def _build_pass1_and_pass2_scripts(initial_theme: str, expected_first_title: str) -> tuple[str, str]:
    flipped_theme = "light" if initial_theme == "dark" else "dark"
    pass1_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(90);

// 1. CSS loaded + initial seed rows + error banner hidden
const bodyBg = getComputedStyle(document.body).backgroundColor;
const errBanner = document.getElementById('error-banner');
const initialRows = document.querySelectorAll('#item-list .item-row');
checks.css_loaded = Boolean(bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)');
checks.initial_error_hidden = Boolean(errBanner && errBanner.hidden && getComputedStyle(errBanner).display === 'none');
checks.initial_items_rendered = initialRows.length >= 2;

// 2. Hash router (#/settings <-> #/items)
window.location.hash = '#/settings';
await wait(60);
const vSet = document.getElementById('view-settings');
const vItems = document.getElementById('view-items');
const vOv = document.getElementById('view-overview');
const navSet = document.getElementById('nav-settings');
checks.route_settings_active = Boolean(
  vSet && !vSet.hidden && getComputedStyle(vSet).display !== 'none' &&
  vItems && vItems.hidden && getComputedStyle(vItems).display === 'none' &&
  vOv && vOv.hidden && getComputedStyle(vOv).display === 'none' &&
  navSet && navSet.classList.contains('active')
);
window.location.hash = '#/items';
await wait(60);
checks.route_items_active = Boolean(
  vItems && !vItems.hidden && getComputedStyle(vItems).display !== 'none' &&
  vSet && vSet.hidden && getComputedStyle(vSet).display === 'none'
);

// 3. Spy on window.fetch for GET, POST (optimistic UI), 503 failure rollback + banner, DELETE
const prevFetch = window.fetch.bind(window);
const fetchCalls = [];
let failNext = false;
window.fetch = async function(url, init) {{
  const method = ((init && init.method) || 'GET').toUpperCase();
  fetchCalls.push({{ url: String(url), method }});
  if (failNext) {{
    failNext = false;
    return new Response(JSON.stringify({{ error: 'Injected 503 error' }}), {{
      status: 503,
      headers: {{ 'Content-Type': 'application/json' }}
    }});
  }}
  return prevFetch(url, init);
}};

document.getElementById('refresh-btn').click();
await wait(60);
checks.fetch_get_called = fetchCalls.some((c) => c.method === 'GET' && c.url.indexOf('/api/items') !== -1);

const titleInput = document.getElementById('item-title');
const itemForm = document.getElementById('item-form');
titleInput.value = 'Probe Item 901';
itemForm.dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
const optimisticImmediate = document.getElementById('item-list').textContent.indexOf('Probe Item 901') !== -1;
await wait(70);
const postCalled = fetchCalls.some((c) => c.method === 'POST' && c.url.indexOf('/api/items') !== -1);
const probePersistedInDom = document.getElementById('item-list').textContent.indexOf('Probe Item 901') !== -1;
checks.fetch_post_optimistic = Boolean(optimisticImmediate && postCalled && probePersistedInDom);

// 4. Simulated HTTP 503 error -> optimistic rollback + visible #error-banner
failNext = true;
titleInput.value = 'Failing Item 999';
itemForm.dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(70);
const rolledBack = document.getElementById('item-list').textContent.indexOf('Failing Item 999') === -1;
const bannerShown = Boolean(errBanner && !errBanner.hidden && getComputedStyle(errBanner).display !== 'none' && document.getElementById('error-text').textContent.trim().length > 0);
document.getElementById('error-dismiss').click();
const bannerDismissed = Boolean(errBanner && errBanner.hidden);
checks.fetch_error_rollback_banner = Boolean(rolledBack && bannerShown && bannerDismissed);

// 5. DELETE an existing seeded item
const rowsBeforeDel = document.querySelectorAll('#item-list .item-row').length;
const targetDelBtn = Array.from(document.querySelectorAll('#item-list .item-row'))
  .find((li) => li.textContent.indexOf({json.dumps(expected_first_title)}) !== -1)
  ?.querySelector('.item-delete');
if (targetDelBtn) targetDelBtn.click();
await wait(70);
const rowsAfterDel = document.querySelectorAll('#item-list .item-row').length;
const delCalled = fetchCalls.some((c) => c.method === 'DELETE' && c.url.indexOf('/api/items/') !== -1);
checks.fetch_delete_ok = Boolean(targetDelBtn && delCalled && rowsAfterDel === rowsBeforeDel - 1);

// 6. Theme toggle + settings persistence into localStorage
document.getElementById('theme-toggle').click();
await wait(30);
checks.theme_toggled = document.documentElement.dataset.theme === {json.dumps(flipped_theme)};

window.location.hash = '#/settings';
await wait(50);
document.getElementById('setting-label').value = 'Custom Ops Team';
document.getElementById('setting-compact').checked = true;
document.getElementById('settings-form').dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(60);

let lsValidJson = false;
for (let i = 0; i < window.localStorage.length; i++) {{
  const val = window.localStorage.getItem(window.localStorage.key(i));
  if (val && val.indexOf('Probe Item 901') !== -1 && val.indexOf('[object Object]') === -1) {{
    lsValidJson = true;
  }}
}}
checks.localstorage_serialized = lsValidJson;
return {{ checks, fetchCalls }};
"""

    pass2_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(110);

const listText = (document.getElementById('item-list') || {{ textContent: '' }}).textContent;
const themeAfterReload = document.documentElement.dataset.theme;
const labelAfterReload = (document.getElementById('setting-label') || {{ value: '' }}).value;
const shell = document.getElementById('app-shell');

checks.reload_item_persisted = listText.indexOf('Probe Item 901') !== -1;
checks.reload_deleted_absent = listText.indexOf({json.dumps(expected_first_title)}) === -1;
checks.reload_theme_persisted = themeAfterReload === {json.dumps(flipped_theme)};
checks.reload_settings_persisted = labelAfterReload === 'Custom Ops Team' && Boolean(shell && shell.classList.contains('compact-mode'));
return {{ checks, themeAfterReload, labelAfterReload }};
"""
    return pass1_js, pass2_js


def _validate_multifile_structure(
    files: Any,
    required: tuple[str, ...] = ("index.html", "styles.css", "api.js", "app.js"),
) -> tuple[bool, str]:
    if not isinstance(files, dict):
        return False, "missing_files_dict"
    for name in required:
        val = files.get(name)
        if not isinstance(val, str) or len(val.strip()) < 25:
            return False, f"missing_or_empty:{name}"
    html = files["index.html"]
    if "styles.css" in required and not re.search(r'<link\b[^>]*href=["\'](?:\./)?styles\.css["\']', html, flags=re.I):
        return False, "index_missing_styles_link"
    for js_name in required:
        if js_name.endswith(".js"):
            escaped = re.escape(js_name)
            if not re.search(rf'<script\b[^>]*src=["\'](?:\./)?{escaped}["\']', html, flags=re.I):
                return False, f"index_missing_{js_name.replace('.', '_')}_script"
    # Reject single-file inline dumps
    for tag in ("style", "script"):
        for blk in re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", html, flags=re.S | re.I):
            if len(blk.strip()) > 250:
                return False, f"disallowed_large_inline_{tag}"
    # Validate JS syntax via real Acorn parser
    for js_name, content in files.items():
        if js_name.endswith(".js") and isinstance(content, str):
            info = lib.check_js_acorn_and_readability(content, min_lines=4)
            if not info.get("valid"):
                return False, f"invalid_js:{js_name}"
    return True, "ok"


def verify_multifile_web_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically grade a multi-file web app JSON prediction in real headless Chrome."""
    if pred_text is None:
        pred_text = v23b.extract_assistant_text(row["messages"][-1]["content"])

    try:
        parsed = lib.extract_json_payload(pred_text)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}

    v = row["verifier"]
    allowed_files = tuple(v.get("allowed_files") or ("index.html", "styles.css", "api.js", "app.js"))
    required_files = tuple(v.get("required_files") or allowed_files)
    files = parsed.get("files") if isinstance(parsed, dict) else None
    if isinstance(files, dict) and isinstance(v.get("base_files"), dict):
        merged = dict(v["base_files"])
        for k, val in files.items():
            if k in allowed_files and isinstance(val, str):
                merged[k] = val
        files = merged
    struct_ok, struct_reason = _validate_multifile_structure(files, required=required_files)
    if not struct_ok:
        return {"passed": False, "score": 0.0, "reason": struct_reason}

    w, h = int(v["width"]), int(v["height"])
    target_png = lib.resolve_repo_path(v["target_png"])
    vendor_css = str(v.get("vendor_css") or "")

    with tempfile.TemporaryDirectory(prefix="w23c_ver_") as td:
        td_path = Path(td)
        app_dir = td_path / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        if vendor_css:
            (app_dir / "vendor.css").write_text(vendor_css, encoding="utf-8")
        for fname, content in files.items():
            if fname in allowed_files and isinstance(content, str):
                (app_dir / fname).write_text(content, encoding="utf-8")

        pred_png = td_path / "pred.png"
        render_multifile_dir_to_png(app_dir, pred_png, width=w, height=h)
        ssim = lib.compute_ssim(pred_png, target_png)

        # Render full HTML + active visible text check
        vis_text = lib.extract_visible_text(files["index.html"])
        text_f1 = lib.token_f1(vis_text, v["expected_visible_text"])

        # Two-pass headless Chromium DOM + fetch + hash-router + localStorage reload verification
        if v.get("pass1_js") and v.get("pass2_js"):
            pass1_js = str(v["pass1_js"])
            pass2_js = str(v["pass2_js"])
        else:
            pass1_js, pass2_js = _build_pass1_and_pass2_scripts(v["initial_theme"], v["expected_first_title"])
        dom_dir = td_path / "dom_app"
        dom_dir.mkdir(parents=True, exist_ok=True)
        if vendor_css:
            (dom_dir / "vendor.css").write_text(vendor_css, encoding="utf-8")
        for fname, content in files.items():
            if fname != "index.html" and fname in allowed_files and isinstance(content, str):
                (dom_dir / fname).write_text(content, encoding="utf-8")

        profile_dir = td_path / "chrome_profile"
        srv, port = _start_ephemeral_server(dom_dir)
        console_errors: list[str] = []
        try:
            # Pass 1: interactive mutations + fetch + hash routing + localStorage write
            (dom_dir / "index.html").write_text(
                _inject_test_harness(files["index.html"], pass1_js), encoding="utf-8"
            )
            res1 = _run_chrome_dump_url(
                f"http://127.0.0.1:{port}/index.html?pass=1", profile_dir, width=w, height=h, virtual_time_ms=3500
            )
            for err_s in (res1.get("console_errors") or []):
                if err_s not in console_errors:
                    console_errors.append(str(err_s))
            if not res1.get("ok"):
                return {
                    "passed": False,
                    "score": 0.0,
                    "ssim": round(ssim, 6),
                    "text_f1": round(text_f1, 6),
                    "dom_error": f"pass1:{res1.get('error')}",
                    "console_errors": console_errors,
                }

            # Pass 2: true browser reload against same ephemeral origin + profile_dir (cache-busted query)
            (dom_dir / "index.html").write_text(
                _inject_test_harness(files["index.html"], pass2_js), encoding="utf-8"
            )
            res2 = _run_chrome_dump_url(
                f"http://127.0.0.1:{port}/index.html?pass=2", profile_dir, width=w, height=h, virtual_time_ms=2800
            )
            for err_s in (res2.get("console_errors") or []):
                if err_s not in console_errors:
                    console_errors.append(str(err_s))
            if not res2.get("ok"):
                return {
                    "passed": False,
                    "score": 0.0,
                    "ssim": round(ssim, 6),
                    "text_f1": round(text_f1, 6),
                    "dom_error": f"pass2:{res2.get('error')}",
                    "console_errors": console_errors,
                }
        finally:
            srv.shutdown()
            srv.server_close()

    checks = {}
    checks.update((res1.get("data") or {}).get("checks") or {})
    checks.update((res2.get("data") or {}).get("checks") or {})
    if not checks:
        return {
            "passed": False,
            "score": 0.0,
            "ssim": round(ssim, 6),
            "dom_error": "no_checks",
            "console_errors": console_errors,
        }

    failed_checks = [k for k, val in checks.items() if not bool(val)]
    n_pass = len(checks) - len(failed_checks)
    dom_rate = n_pass / len(checks)
    min_ssim = float(v.get("min_ssim", 0.85))
    min_text_f1 = float(v.get("min_text_f1", 0.92))
    forbid_console = bool(v.get("forbid_console_errors", False))
    console_ok = (len(console_errors) == 0) if forbid_console else True
    passed = (ssim >= min_ssim) and (text_f1 >= min_text_f1) and (n_pass == len(checks)) and console_ok
    score = 0.35 * max(ssim, 0.0) + 0.15 * text_f1 + 0.50 * dom_rate
    if forbid_console and console_errors:
        score = max(0.0, score - 0.15)
    return {
        "passed": passed,
        "score": round(score, 6),
        "ssim": round(ssim, 6),
        "text_f1": round(text_f1, 6),
        "dom_passed": n_pass,
        "dom_total": len(checks),
        "checks": checks,
        "failed_checks": failed_checks,
        "console_errors": console_errors,
    }


# ---------------------------------------------------------------------------
# Row Construction & Thinking Builders
# ---------------------------------------------------------------------------

def _asset_dir(split: str) -> Path:
    if split == "train":
        p = TRAIN_DIR / "assets"
    else:
        p = lib.EVAL_OUT_DIR / "assets_23c"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _build_thinking_build(
    *,
    fw: dict[str, Any],
    domain: dict[str, Any],
    width: int,
    height: int,
    theme: str,
    default_route: str,
) -> str:
    return (
        f"Inspecting the {width}x{height} {theme}-mode `{domain['brand']}` UI styled with {fw['label']}: "
        f"initial active route is `{default_route}` with nav links `#nav-overview`, `#nav-items`, `#nav-settings`. "
        "Separating concerns across 4 files: `index.html` links `styles.css`, `api.js`, and `app.js` cleanly; "
        f"`styles.css` combines {fw['label']} rules with `[data-theme]` variables, `[hidden]` suppression, and responsive media rules; "
        f"`api.js` wraps `window.fetch` for `/api/items` (GET/POST/DELETE) and `/api/settings` backed by `{domain['storage_prefix']}_api_db`; "
        f"`app.js` synchronizes `window.location.hash` on `hashchange`, persists state in `localStorage` (`{domain['storage_prefix']}_ui_state`), "
        "applies optimistic row creation/deletion with rollback + `#error-banner` display on HTTP error, and toggles dark/light mode."
    )


def _build_thinking_bugfix(
    *,
    fw: dict[str, Any],
    domain: dict[str, Any],
    width: int,
    height: int,
    theme: str,
    bug_kind: str,
    bug_report: str,
) -> str:
    first_line = bug_report.splitlines()[0]
    return (
        f"Diagnosing multi-file regression in {width}x{height} {theme}-mode `{domain['brand']}` ({fw['label']}, category `{bug_kind}`): "
        f"{first_line} Comparing against the healthy target screenshot, restore exact selector alignment in `styles.css` "
        "(`.topbar`, `.nav-link.active`, `.kpi-grid`, `.panel`, `.item-row`, `html[data-theme]`, `.route-view[hidden]`), "
        "repair `window.fetch` error handling and HTTP methods in `api.js`, and fix `JSON.stringify`/`localStorage` persistence, "
        "`window` `hashchange` routing, and optimistic rollback + `#error-banner` updates in `app.js`."
    )


def _make_job_specs(frameworks: list[dict[str, Any]], count: int, track: str, split: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for idx in range(count):
        fw = frameworks[idx % len(frameworks)]
        domain = DOMAINS[(idx + (1 if track == "multifile-web-bugfix" else 0)) % len(DOMAINS)]
        width, height, vp_label = VIEWPORTS[idx % len(VIEWPORTS)]
        theme = "dark" if (idx // len(VIEWPORTS)) % 2 == 1 else "light"
        default_route = "#/items" if (idx % 2 == 0) else "#/overview"
        bug_kind = BUG_ARCHETYPES[idx % len(BUG_ARCHETYPES)]
        jobs.append({
            "idx": idx,
            "split": split,
            "track": track,
            "fw": fw,
            "domain": domain,
            "width": width,
            "height": height,
            "vp_label": vp_label,
            "theme": theme,
            "default_route": default_route,
            "accent_idx": idx,
            "bug_kind": bug_kind,
        })
    return jobs


def _build_single_row(job: dict[str, Any]) -> dict[str, Any]:
    split = job["split"]
    track = job["track"]
    idx = job["idx"]
    fw = job["fw"]
    domain = job["domain"]
    w, h = job["width"], job["height"]
    theme = job["theme"]
    default_route = job["default_route"]

    gold_files = build_clean_app_files(
        fw=fw,
        domain=domain,
        theme=theme,
        width=w,
        height=h,
        default_route=default_route,
        accent_idx=job["accent_idx"],
    )

    vendor_css = gold_files.pop("_vendor_css", "")
    row_prefix = "w23c_mfbuild" if track == "multifile-web-build" else "w23c_mffix"
    row_id = f"{row_prefix}_{split}_{idx:03d}"
    png_path = _asset_dir(split) / f"{row_id}.png"

    with tempfile.TemporaryDirectory(prefix="w23c_gold_") as td:
        app_dir = Path(td)
        if vendor_css:
            (app_dir / "vendor.css").write_text(vendor_css, encoding="utf-8")
        for fname, content in gold_files.items():
            (app_dir / fname).write_text(content, encoding="utf-8")
        render_multifile_dir_to_png(app_dir, png_path, width=w, height=h)

    rel_png = lib.repo_rel(png_path)
    expected_vis_text = lib.extract_visible_text(gold_files["index.html"])
    gold_bundle_text = json.dumps({"files": gold_files}, ensure_ascii=False)
    base_files_for_verifier: dict[str, str] | None = None

    if track == "multifile-web-build":
        spec_text = (
            f"- Brand & subtitle: `{domain['brand']}` — `{domain['subtitle']}`\n"
            f"- Separate files: `index.html` (`<link rel=\"stylesheet\" href=\"vendor.css\">` already served statically, `<link rel=\"stylesheet\" href=\"styles.css\">`, `<script src=\"api.js\"></script>`, `<script src=\"app.js\"></script>`)\n"
            f"- CSS framework base: {fw['label']} (`{fw['repo']}`), responsive layout at {w}x{h}, initial `data-theme=\"{theme}\"`, `#theme-toggle` flips `dark`/`light`\n"
            f"- Hash routes (`window` `hashchange`): `#/overview` (`#view-overview`, `#nav-overview`), `#/items` (`#view-items`, `#nav-items`), `#/settings` (`#view-settings`, `#nav-settings`); default route `{default_route}`\n"
            f"- Mocked `window.fetch` in `api.js`: `GET /api/items`, `POST /api/items`, `DELETE /api/items/:id`, `POST /api/settings` backed by `localStorage` (`{domain['storage_prefix']}_api_db`)\n"
            f"- Optimistic UI & error recovery in `app.js`: `#item-form` (`#item-title`, `#item-tag`, `#item-submit`) adds optimistic `.item-row` immediately, rolls back and shows `#error-banner` (`#error-text`, `#error-dismiss`) on HTTP error; `.item-delete` removes row via `DELETE`; `#refresh-btn` triggers `GET`; `#item-search` filters\n"
            f"- Reload persistence: `window.localStorage` (`{domain['storage_prefix']}_ui_state`) preserves created/deleted items, theme, and `#settings-form` (`#setting-label`, `#setting-compact` -> `.compact-mode`)"
        )
        prompt_idx = idx % len(MULTIFILE_BUILD_PROMPTS)
        user_text = v23b.pick_prompt(
            MULTIFILE_BUILD_PROMPTS,
            prompt_idx,
            width=w,
            height=h,
            theme=theme,
            fw_label=fw["label"],
            spec=spec_text,
        )
        system_prompt = SYSTEM_MULTIFILE_BUILD
        thinking = _build_thinking_build(
            fw=fw, domain=domain, width=w, height=h, theme=theme, default_route=default_route
        )
        min_ssim = 0.85
        extra_meta = {
            "width": w,
            "height": h,
            "viewport": job["vp_label"],
            "theme": theme,
            "default_route": default_route,
            "domain": domain["slug"],
            "framework": fw["label"],
        }
    else:
        broken_files, bug_report = inject_multifile_bug(gold_files, job["bug_kind"], domain)
        base_files_for_verifier = broken_files
        patch_files = {k: gold_files[k] for k in gold_files if gold_files[k] != broken_files.get(k)}
        gold_bundle_text = json.dumps({"files": patch_files or gold_files}, ensure_ascii=False)
        broken_json = json.dumps({"files": broken_files}, ensure_ascii=False)
        prompt_idx = idx % len(MULTIFILE_BUGFIX_PROMPTS)
        user_text = v23b.pick_prompt(
            MULTIFILE_BUGFIX_PROMPTS,
            prompt_idx,
            width=w,
            height=h,
            theme=theme,
            fw_label=fw["label"],
            bug_report=bug_report,
            broken_json=broken_json,
        )
        system_prompt = SYSTEM_MULTIFILE_BUGFIX
        thinking = _build_thinking_bugfix(
            fw=fw,
            domain=domain,
            width=w,
            height=h,
            theme=theme,
            bug_kind=job["bug_kind"],
            bug_report=bug_report,
        )
        min_ssim = 0.94
        extra_meta = {
            "width": w,
            "height": h,
            "viewport": job["vp_label"],
            "theme": theme,
            "default_route": default_route,
            "domain": domain["slug"],
            "framework": fw["label"],
            "bug_kind": job["bug_kind"],
            "broken_files": broken_files,
        }

    verifier: dict[str, Any] = {
        "kind": "multifile_web_stateful",
        "target_png": rel_png,
        "width": w,
        "height": h,
        "initial_theme": theme,
        "expected_first_title": domain["seed_items"][0]["title"],
        "expected_visible_text": expected_vis_text,
        "vendor_css": vendor_css,
        "min_ssim": min_ssim,
        "min_text_f1": 0.92,
    }
    if base_files_for_verifier is not None:
        verifier["base_files"] = base_files_for_verifier

    return v23b.make_multimodal_row_with_thinking(
        row_id=row_id,
        split=split,
        family="multifile-web",
        track=track,
        task_type=track.replace("-", "_"),
        oss_repo=fw["repo"],
        oss_license=fw["license"],
        oss_file=fw["oss_file"],
        oss_commit=fw["commit"],
        image_paths=[rel_png],
        system_prompt=system_prompt,
        user_text=user_text,
        thinking_text=thinking,
        assistant_text=gold_bundle_text,
        verifier=verifier,
        prompt_template_idx=prompt_idx,
        extra_meta=extra_meta,
    )


# ---------------------------------------------------------------------------
# Negative Checks, Audit, and TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------

def run_negative_checks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify negative outputs (single-file inline dump, broken JS, broken localStorage, unfixed bugfix) fail."""
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_track.setdefault(r["track"], []).append(r)

    checks: list[dict[str, Any]] = []
    all_rejected = True

    for track, tr_rows in sorted(by_track.items()):
        for idx, row in enumerate(tr_rows[:3]):
            gold_obj = json.loads(v23b.extract_assistant_text(row["messages"][-1]["content"]))
            files = dict(gold_obj["files"])

            if track == "multifile-web-build":
                if idx == 0:
                    mode = "single_file_inline_dump"
                    corrupted_files = {
                        "index.html": files["index.html"].replace(
                            '<link rel="stylesheet" href="styles.css" />',
                            f"<style>{files['styles.css']}</style>",
                        ),
                        "styles.css": "/* moved inline into index.html */",
                        "api.js": files["api.js"],
                        "app.js": files["app.js"],
                    }
                elif idx == 1:
                    mode = "broken_js_syntax"
                    corrupted_files = dict(files)
                    corrupted_files["app.js"] = "function broken( { return ;;;"
                else:
                    mode = "broken_localstorage"
                    corrupted_files = dict(files)
                    corrupted_files["app.js"] = files["app.js"].replace(
                        "window.localStorage.setItem(STATE_KEY, JSON.stringify(state));",
                        "/* persistence disabled */",
                    )
                pred_text = json.dumps({"files": corrupted_files})
            else:
                mode = "unfixed_broken_bundle"
                broken_files = row["meta"]["broken_files"]
                pred_text = json.dumps({"files": broken_files})

            res = verify_multifile_web_prediction(row, pred_text=pred_text)
            rejected = not bool(res.get("passed"))
            if not rejected:
                all_rejected = False
            checks.append({
                "id": row["id"],
                "track": track,
                "negative_mode": mode,
                "rejected": rejected,
                "score": res.get("score"),
                "reason": res.get("reason") or res.get("dom_error") or "failed_checks",
            })

    return {
        "all_negative_checks_rejected": all_rejected,
        "checked_count": len(checks),
        "checks": checks,
    }


def _strip_internal_meta(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip large `broken_files` helper from persisted row meta (already present in prompt)."""
    cleaned: list[dict[str, Any]] = []
    for r in rows:
        r_copy = dict(r)
        meta = dict(r.get("meta") or {})
        meta.pop("broken_files", None)
        r_copy["meta"] = meta
        cleaned.append(r_copy)
    return cleaned


def _audit_split(split: str, rows: list[dict[str, Any]], other_repos: set[str]) -> dict[str, Any]:
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    missing_imgs: list[str] = []
    bad_imgs: list[str] = []
    failed_sc: list[str] = []
    missing_thinking: list[str] = []
    track_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    viewports: Counter[str] = Counter()
    themes: Counter[str] = Counter()
    prompt_templates: dict[str, set[int]] = {}
    checked_imgs: dict[str, int] = {}

    for r in rows:
        rid = r["id"]
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)

        tr = r["track"]
        track_counts[tr] += 1
        repo_counts[r["oss_repo"]] += 1
        license_counts[r["oss_license"]] += 1

        meta = r.get("meta") or {}
        if "width" in meta and "height" in meta:
            viewports[f"{meta['width']}x{meta['height']}"] += 1
        if "theme" in meta:
            themes[str(meta["theme"])] += 1
        if "prompt_template_idx" in meta:
            prompt_templates.setdefault(tr, set()).add(int(meta["prompt_template_idx"]))

        thinking = v23b.extract_thinking_text(r["messages"][-1]["content"])
        if len(thinking.strip()) < 30:
            missing_thinking.append(rid)

        sc = r["verifier"]
        if sc.get("self_check_passed"):
            track_pass[tr] += 1
        else:
            failed_sc.append(rid)

        for rel_p in r.get("image_paths", []):
            abs_p = lib.resolve_repo_path(rel_p)
            if not abs_p.is_file():
                missing_imgs.append(rel_p)
            elif rel_p not in checked_imgs:
                try:
                    with Image.open(abs_p) as im:
                        im.verify()
                    checked_imgs[rel_p] = abs_p.stat().st_size
                except Exception as exc:
                    bad_imgs.append(f"{rel_p}:{exc}")

    repos_set = set(repo_counts.keys())
    overlap = sorted(repos_set & other_repos)
    ok = (
        len(dup_ids) == 0
        and len(overlap) == 0
        and len(missing_imgs) == 0
        and len(bad_imgs) == 0
        and len(failed_sc) == 0
        and len(missing_thinking) == 0
    )
    return {
        "split": split,
        "audit_passed": ok,
        "total_rows": len(rows),
        "multimodal_rows": sum(1 for r in rows if r.get("image_paths")),
        "self_check_passed_rows": sum(track_pass.values()),
        "self_check_pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 6),
        "thinking_coverage": round((len(rows) - len(missing_thinking)) / max(len(rows), 1), 6),
        "prompt_templates_used_per_track": {k: len(v) for k, v in sorted(prompt_templates.items())},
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
        "viewports": dict(sorted(viewports.items())),
        "themes": dict(sorted(themes.items())),
        "per_repo": dict(sorted(repo_counts.items())),
        "per_license": dict(sorted(license_counts.items())),
        "assets_count": len(checked_imgs),
        "assets_mb": round(sum(checked_imgs.values()) / (1024 * 1024), 3),
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_images": missing_imgs,
            "bad_images": bad_imgs,
            "missing_thinking": missing_thinking,
            "failed_self_checks": failed_sc,
        },
    }


def _collect_existing_wave_repos() -> tuple[set[str], set[str]]:
    w_train: set[str] = set()
    w_eval: set[str] = set()
    w23_tr = lib.TRAIN_OUT_DIR / "audit.json"
    w23_ev = lib.EVAL_OUT_DIR / "audit.json"
    w23b_aud = lib.REPO_ROOT / "runs" / "wave23b-web-vision-diverse" / "audit.json"
    if w23_tr.is_file():
        w_train.update(json.loads(w23_tr.read_text(encoding="utf-8")).get("oss_repos", []))
    if w23_ev.is_file():
        w_eval.update(json.loads(w23_ev.read_text(encoding="utf-8")).get("oss_repos", []))
    if w23b_aud.is_file():
        d = json.loads(w23b_aud.read_text(encoding="utf-8"))
        w_train.update(d.get("train", {}).get("oss_repos", []))
        w_eval.update(d.get("eval", {}).get("oss_repos", []))
    return w_train, w_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Wave 23C Multi-File Stateful Web Apps.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-per-track", type=int, default=36)
    parser.add_argument("--eval-per-track", type=int, default=14)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    print("[Wave 23C] Loading real OSS CSS frameworks...")
    frameworks = load_frameworks()

    train_jobs = (
        _make_job_specs(frameworks["train"], args.train_per_track, "multifile-web-build", "train")
        + _make_job_specs(frameworks["train"], args.train_per_track, "multifile-web-bugfix", "train")
    )
    eval_jobs = (
        _make_job_specs(frameworks["eval"], args.eval_per_track, "multifile-web-build", "eval")
        + _make_job_specs(frameworks["eval"], args.eval_per_track, "multifile-web-bugfix", "eval")
    )

    print(f"[Wave 23C] Rendering {len(train_jobs)} train + {len(eval_jobs)} eval 4-file web apps...")
    train_rows = lib.run_parallel(_build_single_row, train_jobs, max_workers=args.workers)
    eval_rows = lib.run_parallel(_build_single_row, eval_jobs, max_workers=args.workers)

    def _verify_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_multifile_web_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.99
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    print("[Wave 23C] Running 100% real headless Chromium + http.server self-verification...")
    train_rows = lib.run_parallel(_verify_one, train_rows, max_workers=args.workers)
    eval_rows = lib.run_parallel(_verify_one, eval_rows, max_workers=args.workers)

    print("[Wave 23C] Running negative verification checks...")
    neg_train = run_negative_checks(train_rows)
    neg_eval = run_negative_checks(eval_rows)

    train_save = _strip_internal_meta(train_rows)
    eval_save = _strip_internal_meta(eval_rows)
    lib.save_jsonl(TRAIN_OUT, train_save)
    lib.save_jsonl(EVAL_OUT, eval_save)

    tr_repos = {r["oss_repo"] for r in train_save}
    ev_repos = {r["oss_repo"] for r in eval_save}
    prev_tr_repos, prev_ev_repos = _collect_existing_wave_repos()
    cross_tr_vs_prev_ev = sorted(tr_repos & prev_ev_repos)
    cross_ev_vs_prev_tr = sorted(ev_repos & prev_tr_repos)

    tr_audit = _audit_split("train", train_save, ev_repos)
    ev_audit = _audit_split("eval", eval_save, tr_repos)

    audit: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train": tr_audit,
        "eval": ev_audit,
        "cross_wave_disjointness": {
            "23c_train_vs_23_23b_eval_overlap": cross_tr_vs_prev_ev,
            "23c_eval_vs_23_23b_train_overlap": cross_ev_vs_prev_tr,
            "clean": len(cross_tr_vs_prev_ev) == 0 and len(cross_ev_vs_prev_tr) == 0,
        },
        "negative_checks": {
            "train": neg_train,
            "eval": neg_eval,
        },
    }

    if not args.skip_dry_run:
        print("[Wave 23C] Running local TmlV0Renderer tokenization dry-run (max_ctx=65536, zero API calls)...")
        dry_run = v23b.run_tml_v0_dry_run_check(TRAIN_OUT, EVAL_OUT, max_ctx=65536)
        audit["tml_v0_dry_run"] = dry_run
    else:
        audit["tml_v0_dry_run"] = {"skipped": True}

    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    neg_ok = neg_train["all_negative_checks_rejected"] and neg_eval["all_negative_checks_rejected"]
    dry_ok = audit["tml_v0_dry_run"].get("passed", False) if not args.skip_dry_run else True

    print("\n================ WAVE 23C AUDIT SUMMARY ================")
    print(
        f"TRAIN ({TRAIN_OUT.relative_to(lib.REPO_ROOT)}): rows={tr_audit['total_rows']} "
        f"pass={tr_audit['self_check_passed_rows']}/{tr_audit['total_rows']} "
        f"repos={tr_audit['unique_oss_repos']} overlap={len(tr_audit['repo_overlap_with_other_split'])} OK={tr_audit['audit_passed']}"
    )
    for t, info in tr_audit["per_track"].items():
        print(f"  [train] {t:24s} {info['count']:4d} (pass={info['self_check_passed']}/{info['count']})")
    print(
        f"EVAL  ({EVAL_OUT.relative_to(lib.REPO_ROOT)}): rows={ev_audit['total_rows']} "
        f"pass={ev_audit['self_check_passed_rows']}/{ev_audit['total_rows']} "
        f"repos={ev_audit['unique_oss_repos']} overlap={len(ev_audit['repo_overlap_with_other_split'])} OK={ev_audit['audit_passed']}"
    )
    for t, info in ev_audit["per_track"].items():
        print(f"  [eval ] {t:24s} {info['count']:4d} (pass={info['self_check_passed']}/{info['count']})")
    print(
        f"Cross-wave clean: {audit['cross_wave_disjointness']['clean']} | "
        f"Negative checks rejected: {neg_ok} | TmlV0Renderer dry-run: {dry_ok}"
    )

    if not (
        tr_audit["audit_passed"]
        and ev_audit["audit_passed"]
        and audit["cross_wave_disjointness"]["clean"]
        and neg_ok
        and dry_ok
    ):
        print("[ERROR] Wave 23C audit failed! Inspect runs/wave23c-multifile-web/audit.json", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
