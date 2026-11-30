"""Wave 23B Part B: Rich Multi-Component, Dark/Light, Responsive & Interactive HTML+CSS+JS
(`image-to-html-rich` & `html-messy-debug`).

Strictly repo-disjoint from Wave 23 (bulma, pure, sakura, mvp, water.css, chota, simple.css):
  Train repos (MIT):
    - picocss/pico
    - halfmoonui/halfmoon
    - beercss/beercss
    - milligram/milligram
  Eval repos (MIT, strictly disjoint):
    - picturepan2/spectre
    - tachyons-css/tachyons
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any

import wave23_web_vision_lib as lib
import wave23b_verifiers as v23b


SYSTEM_HTML_RICH = (
    "You are a senior front-end engineer. Given a screenshot of a multi-component web page "
    "(light or dark theme, desktop or mobile viewport) and an interactive JavaScript contract, "
    "write a clean, self-contained HTML5 document with inline <style> and <script> that matches "
    "both the visual rendering and all required DOM interactions. Return only the HTML document."
)

SYSTEM_MESSY_DEBUG = (
    "You are a senior full-stack UI debugging engineer. Given two screenshots (Image 1: broken render; "
    "Image 2: target healthy render) and buggy HTML+CSS+JS source, fix BOTH the CSS layout/layering/theme "
    "defect and the broken <script> event/state defect so the page matches Image 2 and passes all DOM "
    "interactions. Return only the complete fixed HTML document."
)


# ---------------------------------------------------------------------------
# Real OSS Framework CSS Loader & Theme/Responsive-Aware Tree-Shaker
# ---------------------------------------------------------------------------

class _DOMTokenCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: set[str] = {"html", "body", "*"}
        self.classes: set[str] = set()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag.lower())
        for k, v in attrs:
            if not v:
                continue
            kl = k.lower()
            if kl == "class":
                for c in v.split():
                    self.classes.add(c.strip())
            elif kl == "id":
                self.ids.add(v.strip())


def _extract_css_blocks(css_text: str) -> list[tuple[str, str]]:
    css = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    blocks: list[tuple[str, str]] = []
    i = 0
    n = len(css)
    while i < n:
        while i < n and css[i].isspace():
            i += 1
        if i >= n:
            break
        brace = css.find("{", i)
        if brace == -1:
            break
        header = css[i:brace].strip()
        depth = 0
        j = brace
        while j < n:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = css[brace + 1 : j].strip()
        i = j + 1
        if header and body:
            blocks.append((header, body))
    return blocks


def _split_selectors(header: str) -> list[str]:
    """Split a CSS selector list on commas outside (), [], and quotes."""
    parts: list[str] = []
    buf: list[str] = []
    paren = 0
    bracket = 0
    quote: str | None = None
    for ch in header:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            paren += 1
            buf.append(ch)
        elif ch == ")":
            paren = max(0, paren - 1)
            buf.append(ch)
        elif ch == "[":
            bracket += 1
            buf.append(ch)
        elif ch == "]":
            bracket = max(0, bracket - 1)
            buf.append(ch)
        elif ch == "," and paren == 0 and bracket == 0:
            s = "".join(buf).strip()
            if s:
                parts.append(s)
            buf = []
        else:
            buf.append(ch)
    s = "".join(buf).strip()
    if s:
        parts.append(s)
    # Reject any selector with unbalanced parens/brackets
    return [
        p for p in parts
        if p.count("(") == p.count(")") and p.count("[") == p.count("]")
    ]


def _selector_matches(sel: str, tags: set[str], classes: set[str], ids: set[str]) -> bool:
    s = sel.strip()
    if not s:
        return False
    if s in (":root", "html", "body", "*", "[data-theme=\"dark\"]", "[data-theme=\"light\"]", "[data-bs-theme=\"dark\"]"):
        return True
    if s.startswith((":root", "[data-theme", "[data-bs-theme")) and ":is(" not in s and ":not(" not in s:
        return True
    sel_classes = re.findall(r"\.([a-zA-Z_-][a-zA-Z0-9_-]*)", s)
    if sel_classes and not all(c in classes for c in sel_classes):
        return False
    sel_ids = re.findall(r"#([a-zA-Z_-][a-zA-Z0-9_-]*)", s)
    if sel_ids and not all(i_name in ids for i_name in sel_ids):
        return False
    cleaned = re.sub(r"\[[^\]]*\]", "", s)
    cleaned = re.sub(r":[a-zA-Z0-9_-]+(\([^)]*\))?", "", cleaned)
    cleaned = re.sub(r"[.#][a-zA-Z0-9_-]+", "", cleaned)
    elem_tokens = re.findall(r"\b([a-z][a-z0-9]*)\b", cleaned.lower())
    if elem_tokens and not all(t in tags for t in elem_tokens):
        return False
    return bool(sel_classes or sel_ids or elem_tokens)


def extract_rich_oss_css(css_text: str, body_html: str, *, max_chars: int = 5500) -> str:
    """Tree-shake real OSS CSS while preserving theme variables and responsive @media rules."""
    col = _DOMTokenCollector()
    col.feed(body_html)
    col.close()
    # Allow interactive classes toggled by <script>
    col.classes.update({"active", "dark", "light", "is-active", "hidden", "error", "success"})

    blocks = _extract_css_blocks(css_text)
    out: list[str] = []
    total_len = 0

    for header, body in blocks:
        if header.startswith("@media"):
            # Keep compact responsive layout rules inside @media (max-width/min-width)
            if "width" not in header:
                continue
            inner_blocks = _extract_css_blocks(body)
            kept_inner: list[str] = []
            for ih, ib in inner_blocks:
                ib_clean = re.sub(r"url\([^)]*\)", "none", ib)
                sels = _split_selectors(ih)
                ks = [s for s in sels if _selector_matches(s, col.tags, col.classes, col.ids)]
                if ks:
                    kept_inner.append(f"  {', '.join(ks)} {{ {ib_clean} }}")
            if kept_inner:
                chunk = f"{header} {{\n" + "\n".join(kept_inner[:8]) + "\n}"
                if total_len + len(chunk) <= max_chars:
                    out.append(chunk)
                    total_len += len(chunk) + 1
            continue
        if header.startswith("@"):
            continue

        body_clean = re.sub(r"url\([^)]*\)", "none", body)
        sels = _split_selectors(header)
        ks = [s for s in sels if _selector_matches(s, col.tags, col.classes, col.ids)]
        if ks:
            # Trim overly bloated custom-property dumps in huge frameworks
            decls = [d.strip() for d in body_clean.split(";") if d.strip()]
            if any(k.startswith((":root", "[data-theme", "[data-bs-theme")) for k in ks):
                decls = decls[:18]
            if not decls:
                continue
            chunk = f"{', '.join(ks)} {{ {'; '.join(decls)}; }}"
            if total_len + len(chunk) <= max_chars:
                out.append(chunk)
                total_len += len(chunk) + 1
    return "\n".join(out)


def _load_framework_configs() -> dict[str, list[dict[str, Any]]]:
    """Load real OSS CSS frameworks strictly split into Train vs Eval."""
    train_defs = [
        ("picocss/pico", "MIT", "css/pico.min.css", "Pico CSS"),
        ("picocss/pico", "MIT", "css/pico.indigo.min.css", "Pico Indigo CSS"),
        ("halfmoonui/halfmoon", "MIT", "css/halfmoon.css", "Halfmoon CSS"),
        ("beercss/beercss", "MIT", "dist/cdn/beer.css", "BeerCSS Material 3"),
        ("milligram/milligram", "MIT", "dist/milligram.css", "Milligram CSS"),
    ]
    eval_defs = [
        ("picturepan2/spectre", "MIT", "dist/spectre.css", "Spectre.css"),
        ("tachyons-css/tachyons", "MIT", "css/tachyons.css", "Tachyons CSS"),
    ]
    out: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    for split, defs in (("train", train_defs), ("eval", eval_defs)):
        for repo, lic, css_rel, label in defs:
            repo_dir, commit = lib.ensure_oss_repo(repo)
            css_path = repo_dir / css_rel
            if not css_path.is_file():
                continue
            out[split].append({
                "split": split,
                "repo": repo,
                "license": lic,
                "oss_file": css_rel,
                "commit": commit,
                "label": label,
                "css_text": css_path.read_text(encoding="utf-8", errors="ignore"),
            })
    return out


# ---------------------------------------------------------------------------
# Realistic Domain Content Pools (sourced from real OSS domain metrics & Spectre docs)
# ---------------------------------------------------------------------------

DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "telemetry",
        "brand": "PulseGrid",
        "subtitle": "Edge Router Telemetry",
        "kpis": [("Requests / s", "14,820", "+12.4%"), ("P95 Latency", "38 ms", "-4.1%"), ("Error Budget", "99.94%", "Healthy")],
        "rows": [
            ("api-gateway", "us-east", 42, "healthy"),
            ("auth-worker", "eu-west", 19, "healthy"),
            ("media-transcode", "us-west", 118, "degraded"),
            ("webhook-relay", "ap-south", 64, "healthy"),
        ],
        "tabs": [
            ("Overview", "Live cluster throughput, latency quantiles, and upstream SLA metrics."),
            ("Alerts", "Two active latency warnings in us-west media-transcode nodes."),
            ("Routing", "Weighted round-robin enabled across 4 edge availability zones."),
        ],
    },
    {
        "slug": "ci_builds",
        "brand": "BuildForge",
        "subtitle": "Release Pipeline Monitor",
        "kpis": [("Queued Jobs", "23", "-8%"), ("Pass Rate", "96.8%", "+1.2%"), ("Cache Hit", "88.5%", "+3.0%")],
        "rows": [
            ("linux-x64-gcc", "runner-01", 94, "healthy"),
            ("wasm-bindgen", "runner-04", 142, "degraded"),
            ("android-ndk", "runner-07", 68, "healthy"),
            ("macos-arm64", "runner-02", 51, "healthy"),
        ],
        "tabs": [
            ("Pipelines", "Active CI stages, artifact checksums, and parallel test runners."),
            ("Artifacts", "Signed tarball bundles and SBOM attestation logs ready for release."),
            ("Runners", "16 ephemeral containers online across 3 build regions."),
        ],
    },
    {
        "slug": "finops",
        "brand": "LedgerFlow",
        "subtitle": "Cloud Compute Allocation",
        "kpis": [("Daily Spend", "$1,420", "-6.2%"), ("GPU Util", "84.1%", "+5.7%"), ("Idle Nodes", "3", "-2")],
        "rows": [
            ("train-cluster", "h100-pod", 210, "healthy"),
            ("eval-sandbox", "cpu-pool", 35, "healthy"),
            ("data-ingest", "etl-batch", 145, "degraded"),
            ("artifact-store", "nvme-tier", 18, "healthy"),
        ],
        "tabs": [
            ("Spend", "Hourly compute burn rate by team namespace and accelerator class."),
            ("Quotas", "Soft budget alert configured at 85% monthly allocation threshold."),
            ("Invoices", "Latest verified billing export reconciled with storage metering."),
        ],
    },
    {
        "slug": "security",
        "brand": "VaultWatch",
        "subtitle": "Dependency & SBOM Audit",
        "kpis": [("Packages Scanned", "418", "+14"), ("Policy Pass", "98.1%", "+0.6%"), ("Open Advisories", "2", "-3")],
        "rows": [
            ("tls-proxy", "prod-edge", 12, "healthy"),
            ("oauth-broker", "prod-core", 29, "healthy"),
            ("pdf-renderer", "sandbox", 165, "degraded"),
            ("audit-sink", "prod-log", 41, "healthy"),
        ],
        "tabs": [
            ("Advisories", "CVSS triage queue with automated lockfile remediation status."),
            ("Policies", "License allowlist enforcing MIT, Apache-2.0, BSD-3-Clause, and ISC."),
            ("Audit Log", "Immutable signed verification events from the last 24 hours."),
        ],
    },
]

VIEWPORTS: list[tuple[int, int, str]] = [
    (800, 600, "desktop"),
    (375, 667, "mobile"),
    (640, 480, "tablet"),
]


def _inline_svg_sparkline(accent: str) -> str:
    return (
        f'<svg class="kpi-spark" viewBox="0 0 220 56" width="220" height="56" role="img" aria-label="Trend chart">\n'
        f'  <rect x="0" y="0" width="220" height="56" rx="6" fill="rgba(148,163,184,0.10)"/>\n'
        f'  <polyline fill="none" stroke="{accent}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" '
        f'points="10,44 44,34 78,39 112,22 146,27 180,14 210,18"/>\n'
        f'  <circle cx="180" cy="14" r="3.5" fill="{accent}"/>\n'
        f'  <circle cx="210" cy="18" r="3.5" fill="{accent}"/>\n'
        f'</svg>'
    )


def _theme_tokens(theme: str, accent_idx: int) -> dict[str, str]:
    accents = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b"]
    accent = accents[accent_idx % len(accents)]
    if theme == "dark":
        return {
            "bg": "#0f172a",
            "surface": "#1e293b",
            "surface_alt": "#273549",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "border": "#334155",
            "accent": accent,
            "badge_ok_bg": "#064e3b",
            "badge_ok_fg": "#6ee7b7",
            "badge_warn_bg": "#78350f",
            "badge_warn_fg": "#fcd34d",
        }
    return {
        "bg": "#f8fafc",
        "surface": "#ffffff",
        "surface_alt": "#f1f5f9",
        "text": "#0f172a",
        "muted": "#475569",
        "border": "#cbd5e1",
        "accent": accent,
        "badge_ok_bg": "#dcfce7",
        "badge_ok_fg": "#166534",
        "badge_warn_bg": "#fef3c7",
        "badge_warn_fg": "#92400e",
    }


def _build_rich_page(
    *,
    fw: dict[str, Any],
    domain: dict[str, Any],
    pattern: str,
    theme: str,
    width: int,
    height: int,
    variant_idx: int,
) -> dict[str, Any]:
    tok = _theme_tokens(theme, variant_idx)
    is_mobile = width <= 420
    cols = "1fr" if is_mobile else "repeat(3, minmax(0, 1fr))"
    pad = "12px" if is_mobile else "20px"

    kpi_html = "\n".join(
        f'      <article class="card kpi-card">\n'
        f'        <span class="kpi-label">{lbl}</span>\n'
        f'        <strong class="kpi-val">{val}</strong>\n'
        f'        <small class="kpi-delta">{delta}</small>\n'
        f'      </article>'
        for lbl, val, delta in domain["kpis"]
    )

    base_layout_css = f"""
:root {{
  --w23b-bg: {tok['bg']};
  --w23b-surface: {tok['surface']};
  --w23b-surface-alt: {tok['surface_alt']};
  --w23b-text: {tok['text']};
  --w23b-muted: {tok['muted']};
  --w23b-border: {tok['border']};
  --w23b-accent: {tok['accent']};
}}
html[data-theme="dark"] {{
  --w23b-bg: #0f172a;
  --w23b-surface: #1e293b;
  --w23b-surface-alt: #273549;
  --w23b-text: #f1f5f9;
  --w23b-muted: #94a3b8;
  --w23b-border: #334155;
}}
html[data-theme="light"] {{
  --w23b-bg: #f8fafc;
  --w23b-surface: #ffffff;
  --w23b-surface-alt: #f1f5f9;
  --w23b-text: #0f172a;
  --w23b-muted: #475569;
  --w23b-border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: {pad};
  background: var(--w23b-bg);
  color: var(--w23b-text);
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  font-size: {'13px' if is_mobile else '14px'};
  line-height: 1.45;
}}
.app-shell {{ max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
.topbar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  background: var(--w23b-surface); border: 1px solid var(--w23b-border);
  border-radius: 10px; padding: 10px 14px; flex-wrap: wrap;
}}
.brand-title {{ font-size: 16px; font-weight: 700; margin: 0; color: var(--w23b-text); }}
.brand-sub {{ font-size: 12px; color: var(--w23b-muted); margin: 0; }}
.kpi-grid {{ display: grid; grid-template-columns: {cols}; gap: 10px; }}
.kpi-card {{
  background: var(--w23b-surface); border: 1px solid var(--w23b-border);
  border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 3px;
}}
.kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--w23b-muted); }}
.kpi-val {{ font-size: 18px; font-weight: 700; color: var(--w23b-text); }}
.kpi-delta {{ font-size: 12px; color: var(--w23b-accent); font-weight: 600; }}
.panel {{
  background: var(--w23b-surface); border: 1px solid var(--w23b-border);
  border-radius: 10px; padding: 12px 14px; position: relative;
}}
.btn-primary {{
  background: var(--w23b-accent); color: #ffffff; border: 0; border-radius: 6px;
  padding: 7px 12px; font-weight: 600; cursor: pointer; font-size: 13px;
}}
.btn-tab {{
  background: var(--w23b-surface-alt); color: var(--w23b-text); border: 1px solid var(--w23b-border);
  border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 13px; font-weight: 600;
}}
.btn-tab.active {{ background: var(--w23b-accent); color: #ffffff; border-color: var(--w23b-accent); }}
.badge {{
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
}}
.badge-healthy {{ background: {tok['badge_ok_bg']}; color: {tok['badge_ok_fg']}; }}
.badge-degraded {{ background: {tok['badge_warn_bg']}; color: {tok['badge_warn_fg']}; }}
.data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
.data-table th, .data-table td {{
  text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--w23b-border); color: var(--w23b-text);
}}
.data-table th button {{
  background: none; border: 0; color: var(--w23b-text); font-weight: 700; cursor: pointer; padding: 0;
}}
.field-row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }}
.field-input {{
  background: var(--w23b-surface-alt); color: var(--w23b-text);
  border: 1px solid var(--w23b-border); border-radius: 6px; padding: 6px 10px; font-size: 13px;
}}
.toolbar {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }}
[hidden] {{ display: none !important; }}
"""

    if pattern == "theme_toggle":
        init_label = "Dark Mode" if theme == "dark" else "Light Mode"
        init_pressed = "true" if theme == "dark" else "false"
        rows_html = "\n".join(
            f'          <tr><td>{svc}</td><td>{reg}</td><td>{lat} ms</td>'
            f'<td><span class="badge badge-{st}">{st}</span></td></tr>'
            for svc, reg, lat, st in domain["rows"][:3]
        )
        body_html = f"""<main class="app-shell">
  <header class="topbar">
    <div>
      <h1 class="brand-title">{domain['brand']}</h1>
      <p class="brand-sub">{domain['subtitle']}</p>
    </div>
    <div style="display:flex;align-items:center;gap:8px;">
      <span id="theme-badge" class="badge badge-healthy">{init_label}</span>
      <button id="theme-toggle" class="btn-primary" type="button" aria-pressed="{init_pressed}">Toggle Theme</button>
    </div>
  </header>
  <section class="kpi-grid">
{kpi_html}
  </section>
  <section class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <strong>Throughput Trend</strong>
      {_inline_svg_sparkline(tok['accent'])}
    </div>
    <table class="data-table">
      <thead><tr><th>Service</th><th>Zone</th><th>Latency</th><th>Status</th></tr></thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
    <p id="theme-status" role="status" style="margin:8px 0 0;font-size:12px;color:var(--w23b-muted);">Active theme: {theme}</p>
  </section>
</main>"""
        script_js = """<script>
(function() {
  const btn = document.getElementById('theme-toggle');
  const badge = document.getElementById('theme-badge');
  const status = document.getElementById('theme-status');
  btn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    const next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    document.body.classList.toggle('dark', next === 'dark');
    btn.setAttribute('aria-pressed', String(next === 'dark'));
    badge.textContent = next === 'dark' ? 'Dark Mode' : 'Light Mode';
    status.textContent = 'Active theme: ' + next;
  });
})();
</script>"""
        spec = (
            "Clicking `#theme-toggle` toggles `html[data-theme]` between `'dark'` and `'light'`, "
            "toggles `document.body` `.dark` class, updates `#theme-toggle` `aria-pressed` (`'true'`/`'false'`), "
            "updates `#theme-badge` to `'Dark Mode'`/`'Light Mode'`, and updates `#theme-status` to `'Active theme: <mode>'`."
        )
        other = "light" if theme == "dark" else "dark"
        other_label = "Light Mode" if theme == "dark" else "Dark Mode"
        dom_test_js = f"""
const btn = document.getElementById('theme-toggle');
const badge = document.getElementById('theme-badge');
const status = document.getElementById('theme-status');
const initOk = document.documentElement.getAttribute('data-theme') === '{theme}' && btn.getAttribute('aria-pressed') === '{init_pressed}';
btn.click();
const toggledOk = document.documentElement.getAttribute('data-theme') === '{other}'
  && btn.getAttribute('aria-pressed') === '{'false' if theme == 'dark' else 'true'}'
  && badge.textContent.trim() === '{other_label}'
  && status.textContent.trim() === 'Active theme: {other}';
btn.click();
const restoredOk = document.documentElement.getAttribute('data-theme') === '{theme}'
  && badge.textContent.trim() === '{init_label}';
return {{ checks: {{ initOk, toggledOk, restoredOk }} }};
"""
        control_ids = ["theme-toggle", "theme-badge", "theme-status"]

    elif pattern == "sortable_table":
        rows_html = "\n".join(
            f'          <tr data-service="{svc}" data-latency="{lat}"><td>{svc}</td><td>{reg}</td><td>{lat}</td>'
            f'<td><span class="badge badge-{st}">{st}</span></td></tr>'
            for svc, reg, lat, st in domain["rows"]
        )
        body_html = f"""<main class="app-shell">
  <header class="topbar">
    <div>
      <h1 class="brand-title">{domain['brand']}</h1>
      <p class="brand-sub">{domain['subtitle']}</p>
    </div>
    {_inline_svg_sparkline(tok['accent'])}
  </header>
  <section class="panel">
    <p id="sort-status" style="margin:0 0 8px;font-size:12px;color:var(--w23b-muted);">Default order</p>
    <table id="metrics-table" class="data-table">
      <thead>
        <tr>
          <th aria-sort="none"><button id="sort-service" type="button" data-sort-key="service">Service</button></th>
          <th>Zone</th>
          <th aria-sort="none"><button id="sort-latency" type="button" data-sort-key="latency">Latency (ms)</button></th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody id="metrics-body">
{rows_html}
      </tbody>
    </table>
  </section>
</main>"""
        script_js = """<script>
(function() {
  const tbody = document.getElementById('metrics-body');
  const statusEl = document.getElementById('sort-status');
  const buttons = Array.from(document.querySelectorAll('#metrics-table th button[data-sort-key]'));
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const th = btn.closest('th');
      const key = btn.dataset.sortKey;
      const cur = th.getAttribute('aria-sort');
      const dir = cur === 'ascending' ? 'descending' : 'ascending';
      buttons.forEach((b) => b.closest('th').setAttribute('aria-sort', 'none'));
      th.setAttribute('aria-sort', dir);
      const rows = Array.from(tbody.querySelectorAll('tr'));
      rows.sort((a, b) => {
        const av = a.dataset[key];
        const bv = b.dataset[key];
        const cmp = key === 'latency' ? (Number(av) - Number(bv)) : av.localeCompare(bv);
        return dir === 'ascending' ? cmp : -cmp;
      });
      rows.forEach((r) => tbody.appendChild(r));
      statusEl.textContent = 'Sorted by ' + key + ' (' + dir + ')';
    });
  });
})();
</script>"""
        spec = (
            "Clicking `#sort-service` or `#sort-latency` inside `#metrics-table` sorts `#metrics-body` rows by `data-service` "
            "(lexicographic) or `data-latency` (numeric), toggling the parent `<th>`'s `aria-sort` between `'ascending'` and `'descending'` "
            "(resetting other sortable `<th>` to `'none'`), and updates `#sort-status` to `'Sorted by <key> (<dir>)'`."
        )
        dom_test_js = """
const latBtn = document.getElementById('sort-latency');
const svcBtn = document.getElementById('sort-service');
const tbody = document.getElementById('metrics-body');
const status = document.getElementById('sort-status');
latBtn.click();
const ascVals = Array.from(tbody.querySelectorAll('tr')).map(r => Number(r.dataset.latency));
const latAscOk = ascVals.every((v, i) => i === 0 || ascVals[i - 1] <= v)
  && latBtn.closest('th').getAttribute('aria-sort') === 'ascending'
  && status.textContent.trim() === 'Sorted by latency (ascending)';
latBtn.click();
const descVals = Array.from(tbody.querySelectorAll('tr')).map(r => Number(r.dataset.latency));
const latDescOk = descVals.every((v, i) => i === 0 || descVals[i - 1] >= v)
  && latBtn.closest('th').getAttribute('aria-sort') === 'descending';
svcBtn.click();
const svcVals = Array.from(tbody.querySelectorAll('tr')).map(r => r.dataset.service);
const svcOk = svcVals.every((v, i) => i === 0 || svcVals[i - 1].localeCompare(v) <= 0)
  && latBtn.closest('th').getAttribute('aria-sort') === 'none'
  && status.textContent.trim() === 'Sorted by service (ascending)';
return { checks: { latAscOk, latDescOk, svcOk } };
"""
        control_ids = ["sort-service", "sort-latency", "metrics-body", "sort-status"]

    elif pattern == "tab_dashboard":
        tabs_btn = "\n".join(
            f'      <button id="tab-btn-{i}" class="btn-tab{" active" if i == 0 else ""}" type="button" '
            f'role="tab" aria-selected="{"true" if i == 0 else "false"}" aria-controls="tab-panel-{i}">{t_title}</button>'
            for i, (t_title, _) in enumerate(domain["tabs"])
        )
        tabs_pan = "\n".join(
            f'    <div id="tab-panel-{i}" role="tabpanel" aria-labelledby="tab-btn-{i}"{"" if i == 0 else " hidden"}>\n'
            f'      <h2 style="margin:0 0 6px;font-size:15px;">{t_title}</h2>\n'
            f'      <p style="margin:0;color:var(--w23b-muted);">{t_desc}</p>\n'
            f'    </div>'
            for i, (t_title, t_desc) in enumerate(domain["tabs"])
        )
        body_html = f"""<main class="app-shell">
  <header class="topbar">
    <div>
      <h1 class="brand-title">{domain['brand']}</h1>
      <p class="brand-sub">{domain['subtitle']}</p>
    </div>
    <span id="active-tab-label" class="badge badge-healthy">{domain['tabs'][0][0]}</span>
  </header>
  <section class="kpi-grid">
{kpi_html}
  </section>
  <section class="panel">
    <div class="toolbar" role="tablist">
{tabs_btn}
    </div>
{tabs_pan}
  </section>
</main>"""
        script_js = """<script>
(function() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  const label = document.getElementById('active-tab-label');
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const targetId = tab.getAttribute('aria-controls');
      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle('active', active);
        t.setAttribute('aria-selected', String(active));
      });
      panels.forEach((p) => {
        p.hidden = p.id !== targetId;
      });
      label.textContent = tab.textContent.trim();
    });
  });
})();
</script>"""
        spec = (
            "Wire `[role=\"tab\"]` buttons (`#tab-btn-0..2`) so clicking activates the clicked tab (`.active`, "
            "`aria-selected='true'`), deactivates sibling tabs, shows only the matching `[role=\"tabpanel\"]` via `hidden`, "
            "and updates `#active-tab-label` to the active tab's text."
        )
        t1_title = domain["tabs"][1][0]
        t2_title = domain["tabs"][2][0]
        dom_test_js = f"""
const b0 = document.getElementById('tab-btn-0');
const b1 = document.getElementById('tab-btn-1');
const b2 = document.getElementById('tab-btn-2');
const p0 = document.getElementById('tab-panel-0');
const p1 = document.getElementById('tab-panel-1');
const p2 = document.getElementById('tab-panel-2');
const lbl = document.getElementById('active-tab-label');
const initOk = b0.getAttribute('aria-selected') === 'true' && !p0.hidden && p1.hidden && p2.hidden;
b1.click();
const tab1Ok = b1.getAttribute('aria-selected') === 'true' && b0.getAttribute('aria-selected') === 'false'
  && p0.hidden && !p1.hidden && p2.hidden && lbl.textContent.trim() === '{t1_title}';
b2.click();
const tab2Ok = b2.getAttribute('aria-selected') === 'true' && !p2.hidden && p1.hidden && lbl.textContent.trim() === '{t2_title}';
return {{ checks: {{ initOk, tab1Ok, tab2Ok }} }};
"""
        control_ids = ["tab-btn-0", "tab-btn-1", "tab-btn-2", "active-tab-label"]

    elif pattern == "live_filter_metrics":
        items_html = "\n".join(
            f'      <li class="panel" data-item data-status="{st}" style="list-style:none;display:flex;justify-content:space-between;align-items:center;">\n'
            f'        <span><strong>{svc}</strong> <small style="color:var(--w23b-muted);">({reg}, {lat} ms)</small></span>\n'
            f'        <span class="badge badge-{st}">{st}</span>\n'
            f'      </li>'
            for svc, reg, lat, st in domain["rows"]
        )
        body_html = f"""<main class="app-shell">
  <header class="topbar">
    <div>
      <h1 class="brand-title">{domain['brand']}</h1>
      <p class="brand-sub">{domain['subtitle']}</p>
    </div>
    <span id="match-count" class="badge badge-healthy">{len(domain['rows'])} matching</span>
  </header>
  <section class="panel">
    <div class="toolbar">
      <input id="search-q" class="field-input" type="search" placeholder="Filter services...">
      <select id="status-filter" class="field-input">
        <option value="all">All statuses</option>
        <option value="healthy">Healthy</option>
        <option value="degraded">Degraded</option>
      </select>
    </div>
    <ul id="items-list" style="margin:0;padding:0;display:flex;flex-direction:column;gap:8px;">
{items_html}
    </ul>
    <p id="empty-state" hidden style="margin:8px 0 0;color:var(--w23b-muted);">No matching services found.</p>
  </section>
</main>"""
        script_js = """<script>
(function() {
  const qInput = document.getElementById('search-q');
  const statusSelect = document.getElementById('status-filter');
  const items = Array.from(document.querySelectorAll('#items-list [data-item]'));
  const countEl = document.getElementById('match-count');
  const emptyEl = document.getElementById('empty-state');
  function updateFilter() {
    const q = qInput.value.trim().toLowerCase();
    const st = statusSelect.value;
    let visible = 0;
    items.forEach((el) => {
      const textMatch = !q || el.textContent.toLowerCase().includes(q);
      const stMatch = st === 'all' || el.dataset.status === st;
      const show = textMatch && stMatch;
      el.hidden = !show;
      if (show) visible += 1;
    });
    countEl.textContent = visible + ' matching';
    emptyEl.hidden = visible > 0;
  }
  qInput.addEventListener('input', updateFilter);
  statusSelect.addEventListener('change', updateFilter);
})();
</script>"""
        spec = (
            "Wire `#search-q` (`input`) and `#status-filter` (`change`) to filter `#items-list [data-item]` elements "
            "simultaneously by case-insensitive text match AND `data-status` (`'all'` matches any). Set `el.hidden`, "
            "update `#match-count` to `'<N> matching'`, and show `#empty-state` (`hidden = false`) iff `N === 0`."
        )
        first_svc = domain["rows"][0][0]
        dom_test_js = f"""
const q = document.getElementById('search-q');
const st = document.getElementById('status-filter');
const items = Array.from(document.querySelectorAll('#items-list [data-item]'));
const cnt = document.getElementById('match-count');
const empty = document.getElementById('empty-state');
st.value = 'degraded';
st.dispatchEvent(new Event('change', {{ bubbles: true }}));
const degVis = items.filter(el => !el.hidden).length;
const degOk = degVis === 1 && cnt.textContent.trim() === '1 matching' && empty.hidden;
st.value = 'all';
q.value = {repr(first_svc[:4])};
q.dispatchEvent(new Event('input', {{ bubbles: true }}));
const qVis = items.filter(el => !el.hidden).length;
const qOk = qVis >= 1 && cnt.textContent.trim() === (qVis + ' matching') && empty.hidden;
q.value = 'zz_nomatch_zz';
q.dispatchEvent(new Event('input', {{ bubbles: true }}));
const emptyOk = items.every(el => el.hidden) && cnt.textContent.trim() === '0 matching' && !empty.hidden;
return {{ checks: {{ degOk, qOk, emptyOk }} }};
"""
        control_ids = ["search-q", "status-filter", "match-count", "empty-state"]

    else:  # validated_form_list
        init_svc = domain["rows"][0][0]
        body_html = f"""<main class="app-shell">
  <header class="topbar">
    <div>
      <h1 class="brand-title">{domain['brand']}</h1>
      <p class="brand-sub">{domain['subtitle']}</p>
    </div>
    {_inline_svg_sparkline(tok['accent'])}
  </header>
  <section class="panel">
    <form id="entry-form" novalidate>
      <div class="field-row">
        <input id="entry-name" class="field-input" type="text" placeholder="Target service name">
        <input id="entry-endpoint" class="field-input" type="url" placeholder="https://api.example.org/hook">
        <button id="entry-submit" class="btn-primary" type="submit">Register</button>
      </div>
      <p id="form-feedback" role="status" style="margin:0 0 8px;font-size:12px;color:var(--w23b-muted);">Ready to register target</p>
    </form>
    <ul id="entries-list" style="margin:0;padding-left:18px;">
      <li>{init_svc} — https://internal.service.local/health</li>
    </ul>
  </section>
</main>"""
        script_js = """<script>
(function() {
  const form = document.getElementById('entry-form');
  const nameEl = document.getElementById('entry-name');
  const urlEl = document.getElementById('entry-endpoint');
  const fb = document.getElementById('form-feedback');
  const list = document.getElementById('entries-list');
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const name = nameEl.value.trim();
    const url = urlEl.value.trim();
    const nameOk = name.length >= 3;
    const urlOk = /^https?:\\/\\/[^\\s]+$/.test(url);
    nameEl.setAttribute('aria-invalid', String(!nameOk));
    urlEl.setAttribute('aria-invalid', String(!urlOk));
    if (!nameOk || !urlOk) {
      fb.dataset.state = 'error';
      fb.textContent = 'Enter a name (>=3 chars) and http(s) URL.';
      return;
    }
    const li = document.createElement('li');
    li.textContent = name + ' — ' + url;
    list.appendChild(li);
    fb.dataset.state = 'success';
    fb.textContent = 'Registered ' + name;
  });
})();
</script>"""
        spec = (
            "Intercept `#entry-form` `submit` (`e.preventDefault()`). Validate `#entry-name` (`trim().length >= 3`) "
            "and `#entry-endpoint` (`/^https?:\\/\\/[^\\s]+$/`). Set `aria-invalid` on each input. On failure, set "
            "`#form-feedback` `data-state='error'` with message `'Enter a name (>=3 chars) and http(s) URL.'`. "
            "On success, append `<li><name> — <url></li>` to `#entries-list`, set `data-state='success'`, and set "
            "`#form-feedback` text to `'Registered <name>'`."
        )
        dom_test_js = """
const form = document.getElementById('entry-form');
const nameEl = document.getElementById('entry-name');
const urlEl = document.getElementById('entry-endpoint');
const fb = document.getElementById('form-feedback');
const list = document.getElementById('entries-list');
form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
const badEmpty = fb.dataset.state === 'error' && nameEl.getAttribute('aria-invalid') === 'true' && urlEl.getAttribute('aria-invalid') === 'true' && list.children.length === 1;
nameEl.value = 'edge-cache';
urlEl.value = 'ftp://invalid';
form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
const badUrl = fb.dataset.state === 'error' && nameEl.getAttribute('aria-invalid') === 'false' && urlEl.getAttribute('aria-invalid') === 'true';
urlEl.value = 'https://edge.example.org/v1';
form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
const okAdd = fb.dataset.state === 'success' && urlEl.getAttribute('aria-invalid') === 'false'
  && list.children.length === 2 && fb.textContent.trim() === 'Registered edge-cache';
return { checks: { badEmpty, badUrl, okAdd } };
"""
        control_ids = ["entry-form", "entry-name", "entry-endpoint", "form-feedback", "entries-list"]

    oss_css = extract_rich_oss_css(fw["css_text"], body_html, max_chars=4800)
    full_html = (
        "<!DOCTYPE html>\n"
        f'<html lang="en" data-theme="{theme}">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>{domain['brand']} — {domain['subtitle']}</title>\n"
        "  <style>\n"
        f"{oss_css}\n"
        f"{base_layout_css.strip()}\n"
        "  </style>\n"
        "</head>\n"
        f'<body class="{theme}">\n'
        f"{body_html}\n"
        f"{script_js}\n"
        "</body>\n"
        "</html>\n"
    )
    return {
        "full_html": full_html,
        "body_html": body_html,
        "script_js": script_js,
        "spec": spec,
        "dom_test_js": dom_test_js.strip(),
        "control_ids": control_ids,
        "visible_text": lib.extract_visible_text(full_html),
        "width": width,
        "height": height,
        "theme": theme,
        "pattern": pattern,
    }


# ---------------------------------------------------------------------------
# Compound Messy Visual + JS Bug Injectors for `html-messy-debug`
# ---------------------------------------------------------------------------

COMPOUND_BUGS: list[dict[str, str]] = [
    {
        "name": "zindex_overlay_and_broken_selector",
        "css_symptom": "invisible high-z-index overlay / broken panel layout covering content",
        "js_symptom": "wrong DOM selector ID prevents event listener from firing",
        "bug_css": ".app-shell::after { content: 'MAINTENANCE OVERLAY'; position: fixed; inset: 0; z-index: 999; background: rgba(239,68,68,0.82); color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 20px; }",
    },
    {
        "name": "overflow_clip_and_inverted_hidden",
        "css_symptom": "main panel vertically clipped with overflow:hidden",
        "js_symptom": "state update inverts hidden/attribute logic",
        "bug_css": ".app-shell { max-height: 92px !important; overflow: hidden !important; }",
    },
    {
        "name": "flex_collapse_and_broken_handler",
        "css_symptom": "grid/flex container squished and reversed horizontally",
        "js_symptom": "event handler fails to update target DOM state cleanly",
        "bug_css": ".kpi-grid { display: flex !important; flex-direction: column-reverse !important; max-width: 140px !important; } .panel { transform: scale(0.75); transform-origin: top left; }",
    },
    {
        "name": "contrast_collapse_and_broken_logic",
        "css_symptom": "collapsed foreground/background contrast hiding labels and values",
        "js_symptom": "script throws or skips updating status text",
        "bug_css": ".panel, .panel * { color: #334155 !important; background-color: #1e293b !important; }",
    },
]


def _inject_compound_messy_bug(full_html: str, bug_idx: int) -> tuple[str, str, str, str]:
    bug = COMPOUND_BUGS[bug_idx % len(COMPOUND_BUGS)]
    # 1) Inject CSS bug right before </style>
    idx = full_html.lower().rfind("</style>")
    buggy = full_html[:idx] + f"\n/* MESSY REGRESSION */\n{bug['bug_css']}\n" + full_html[idx:]

    # 2) Inject JS bug inside <script>...</script> so interactive DOM tests deterministically fail
    s_start = buggy.lower().find("<script>")
    s_end = buggy.lower().rfind("</script>")
    script_body = buggy[s_start + len("<script>") : s_end]
    # Break the script cleanly by replacing first getElementById / querySelectorAll target or early-returning
    broken_script = re.sub(
        r"addEventListener\((['\"][^'\"]+['\"])\s*,",
        r"addEventListener(\1, () => { return; }); void(",
        script_body,
        count=1,
    )
    if broken_script == script_body:
        broken_script = "\n/* broken handler */\nreturn;\n" + script_body
    else:
        # Balance syntax safely: wrap original callback cleanly using an early no-op inside listener
        broken_script = re.sub(
            r"addEventListener\((['\"][^'\"]+['\"])\s*,\s*(\([^)]*\)\s*=>\s*\{)",
            r"addEventListener(\1, \2 if (true) return; ",
            script_body,
            count=1,
        )
        if broken_script == script_body:
            broken_script = "\n(function(){ /* disabled */ });\n"
    buggy = buggy[: s_start + len("<script>")] + broken_script + buggy[s_end:]
    return buggy, bug["name"], bug["css_symptom"], bug["js_symptom"]


def _asset_dir(split: str, sub: str) -> Path:
    if split == "train":
        p = lib.REPO_ROOT / "runs" / "wave23b-web-vision-diverse" / "assets" / sub
    else:
        p = lib.REPO_ROOT / "runs" / "web-vision-bench-v1" / "assets_23b" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _build_one_rich_row(job: dict[str, Any]) -> dict[str, Any] | None:
    split = job["split"]
    fw = job["fw"]
    page = _build_rich_page(
        fw=fw,
        domain=job["domain"],
        pattern=job["pattern"],
        theme=job["theme"],
        width=job["width"],
        height=job["height"],
        variant_idx=job["idx"],
    )
    png_path = _asset_dir(split, "html_rich") / f"{job['row_id']}.png"
    try:
        lib.render_html_to_png(page["full_html"], png_path, width=page["width"], height=page["height"])
    except Exception:
        return None
    rel_png = lib.repo_rel(png_path)
    t_idx = job["idx"]
    user_text = v23b.pick_prompt(
        v23b.HTML_RICH_PROMPTS,
        t_idx,
        width=page["width"],
        height=page["height"],
        theme=page["theme"],
        spec=page["spec"],
    )
    thinking = v23b.build_html_rich_thinking(
        width=page["width"],
        height=page["height"],
        theme=page["theme"],
        pattern=page["pattern"],
        framework=fw["label"],
        html_doc=page["full_html"],
        control_ids=page["control_ids"],
    )
    verifier = {
        "kind": "html_rich_render_and_dom",
        "ref_png": rel_png,
        "width": page["width"],
        "height": page["height"],
        "ref_visible_text": page["visible_text"],
        "dom_test_js": page["dom_test_js"],
        "min_ssim": 0.95,
        "min_text_f1": 0.95,
    }
    return v23b.make_multimodal_row_with_thinking(
        row_id=job["row_id"],
        split=split,
        family="html-vision",
        track="image-to-html-rich",
        task_type=f"rich_{page['pattern']}_{page['theme']}",
        oss_repo=fw["repo"],
        oss_license=fw["license"],
        oss_file=fw["oss_file"],
        oss_commit=fw["commit"],
        image_paths=[rel_png],
        system_prompt=SYSTEM_HTML_RICH,
        user_text=user_text,
        thinking_text=thinking,
        assistant_text=page["full_html"],
        verifier=verifier,
        prompt_template_idx=t_idx % len(v23b.HTML_RICH_PROMPTS),
        extra_meta={
            "viewport": f"{page['width']}x{page['height']}",
            "theme": page["theme"],
            "pattern": page["pattern"],
            "has_script": True,
            "framework": fw["label"],
        },
    )


def _build_one_messy_debug_row(job: dict[str, Any]) -> dict[str, Any] | None:
    split = job["split"]
    fw = job["fw"]
    page = _build_rich_page(
        fw=fw,
        domain=job["domain"],
        pattern=job["pattern"],
        theme=job["theme"],
        width=job["width"],
        height=job["height"],
        variant_idx=job["idx"],
    )
    target_png = _asset_dir(split, "messy_debug") / f"{job['row_id']}_target.png"
    broken_png = _asset_dir(split, "messy_debug") / f"{job['row_id']}_broken.png"
    buggy_html, css_bug_name, css_symptom, js_symptom = _inject_compound_messy_bug(page["full_html"], job["idx"])

    try:
        lib.render_html_to_png(page["full_html"], target_png, width=page["width"], height=page["height"])
        lib.render_html_to_png(buggy_html, broken_png, width=page["width"], height=page["height"])
        ssim_diff = lib.compute_ssim(broken_png, target_png)
        if ssim_diff >= 0.96:
            return None
        # Confirm buggy HTML actually fails interactive DOM check!
        dom_bug = lib.run_chrome_dom_script(buggy_html, page["dom_test_js"], width=page["width"], height=page["height"])
        checks = (dom_bug.get("data") or {}).get("checks") or {}
        if dom_bug.get("ok") and checks and all(bool(v) for v in checks.values()):
            return None
    except Exception:
        return None

    rel_broken = lib.repo_rel(broken_png)
    rel_target = lib.repo_rel(target_png)
    t_idx = job["idx"]
    user_text = v23b.pick_prompt(
        v23b.MESSY_DEBUG_PROMPTS,
        t_idx,
        width=page["width"],
        height=page["height"],
        theme=page["theme"],
        css_symptom=css_symptom,
        js_symptom=js_symptom,
        buggy_html=buggy_html,
    )
    thinking = v23b.build_messy_debug_thinking(
        width=page["width"],
        height=page["height"],
        theme=page["theme"],
        css_bug_name=css_bug_name,
        css_symptom=css_symptom,
        js_bug_name="broken_event_handler",
        js_symptom=js_symptom,
    )
    verifier = {
        "kind": "html_messy_debug",
        "broken_png": rel_broken,
        "target_png": rel_target,
        "buggy_vs_target_ssim": round(ssim_diff, 4),
        "width": page["width"],
        "height": page["height"],
        "target_visible_text": page["visible_text"],
        "dom_test_js": page["dom_test_js"],
        "min_ssim": 0.98,
        "min_text_f1": 0.95,
    }
    return v23b.make_multimodal_row_with_thinking(
        row_id=job["row_id"],
        split=split,
        family="html-manipulation",
        track="html-messy-debug",
        task_type=f"messy_debug_{css_bug_name}",
        oss_repo=fw["repo"],
        oss_license=fw["license"],
        oss_file=fw["oss_file"],
        oss_commit=fw["commit"],
        image_paths=[rel_broken, rel_target],
        system_prompt=SYSTEM_MESSY_DEBUG,
        user_text=user_text,
        thinking_text=thinking,
        assistant_text=page["full_html"],
        verifier=verifier,
        prompt_template_idx=t_idx % len(v23b.MESSY_DEBUG_PROMPTS),
        extra_meta={
            "viewport": f"{page['width']}x{page['height']}",
            "theme": page["theme"],
            "pattern": page["pattern"],
            "css_bug": css_bug_name,
            "has_script": True,
            "framework": fw["label"],
        },
    )


def build_html_rich_and_debug(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fws = _load_framework_configs()
    patterns = ["theme_toggle", "sortable_table", "tab_dashboard", "live_filter_metrics", "validated_form_list"]
    themes = ["dark", "light"]

    def _make_jobs(split: str, n_rich: int, n_debug: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        fw_list = fws[split]
        rich_jobs: list[dict[str, Any]] = []
        for idx in range(n_rich):
            vp = VIEWPORTS[idx % len(VIEWPORTS)]
            rich_jobs.append({
                "split": split,
                "row_id": f"w23b_htmlrich_{split}_{idx:03d}",
                "fw": fw_list[idx % len(fw_list)],
                "domain": DOMAINS[idx % len(DOMAINS)],
                "pattern": patterns[idx % len(patterns)],
                "theme": themes[(idx // len(VIEWPORTS)) % 2],
                "width": vp[0],
                "height": vp[1],
                "idx": idx,
            })
        dbg_jobs: list[dict[str, Any]] = []
        for idx in range(n_debug):
            vp = VIEWPORTS[(idx + 1) % len(VIEWPORTS)]
            dbg_jobs.append({
                "split": split,
                "row_id": f"w23b_messydbg_{split}_{idx:03d}",
                "fw": fw_list[(idx + 1) % len(fw_list)],
                "domain": DOMAINS[(idx + 2) % len(DOMAINS)],
                "pattern": patterns[(idx + 1) % len(patterns)],
                "theme": themes[idx % 2],
                "width": vp[0],
                "height": vp[1],
                "idx": idx,
            })
        return rich_jobs, dbg_jobs

    tr_rich_jobs, tr_dbg_jobs = _make_jobs("train", n_rich=36, n_debug=24)
    ev_rich_jobs, ev_dbg_jobs = _make_jobs("eval", n_rich=12, n_debug=8)

    tr_rows = [r for r in lib.run_parallel(_build_one_rich_row, tr_rich_jobs, max_workers=max_workers) if r is not None]
    tr_rows += [r for r in lib.run_parallel(_build_one_messy_debug_row, tr_dbg_jobs, max_workers=max_workers) if r is not None]

    ev_rows = [r for r in lib.run_parallel(_build_one_rich_row, ev_rich_jobs, max_workers=max_workers) if r is not None]
    ev_rows += [r for r in lib.run_parallel(_build_one_messy_debug_row, ev_dbg_jobs, max_workers=max_workers) if r is not None]

    return tr_rows, ev_rows
