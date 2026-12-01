#!/usr/bin/env python3
"""Diverse Multi-File Web App Architectures for Wave 27A (`WebRepoEnv`).

Supports 5 distinct production-style 4-file web app architectures (`index.html`,
`styles.css`, `api.js`, `app.js`) backed by real tree-shaken OSS CSS frameworks:
  1. `crud_dashboard`        - Ops CRUD dashboard with hash routing, optimistic fetch + 503 rollback
  2. `sortable_data_table`   - Multi-column sortable/filterable metrics table with inline PATCH & reload state
  3. `multistep_wizard`      - 3-step validated provisioning wizard with draft auto-save & error retry
  4. `kanban_board`          - 3-column kanban/todo board with optimistic column moves, 503 rollback & priority filter
  5. `settings_live_preview` - Split-pane theme & layout studio with live CSS custom-property preview & presets

Each architecture provides:
  - `build_architecture_files(...)` -> clean 4-file workspace + `_vendor_css`
  - `build_architecture_verifiers(...)` -> `(pass1_js, pass2_js)` for 2-pass headless Chromium verification
  - `inject_architecture_bug(...)` -> compound cross-file visual + JS + optional Chromium console/runtime error defects
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import wave23b_html_rich as hr  # noqa: E402
import wave23c_multifile_web as w23c  # noqa: E402


ARCHITECTURES: tuple[str, ...] = (
    "crud_dashboard",
    "sortable_data_table",
    "multistep_wizard",
    "kanban_board",
    "settings_live_preview",
)

TABLE_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "cluster_telemetry",
        "brand": "ClusterGrid",
        "subtitle": "Node Latency & Health Matrix",
        "storage_prefix": "w27a_tbl_cluster",
        "rows": [
            {"id": "nd-1", "name": "us-east-gpu-01", "status": "healthy", "score": 98, "latency": 18},
            {"id": "nd-2", "name": "eu-west-api-04", "status": "degraded", "score": 74, "latency": 64},
            {"id": "nd-3", "name": "ap-south-edge-09", "status": "healthy", "score": 91, "latency": 32},
            {"id": "nd-4", "name": "us-west-db-02", "status": "paused", "score": 82, "latency": 47},
        ],
    },
    {
        "slug": "model_registry",
        "brand": "EvalLedger",
        "subtitle": "Benchmark Checkpoint Leaderboard",
        "storage_prefix": "w27a_tbl_eval",
        "rows": [
            {"id": "ck-1", "name": "stage17-rl40", "status": "healthy", "score": 95, "latency": 22},
            {"id": "ck-2", "name": "stage16-sft", "status": "degraded", "score": 79, "latency": 51},
            {"id": "ck-3", "name": "stage18-beta", "status": "healthy", "score": 99, "latency": 19},
            {"id": "ck-4", "name": "baseline-v0", "status": "paused", "score": 68, "latency": 41},
        ],
    },
    {
        "slug": "build_matrix",
        "brand": "BuildPulse",
        "subtitle": "CI Target Execution Matrix",
        "storage_prefix": "w27a_tbl_build",
        "rows": [
            {"id": "ci-1", "name": "linux-x64-gcc", "status": "healthy", "score": 97, "latency": 28},
            {"id": "ci-2", "name": "macos-arm64-clang", "status": "degraded", "score": 72, "latency": 75},
            {"id": "ci-3", "name": "wasm32-wasi", "status": "healthy", "score": 93, "latency": 14},
            {"id": "ci-4", "name": "win64-msvc", "status": "paused", "score": 81, "latency": 58},
        ],
    },
]

WIZARD_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "cluster_provision",
        "brand": "CloudForge",
        "subtitle": "Multi-Step Cluster Provisioning Wizard",
        "storage_prefix": "w27a_wiz_cloud",
        "default_name": "prod-inference-01",
        "regions": ["us-east", "eu-central", "ap-tokyo"],
        "tiers": ["standard", "gpu-xl", "edge-lite"],
    },
    {
        "slug": "pipeline_onboard",
        "brand": "StreamPilot",
        "subtitle": "Data Pipeline Onboarding Wizard",
        "storage_prefix": "w27a_wiz_stream",
        "default_name": "clickstream-etl-v3",
        "regions": ["us-west", "eu-west", "sa-east"],
        "tiers": ["batch", "realtime", "archive"],
    },
    {
        "slug": "tenant_setup",
        "brand": "TenantFlow",
        "subtitle": "Workspace Security Setup Wizard",
        "storage_prefix": "w27a_wiz_tenant",
        "default_name": "acme-security-org",
        "regions": ["us-east", "uk-south", "ap-singapore"],
        "tiers": ["starter", "enterprise", "dedicated"],
    },
]

KANBAN_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "sprint_board",
        "brand": "SprintDeck",
        "subtitle": "Release Engineering Kanban Board",
        "storage_prefix": "w27a_kb_sprint",
        "cards": [
            {"id": "kb-1", "title": "Fix Chrome headless PDF margins", "col": "todo", "priority": "high"},
            {"id": "kb-2", "title": "Add manifold3d boolean checks", "col": "doing", "priority": "medium"},
            {"id": "kb-3", "title": "Audit Lean 4 olean cache keys", "col": "done", "priority": "low"},
        ],
    },
    {
        "slug": "triage_board",
        "brand": "BugQueue",
        "subtitle": "Frontend & Runtime Issue Board",
        "storage_prefix": "w27a_kb_triage",
        "cards": [
            {"id": "bg-1", "title": "Patch dark mode contrast ratio", "col": "todo", "priority": "high"},
            {"id": "bg-2", "title": "Guard localStorage JSON parse", "col": "doing", "priority": "high"},
            {"id": "bg-3", "title": "Cache static vendor stylesheets", "col": "done", "priority": "medium"},
        ],
    },
    {
        "slug": "ops_board",
        "brand": "RunbookBoard",
        "subtitle": "Infrastructure Migration Tracker",
        "storage_prefix": "w27a_kb_ops",
        "cards": [
            {"id": "op-1", "title": "Rotate TLS edge certificates", "col": "todo", "priority": "high"},
            {"id": "op-2", "title": "Drain worker shard eu-03", "col": "doing", "priority": "medium"},
            {"id": "op-3", "title": "Archive Q3 snapshot manifests", "col": "done", "priority": "low"},
        ],
    },
]

PREVIEW_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "theme_studio",
        "brand": "TokenCraft",
        "subtitle": "Design System Live-Preview Studio",
        "storage_prefix": "w27a_prev_token",
        "default_title": "Launchpad Status Card",
        "default_tagline": "Zero-downtime edge routing active across 18 regions",
        "accents": ["#2563eb", "#059669", "#7c3aed", "#dc2626"],
    },
    {
        "slug": "banner_editor",
        "brand": "CardLab",
        "subtitle": "Component Settings & Preview Editor",
        "storage_prefix": "w27a_prev_card",
        "default_title": "Release v4.2 Announcement",
        "default_tagline": "Multi-turn Chromium and native CAD verification enabled",
        "accents": ["#0284c7", "#16a34a", "#9333ea", "#ea580c"],
    },
    {
        "slug": "profile_studio",
        "brand": "BadgeForge",
        "subtitle": "Widget Appearance & Live Preview",
        "storage_prefix": "w27a_prev_badge",
        "default_title": "Telemetry SLA Monitor",
        "default_tagline": "P99 verification latency under 120ms across all shards",
        "accents": ["#4f46e5", "#0d9488", "#c026d3", "#d97706"],
    },
]


def _base_css_vars(theme: str, accent_idx: int, width: int) -> tuple[dict[str, str], bool, str]:
    pal = w23c._theme_palette(theme, accent_idx)
    is_mobile = width <= 420
    pad = "10px" if is_mobile else "18px"
    return pal, is_mobile, pad


# ---------------------------------------------------------------------------
# Architecture 2: Sortable / Filterable Data Table
# ---------------------------------------------------------------------------

def _build_sortable_table(
    *, fw: dict[str, Any], domain: dict[str, Any], theme: str, width: int, height: int, accent_idx: int
) -> tuple[dict[str, str], str, str, str]:
    pal, is_mobile, pad = _base_css_vars(theme, accent_idx, width)
    fw_cls = fw["fw_classes"]
    prefix = domain["storage_prefix"]
    seed_json = json.dumps(domain["rows"])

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
      <div>
        <h1 class="brand-title">{domain['brand']}</h1>
        <p class="brand-sub">{domain['subtitle']}</p>
      </div>
      <div class="topbar-actions">
        <span class="metric-pill">Visible: <strong id="visible-count">{len(domain['rows'])}</strong></span>
        <span class="metric-pill">Avg Score: <strong id="avg-score">0</strong></span>
        <button id="theme-toggle" type="button" class="btn-secondary {fw_cls}">{ 'Light' if theme == 'dark' else 'Dark' } Mode</button>
      </div>
    </header>

    <div id="error-banner" class="error-banner" role="alert" hidden>
      <span id="error-text"></span>
      <button id="error-dismiss" type="button" class="btn-dismiss">Dismiss</button>
    </div>

    <section class="panel">
      <div class="toolbar-row">
        <input id="table-search" class="text-input" type="search" placeholder="Filter by node or status..." aria-label="Search table" />
        <select id="status-filter" class="select-input" aria-label="Status filter">
          <option value="all">All Statuses</option>
          <option value="healthy">healthy</option>
          <option value="degraded">degraded</option>
          <option value="paused">paused</option>
        </select>
        <button id="reset-filters" type="button" class="btn-secondary {fw_cls}">Reset</button>
      </div>

      <div class="table-wrap">
        <table id="data-table" class="data-table">
          <thead>
            <tr>
              <th><button id="sort-name" type="button" class="sort-btn" data-col="name">Name</button></th>
              <th>Status</th>
              <th><button id="sort-score" type="button" class="sort-btn" data-col="score">Score</button></th>
              <th><button id="sort-latency" type="button" class="sort-btn" data-col="latency">Latency (ms)</button></th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody id="table-body"></tbody>
        </table>
      </div>
    </section>
  </div>
  <script src="api.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""
    vendor_css = hr.extract_rich_oss_css(fw["css_text"], index_html, max_chars=1600).strip() + "\n"
    styles_css = f"""/* {fw['label']} Sortable Data Table */
:root {{
  --app-bg: {pal['bg']}; --app-surface: {pal['surface']}; --app-surface-alt: {pal['surface_alt']};
  --app-text: {pal['text']}; --app-muted: {pal['muted']}; --app-border: {pal['border']};
  --app-accent: {pal['accent']}; --app-danger-bg: {pal['danger_bg']}; --app-danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --app-bg: #0f172a; --app-surface: #1e293b; --app-surface-alt: #263348;
  --app-text: #f1f5f9; --app-muted: #94a3b8; --app-border: #334155;
}}
html[data-theme="light"] {{
  --app-bg: #f8fafc; --app-surface: #ffffff; --app-surface-alt: #f1f5f9;
  --app-text: #0f172a; --app-muted: #475569; --app-border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: var(--app-bg); color: var(--app-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: {'12px' if is_mobile else '14px'}; line-height: 1.4;
}}
body {{ padding: {pad}; }}
.app-shell {{ max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.topbar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px; padding: 10px 14px;
}}
.topbar-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--app-text); }}
.brand-sub {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.metric-pill {{
  font-size: 12px; padding: 4px 8px; border-radius: 6px;
  background: var(--app-surface-alt); border: 1px solid var(--app-border); color: var(--app-text);
}}
.panel {{
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
}}
.toolbar-row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
.text-input, .select-input {{
  padding: 6px 10px; border-radius: 6px; border: 1px solid var(--app-border);
  background: var(--app-bg); color: var(--app-text); font-size: 13px; min-height: 32px;
}}
.text-input {{ flex: 1 1 160px; }}
.btn-secondary, .btn-dismiss, .toggle-status-btn {{
  padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--app-border); background: var(--app-surface-alt); color: var(--app-text);
}}
.table-wrap {{ width: 100%; overflow-x: auto; }}
.data-table {{ width: 100%; border-collapse: collapse; }}
.data-table th, .data-table td {{
  text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--app-border); color: var(--app-text);
}}
.data-table thead th {{ background: var(--app-surface-alt); font-size: 12px; }}
.sort-btn {{
  background: none; border: none; color: var(--app-text); font-weight: 700; cursor: pointer; padding: 0;
}}
.sort-btn.active-sort {{ color: var(--app-accent); text-decoration: underline; }}
.status-badge {{
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
  background: var(--app-accent); color: #ffffff;
}}
.error-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; border-radius: 8px; background: var(--app-danger-bg); color: var(--app-danger-fg);
  border: 1px solid var(--app-danger-fg); font-size: 13px; font-weight: 600;
}}
#error-banner[hidden] {{ display: none !important; }}
"""

    api_js = f"""(function () {{
  "use strict";
  const DB_KEY = "{prefix}_records_db";
  const SEED = {seed_json};

  function readDb() {{
    try {{
      const raw = window.localStorage.getItem(DB_KEY);
      if (raw) {{
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.records)) return parsed;
      }}
    }} catch (_e) {{}}
    const init = {{ records: SEED.map(function (r) {{ return Object.assign({{}}, r); }}) }};
    window.localStorage.setItem(DB_KEY, JSON.stringify(init));
    return init;
  }}

  function writeDb(db) {{
    window.localStorage.setItem(DB_KEY, JSON.stringify(db));
  }}

  function jsonResp(obj, status) {{
    return new Response(JSON.stringify(obj), {{
      status: status || 200,
      headers: {{ "Content-Type": "application/json" }}
    }});
  }}

  const origFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;
  window.fetch = async function (input, init) {{
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || "GET").toUpperCase();
    if (!url.startsWith("/api/")) {{
      return origFetch ? origFetch(input, init) : jsonResp({{ error: "not_found" }}, 404);
    }}
    const db = readDb();
    if (url === "/api/records" && method === "GET") {{
      return jsonResp({{ records: db.records }});
    }}
    if (url.startsWith("/api/records/") && method === "PATCH") {{
      const id = decodeURIComponent(url.slice("/api/records/".length));
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      const rec = db.records.find(function (r) {{ return r.id === id; }});
      if (!rec) return jsonResp({{ error: "record_not_found" }}, 404);
      if (typeof body.status === "string") rec.status = body.status;
      writeDb(db);
      return jsonResp({{ record: rec }}, 200);
    }}
    return jsonResp({{ error: "unsupported_route" }}, 404);
  }};

  async function reqJson(url, opts) {{
    const res = await window.fetch(url, opts);
    const data = await res.json().catch(function () {{ return {{}}; }});
    if (!res.ok) {{
      throw new Error(data.error || ("HTTP " + res.status));
    }}
    return data;
  }}

  window.TableApi = {{
    listRecords: function () {{ return reqJson("/api/records", {{ method: "GET" }}); }},
    patchStatus: function (id, status) {{
      return reqJson("/api/records/" + encodeURIComponent(id), {{
        method: "PATCH",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ status: status }})
      }});
    }}
  }};
}})();
"""

    app_js = f"""(function () {{
  "use strict";
  const STATE_KEY = "{prefix}_table_state";
  const STATUS_CYCLE = ["healthy", "degraded", "paused"];

  let state = {{
    theme: "{theme}",
    search: "",
    statusFilter: "all",
    sortCol: "score",
    sortDir: "desc",
    records: []
  }};

  function loadState() {{
    try {{
      const raw = window.localStorage.getItem(STATE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved && typeof saved === "object") {{
        if (saved.theme === "dark" || saved.theme === "light") state.theme = saved.theme;
        if (typeof saved.search === "string") state.search = saved.search;
        if (typeof saved.statusFilter === "string") state.statusFilter = saved.statusFilter;
        if (typeof saved.sortCol === "string") state.sortCol = saved.sortCol;
        if (saved.sortDir === "asc" || saved.sortDir === "desc") state.sortDir = saved.sortDir;
      }}
    }} catch (_e) {{}}
  }}

  function saveState() {{
    window.localStorage.setItem(STATE_KEY, JSON.stringify({{
      theme: state.theme,
      search: state.search,
      statusFilter: state.statusFilter,
      sortCol: state.sortCol,
      sortDir: state.sortDir
    }}));
  }}

  function showError(msg) {{
    const b = document.getElementById("error-banner");
    const t = document.getElementById("error-text");
    if (t) t.textContent = msg;
    if (b) b.hidden = false;
  }}

  function hideError() {{
    const b = document.getElementById("error-banner");
    if (b) b.hidden = true;
  }}

  function applyTheme() {{
    document.documentElement.dataset.theme = state.theme;
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
  }}

  function getVisibleRecords() {{
    const q = state.search.trim().toLowerCase();
    const filtered = state.records.filter(function (r) {{
      if (state.statusFilter !== "all" && r.status !== state.statusFilter) return false;
      if (!q) return true;
      return r.name.toLowerCase().indexOf(q) !== -1 || r.status.toLowerCase().indexOf(q) !== -1;
    }});
    const col = state.sortCol;
    const mult = state.sortDir === "asc" ? 1 : -1;
    return filtered.slice().sort(function (a, b) {{
      const va = a[col];
      const vb = b[col];
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * mult;
      return String(va).localeCompare(String(vb)) * mult;
    }});
  }}

  function renderTable() {{
    const body = document.getElementById("table-body");
    const visCount = document.getElementById("visible-count");
    const avgEl = document.getElementById("avg-score");
    const searchEl = document.getElementById("table-search");
    const statusEl = document.getElementById("status-filter");
    if (searchEl && searchEl.value !== state.search) searchEl.value = state.search;
    if (statusEl && statusEl.value !== state.statusFilter) statusEl.value = state.statusFilter;

    document.querySelectorAll(".sort-btn").forEach(function (btn) {{
      const isCol = btn.getAttribute("data-col") === state.sortCol;
      btn.classList.toggle("active-sort", isCol);
      btn.setAttribute("aria-sort", isCol ? (state.sortDir === "asc" ? "ascending" : "descending") : "none");
    }});

    const rows = getVisibleRecords();
    if (visCount) visCount.textContent = String(rows.length);
    if (avgEl) {{
      const avg = rows.length ? Math.round(rows.reduce(function (s, r) {{ return s + Number(r.score); }}, 0) / rows.length) : 0;
      avgEl.textContent = String(avg);
    }}
    if (!body) return;
    body.innerHTML = "";
    rows.forEach(function (r) {{
      const tr = document.createElement("tr");
      tr.className = "data-row";
      tr.setAttribute("data-record-id", r.id);

      const tdName = document.createElement("td");
      tdName.className = "cell-name";
      tdName.textContent = r.name;

      const tdStatus = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = "status-badge";
      badge.textContent = r.status;
      tdStatus.appendChild(badge);

      const tdScore = document.createElement("td");
      tdScore.className = "cell-score";
      tdScore.textContent = String(r.score);

      const tdLat = document.createElement("td");
      tdLat.className = "cell-latency";
      tdLat.textContent = String(r.latency);

      const tdAct = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toggle-status-btn";
      btn.textContent = "Cycle Status";
      btn.addEventListener("click", function () {{ handleCycleStatus(r.id); }});
      tdAct.appendChild(btn);

      tr.appendChild(tdName);
      tr.appendChild(tdStatus);
      tr.appendChild(tdScore);
      tr.appendChild(tdLat);
      tr.appendChild(tdAct);
      body.appendChild(tr);
    }});
  }}

  async function handleCycleStatus(id) {{
    hideError();
    const rec = state.records.find(function (r) {{ return r.id === id; }});
    if (!rec) return;
    const prev = rec.status;
    const next = STATUS_CYCLE[(STATUS_CYCLE.indexOf(prev) + 1) % STATUS_CYCLE.length];
    rec.status = next;
    renderTable();
    try {{
      await window.TableApi.patchStatus(id, next);
    }} catch (err) {{
      rec.status = prev;
      renderTable();
      showError("Status update failed: " + (err && err.message ? err.message : "error"));
    }}
  }}

  async function refreshRecords() {{
    try {{
      const data = await window.TableApi.listRecords();
      state.records = Array.isArray(data.records) ? data.records : [];
      renderTable();
    }} catch (err) {{
      showError("Load failed: " + (err && err.message ? err.message : "error"));
    }}
  }}

  function bindEvents() {{
    document.getElementById("theme-toggle").addEventListener("click", function () {{
      state.theme = state.theme === "dark" ? "light" : "dark";
      applyTheme();
      saveState();
    }});
    document.getElementById("error-dismiss").addEventListener("click", hideError);
    document.getElementById("table-search").addEventListener("input", function (e) {{
      state.search = e.target.value;
      saveState();
      renderTable();
    }});
    document.getElementById("status-filter").addEventListener("change", function (e) {{
      state.statusFilter = e.target.value;
      saveState();
      renderTable();
    }});
    document.getElementById("reset-filters").addEventListener("click", function () {{
      state.search = "";
      state.statusFilter = "all";
      state.sortCol = "score";
      state.sortDir = "desc";
      saveState();
      renderTable();
    }});
    document.querySelectorAll(".sort-btn").forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        const col = btn.getAttribute("data-col");
        if (state.sortCol === col) {{
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        }} else {{
          state.sortCol = col;
          state.sortDir = col === "name" ? "asc" : "desc";
        }}
        saveState();
        renderTable();
      }});
    }});
  }}

  document.addEventListener("DOMContentLoaded", function () {{
    loadState();
    applyTheme();
    bindEvents();
    refreshRecords();
  }});
}})();
"""

    flipped = "light" if theme == "dark" else "dark"
    first_id = domain["rows"][0]["id"]
    pass1_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(90);
const bodyBg = getComputedStyle(document.body).backgroundColor;
checks.css_loaded = Boolean(bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)');
checks.initial_rows_rendered = document.querySelectorAll('#table-body tr.data-row').length === 4;

// Sort by latency ascending (click latency twice: default desc -> asc)
document.getElementById('sort-latency').click();
await wait(30);
document.getElementById('sort-latency').click();
await wait(30);
const lats = Array.from(document.querySelectorAll('#table-body .cell-latency')).map((td) => Number(td.textContent));
checks.sort_latency_asc = lats.length === 4 && lats[0] <= lats[1] && lats[1] <= lats[2] && lats[2] <= lats[3];

// Filter by status=healthy
const sf = document.getElementById('status-filter');
sf.value = 'healthy';
sf.dispatchEvent(new Event('change', {{ bubbles: true }}));
await wait(30);
checks.filter_status_works = document.querySelectorAll('#table-body tr.data-row').length === 2;

// Reset filter & cycle first record status via PATCH
document.getElementById('reset-filters').click();
await wait(30);
const row0 = document.querySelector('#table-body tr[data-record-id="{first_id}"]');
const beforeSt = row0 ? row0.querySelector('.status-badge').textContent : '';
if (row0) row0.querySelector('.toggle-status-btn').click();
await wait(60);
const afterSt = document.querySelector('#table-body tr[data-record-id="{first_id}"] .status-badge')?.textContent || '';
checks.patch_status_updated = Boolean(beforeSt && afterSt && beforeSt !== afterSt);

// Keep latency ascending sort + theme flip for reload persistence check
document.getElementById('sort-latency').click();
await wait(20);
document.getElementById('sort-latency').click();
await wait(20);
document.getElementById('theme-toggle').click();
await wait(40);
checks.theme_toggled = document.documentElement.dataset.theme === {json.dumps(flipped)};
return {{ checks }};
"""
    pass2_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(100);
const lats = Array.from(document.querySelectorAll('#table-body .cell-latency')).map((td) => Number(td.textContent));
checks.reload_sort_persisted = lats.length === 4 && lats[0] <= lats[1] && lats[1] <= lats[2];
checks.reload_theme_persisted = document.documentElement.dataset.theme === {json.dumps(flipped)};
const st = document.querySelector('#table-body tr[data-record-id="{first_id}"] .status-badge')?.textContent || '';
checks.reload_status_persisted = st === 'degraded';
return {{ checks }};
"""
    spec = (
        f"Sortable/Filterable Data Table (`{domain['brand']}` — `{domain['subtitle']}`): "
        "renders 4 rows in `#data-table`/`#table-body`, supports clickable column sorting (`#sort-name`, `#sort-score`, `#sort-latency`), "
        "live search (`#table-search`), status filter (`#status-filter`), `#reset-filters`, inline status cycling via `PATCH /api/records/:id` "
        "in `api.js`, `#theme-toggle`, and `localStorage` persistence of sort state, theme, and patched statuses across reload."
    )
    return {
        "index.html": index_html,
        "styles.css": styles_css,
        "api.js": api_js,
        "app.js": app_js,
        "_vendor_css": vendor_css,
    }, pass1_js, pass2_js, spec


# ---------------------------------------------------------------------------
# Architecture 3: Multi-Step Wizard Form
# ---------------------------------------------------------------------------

def _build_multistep_wizard(
    *, fw: dict[str, Any], domain: dict[str, Any], theme: str, width: int, height: int, accent_idx: int
) -> tuple[dict[str, str], str, str, str]:
    pal, is_mobile, pad = _base_css_vars(theme, accent_idx, width)
    fw_cls = fw["fw_classes"]
    prefix = domain["storage_prefix"]
    reg_opts = "\n".join(f'          <option value="{r}">{r}</option>' for r in domain["regions"])
    tier_opts = "\n".join(f'          <option value="{t}">{t}</option>' for t in domain["tiers"])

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
      <div>
        <h1 class="brand-title">{domain['brand']}</h1>
        <p class="brand-sub">{domain['subtitle']}</p>
      </div>
      <div class="topbar-actions">
        <span class="badge">Step <strong id="step-num">1</strong> / 3</span>
        <button id="theme-toggle" type="button" class="btn-secondary {fw_cls}">{ 'Light' if theme == 'dark' else 'Dark' } Mode</button>
      </div>
    </header>

    <ol id="stepper-bar" class="stepper-bar">
      <li id="pill-1" class="step-pill active">1. Identity</li>
      <li id="pill-2" class="step-pill">2. Topology</li>
      <li id="pill-3" class="step-pill">3. Review</li>
    </ol>

    <div id="step-error" class="error-banner" role="alert" hidden>
      <span id="step-error-text"></span>
      <button id="step-error-dismiss" type="button" class="btn-dismiss">Dismiss</button>
    </div>

    <form id="wizard-form" class="panel" novalidate>
      <section id="step-1" class="wizard-step">
        <h2>Step 1: Identity &amp; Owner</h2>
        <label class="field-label" for="wiz-name">Deployment Name</label>
        <input id="wiz-name" class="text-input" type="text" placeholder="{domain['default_name']}" />
        <label class="field-label" for="wiz-email">Owner Email</label>
        <input id="wiz-email" class="text-input" type="email" placeholder="ops@example.com" />
      </section>

      <section id="step-2" class="wizard-step" hidden>
        <h2>Step 2: Region &amp; Capacity</h2>
        <label class="field-label" for="wiz-region">Primary Region</label>
        <select id="wiz-region" class="select-input">
{reg_opts}
        </select>
        <label class="field-label" for="wiz-tier">Compute Tier</label>
        <select id="wiz-tier" class="select-input">
{tier_opts}
        </select>
      </section>

      <section id="step-3" class="wizard-step" hidden>
        <h2>Step 3: Review &amp; Provision</h2>
        <div id="review-summary" class="review-box"></div>
        <div id="submit-status" class="status-note"></div>
      </section>

      <div class="wizard-footer">
        <button id="btn-prev" type="button" class="btn-secondary {fw_cls}" disabled>Back</button>
        <button id="btn-next" type="button" class="btn-primary {fw_cls}">Next Step</button>
        <button id="btn-submit" type="submit" class="btn-primary {fw_cls}" hidden>Provision</button>
      </div>
    </form>
  </div>
  <script src="api.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""
    vendor_css = hr.extract_rich_oss_css(fw["css_text"], index_html, max_chars=1600).strip() + "\n"
    styles_css = f"""/* {fw['label']} Multi-Step Wizard */
:root {{
  --app-bg: {pal['bg']}; --app-surface: {pal['surface']}; --app-surface-alt: {pal['surface_alt']};
  --app-text: {pal['text']}; --app-muted: {pal['muted']}; --app-border: {pal['border']};
  --app-accent: {pal['accent']}; --app-danger-bg: {pal['danger_bg']}; --app-danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --app-bg: #0f172a; --app-surface: #1e293b; --app-surface-alt: #263348;
  --app-text: #f1f5f9; --app-muted: #94a3b8; --app-border: #334155;
}}
html[data-theme="light"] {{
  --app-bg: #f8fafc; --app-surface: #ffffff; --app-surface-alt: #f1f5f9;
  --app-text: #0f172a; --app-muted: #475569; --app-border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: var(--app-bg); color: var(--app-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: {'13px' if is_mobile else '14px'}; line-height: 1.4;
}}
body {{ padding: {pad}; }}
.app-shell {{ max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.topbar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px; padding: 10px 14px;
}}
.topbar-actions {{ display: flex; align-items: center; gap: 8px; }}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--app-text); }}
.brand-sub {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.stepper-bar {{
  list-style: none; margin: 0; padding: 0; display: grid;
  grid-template-columns: {'1fr' if is_mobile else 'repeat(3, 1fr)'}; gap: 8px;
}}
.step-pill {{
  text-align: center; padding: 7px 10px; border-radius: 8px; font-size: 12px; font-weight: 600;
  background: var(--app-surface); border: 1px solid var(--app-border); color: var(--app-muted);
}}
.step-pill.active {{ background: var(--app-accent); color: #ffffff; border-color: var(--app-accent); }}
.panel {{
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px;
  padding: 14px; display: flex; flex-direction: column; gap: 12px;
}}
.wizard-step {{ display: flex; flex-direction: column; gap: 8px; }}
.wizard-step[hidden], #step-error[hidden], #btn-submit[hidden], #btn-next[hidden] {{ display: none !important; }}
.field-label {{ font-size: 12px; font-weight: 600; color: var(--app-muted); }}
.text-input, .select-input {{
  padding: 7px 10px; border-radius: 6px; border: 1px solid var(--app-border);
  background: var(--app-bg); color: var(--app-text); font-size: 13px; width: 100%;
}}
.review-box {{
  background: var(--app-surface-alt); border: 1px solid var(--app-border); border-radius: 8px;
  padding: 10px 12px; font-size: 13px; color: var(--app-text);
}}
.wizard-footer {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; padding-top: 6px; }}
.btn-primary, .btn-secondary, .btn-dismiss {{
  padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--app-border); background: var(--app-surface-alt); color: var(--app-text);
}}
.btn-primary {{ background: var(--app-accent); color: #ffffff; border-color: var(--app-accent); }}
.error-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; border-radius: 8px; background: var(--app-danger-bg); color: var(--app-danger-fg);
  border: 1px solid var(--app-danger-fg); font-size: 13px; font-weight: 600;
}}
.status-note {{ font-size: 13px; font-weight: 600; color: var(--app-accent); }}
"""

    api_js = f"""(function () {{
  "use strict";
  const SUB_KEY = "{prefix}_submissions";

  function jsonResp(obj, status) {{
    return new Response(JSON.stringify(obj), {{
      status: status || 200,
      headers: {{ "Content-Type": "application/json" }}
    }});
  }}

  const origFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;
  window.fetch = async function (input, init) {{
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || "GET").toUpperCase();
    if (!url.startsWith("/api/")) {{
      return origFetch ? origFetch(input, init) : jsonResp({{ error: "not_found" }}, 404);
    }}
    if (url === "/api/submissions" && method === "POST") {{
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      const list = JSON.parse(window.localStorage.getItem(SUB_KEY) || "[]");
      const entry = Object.assign({{ id: "sub-" + Date.now().toString(36) }}, body);
      list.push(entry);
      window.localStorage.setItem(SUB_KEY, JSON.stringify(list));
      return jsonResp({{ submission: entry }}, 201);
    }}
    return jsonResp({{ error: "unsupported_route" }}, 404);
  }};

  window.WizardApi = {{
    submitProvision: async function (payload) {{
      const res = await window.fetch("/api/submissions", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const data = await res.json().catch(function () {{ return {{}}; }});
      if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
      return data;
    }}
  }};
}})();
"""

    app_js = f"""(function () {{
  "use strict";
  const DRAFT_KEY = "{prefix}_wizard_draft";

  let state = {{
    theme: "{theme}",
    step: 1,
    name: "",
    email: "",
    region: "{domain['regions'][0]}",
    tier: "{domain['tiers'][0]}",
    submittedId: ""
  }};

  function loadDraft() {{
    try {{
      const raw = window.localStorage.getItem(DRAFT_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      if (d && typeof d === "object") {{
        if (d.theme === "dark" || d.theme === "light") state.theme = d.theme;
        if (d.step >= 1 && d.step <= 3) state.step = d.step;
        if (typeof d.name === "string") state.name = d.name;
        if (typeof d.email === "string") state.email = d.email;
        if (typeof d.region === "string") state.region = d.region;
        if (typeof d.tier === "string") state.tier = d.tier;
        if (typeof d.submittedId === "string") state.submittedId = d.submittedId;
      }}
    }} catch (_e) {{}}
  }}

  function saveDraft() {{
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify(state));
  }}

  function showError(msg) {{
    const b = document.getElementById("step-error");
    const t = document.getElementById("step-error-text");
    if (t) t.textContent = msg;
    if (b) b.hidden = false;
  }}

  function hideError() {{
    const b = document.getElementById("step-error");
    if (b) b.hidden = true;
  }}

  function render() {{
    document.documentElement.dataset.theme = state.theme;
    const tBtn = document.getElementById("theme-toggle");
    if (tBtn) tBtn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    document.getElementById("step-num").textContent = String(state.step);
    document.getElementById("wiz-name").value = state.name;
    document.getElementById("wiz-email").value = state.email;
    document.getElementById("wiz-region").value = state.region;
    document.getElementById("wiz-tier").value = state.tier;

    [1, 2, 3].forEach(function (n) {{
      const sec = document.getElementById("step-" + n);
      const pill = document.getElementById("pill-" + n);
      if (sec) sec.hidden = state.step !== n;
      if (pill) pill.classList.toggle("active", state.step === n);
    }});
    document.getElementById("btn-prev").disabled = state.step === 1;
    document.getElementById("btn-next").hidden = state.step === 3;
    document.getElementById("btn-submit").hidden = state.step !== 3;

    const rev = document.getElementById("review-summary");
    if (rev) {{
      rev.textContent = "Name: " + state.name + " | Owner: " + state.email + " | Region: " + state.region + " | Tier: " + state.tier;
    }}
    const st = document.getElementById("submit-status");
    if (st) st.textContent = state.submittedId ? ("Provisioned: " + state.submittedId) : "";
  }}

  function validateStep(step) {{
    if (step === 1) {{
      if (!state.name.trim() || state.email.indexOf("@") === -1) {{
        showError("Enter a deployment name and a valid owner email before continuing.");
        return false;
      }}
    }}
    return true;
  }}

  function bindEvents() {{
    document.getElementById("theme-toggle").addEventListener("click", function () {{
      state.theme = state.theme === "dark" ? "light" : "dark";
      saveDraft();
      render();
    }});
    document.getElementById("step-error-dismiss").addEventListener("click", hideError);
    document.getElementById("wiz-name").addEventListener("input", function (e) {{
      state.name = e.target.value;
      saveDraft();
    }});
    document.getElementById("wiz-email").addEventListener("input", function (e) {{
      state.email = e.target.value;
      saveDraft();
    }});
    document.getElementById("wiz-region").addEventListener("change", function (e) {{
      state.region = e.target.value;
      saveDraft();
    }});
    document.getElementById("wiz-tier").addEventListener("change", function (e) {{
      state.tier = e.target.value;
      saveDraft();
    }});
    document.getElementById("btn-prev").addEventListener("click", function () {{
      hideError();
      if (state.step > 1) {{
        state.step -= 1;
        saveDraft();
        render();
      }}
    }});
    document.getElementById("btn-next").addEventListener("click", function () {{
      hideError();
      if (!validateStep(state.step)) return;
      if (state.step < 3) {{
        state.step += 1;
        saveDraft();
        render();
      }}
    }});
    document.getElementById("wizard-form").addEventListener("submit", async function (e) {{
      e.preventDefault();
      hideError();
      if (!validateStep(1)) return;
      try {{
        const res = await window.WizardApi.submitProvision({{
          name: state.name,
          email: state.email,
          region: state.region,
          tier: state.tier
        }});
        state.submittedId = (res && res.submission && res.submission.id) || "ok";
        saveDraft();
        render();
      }} catch (err) {{
        showError("Provision failed: " + (err && err.message ? err.message : "error"));
      }}
    }});
  }}

  document.addEventListener("DOMContentLoaded", function () {{
    loadDraft();
    bindEvents();
    render();
  }});
}})();
"""

    flipped = "light" if theme == "dark" else "dark"
    second_region = domain["regions"][1]
    pass1_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(80);
const bodyBg = getComputedStyle(document.body).backgroundColor;
checks.css_loaded = Boolean(bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)');
checks.initial_step1_visible = !document.getElementById('step-1').hidden && document.getElementById('step-2').hidden;

// Attempt next with empty fields -> validation blocks & shows #step-error
document.getElementById('btn-next').click();
await wait(30);
const errEl = document.getElementById('step-error');
checks.validation_blocks_empty = Boolean(!errEl.hidden && getComputedStyle(errEl).display !== 'none' && !document.getElementById('step-1').hidden);

// Fill step 1 and advance to step 2
const nameIn = document.getElementById('wiz-name');
const emailIn = document.getElementById('wiz-email');
nameIn.value = 'cluster-alpha';
nameIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
emailIn.value = 'sre@acme.dev';
emailIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
document.getElementById('btn-next').click();
await wait(30);
checks.advanced_to_step2 = !document.getElementById('step-2').hidden && document.getElementById('step-1').hidden;

// Pick region and advance to step 3 review
const regIn = document.getElementById('wiz-region');
regIn.value = {json.dumps(second_region)};
regIn.dispatchEvent(new Event('change', {{ bubbles: true }}));
document.getElementById('btn-next').click();
await wait(30);
const revText = document.getElementById('review-summary').textContent;
checks.review_summary_matches = !document.getElementById('step-3').hidden && revText.indexOf('cluster-alpha') !== -1 && revText.indexOf({json.dumps(second_region)}) !== -1;

// Inject 503 failure once, verify error banner, then succeed on retry
const prevFetch = window.fetch.bind(window);
let failOnce = true;
window.fetch = async function(u, init) {{
  if (failOnce) {{
    failOnce = false;
    return new Response(JSON.stringify({{ error: 'Capacity 503' }}), {{ status: 503, headers: {{ 'Content-Type': 'application/json' }} }});
  }}
  return prevFetch(u, init);
}};
document.getElementById('wizard-form').dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(60);
const failedBanner = !document.getElementById('step-error').hidden;
document.getElementById('wizard-form').dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(60);
const succeededStatus = document.getElementById('submit-status').textContent.indexOf('Provisioned:') !== -1;
checks.submit_error_and_retry_ok = Boolean(failedBanner && succeededStatus);

document.getElementById('theme-toggle').click();
await wait(30);
return {{ checks }};
"""
    pass2_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(90);
checks.reload_step3_persisted = !document.getElementById('step-3').hidden && document.getElementById('step-num').textContent === '3';
checks.reload_draft_persisted = document.getElementById('review-summary').textContent.indexOf('cluster-alpha') !== -1;
checks.reload_theme_persisted = document.documentElement.dataset.theme === {json.dumps(flipped)};
return {{ checks }};
"""
    spec = (
        f"Multi-Step Wizard Form (`{domain['brand']}` — `{domain['subtitle']}`): "
        "3-step wizard (`#step-1`, `#step-2`, `#step-3`) with `#stepper-bar`, step-1 required validation (`#step-error`), "
        "Back/Next buttons (`#btn-prev`, `#btn-next`), live `#review-summary`, `POST /api/submissions` with error handling and retry, "
        "and `localStorage` draft persistence across reload."
    )
    return {
        "index.html": index_html,
        "styles.css": styles_css,
        "api.js": api_js,
        "app.js": app_js,
        "_vendor_css": vendor_css,
    }, pass1_js, pass2_js, spec


# ---------------------------------------------------------------------------
# Architecture 4: Kanban / Todo Board
# ---------------------------------------------------------------------------

def _build_kanban_board(
    *, fw: dict[str, Any], domain: dict[str, Any], theme: str, width: int, height: int, accent_idx: int
) -> tuple[dict[str, str], str, str, str]:
    pal, is_mobile, pad = _base_css_vars(theme, accent_idx, width)
    fw_cls = fw["fw_classes"]
    prefix = domain["storage_prefix"]
    seed_json = json.dumps(domain["cards"])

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
      <div>
        <h1 class="brand-title">{domain['brand']}</h1>
        <p class="brand-sub">{domain['subtitle']}</p>
      </div>
      <div class="topbar-actions">
        <select id="priority-filter" class="select-input" aria-label="Priority filter">
          <option value="all">All Priorities</option>
          <option value="high">high</option>
          <option value="medium">medium</option>
          <option value="low">low</option>
        </select>
        <button id="theme-toggle" type="button" class="btn-secondary {fw_cls}">{ 'Light' if theme == 'dark' else 'Dark' } Mode</button>
      </div>
    </header>

    <div id="error-banner" class="error-banner" role="alert" hidden>
      <span id="error-text"></span>
      <button id="error-dismiss" type="button" class="btn-dismiss">Dismiss</button>
    </div>

    <form id="card-form" class="panel toolbar-row">
      <input id="card-title" class="text-input" type="text" placeholder="Add new task card..." required />
      <select id="card-priority" class="select-input" aria-label="Card priority">
        <option value="high">high</option>
        <option value="medium">medium</option>
        <option value="low">low</option>
      </select>
      <button id="card-submit" type="submit" class="btn-primary {fw_cls}">Add Card</button>
    </form>

    <main class="kanban-grid">
      <section class="kanban-col">
        <div class="col-head"><h2>Todo</h2><span id="count-todo" class="badge">0</span></div>
        <div id="col-todo" class="card-stack"></div>
      </section>
      <section class="kanban-col">
        <div class="col-head"><h2>In Progress</h2><span id="count-doing" class="badge">0</span></div>
        <div id="col-doing" class="card-stack"></div>
      </section>
      <section class="kanban-col">
        <div class="col-head"><h2>Done</h2><span id="count-done" class="badge">0</span></div>
        <div id="col-done" class="card-stack"></div>
      </section>
    </main>
  </div>
  <script src="api.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""
    vendor_css = hr.extract_rich_oss_css(fw["css_text"], index_html, max_chars=1600).strip() + "\n"
    cols_css = "1fr" if is_mobile else "repeat(3, minmax(0, 1fr))"
    styles_css = f"""/* {fw['label']} Kanban Board */
:root {{
  --app-bg: {pal['bg']}; --app-surface: {pal['surface']}; --app-surface-alt: {pal['surface_alt']};
  --app-text: {pal['text']}; --app-muted: {pal['muted']}; --app-border: {pal['border']};
  --app-accent: {pal['accent']}; --app-danger-bg: {pal['danger_bg']}; --app-danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --app-bg: #0f172a; --app-surface: #1e293b; --app-surface-alt: #263348;
  --app-text: #f1f5f9; --app-muted: #94a3b8; --app-border: #334155;
}}
html[data-theme="light"] {{
  --app-bg: #f8fafc; --app-surface: #ffffff; --app-surface-alt: #f1f5f9;
  --app-text: #0f172a; --app-muted: #475569; --app-border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: var(--app-bg); color: var(--app-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: {'12px' if is_mobile else '13px'}; line-height: 1.4;
}}
body {{ padding: {pad}; }}
.app-shell {{ max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.topbar, .panel {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px; padding: 10px 14px;
}}
.topbar-actions, .toolbar-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--app-text); }}
.brand-sub {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.kanban-grid {{ display: grid; grid-template-columns: {cols_css}; gap: 10px; }}
.kanban-col {{
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px;
  padding: 10px; display: flex; flex-direction: column; gap: 8px; min-height: 180px;
}}
.col-head {{ display: flex; align-items: center; justify-content: space-between; }}
.col-head h2 {{ margin: 0; font-size: 13px; color: var(--app-text); }}
.card-stack {{ display: flex; flex-direction: column; gap: 8px; }}
.kanban-card {{
  background: var(--app-surface-alt); border: 1px solid var(--app-border); border-radius: 8px;
  padding: 8px; display: flex; flex-direction: column; gap: 6px;
}}
.card-meta {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
.prio-tag {{
  font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 999px;
  background: var(--app-accent); color: #ffffff;
}}
.card-actions {{ display: flex; gap: 6px; }}
.text-input, .select-input {{
  padding: 6px 10px; border-radius: 6px; border: 1px solid var(--app-border);
  background: var(--app-bg); color: var(--app-text); font-size: 13px;
}}
.text-input {{ flex: 1 1 180px; }}
.btn-primary, .btn-secondary, .btn-dismiss, .btn-advance, .btn-retreat {{
  padding: 4px 9px; border-radius: 6px; font-size: 11px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--app-border); background: var(--app-surface); color: var(--app-text);
}}
.btn-primary {{ background: var(--app-accent); color: #ffffff; border-color: var(--app-accent); }}
.error-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; border-radius: 8px; background: var(--app-danger-bg); color: var(--app-danger-fg);
  border: 1px solid var(--app-danger-fg); font-size: 13px; font-weight: 600;
}}
#error-banner[hidden] {{ display: none !important; }}
"""

    api_js = f"""(function () {{
  "use strict";
  const DB_KEY = "{prefix}_cards_db";
  const SEED = {seed_json};

  function readDb() {{
    try {{
      const raw = window.localStorage.getItem(DB_KEY);
      if (raw) {{
        const p = JSON.parse(raw);
        if (p && Array.isArray(p.cards)) return p;
      }}
    }} catch (_e) {{}}
    const init = {{ cards: SEED.map(function (c) {{ return Object.assign({{}}, c); }}) }};
    window.localStorage.setItem(DB_KEY, JSON.stringify(init));
    return init;
  }}

  function writeDb(db) {{
    window.localStorage.setItem(DB_KEY, JSON.stringify(db));
  }}

  function jsonResp(obj, status) {{
    return new Response(JSON.stringify(obj), {{
      status: status || 200,
      headers: {{ "Content-Type": "application/json" }}
    }});
  }}

  const origFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;
  window.fetch = async function (input, init) {{
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || "GET").toUpperCase();
    if (!url.startsWith("/api/")) {{
      return origFetch ? origFetch(input, init) : jsonResp({{ error: "not_found" }}, 404);
    }}
    const db = readDb();
    if (url === "/api/cards" && method === "GET") return jsonResp({{ cards: db.cards }});
    if (url === "/api/cards" && method === "POST") {{
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      const created = {{
        id: "kb-" + Date.now().toString(36),
        title: String(body.title || "").trim(),
        priority: String(body.priority || "medium"),
        col: "todo"
      }};
      db.cards.push(created);
      writeDb(db);
      return jsonResp({{ card: created }}, 201);
    }}
    if (url.startsWith("/api/cards/") && method === "PATCH") {{
      const id = decodeURIComponent(url.slice("/api/cards/".length));
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      const card = db.cards.find(function (c) {{ return c.id === id; }});
      if (!card) return jsonResp({{ error: "not_found" }}, 404);
      if (typeof body.col === "string") card.col = body.col;
      writeDb(db);
      return jsonResp({{ card: card }}, 200);
    }}
    return jsonResp({{ error: "unsupported_route" }}, 404);
  }};

  async function reqJson(url, opts) {{
    const res = await window.fetch(url, opts);
    const data = await res.json().catch(function () {{ return {{}}; }});
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }}

  window.KanbanApi = {{
    listCards: function () {{ return reqJson("/api/cards", {{ method: "GET" }}); }},
    createCard: function (payload) {{
      return reqJson("/api/cards", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
    }},
    moveCard: function (id, col) {{
      return reqJson("/api/cards/" + encodeURIComponent(id), {{
        method: "PATCH",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ col: col }})
      }});
    }}
  }};
}})();
"""

    app_js = f"""(function () {{
  "use strict";
  const PREFS_KEY = "{prefix}_kb_prefs";
  const COLS = ["todo", "doing", "done"];

  let state = {{
    theme: "{theme}",
    priorityFilter: "all",
    cards: []
  }};

  function loadPrefs() {{
    try {{
      const raw = window.localStorage.getItem(PREFS_KEY);
      if (!raw) return;
      const p = JSON.parse(raw);
      if (p && typeof p === "object") {{
        if (p.theme === "dark" || p.theme === "light") state.theme = p.theme;
        if (typeof p.priorityFilter === "string") state.priorityFilter = p.priorityFilter;
      }}
    }} catch (_e) {{}}
  }}

  function savePrefs() {{
    window.localStorage.setItem(PREFS_KEY, JSON.stringify({{
      theme: state.theme,
      priorityFilter: state.priorityFilter
    }}));
  }}

  function showError(msg) {{
    const b = document.getElementById("error-banner");
    const t = document.getElementById("error-text");
    if (t) t.textContent = msg;
    if (b) b.hidden = false;
  }}

  function hideError() {{
    const b = document.getElementById("error-banner");
    if (b) b.hidden = true;
  }}

  function applyTheme() {{
    document.documentElement.dataset.theme = state.theme;
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    const pf = document.getElementById("priority-filter");
    if (pf) pf.value = state.priorityFilter;
  }}

  function renderBoard() {{
    COLS.forEach(function (col) {{
      const stack = document.getElementById("col-" + col);
      const cnt = document.getElementById("count-" + col);
      if (!stack) return;
      stack.innerHTML = "";
      const list = state.cards.filter(function (c) {{
        if (c.col !== col) return false;
        if (state.priorityFilter !== "all" && c.priority !== state.priorityFilter) return false;
        return true;
      }});
      if (cnt) cnt.textContent = String(list.length);
      list.forEach(function (c) {{
        const el = document.createElement("article");
        el.className = "kanban-card";
        el.setAttribute("data-card-id", c.id);

        const title = document.createElement("div");
        title.className = "card-title";
        title.textContent = c.title;

        const meta = document.createElement("div");
        meta.className = "card-meta";
        const prio = document.createElement("span");
        prio.className = "prio-tag";
        prio.textContent = c.priority;
        const actions = document.createElement("div");
        actions.className = "card-actions";

        const ci = COLS.indexOf(c.col);
        if (ci > 0) {{
          const prevBtn = document.createElement("button");
          prevBtn.type = "button";
          prevBtn.className = "btn-retreat";
          prevBtn.textContent = "Back";
          prevBtn.addEventListener("click", function () {{ handleMove(c.id, COLS[ci - 1]); }});
          actions.appendChild(prevBtn);
        }}
        if (ci < COLS.length - 1) {{
          const nextBtn = document.createElement("button");
          nextBtn.type = "button";
          nextBtn.className = "btn-advance";
          nextBtn.textContent = "Next";
          nextBtn.addEventListener("click", function () {{ handleMove(c.id, COLS[ci + 1]); }});
          actions.appendChild(nextBtn);
        }}
        meta.appendChild(prio);
        meta.appendChild(actions);
        el.appendChild(title);
        el.appendChild(meta);
        stack.appendChild(el);
      }});
    }});
  }}

  async function handleMove(id, nextCol) {{
    hideError();
    const card = state.cards.find(function (c) {{ return c.id === id; }});
    if (!card) return;
    const prevCol = card.col;
    card.col = nextCol;
    renderBoard();
    try {{
      await window.KanbanApi.moveCard(id, nextCol);
    }} catch (err) {{
      card.col = prevCol;
      renderBoard();
      showError("Move failed: " + (err && err.message ? err.message : "error"));
    }}
  }}

  async function refresh() {{
    try {{
      const data = await window.KanbanApi.listCards();
      state.cards = Array.isArray(data.cards) ? data.cards : [];
      renderBoard();
    }} catch (err) {{
      showError("Load failed: " + (err && err.message ? err.message : "error"));
    }}
  }}

  function bindEvents() {{
    document.getElementById("theme-toggle").addEventListener("click", function () {{
      state.theme = state.theme === "dark" ? "light" : "dark";
      applyTheme();
      savePrefs();
    }});
    document.getElementById("error-dismiss").addEventListener("click", hideError);
    document.getElementById("priority-filter").addEventListener("change", function (e) {{
      state.priorityFilter = e.target.value;
      savePrefs();
      renderBoard();
    }});
    document.getElementById("card-form").addEventListener("submit", async function (e) {{
      e.preventDefault();
      hideError();
      const titleEl = document.getElementById("card-title");
      const prioEl = document.getElementById("card-priority");
      const title = titleEl.value.trim();
      if (!title) return;
      titleEl.value = "";
      try {{
        const res = await window.KanbanApi.createCard({{ title: title, priority: prioEl.value }});
        if (res && res.card) {{
          state.cards.push(res.card);
          renderBoard();
        }}
      }} catch (err) {{
        showError("Create failed: " + (err && err.message ? err.message : "error"));
      }}
    }});
  }}

  document.addEventListener("DOMContentLoaded", function () {{
    loadPrefs();
    applyTheme();
    bindEvents();
    refresh();
  }});
}})();
"""
    flipped = "light" if theme == "dark" else "dark"
    first_id = domain["cards"][0]["id"]
    pass1_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(90);
const bodyBg = getComputedStyle(document.body).backgroundColor;
checks.css_loaded = Boolean(bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)');
checks.initial_columns_populated = document.querySelectorAll('#col-todo .kanban-card').length === 1 && document.querySelectorAll('#col-doing .kanban-card').length === 1;

// Create a new card via POST /api/cards
document.getElementById('card-title').value = 'Ship WebRepoEnv v2';
document.getElementById('card-form').dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(60);
checks.create_card_ok = document.getElementById('col-todo').textContent.indexOf('Ship WebRepoEnv v2') !== -1;

// Move first seeded card from todo -> doing
const card0 = document.querySelector('#col-todo [data-card-id="{first_id}"]');
if (card0) card0.querySelector('.btn-advance').click();
await wait(60);
checks.move_card_ok = Boolean(document.querySelector('#col-doing [data-card-id="{first_id}"]'));

// Inject 503 failure on next move and verify rollback + error banner
const prevFetch = window.fetch.bind(window);
let failNext = true;
window.fetch = async function(u, init) {{
  if (failNext) {{
    failNext = false;
    return new Response(JSON.stringify({{ error: 'Conflict 503' }}), {{ status: 503, headers: {{ 'Content-Type': 'application/json' }} }});
  }}
  return prevFetch(u, init);
}};
const moved0 = document.querySelector('#col-doing [data-card-id="{first_id}"]');
if (moved0) moved0.querySelector('.btn-advance').click();
await wait(60);
const rolledBack = Boolean(document.querySelector('#col-doing [data-card-id="{first_id}"]'));
const bannerVis = !document.getElementById('error-banner').hidden;
checks.move_error_rollback_banner = Boolean(rolledBack && bannerVis);

document.getElementById('theme-toggle').click();
await wait(30);
return {{ checks }};
"""
    pass2_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(100);
checks.reload_created_card_persisted = document.getElementById('col-todo').textContent.indexOf('Ship WebRepoEnv v2') !== -1;
checks.reload_moved_card_persisted = Boolean(document.querySelector('#col-doing [data-card-id="{first_id}"]'));
checks.reload_theme_persisted = document.documentElement.dataset.theme === {json.dumps(flipped)};
return {{ checks }};
"""
    spec = (
        f"Kanban / Todo Board (`{domain['brand']}` — `{domain['subtitle']}`): "
        "3-column board (`#col-todo`, `#col-doing`, `#col-done`) with live counts, `#card-form` creation (`POST /api/cards`), "
        "optimistic column movement (`.btn-advance` / `.btn-retreat` -> `PATCH /api/cards/:id`) with 503 rollback + `#error-banner`, "
        "`#priority-filter`, `#theme-toggle`, and `localStorage` reload persistence."
    )
    return {
        "index.html": index_html,
        "styles.css": styles_css,
        "api.js": api_js,
        "app.js": app_js,
        "_vendor_css": vendor_css,
    }, pass1_js, pass2_js, spec


# ---------------------------------------------------------------------------
# Architecture 5: Settings + Live-Preview Editor
# ---------------------------------------------------------------------------

def _build_settings_live_preview(
    *, fw: dict[str, Any], domain: dict[str, Any], theme: str, width: int, height: int, accent_idx: int
) -> tuple[dict[str, str], str, str, str]:
    pal, is_mobile, pad = _base_css_vars(theme, accent_idx, width)
    fw_cls = fw["fw_classes"]
    prefix = domain["storage_prefix"]
    accent_opts = "\n".join(f'            <option value="{c}">{c}</option>' for c in domain["accents"])
    default_accent = domain["accents"][accent_idx % len(domain["accents"])]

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
      <div>
        <h1 class="brand-title">{domain['brand']}</h1>
        <p class="brand-sub">{domain['subtitle']}</p>
      </div>
      <div class="topbar-actions">
        <button id="ctrl-theme" type="button" class="btn-secondary {fw_cls}">{ 'Light' if theme == 'dark' else 'Dark' } Mode</button>
      </div>
    </header>

    <div id="error-banner" class="error-banner" role="alert" hidden>
      <span id="error-text"></span>
      <button id="error-dismiss" type="button" class="btn-dismiss">Dismiss</button>
    </div>

    <main class="studio-grid">
      <form id="editor-controls" class="panel">
        <h2>Controls</h2>
        <label class="field-label" for="ctrl-title">Card Title</label>
        <input id="ctrl-title" class="text-input" type="text" value="{domain['default_title']}" />
        <label class="field-label" for="ctrl-tagline">Tagline</label>
        <input id="ctrl-tagline" class="text-input" type="text" value="{domain['default_tagline']}" />
        <label class="field-label" for="ctrl-accent">Accent Swatch</label>
        <select id="ctrl-accent" class="select-input">
{accent_opts}
        </select>
        <label class="field-label" for="ctrl-radius">Corner Radius (<span id="radius-val">12</span>px)</label>
        <input id="ctrl-radius" type="range" min="4" max="24" value="12" />
        <div class="toolbar-row">
          <button id="btn-save-preset" type="submit" class="btn-primary {fw_cls}">Save Preset</button>
          <span id="preset-status" class="muted-copy"></span>
        </div>
      </form>

      <section id="preview-canvas" class="panel">
        <h2>Live Preview</h2>
        <article id="preview-card" class="preview-card">
          <span id="preview-badge" class="preview-badge">LIVE</span>
          <h3 id="preview-title" class="preview-title">{domain['default_title']}</h3>
          <p id="preview-tagline" class="preview-tagline">{domain['default_tagline']}</p>
        </article>
      </section>
    </main>
  </div>
  <script src="api.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""
    vendor_css = hr.extract_rich_oss_css(fw["css_text"], index_html, max_chars=1600).strip() + "\n"
    cols_css = "1fr" if is_mobile else "1fr 1fr"
    styles_css = f"""/* {fw['label']} Settings + Live-Preview Editor */
:root {{
  --app-bg: {pal['bg']}; --app-surface: {pal['surface']}; --app-surface-alt: {pal['surface_alt']};
  --app-text: {pal['text']}; --app-muted: {pal['muted']}; --app-border: {pal['border']};
  --preview-accent: {default_accent}; --preview-radius: 12px;
  --app-danger-bg: {pal['danger_bg']}; --app-danger-fg: {pal['danger_fg']};
}}
html[data-theme="dark"] {{
  --app-bg: #0f172a; --app-surface: #1e293b; --app-surface-alt: #263348;
  --app-text: #f1f5f9; --app-muted: #94a3b8; --app-border: #334155;
}}
html[data-theme="light"] {{
  --app-bg: #f8fafc; --app-surface: #ffffff; --app-surface-alt: #f1f5f9;
  --app-text: #0f172a; --app-muted: #475569; --app-border: #cbd5e1;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: var(--app-bg); color: var(--app-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: {'13px' if is_mobile else '14px'}; line-height: 1.4;
}}
body {{ padding: {pad}; }}
.app-shell {{ max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
.topbar {{
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px; padding: 10px 14px;
}}
.brand-title {{ margin: 0; font-size: 16px; font-weight: 700; color: var(--app-text); }}
.brand-sub {{ margin: 0; font-size: 12px; color: var(--app-muted); }}
.studio-grid {{ display: grid; grid-template-columns: {cols_css}; gap: 12px; }}
.panel {{
  background: var(--app-surface); border: 1px solid var(--app-border); border-radius: 10px;
  padding: 14px; display: flex; flex-direction: column; gap: 8px;
}}
.panel h2 {{ margin: 0; font-size: 14px; color: var(--app-text); }}
.field-label {{ font-size: 12px; font-weight: 600; color: var(--app-muted); }}
.text-input, .select-input {{
  padding: 6px 10px; border-radius: 6px; border: 1px solid var(--app-border);
  background: var(--app-bg); color: var(--app-text); font-size: 13px; width: 100%;
}}
.preview-card {{
  background: var(--app-surface-alt); border: 2px solid var(--preview-accent);
  border-radius: var(--preview-radius); padding: 16px; display: flex; flex-direction: column; gap: 8px;
}}
.preview-badge {{
  align-self: flex-start; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  background: var(--preview-accent); color: #ffffff;
}}
.preview-title {{ margin: 0; font-size: 17px; color: var(--app-text); }}
.preview-tagline {{ margin: 0; font-size: 13px; color: var(--app-muted); }}
.toolbar-row {{ display: flex; align-items: center; gap: 8px; margin-top: 6px; }}
.btn-primary, .btn-secondary, .btn-dismiss {{
  padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--app-border); background: var(--app-surface-alt); color: var(--app-text);
}}
.btn-primary {{ background: var(--preview-accent); color: #ffffff; border-color: var(--preview-accent); }}
.muted-copy {{ font-size: 12px; color: var(--app-muted); }}
.error-banner {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; border-radius: 8px; background: var(--app-danger-bg); color: var(--app-danger-fg);
  border: 1px solid var(--app-danger-fg); font-size: 13px; font-weight: 600;
}}
#error-banner[hidden] {{ display: none !important; }}
"""

    api_js = f"""(function () {{
  "use strict";
  const PRESET_KEY = "{prefix}_preset_db";

  function jsonResp(obj, status) {{
    return new Response(JSON.stringify(obj), {{
      status: status || 200,
      headers: {{ "Content-Type": "application/json" }}
    }});
  }}

  const origFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;
  window.fetch = async function (input, init) {{
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || "GET").toUpperCase();
    if (!url.startsWith("/api/")) {{
      return origFetch ? origFetch(input, init) : jsonResp({{ error: "not_found" }}, 404);
    }}
    if (url === "/api/presets" && method === "GET") {{
      const raw = window.localStorage.getItem(PRESET_KEY);
      return jsonResp({{ preset: raw ? JSON.parse(raw) : null }});
    }}
    if (url === "/api/presets" && method === "POST") {{
      const body = init && init.body ? JSON.parse(init.body) : {{}};
      window.localStorage.setItem(PRESET_KEY, JSON.stringify(body));
      return jsonResp({{ saved: true, preset: body }}, 200);
    }}
    return jsonResp({{ error: "unsupported_route" }}, 404);
  }};

  window.StudioApi = {{
    loadPreset: async function () {{
      const res = await window.fetch("/api/presets", {{ method: "GET" }});
      const data = await res.json().catch(function () {{ return {{}}; }});
      if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
      return data;
    }},
    savePreset: async function (preset) {{
      const res = await window.fetch("/api/presets", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(preset)
      }});
      const data = await res.json().catch(function () {{ return {{}}; }});
      if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
      return data;
    }}
  }};
}})();
"""

    app_js = f"""(function () {{
  "use strict";
  const STATE_KEY = "{prefix}_studio_state";

  let state = {{
    theme: "{theme}",
    title: "{domain['default_title']}",
    tagline: "{domain['default_tagline']}",
    accent: "{default_accent}",
    radius: 12
  }};

  function loadState() {{
    try {{
      const raw = window.localStorage.getItem(STATE_KEY);
      if (!raw) return;
      const s = JSON.parse(raw);
      if (s && typeof s === "object") {{
        if (s.theme === "dark" || s.theme === "light") state.theme = s.theme;
        if (typeof s.title === "string") state.title = s.title;
        if (typeof s.tagline === "string") state.tagline = s.tagline;
        if (typeof s.accent === "string") state.accent = s.accent;
        if (typeof s.radius === "number") state.radius = s.radius;
      }}
    }} catch (_e) {{}}
  }}

  function saveState() {{
    window.localStorage.setItem(STATE_KEY, JSON.stringify(state));
  }}

  function showError(msg) {{
    const b = document.getElementById("error-banner");
    const t = document.getElementById("error-text");
    if (t) t.textContent = msg;
    if (b) b.hidden = false;
  }}

  function hideError() {{
    const b = document.getElementById("error-banner");
    if (b) b.hidden = true;
  }}

  function applyPreview() {{
    document.documentElement.dataset.theme = state.theme;
    document.documentElement.style.setProperty("--preview-accent", state.accent);
    document.documentElement.style.setProperty("--preview-radius", state.radius + "px");
    const tBtn = document.getElementById("ctrl-theme");
    if (tBtn) tBtn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    document.getElementById("ctrl-title").value = state.title;
    document.getElementById("ctrl-tagline").value = state.tagline;
    document.getElementById("ctrl-accent").value = state.accent;
    document.getElementById("ctrl-radius").value = String(state.radius);
    document.getElementById("radius-val").textContent = String(state.radius);
    document.getElementById("preview-title").textContent = state.title;
    document.getElementById("preview-tagline").textContent = state.tagline;
  }}

  function bindEvents() {{
    document.getElementById("error-dismiss").addEventListener("click", hideError);
    document.getElementById("ctrl-theme").addEventListener("click", function () {{
      state.theme = state.theme === "dark" ? "light" : "dark";
      applyPreview();
      saveState();
    }});
    document.getElementById("ctrl-title").addEventListener("input", function (e) {{
      state.title = e.target.value;
      applyPreview();
      saveState();
    }});
    document.getElementById("ctrl-tagline").addEventListener("input", function (e) {{
      state.tagline = e.target.value;
      applyPreview();
      saveState();
    }});
    document.getElementById("ctrl-accent").addEventListener("change", function (e) {{
      state.accent = e.target.value;
      applyPreview();
      saveState();
    }});
    document.getElementById("ctrl-radius").addEventListener("input", function (e) {{
      state.radius = Number(e.target.value);
      applyPreview();
      saveState();
    }});
    document.getElementById("editor-controls").addEventListener("submit", async function (e) {{
      e.preventDefault();
      hideError();
      try {{
        await window.StudioApi.savePreset(state);
        saveState();
        document.getElementById("preset-status").textContent = "Preset Saved";
      }} catch (err) {{
        showError("Save failed: " + (err && err.message ? err.message : "error"));
      }}
    }});
  }}

  document.addEventListener("DOMContentLoaded", function () {{
    loadState();
    applyPreview();
    bindEvents();
  }});
}})();
"""
    flipped = "light" if theme == "dark" else "dark"
    alt_accent = domain["accents"][(accent_idx + 1) % len(domain["accents"])]
    pass1_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(80);
const bodyBg = getComputedStyle(document.body).backgroundColor;
checks.css_loaded = Boolean(bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)');

// Live title + radius + accent updates
const tIn = document.getElementById('ctrl-title');
tIn.value = 'Live Ops Card v9';
tIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
const rIn = document.getElementById('ctrl-radius');
rIn.value = '20';
rIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
const aIn = document.getElementById('ctrl-accent');
aIn.value = {json.dumps(alt_accent)};
aIn.dispatchEvent(new Event('change', {{ bubbles: true }}));
await wait(30);
checks.live_preview_title_sync = document.getElementById('preview-title').textContent === 'Live Ops Card v9';
checks.live_preview_css_vars = getComputedStyle(document.documentElement).getPropertyValue('--preview-radius').trim() === '20px';

// Save preset via POST /api/presets
document.getElementById('editor-controls').dispatchEvent(new Event('submit', {{ bubbles: true, cancelable: true }}));
await wait(60);
checks.preset_saved = document.getElementById('preset-status').textContent.indexOf('Saved') !== -1;

document.getElementById('ctrl-theme').click();
await wait(30);
checks.theme_toggled = document.documentElement.dataset.theme === {json.dumps(flipped)};
return {{ checks }};
"""
    pass2_js = f"""
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = {{}};
await wait(90);
checks.reload_title_persisted = document.getElementById('preview-title').textContent === 'Live Ops Card v9';
checks.reload_radius_persisted = document.getElementById('radius-val').textContent === '20';
checks.reload_theme_persisted = document.documentElement.dataset.theme === {json.dumps(flipped)};
return {{ checks }};
"""
    spec = (
        f"Settings + Live-Preview Editor (`{domain['brand']}` — `{domain['subtitle']}`): "
        "split-pane `#editor-controls` and `#preview-canvas` updating `#preview-title`, `#preview-tagline`, "
        "`--preview-accent`, and `--preview-radius` live on input/change, saving presets via `POST /api/presets`, "
        "toggling dark/light via `#ctrl-theme`, and persisting state in `localStorage` across reload."
    )
    return {
        "index.html": index_html,
        "styles.css": styles_css,
        "api.js": api_js,
        "app.js": app_js,
        "_vendor_css": vendor_css,
    }, pass1_js, pass2_js, spec


# ---------------------------------------------------------------------------
# Unified Builder & Compound Bug Injector Across All 5 Architectures
# ---------------------------------------------------------------------------

def build_architecture_workspace(
    *,
    architecture: str,
    fw: dict[str, Any],
    idx: int,
    theme: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    if architecture == "crud_dashboard":
        domain = w23c.DOMAINS[idx % len(w23c.DOMAINS)]
        default_route = "#/items" if idx % 2 == 0 else "#/overview"
        files = w23c.build_clean_app_files(
            fw=fw,
            domain=domain,
            theme=theme,
            width=width,
            height=height,
            default_route=default_route,
            accent_idx=idx,
        )
        pass1_js, pass2_js = w23c._build_pass1_and_pass2_scripts(theme, domain["seed_items"][0]["title"])
        spec = (
            f"CRUD Dashboard (`{domain['brand']}` — `{domain['subtitle']}`): "
            f"hash routes `#/overview`, `#/items`, `#/settings` (default `{default_route}`), optimistic `fetch` POST/DELETE "
            "with HTTP 503 rollback + `#error-banner`, `#theme-toggle`, and `localStorage` persistence across reload."
        )
        return {
            "architecture": architecture,
            "domain": domain,
            "files": files,
            "pass1_js": pass1_js,
            "pass2_js": pass2_js,
            "spec": spec,
            "expected_first_title": domain["seed_items"][0]["title"],
        }
    if architecture == "sortable_data_table":
        domain = TABLE_DOMAINS[idx % len(TABLE_DOMAINS)]
        files, p1, p2, spec = _build_sortable_table(
            fw=fw, domain=domain, theme=theme, width=width, height=height, accent_idx=idx
        )
        return {
            "architecture": architecture,
            "domain": domain,
            "files": files,
            "pass1_js": p1,
            "pass2_js": p2,
            "spec": spec,
            "expected_first_title": domain["rows"][0]["name"],
        }
    if architecture == "multistep_wizard":
        domain = WIZARD_DOMAINS[idx % len(WIZARD_DOMAINS)]
        files, p1, p2, spec = _build_multistep_wizard(
            fw=fw, domain=domain, theme=theme, width=width, height=height, accent_idx=idx
        )
        return {
            "architecture": architecture,
            "domain": domain,
            "files": files,
            "pass1_js": p1,
            "pass2_js": p2,
            "spec": spec,
            "expected_first_title": domain["default_name"],
        }
    if architecture == "kanban_board":
        domain = KANBAN_DOMAINS[idx % len(KANBAN_DOMAINS)]
        files, p1, p2, spec = _build_kanban_board(
            fw=fw, domain=domain, theme=theme, width=width, height=height, accent_idx=idx
        )
        return {
            "architecture": architecture,
            "domain": domain,
            "files": files,
            "pass1_js": p1,
            "pass2_js": p2,
            "spec": spec,
            "expected_first_title": domain["cards"][0]["title"],
        }
    if architecture == "settings_live_preview":
        domain = PREVIEW_DOMAINS[idx % len(PREVIEW_DOMAINS)]
        files, p1, p2, spec = _build_settings_live_preview(
            fw=fw, domain=domain, theme=theme, width=width, height=height, accent_idx=idx
        )
        return {
            "architecture": architecture,
            "domain": domain,
            "files": files,
            "pass1_js": p1,
            "pass2_js": p2,
            "spec": spec,
            "expected_first_title": domain["default_title"],
        }
    raise ValueError(f"Unknown architecture: {architecture!r}")


def inject_architecture_bug(
    architecture: str,
    gold_files: dict[str, str],
    domain: dict[str, Any],
    variant: int,
) -> tuple[dict[str, str], str, str]:
    """Inject realistic cross-file CSS + JS + optional runtime console.error bugs.

    Returns `(broken_files, bug_kind, bug_summary)`.
    """
    inject_console_err = (variant % 2 == 0)
    if architecture == "crud_dashboard":
        bug_kind = w23c.BUG_ARCHETYPES[variant % len(w23c.BUG_ARCHETYPES)]
        broken, report = w23c.inject_multifile_bug(gold_files, bug_kind, domain)
        if inject_console_err:
            broken["app.js"] = broken["app.js"].replace(
                "refreshFromServer();",
                "console.error('CrudSyncError: stale API token cache during initial bootstrap');\n    refreshFromServer();",
                1,
            )
            bug_kind = f"{bug_kind}+console_error"
            report += "\n3) Console error logged during app bootstrap (`CrudSyncError`)."
        return broken, bug_kind, report

    broken = dict(gold_files)
    css = broken["styles.css"]
    api = broken["api.js"]
    app = broken["app.js"]

    if architecture == "sortable_data_table":
        css = css.replace(".data-table th, .data-table td {", ".legacy-grid-table th, .legacy-grid-table td {")
        css = css.replace(".topbar {", ".topbar-old {")
        api = api.replace('method: "PATCH"', 'method: "POST"')
        app = app.replace("if (typeof va === \"number\" && typeof vb === \"number\") return (va - vb) * mult;", "return 0;")
        if inject_console_err:
            app = app.replace(
                "refreshRecords();",
                "console.error('TableSortError: comparator returned non-total order');\n    refreshRecords();",
                1,
            )
        bug_kind = "table_css_sort_and_patch_method" + ("+console_error" if inject_console_err else "")
        report = (
            "1) CSS selector regression: `.data-table` / `.topbar` renamed to `.legacy-grid-table` / `.topbar-old`.\n"
            "2) `api.js` sends `POST` instead of `PATCH` for status updates and `app.js` numeric comparator returns `0`."
        )
    elif architecture == "multistep_wizard":
        css = css.replace(".stepper-bar {", ".stepper-legacy {")
        css = css.replace(".wizard-step[hidden], #step-error[hidden], #btn-submit[hidden], #btn-next[hidden] { display: none !important; }", ".wizard-step { display: flex !important; }")
        app = app.replace("if (!validateStep(state.step)) return;", "/* validation skipped */")
        app = app.replace("window.localStorage.setItem(DRAFT_KEY, JSON.stringify(state));", "window.localStorage.setItem(DRAFT_KEY, state);")
        if inject_console_err:
            api = api.replace(
                'if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));',
                'if (!res.ok) { console.error("WizardProvisionError: unhandled HTTP " + res.status); return data; }',
                1,
            )
        bug_kind = "wizard_visibility_validation_and_draft" + ("+console_error" if inject_console_err else "")
        report = (
            "1) CSS hides/stepper break: `.wizard-step { display: flex !important; }` overrides `[hidden]` and `.stepper-bar` selector mismatched.\n"
            "2) `app.js` skips step-1 validation and writes raw `[object Object]` to `localStorage`."
        )
    elif architecture == "kanban_board":
        css = css.replace(".kanban-grid {", ".board-columns-old {")
        css = css.replace(".kanban-card {", ".task-tile-legacy {")
        api = api.replace('if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));', "/* missing error throw */")
        app = app.replace(
            'card.col = prevCol;\n      renderBoard();\n      showError("Move failed: " + (err && err.message ? err.message : "error"));',
            "/* rollback dropped */",
        )
        if inject_console_err:
            app = app.replace(
                "refresh();",
                "console.error('KanbanHydrateError: column state desynchronized');\n    refresh();",
                1,
            )
        bug_kind = "kanban_grid_and_move_rollback" + ("+console_error" if inject_console_err else "")
        report = (
            "1) CSS layout regression: `.kanban-grid` and `.kanban-card` selectors renamed to legacy names.\n"
            "2) `api.js` swallows non-2xx responses and `app.js` fails to roll back card column or show `#error-banner` on 503."
        )
    else:  # settings_live_preview
        css = css.replace(".studio-grid {", ".studio-pane-old {")
        css = css.replace(".preview-card {", ".preview-box-legacy {")
        app = app.replace('document.documentElement.style.setProperty("--preview-radius", state.radius + "px");', "/* radius css var dropped */")
        app = app.replace("window.localStorage.setItem(STATE_KEY, JSON.stringify(state));", "/* state save dropped */")
        if inject_console_err:
            app = app.replace(
                "bindEvents();",
                "console.error('StudioPreviewError: CSS custom property sync missing');\n    bindEvents();",
                1,
            )
        bug_kind = "studio_css_var_sync_and_persistence" + ("+console_error" if inject_console_err else "")
        report = (
            "1) CSS layout break: `.studio-grid` and `.preview-card` selectors mismatched in `styles.css`.\n"
            "2) `app.js` fails to sync `--preview-radius` CSS custom property and drops `localStorage` persistence."
        )

    broken["styles.css"] = css
    broken["api.js"] = api
    broken["app.js"] = app
    return broken, bug_kind, report
