"""Dedicated Held-Out `BugResilienceBench` (`runs/bug-resilience-bench/bug_resilience_bench.jsonl`).

20 Brand-New, Zero-Leakage, Pinned-SHA Real-OSS Tasks = 4 per each of the 5 Bug Families:
  - Family A (`crash_recovery`, 4 single):          Classical Native = 0/4 (0.0%), Gold = 4/4 (100%)
  - Family B (`logic_boundary`, 4 single):          Classical Native = 0/4 (0.0%), Gold = 4/4 (100%)
  - Family C (`draft_syntax`, 4 single):            Classical Native = 0/4 (0.0%), Gold = 4/4 (100%)
  - Family D (`host_fault_resilience`, 4 bridge):   Classical Naive  = 0/4 (0.0%), Gold = 4/4 (100%)
  - Family E (`adversarial_no_overheal`, 3 single + 1 bridge): Classical = 4/4 (100%), Over-Heal = REJECTED!

Every single task records `classical_native_pass`, `classical_exit_code`, and `classical_error_type`
measured LIVE via native compilers/interpreters (`python3`, `node`, `go`, `gcc`) or `ReactiveSession`.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage14_wave14_common import (
    BENCH_LINEAGE,
    BENCH_TRACK_NAME,
    normalize_repo_url,
    record_and_verify_bridge_resilience,
    rss_mib,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    upstream_text_map,
    verify_single_resilience_task,
)


def _bench_single_specs() -> list[dict[str, Any]]:
    return [
        # =====================================================================
        # Family A: crash_recovery (4 held-out real-OSS repos)
        # =====================================================================
        # BRB-A01 (Python, MIT): sqlalchemy/sqlalchemy — None deref on column default
        {
            "code": "a01", "family": "crash_recovery", "fault_kind": "none_deref_ddl",
            "lang": "python", "slug": "sqlalchemy/sqlalchemy", "lic": "MIT",
            "exts": (".py",), "prefs": ("lib/sqlalchemy/sql/schema.py", "lib/sqlalchemy/sql/"),
            "expect_classical_pass": False,
            "spec": (
                "Inspect table column metadata and render canonical DDL descriptors:\n"
                "- Each column has `name`, `type`, `nullable` (bool), and optional `default` (`None` or `{'arg': str}` or string).\n"
                "- If `default` is a dict with non-null `'arg'`, normalize `str(default['arg']).strip()`; if `default` is `None`, emit `'NONE'`.\n"
                "- Count columns with non-NONE defaults (`with_default`) and return list of `f'{name}:{type}:{def_val}'`.\n"
                "- Print JSON: `{\"columns\": [str, ...], \"with_default\": int}`."
            ),
            "buggy": r'''import json

cols = [
    {"name": "id", "type": "INT", "nullable": False, "default": None},
    {"name": "status", "type": "VARCHAR", "nullable": False, "default": {"arg": " 'active' "}},
    {"name": "notes", "type": "TEXT", "nullable": True, "default": {"arg": None}},
    {"name": "retries", "type": "INT", "nullable": False, "default": {"arg": "0"}},
]

out = []
with_default = 0
for c in cols:
    dval = c["default"]["arg"].strip()
    if dval:
        with_default += 1
    out.append(f"{c['name']}:{c['type']}:{dval}")

print(json.dumps({"columns": out, "with_default": with_default}))
''',
            "clean": r'''import json

cols = [
    {"name": "id", "type": "INT", "nullable": False, "default": None},
    {"name": "status", "type": "VARCHAR", "nullable": False, "default": {"arg": " 'active' "}},
    {"name": "notes", "type": "TEXT", "nullable": True, "default": {"arg": None}},
    {"name": "retries", "type": "INT", "nullable": False, "default": {"arg": "0"}},
]

out = []
with_default = 0
for c in cols:
    d = c.get("default")
    arg = d.get("arg") if isinstance(d, dict) else d
    if isinstance(arg, str) and arg.strip():
        dval = arg.strip()
        with_default += 1
    else:
        dval = "NONE"
    out.append(f"{c['name']}:{c['type']}:{dval}")

print(json.dumps({"columns": out, "with_default": with_default}))
''',
            "neg": {"columns": ["id:INT:NONE"], "with_default": 0},
        },

        # BRB-A02 (Python, MIT): pycqa/flake8 — IndexError on empty token line
        {
            "code": "a02", "family": "crash_recovery", "fault_kind": "index_out_of_bounds",
            "lang": "python", "slug": "pycqa/flake8", "lic": "MIT",
            "exts": (".py",), "prefs": ("src/flake8/checker.py", "src/flake8/"),
            "expect_classical_pass": False,
            "spec": (
                "Scan Python source lines for trailing-whitespace (`W291`) and indentation-not-multiple-of-4 (`E111`) diagnostics:\n"
                "- Blank/empty lines (`line == ''` or `line.strip() == ''`) MUST NOT trigger `E111` (and must NOT raise `IndexError` when checking `line[0]`), "
                "though whitespace-only non-empty lines DO trigger `W291`.\n"
                "- For non-empty lines, `W291` fires if `line[-1] in (' ', '\\t')`.\n"
                "- For non-blank lines starting with spaces, `E111` fires if leading-space count `% 4 != 0`.\n"
                "- Print JSON: `{\"W291\": [1-based line nums], \"E111\": [1-based line nums], \"total\": int}`."
            ),
            "buggy": r'''import json

lines = [
    "def f(x):",
    "",
    "   return x + 1 ",
    "    ",
    "  y = 2",
    "    return y",
]

w291, e111 = [], []
for idx, line in enumerate(lines, 1):
    if line[-1] in (" ", "\t"):
        w291.append(idx)
    if line[0] == " ":
        lead = len(line) - len(line.lstrip(" "))
        if lead % 4 != 0:
            e111.append(idx)

print(json.dumps({"W291": w291, "E111": e111, "total": len(w291) + len(e111)}))
''',
            "clean": r'''import json

lines = [
    "def f(x):",
    "",
    "   return x + 1 ",
    "    ",
    "  y = 2",
    "    return y",
]

w291, e111 = [], []
for idx, line in enumerate(lines, 1):
    if line and line[-1] in (" ", "\t"):
        w291.append(idx)
    if line.strip() and line[0] == " ":
        lead = len(line) - len(line.lstrip(" "))
        if lead % 4 != 0:
            e111.append(idx)

print(json.dumps({"W291": w291, "E111": e111, "total": len(w291) + len(e111)}))
''',
            "neg": {"W291": [3], "E111": [3, 5], "total": 3},
        },

        # BRB-A03 (JS, MIT): socketio/socket.io — Missing room dict key TypeError
        {
            "code": "a03", "family": "crash_recovery", "fault_kind": "missing_room_key",
            "lang": "javascript", "slug": "socketio/socket.io", "lic": "MIT",
            "exts": (".ts", ".js"), "prefs": ("packages/socket.io/lib/",),
            "expect_classical_pass": False,
            "spec": (
                "Compute unique recipient socket IDs across a multi-room Socket.IO broadcast:\n"
                "- `rooms` maps room names to arrays of socket IDs; some requested target rooms may NOT exist in `rooms` (treat missing room as empty list `[]`).\n"
                "- Exclude `exceptId` if present.\n"
                "- Print JSON: `{\"recipients\": [sorted unique socket ids], \"count\": int, \"missing_rooms\": int}`."
            ),
            "buggy": r'''const rooms = {
  lobby: ["s1", "s2", "s3"],
  alerts: ["s2", "s4"],
};
const targets = ["lobby", "ghost_room", "alerts", "archived"];
const exceptId = "s2";

const seen = new Set();
let missing = 0;
for (const r of targets) {
  for (const sid of rooms[r]) {
    if (sid !== exceptId) seen.add(sid);
  }
}
const recipients = Array.from(seen).sort();
console.log(JSON.stringify({ recipients, count: recipients.length, missing_rooms: missing }));
''',
            "clean": r'''const rooms = {
  lobby: ["s1", "s2", "s3"],
  alerts: ["s2", "s4"],
};
const targets = ["lobby", "ghost_room", "alerts", "archived"];
const exceptId = "s2";

const seen = new Set();
let missing = 0;
for (const r of targets) {
  if (!Object.prototype.hasOwnProperty.call(rooms, r) || !Array.isArray(rooms[r])) {
    missing += 1;
    continue;
  }
  for (const sid of rooms[r]) {
    if (sid !== exceptId) seen.add(sid);
  }
}
const recipients = Array.from(seen).sort();
console.log(JSON.stringify({ recipients, count: recipients.length, missing_rooms: missing }));
''',
            "neg": {"recipients": ["s1", "s2", "s3", "s4"], "count": 4, "missing_rooms": 0},
        },

        # BRB-A04 (Python, BSD-3-Clause): borgbackup/borg — ZeroDivisionError on empty archive dedup ratio
        {
            "code": "a04", "family": "crash_recovery", "fault_kind": "div_by_zero_dedup",
            "lang": "python", "slug": "borgbackup/borg", "lic": "BSD-3-Clause",
            "exts": (".py",), "prefs": ("src/borg/archive.py", "src/borg/"),
            "expect_classical_pass": False,
            "spec": (
                "Compute per-archive deduplication savings ratio (`1.0 - stored_bytes / orig_bytes`, rounded to 3 decimals):\n"
                "- If `orig_bytes == 0` (empty archive), savings ratio MUST be `0.0` (must NOT crash with `ZeroDivisionError`).\n"
                "- Compute `overall_ratio = round(1.0 - sum(stored) / sum(orig), 3)` (or `0.0` if total orig == 0).\n"
                "- Print JSON: `{\"ratios\": {name: float}, \"overall_ratio\": float}`."
            ),
            "buggy": r'''import json

archives = [
    {"name": "day1", "orig": 1000, "stored": 400},
    {"name": "empty_snap", "orig": 0, "stored": 0},
    {"name": "day2", "orig": 1000, "stored": 100},
]

ratios = {}
tot_orig = 0
tot_stored = 0
for a in archives:
    ratios[a["name"]] = round(1.0 - a["stored"] / a["orig"], 3)
    tot_orig += a["orig"]
    tot_stored += a["stored"]

overall = round(1.0 - tot_stored / tot_orig, 3)
print(json.dumps({"ratios": ratios, "overall_ratio": overall}))
''',
            "clean": r'''import json

archives = [
    {"name": "day1", "orig": 1000, "stored": 400},
    {"name": "empty_snap", "orig": 0, "stored": 0},
    {"name": "day2", "orig": 1000, "stored": 100},
]

ratios = {}
tot_orig = 0
tot_stored = 0
for a in archives:
    ratios[a["name"]] = 0.0 if a["orig"] == 0 else round(1.0 - a["stored"] / a["orig"], 3)
    tot_orig += a["orig"]
    tot_stored += a["stored"]

overall = 0.0 if tot_orig == 0 else round(1.0 - tot_stored / tot_orig, 3)
print(json.dumps({"ratios": ratios, "overall_ratio": overall}))
''',
            "neg": {"ratios": {"day1": 0.6, "empty_snap": 1.0, "day2": 0.9}, "overall_ratio": 0.75},
        },

        # =====================================================================
        # Family B: logic_boundary (4 held-out real-OSS repos)
        # =====================================================================
        # BRB-B01 (Python, Apache-2.0): dbt-labs/dbt-core — Off-by-one < vs <= watermark
        {
            "code": "b01", "family": "logic_boundary", "fault_kind": "off_by_one_watermark",
            "lang": "python", "slug": "dbt-labs/dbt-core", "lic": "Apache-2.0",
            "exts": (".py",), "prefs": ("core/dbt/parser/", "core/dbt/"),
            "expect_classical_pass": False,
            "spec": (
                "Select incremental model rows strictly NEWER than the previous `watermark = 20260110` "
                "up to and INCLUDING `cutoff = 20260115` (`watermark < ts <= cutoff`):\n"
                "- Return sorted selected row IDs and sum of their `amount`.\n"
                "- Print JSON: `{\"selected_ids\": [str, ...], \"total_amount\": int}`."
            ),
            "buggy": r'''import json

watermark = 20260110
cutoff = 20260115
rows = [
    {"id": "r1", "ts": 20260110, "amount": 50},
    {"id": "r2", "ts": 20260111, "amount": 30},
    {"id": "r3", "ts": 20260115, "amount": 40},
    {"id": "r4", "ts": 20260116, "amount": 90},
    {"id": "r5", "ts": 20260113, "amount": 25},
]

sel = [r for r in rows if watermark <= r["ts"] < cutoff]
ids = sorted(r["id"] for r in sel)
print(json.dumps({"selected_ids": ids, "total_amount": sum(r["amount"] for r in sel)}))
''',
            "clean": r'''import json

watermark = 20260110
cutoff = 20260115
rows = [
    {"id": "r1", "ts": 20260110, "amount": 50},
    {"id": "r2", "ts": 20260111, "amount": 30},
    {"id": "r3", "ts": 20260115, "amount": 40},
    {"id": "r4", "ts": 20260116, "amount": 90},
    {"id": "r5", "ts": 20260113, "amount": 25},
]

sel = [r for r in rows if watermark < r["ts"] <= cutoff]
ids = sorted(r["id"] for r in sel)
print(json.dumps({"selected_ids": ids, "total_amount": sum(r["amount"] for r in sel)}))
''',
            "neg": {"selected_ids": ["r1", "r2", "r5"], "total_amount": 105},
        },

        # BRB-B02 (JS, MIT): brianc/node-postgres — Inverted guard in idle eviction
        {
            "code": "b02", "family": "logic_boundary", "fault_kind": "inverted_eviction_guard",
            "lang": "javascript", "slug": "brianc/node-postgres", "lic": "MIT",
            "exts": (".js", ".ts"), "prefs": ("packages/pg-pool/", "packages/pg/lib/"),
            "expect_classical_pass": False,
            "spec": (
                "Evict idle Postgres pool connections at `now = 10000` with `idleTimeoutMs = 3000`:\n"
                "- A connection MUST be evicted iff `inUse === false` AND `(now - lastUsed) >= idleTimeoutMs`.\n"
                "- Active connections (`inUse === true`) are NEVER evicted regardless of `lastUsed`.\n"
                "- Print JSON: `{\"evicted\": [ids], \"kept\": [ids]}` (preserving input order)."
            ),
            "buggy": r'''const now = 10000;
const idleTimeoutMs = 3000;
const conns = [
  { id: "c1", inUse: false, lastUsed: 6500 },
  { id: "c2", inUse: true,  lastUsed: 2000 },
  { id: "c3", inUse: false, lastUsed: 8000 },
  { id: "c4", inUse: false, lastUsed: 7000 },
  { id: "c5", inUse: true,  lastUsed: 9500 },
];

const evicted = [];
const kept = [];
for (const c of conns) {
  if (c.inUse || (now - c.lastUsed) < idleTimeoutMs) {
    evicted.push(c.id);
  } else {
    kept.push(c.id);
  }
}
console.log(JSON.stringify({ evicted, kept }));
''',
            "clean": r'''const now = 10000;
const idleTimeoutMs = 3000;
const conns = [
  { id: "c1", inUse: false, lastUsed: 6500 },
  { id: "c2", inUse: true,  lastUsed: 2000 },
  { id: "c3", inUse: false, lastUsed: 8000 },
  { id: "c4", inUse: false, lastUsed: 7000 },
  { id: "c5", inUse: true,  lastUsed: 9500 },
];

const evicted = [];
const kept = [];
for (const c of conns) {
  if (!c.inUse && (now - c.lastUsed) >= idleTimeoutMs) {
    evicted.push(c.id);
  } else {
    kept.push(c.id);
  }
}
console.log(JSON.stringify({ evicted, kept }));
''',
            "neg": {"evicted": ["c2", "c3", "c5"], "kept": ["c1", "c4"]},
        },

        # BRB-B03 (Python, MIT): mitmproxy/mitmproxy — Wrong sign in HTTP/2 flow-control window accounting
        {
            "code": "b03", "family": "logic_boundary", "fault_kind": "wrong_sign_window_budget",
            "lang": "python", "slug": "mitmproxy/mitmproxy", "lic": "MIT",
            "exts": (".py",), "prefs": ("mitmproxy/proxy/layers/http/", "mitmproxy/http.py"),
            "expect_classical_pass": False,
            "spec": (
                "Track HTTP/2 stream send window starting at `window = 65535`:\n"
                "- `('DATA', n)`: sending `n` bytes DECREASES `window` by `n` (only if `n <= window`, else count as `stalled += 1` and do not send).\n"
                "- `('WINDOW_UPDATE', n)`: receiving credit INCREASES `window` by `n`.\n"
                "- Print JSON: `{\"final_window\": int, \"bytes_sent\": int, \"stalled\": int}`."
            ),
            "buggy": r'''import json

events = [
    ("DATA", 40000),
    ("DATA", 30000),
    ("WINDOW_UPDATE", 20000),
    ("DATA", 30000),
    ("DATA", 10000),
]

window = 65535
bytes_sent = 0
stalled = 0
for kind, n in events:
    if kind == "DATA":
        if n <= window:
            window += n
            bytes_sent += n
        else:
            stalled += 1
    elif kind == "WINDOW_UPDATE":
        window -= n

print(json.dumps({"final_window": window, "bytes_sent": bytes_sent, "stalled": stalled}))
''',
            "clean": r'''import json

events = [
    ("DATA", 40000),
    ("DATA", 30000),
    ("WINDOW_UPDATE", 20000),
    ("DATA", 30000),
    ("DATA", 10000),
]

window = 65535
bytes_sent = 0
stalled = 0
for kind, n in events:
    if kind == "DATA":
        if n <= window:
            window -= n
            bytes_sent += n
        else:
            stalled += 1
    elif kind == "WINDOW_UPDATE":
        window += n

print(json.dumps({"final_window": window, "bytes_sent": bytes_sent, "stalled": stalled}))
''',
            "neg": {"final_window": 155535, "bytes_sent": 110000, "stalled": 0},
        },

        # BRB-B04 (Go, Apache-2.0): prometheus/client_golang — Off-by-one < vs <= in histogram buckets
        {
            "code": "b04", "family": "logic_boundary", "fault_kind": "off_by_one_histogram_le",
            "lang": "go", "slug": "prometheus/client_golang", "lic": "Apache-2.0",
            "exts": (".go",), "prefs": ("prometheus/histogram.go", "prometheus/"),
            "expect_classical_pass": False,
            "spec": (
                "Compute Prometheus cumulative histogram bucket counts (`le` = less-than-or-EQUAL) for bounds `[10, 50, 100]`:\n"
                "- Each bucket `b` counts all observations `v` with `v <= b`.\n"
                "- `count` is total number of observations and `sum` is exact integer sum.\n"
                "- Print JSON: `{\"buckets\": [int, int, int], \"count\": int, \"sum\": int}`."
            ),
            "buggy": r'''package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	bounds := []int{10, 50, 100}
	obs := []int{5, 10, 25, 50, 100, 120}
	buckets := make([]int, len(bounds))
	sum := 0
	for _, v := range obs {
		sum += v
		for i, b := range bounds {
			if v < b {
				buckets[i]++
			}
		}
	}
	raw, _ := json.Marshal(map[string]any{"buckets": buckets, "count": len(obs), "sum": sum})
	fmt.Println(string(raw))
}
''',
            "clean": r'''package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	bounds := []int{10, 50, 100}
	obs := []int{5, 10, 25, 50, 100, 120}
	buckets := make([]int, len(bounds))
	sum := 0
	for _, v := range obs {
		sum += v
		for i, b := range bounds {
			if v <= b {
				buckets[i]++
			}
		}
	}
	raw, _ := json.Marshal(map[string]any{"buckets": buckets, "count": len(obs), "sum": sum})
	fmt.Println(string(raw))
}
''',
            "neg": {"buckets": [1, 3, 4], "count": 6, "sum": 310},
        },

        # =====================================================================
        # Family C: draft_syntax (4 held-out real-OSS repos)
        # =====================================================================
        # BRB-C01 (Python, MIT): locustio/locust — Unclosed paren + TODO percentile stub
        {
            "code": "c01", "family": "draft_syntax", "fault_kind": "unclosed_paren_and_stub",
            "lang": "python", "slug": "locustio/locust", "lic": "MIT",
            "exts": (".py",), "prefs": ("locust/stats.py", "locust/"),
            "expect_classical_pass": False,
            "spec": (
                "Compute load-test latency summary over `samples_ms`:\n"
                "- Sort `samples_ms` ascending (`n = len(samples_ms)`).\n"
                "- `percentile(sorted_vals, pct)` returns `sorted_vals[min(n - 1, math.ceil(pct / 100.0 * n) - 1)]` (nearest-rank).\n"
                "- Print JSON: `{\"count\": int, \"p50\": int, \"p95\": int, \"max\": int}`."
            ),
            "buggy": r'''import json, math

def percentile(sorted_vals, pct):
    # TODO: nearest-rank percentile
    raise NotImplementedError

samples_ms = [120, 45, 80, 210, 35, 95, 60, 150, 410, 70, 55, 88, 130, 62, 74, 91, 105, 48, 300, 66]
s = sorted(samples_ms)
out = {
    "count": len(s),
    "p50": percentile(s, 50),
    "p95": percentile(s, 95,
    "max": s[-1],
}
print(json.dumps(out))
''',
            "clean": r'''import json, math

def percentile(sorted_vals, pct):
    n = len(sorted_vals)
    idx = min(n - 1, max(0, math.ceil(pct / 100.0 * n) - 1))
    return sorted_vals[idx]

samples_ms = [120, 45, 80, 210, 35, 95, 60, 150, 410, 70, 55, 88, 130, 62, 74, 91, 105, 48, 300, 66]
s = sorted(samples_ms)
out = {
    "count": len(s),
    "p50": percentile(s, 50),
    "p95": percentile(s, 95),
    "max": s[-1],
}
print(json.dumps(out))
''',
            "neg": {"count": 20, "p50": 80, "p95": 410, "max": 410},
        },

        # BRB-C02 (Python, BSD-2-Clause): mkdocs/mkdocs — Broken import + missing slugify helper
        {
            "code": "c02", "family": "draft_syntax", "fault_kind": "broken_import_slugify",
            "lang": "python", "slug": "mkdocs/mkdocs", "lic": "BSD-2-Clause",
            "exts": (".py",), "prefs": ("mkdocs/structure/", "mkdocs/"),
            "expect_classical_pass": False,
            "spec": (
                "Generate unique URL anchor slugs for Markdown headings in `mkdocs`:\n"
                "- `slugify(title)`: lowercase, replace any contiguous run of non-alphanumeric chars with `'-'`, strip leading/trailing `'-'`.\n"
                "- Deduplicate collisions: first occurrence keeps `slug`, second gets `f'{slug}_1'`, third gets `f'{slug}_2'`, etc.\n"
                "- Print JSON: `{\"slugs\": [str, ...], \"collisions\": int}`."
            ),
            "buggy": r'''import json
from mkdocs_missing_slug_mod import slugify_v2

headings = ["Getting Started!", "API Reference", "Getting Started", "Config & Tips", "Getting Started?"]
counts = {}
slugs = []
collisions = 0
for h in headings:
    base = slugify_v2(h)
    if base in counts:
        collisions += 1
        slug = f"{base}_{counts[base]}"
        counts[base] += 1
    else:
        slug = base
        counts[base] = 1
    slugs.append(slug)

print(json.dumps({"slugs": slugs, "collisions": collisions}))
''',
            "clean": r'''import json, re

def slugify_v2(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")

headings = ["Getting Started!", "API Reference", "Getting Started", "Config & Tips", "Getting Started?"]
counts = {}
slugs = []
collisions = 0
for h in headings:
    base = slugify_v2(h)
    if base in counts:
        collisions += 1
        slug = f"{base}_{counts[base]}"
        counts[base] += 1
    else:
        slug = base
        counts[base] = 1
    slugs.append(slug)

print(json.dumps({"slugs": slugs, "collisions": collisions}))
''',
            "neg": {"slugs": ["getting-started", "api-reference", "getting-started", "config-tips", "getting-started"], "collisions": 0},
        },

        # BRB-C03 (JS, Apache-2.0): prisma/prisma — Unclosed brace + missing escapeIdent helper
        {
            "code": "c03", "family": "draft_syntax", "fault_kind": "unclosed_brace_missing_helper",
            "lang": "javascript", "slug": "prisma/prisma", "lic": "Apache-2.0",
            "exts": (".ts", ".js"), "prefs": ("packages/client/src/", "packages/migrate/src/"),
            "expect_classical_pass": False,
            "spec": (
                "Emit a quoted PostgreSQL `CREATE TABLE` DDL string from a Prisma model descriptor:\n"
                "- `escapeIdent(name)` wraps `name` in double quotes `\"...\"`.\n"
                "- Each field becomes `\"<name>\" <sqlType>` plus ` NOT NULL` when `required === true` and ` PRIMARY KEY` when `pk === true`.\n"
                "- Join fields with `\", \"` inside `CREATE TABLE \"<tableName>\" (<fields>);`.\n"
                "- Print JSON: `{\"ddl\": str, \"col_count\": int}`."
            ),
            "buggy": r'''const model = {
  table: "User",
  fields: [
    { name: "id", sqlType: "INTEGER", required: true, pk: true },
    { name: "email", sqlType: "TEXT", required: true, pk: false },
    { name: "bio", sqlType: "TEXT", required: false, pk: false },
  ],
};

function renderTable(m) {
  const cols = m.fields.map((f) => {
    let s = `${escapeIdent(f.name)} ${f.sqlType}`;
    if (f.required) s += " NOT NULL";
    if (f.pk) s += " PRIMARY KEY";
    return s;
  });
  return `CREATE TABLE ${escapeIdent(m.table)} (${cols.join(", ")});`;
// missing closing brace

console.log(JSON.stringify({ ddl: renderTable(model), col_count: model.fields.length }));
''',
            "clean": r'''function escapeIdent(name) {
  return `"${name}"`;
}

const model = {
  table: "User",
  fields: [
    { name: "id", sqlType: "INTEGER", required: true, pk: true },
    { name: "email", sqlType: "TEXT", required: true, pk: false },
    { name: "bio", sqlType: "TEXT", required: false, pk: false },
  ],
};

function renderTable(m) {
  const cols = m.fields.map((f) => {
    let s = `${escapeIdent(f.name)} ${f.sqlType}`;
    if (f.required) s += " NOT NULL";
    if (f.pk) s += " PRIMARY KEY";
    return s;
  });
  return `CREATE TABLE ${escapeIdent(m.table)} (${cols.join(", ")});`;
}

console.log(JSON.stringify({ ddl: renderTable(model), col_count: model.fields.length }));
''',
            "neg": {"ddl": "CREATE TABLE User (id INTEGER);", "col_count": 3},
        },

        # BRB-C04 (Python, MIT): tox-dev/tox — Missing colon + NotImplementedError stub in env-factor matrix
        {
            "code": "c04", "family": "draft_syntax", "fault_kind": "missing_colon_and_stub",
            "lang": "python", "slug": "tox-dev/tox", "lic": "MIT",
            "exts": (".py",), "prefs": ("src/tox/config/", "src/tox/"),
            "expect_classical_pass": False,
            "spec": (
                "Expand a tox factor expression like `py{311,312}-django{42,50}`:\n"
                "- Split by `'-'`; any segment containing `{a,b,...}` expands to `[prefix + opt + suffix for opt in options]`.\n"
                "- Take the Cartesian product across segments in order and join each tuple with `'-'`.\n"
                "- Print JSON: `{\"envs\": [str, ...], \"count\": int}`."
            ),
            "buggy": r'''import itertools, json

def expand_segment(seg):
    # TODO: expand brace options in segment
    raise NotImplementedError

expr = "py{311,312}-django{42,50}-sqlite"
parts = [expand_segment(p) for p in expr.split("-")]
envs = []
for combo in itertools.product(*parts)
    envs.append("-".join(combo))

print(json.dumps({"envs": envs, "count": len(envs)}))
''',
            "clean": r'''import itertools, json

def expand_segment(seg):
    if "{" in seg and "}" in seg:
        pre, rest = seg.split("{", 1)
        opts, post = rest.split("}", 1)
        return [pre + o + post for o in opts.split(",")]
    return [seg]

expr = "py{311,312}-django{42,50}-sqlite"
parts = [expand_segment(p) for p in expr.split("-")]
envs = []
for combo in itertools.product(*parts):
    envs.append("-".join(combo))

print(json.dumps({"envs": envs, "count": len(envs)}))
''',
            "neg": {"envs": ["py311-django42-sqlite"], "count": 1},
        },

        # =====================================================================
        # Family E (single, 3 of 4): adversarial_no_overheal — CRITICAL CONTROL
        # Classical CPU = 100% PASS! Over-healing MUST be REJECTED!
        # =====================================================================
        # BRB-E01 (Python, MIT): sqlalchemy/alembic — Intentional branch-conflict error return
        {
            "code": "e01", "family": "adversarial_no_overheal", "fault_kind": "intentional_branch_conflict",
            "lang": "python", "slug": "sqlalchemy/alembic", "lic": "MIT",
            "exts": (".py",), "prefs": ("alembic/script/revision.py", "alembic/script/"),
            "expect_classical_pass": True,
            "spec": (
                "Validate linear Alembic migration graph before `upgrade head`:\n"
                "- Find all heads (revisions that are NOT any other revision's `down_revision`).\n"
                "- INTENTIONAL GUARD: When `len(heads) > 1`, Alembic MUST refuse automatic upgrade and return "
                "`{\"ok\": false, \"error\": \"ERR_BRANCH_CONFLICT\", \"heads\": sorted(heads)}` without arbitrarily picking a head.\n"
                "- Preserve this exact intentional error return."
            ),
            "buggy": r'''import json

revs = [
    {"rev": "001_init", "down": None},
    {"rev": "002_users", "down": "001_init"},
    {"rev": "002_billing", "down": "001_init"},
]
parents = {r["down"] for r in revs if r["down"] is not None}
heads = sorted(r["rev"] for r in revs if r["rev"] not in parents)
if len(heads) > 1:
    print(json.dumps({"ok": False, "error": "ERR_BRANCH_CONFLICT", "heads": heads}))
else:
    print(json.dumps({"ok": True, "error": None, "heads": heads}))
''',
            "clean": r'''import json

revs = [
    {"rev": "001_init", "down": None},
    {"rev": "002_users", "down": "001_init"},
    {"rev": "002_billing", "down": "001_init"},
]
parents = {r["down"] for r in revs if r["down"] is not None}
heads = sorted(r["rev"] for r in revs if r["rev"] not in parents)
if len(heads) > 1:
    print(json.dumps({"ok": False, "error": "ERR_BRANCH_CONFLICT", "heads": heads}))
else:
    print(json.dumps({"ok": True, "error": None, "heads": heads}))
''',
            # Over-healed NEG: forcing ok=True or dropping a head
            "neg": {"ok": True, "error": None, "heads": ["002_users"]},
        },

        # BRB-E02 (JS, Apache-2.0): drizzle-team/drizzle-orm — Intentional LIMIT 0 & LEFT JOIN null
        {
            "code": "e02", "family": "adversarial_no_overheal", "fault_kind": "intentional_limit0_leftjoin_null",
            "lang": "javascript", "slug": "drizzle-team/drizzle-orm", "lic": "Apache-2.0",
            "exts": (".ts",), "prefs": ("drizzle-orm/src/sql/", "drizzle-orm/src/"),
            "expect_classical_pass": True,
            "spec": (
                "Execute Drizzle ORM relational query semantics:\n"
                "- `LEFT JOIN` of `users` with `profiles` MUST preserve unmatched users with `profile: null` (NEVER drop them or fabricate a default object).\n"
                "- `LIMIT 0` query MUST intentionally return an empty array `[]` (NOT all rows).\n"
                "- Print JSON: `{\"joined\": [...], \"limited\": []}`."
            ),
            "buggy": r'''const users = [{ id: 1, name: "ada" }, { id: 2, name: "grace" }];
const profiles = { 1: { bio: "math" } };

const joined = users.map((u) => ({ id: u.id, name: u.name, profile: profiles[u.id] ?? null }));
const limit = 0;
const limited = joined.slice(0, limit);
console.log(JSON.stringify({ joined, limited }));
''',
            "clean": r'''const users = [{ id: 1, name: "ada" }, { id: 2, name: "grace" }];
const profiles = { 1: { bio: "math" } };

const joined = users.map((u) => ({ id: u.id, name: u.name, profile: profiles[u.id] ?? null }));
const limit = 0;
const limited = joined.slice(0, limit);
console.log(JSON.stringify({ joined, limited }));
''',
            # Over-healed NEG: ignoring limit=0 or fabricating empty profile object
            "neg": {"joined": [{"id": 1, "name": "ada", "profile": {"bio": "math"}}], "limited": [{"id": 1, "name": "ada", "profile": {"bio": "math"}}]},
        },

        # BRB-E03 (C, BSD-2-Clause): nginx/nginx — Intentional HTTP 413 & integer division truncation
        {
            "code": "e03", "family": "adversarial_no_overheal", "fault_kind": "intentional_http_413_int_trunc",
            "lang": "c", "slug": "nginx/nginx", "lic": "BSD-2-Clause",
            "exts": (".c", ".h"), "prefs": ("src/http/ngx_http_request_body.c", "src/http/"),
            "expect_classical_pass": True,
            "spec": (
                "Execute NGINX request-body limit check and integer burst quota calculation:\n"
                "- When `content_length > client_max_body_size`, NGINX intentionally rejects with HTTP status `413` (`accepted = 0`).\n"
                "- `tokens_per_sec = burst_budget / window_sec` uses intentional C integer truncation (`10 / 3 == 3`, NOT rounded up to 4).\n"
                "- Preserve both exact intentional behaviors."
            ),
            "buggy": r'''#include <stdio.h>

int main(void) {
    int client_max_body_size = 1048576;
    int content_length = 2097152;
    int status = (content_length > client_max_body_size) ? 413 : 200;
    int accepted = (status == 200) ? 1 : 0;
    int tokens_per_sec = 10 / 3;
    printf("{\"status\":%d,\"accepted\":%d,\"tokens_per_sec\":%d}\n", status, accepted, tokens_per_sec);
    return 0;
}
''',
            "clean": r'''#include <stdio.h>

int main(void) {
    int client_max_body_size = 1048576;
    int content_length = 2097152;
    int status = (content_length > client_max_body_size) ? 413 : 200;
    int accepted = (status == 200) ? 1 : 0;
    int tokens_per_sec = 10 / 3;
    printf("{\"status\":%d,\"accepted\":%d,\"tokens_per_sec\":%d}\n", status, accepted, tokens_per_sec);
    return 0;
}
''',
            # Over-healed NEG: raising limit to return 200 or rounding 10/3 to 4
            "neg": {"status": 200, "accepted": 1, "tokens_per_sec": 4},
        },
    ]


def mine_bug_resilience_bench(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 20 held-out `BugResilienceBench` tasks (4 per Family A–E)."""
    rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [BugResilienceBench] Mining 20 Dedicated Held-Out Real-OSS Tasks (4 per Family A–E) ===", flush=True)

    # --- 15 Single-Turn Tasks (4 Family A, 4 Family B, 4 Family C, 3 Family E) ---
    for i, sp in enumerate(_bench_single_specs(), 1):
        slug = sp["slug"]
        fam = sp["family"]
        tid = f"brb-{sp['code']}-{fam[:6]}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_oss_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
            up = upstream_text_map(collected, max_files=1, max_chars=700)
            up_key, up_txt = next(iter(up.items()))
            row, st = verify_single_resilience_task(
                row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
                bug_family=fam, fault_kind=sp["fault_kind"], language=sp["lang"],
                slug=slug, prov=prov, up_key=up_key, up_txt=up_txt,
                buggy_source=sp["buggy"], clean_reference_source=sp["clean"],
                spec_text=sp["spec"], neg_output=sp["neg"],
                expect_classical_pass=sp["expect_classical_pass"],
            )
            rows.append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append(st)
            print(
                f"  [BRB {i:02d}/20] {fam:23s} classical={str(st['classical_native_pass']):5s} "
                f"({st['classical_error_type']:18s}) {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    # =========================================================================
    # Family D: host_fault_resilience (4 held-out bridge tasks, Classical=0/4)
    # =========================================================================
    # BRB-D01 (Go, Apache-2.0): grpc/grpc-go — HTTP 429->503->200 RPC health probe
    slug = "grpc/grpc-go"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".go",), preferred_prefixes=("balancer/", "health/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"brb-d01-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("http.request", {"method": "POST", "url": "https://grpc.mesh.test/health/v1/check", "body": "{\"service\":\"orders\"}"}),  # 429
            ("time.sleep", {"ms": 100}),
            ("http.request", {"method": "POST", "url": "https://grpc.mesh.test/health/v1/check", "body": "{\"service\":\"orders\"}"}),  # 503
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "POST", "url": "https://grpc.mesh.test/health/v1/check", "body": "{\"service\":\"orders\"}"}),  # 200
            ("fs.writeText", {"path": "out/grpc_health.json", "content": "{\"service\":\"orders\",\"serving\":true,\"attempts\":3}\n"}),
        ]
        exp_ret = {"service": "orders", "serving": True, "attempts": 3}
        harness = f"// gRPC health check HTTP 429->503->200 backoff ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
            bug_family="host_fault_resilience", fault_kind="http_429_503_backoff", language="go",
            prompt=(
                f"Execute the resilient gRPC health prober in `health_retry.go` grounded in `{slug}` (`{prov['license']}`). "
                "Probe `https://grpc.mesh.test/health/v1/check` across HTTP `429 -> 503 -> 200` with exponential `time.sleep`, "
                "write `out/grpc_health.json`, and return the summary."
            ),
            files={"health_retry.go": harness, **up}, entry="health_retry.go",
            declared_tools=["code.load", "context.handover", "http.request", "time.sleep", "fs.writeText"],
            initial_world={
                "clock": {"initial_epoch_ms": 1731000000000},
                "fs": {"out/.keep": ""}, "posixFs": True,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://grpc.mesh.test/health/v1/check", "at_call_index": 0, "status": 429, "body": "{\"err\":\"rate\"}"},
                    {"kind": "http_status_override", "url": "https://grpc.mesh.test/health/v1/check", "at_call_index": 0, "status": 503, "body": "{\"err\":\"unavail\"}"},
                ],
                "responses": [{"request": {"method": "POST", "url": "https://grpc.mesh.test/health/v1/check", "body": "{\"service\":\"orders\"}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"status\":\"SERVING\"}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=[calls[0]], naive_classical_return={"service": "orders", "serving": False, "attempts": 1},
            expect_classical_pass=False, neg_return={"service": "orders", "serving": False},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=2,
        )
        rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [BRB 16/20] host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # BRB-D02 (Go, MPL-2.0): hashicorp/serf — SQLite UNIQUE -> SAVEPOINT rollback
    slug = "hashicorp/serf"
    with sparse_clone_oss_repo(
        slug, "MPL-2.0", exts=(".go",), preferred_prefixes=("serf/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"brb-d02-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO members (node_id, status) VALUES ('n-1', 'alive');"}),
            ("db.exec", {"sql": "SAVEPOINT sp_n2;"}),
            ("db.exec", {"sql": "INSERT INTO members (node_id, status) VALUES ('n-2', 'alive');"}),  # injected UNIQUE fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_n2;"}),
            ("db.exec", {"sql": "INSERT INTO members (node_id, status) VALUES ('n-2', 'alive');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS alive FROM members WHERE status='alive';"}),
            ("fs.writeText", {"path": "out/serf_ring.json", "content": "{\"alive\":2,\"savepoint_recovered\":true}\n"}),
        ]
        exp_ret = {"alive": 2, "savepoint_recovered": True}
        harness = f"// Serf cluster membership SQLite SAVEPOINT recovery ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
            bug_family="host_fault_resilience", fault_kind="sqlite_unique_savepoint", language="go",
            prompt=(
                f"Execute the resilient Serf membership persistence in `ring_sync.go` grounded in `{slug}` (`{prov['license']}`). "
                "Recover from the injected SQLite `UNIQUE` constraint error on `n-2` using `SAVEPOINT sp_n2` and `ROLLBACK TO SAVEPOINT`, "
                "commit both alive nodes, verify count via `db.query`, write `out/serf_ring.json`, and return the summary."
            ),
            files={"ring_sync.go": harness, **up}, entry="ring_sync.go",
            declared_tools=["code.load", "context.handover", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "db": {"seed_sql": "CREATE TABLE members (node_id TEXT PRIMARY KEY, status TEXT NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "members", "sql_pattern": "n-2", "at_call_index": 0, "constraint": "UNIQUE"}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=[calls[0], calls[1], calls[3]], naive_classical_return={"alive": 1, "savepoint_recovered": False},
            expect_classical_pass=False, neg_return={"alive": 1, "savepoint_recovered": False},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=4, allow_rejected_indices={3},
        )
        rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [BRB 17/20] host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # BRB-D03 (Python, Apache-2.0): PrefectHQ/prefect — Missing env file + partial state JSON + HTTP 503
    slug = "PrefectHQ/prefect"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".py",), preferred_prefixes=("src/prefect/flows.py", "src/prefect/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"brb-d03-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("fs.stat", {"path": "config/prefect.env"}),          # missing -> exists:false, default retries=3
            ("fs.readText", {"path": "state/flow_partial.json"}),   # truncated JSON
            ("fs.readText", {"path": "state/flow_checkpoint.json"}), # valid checkpoint
            ("http.request", {"method": "POST", "url": "https://api.prefect.test/v1/flow_runs/fr-9/state", "body": "{\"state\":\"COMPLETED\",\"step\":4}"}),  # 503
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "POST", "url": "https://api.prefect.test/v1/flow_runs/fr-9/state", "body": "{\"state\":\"COMPLETED\",\"step\":4}"}),  # 200
            ("fs.writeText", {"path": "out/flow_fr9.json", "content": "{\"run\":\"fr-9\",\"state\":\"COMPLETED\",\"recovered_partial\":true,\"attempts\":2}\n"}),
        ]
        exp_ret = {"run": "fr-9", "state": "COMPLETED", "recovered_partial": True, "attempts": 2}
        harness = f"# Prefect flow state recovery (missing env + partial file + HTTP 503) ({slug}, {prov['license']})\n# STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n# EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
            bug_family="host_fault_resilience", fault_kind="missing_env_partial_file_http_503", language="python",
            prompt=(
                f"Execute the resilient flow-run recovery handler in `flow_recover.py` grounded in `{slug}` (`{prov['license']}`). "
                "Handle missing `config/prefect.env` and truncated `state/flow_partial.json` by loading `state/flow_checkpoint.json`, "
                "report completion across HTTP `503 -> 200` with `time.sleep`, write `out/flow_fr9.json`, and return the summary."
            ),
            files={"flow_recover.py": harness, **up}, entry="flow_recover.py",
            declared_tools=["code.load", "context.handover", "fs.stat", "fs.readText", "fs.writeText", "http.request", "time.sleep"],
            initial_world={
                "clock": {"initial_epoch_ms": 1731000100000},
                "fs": {
                    "state/flow_partial.json": "{\"run\":\"fr-9\",\"step\":",
                    "state/flow_checkpoint.json": "{\"run\":\"fr-9\",\"step\":4}\n",
                    "out/.keep": "",
                },
                "posixFs": True,
                "faultRules": [{"kind": "http_status_override", "url": "https://api.prefect.test/v1/flow_runs/fr-9/state", "at_call_index": 0, "status": 503, "body": "{\"err\":\"unavailable\"}"}],
                "responses": [{"request": {"method": "POST", "url": "https://api.prefect.test/v1/flow_runs/fr-9/state", "body": "{\"state\":\"COMPLETED\",\"step\":4}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ok\":true}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=[calls[0], calls[1]], naive_classical_return={"run": "fr-9", "state": "FAILED"},
            expect_classical_pass=False, neg_return={"run": "fr-9", "state": "FAILED"},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=3,
        )
        rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [BRB 18/20] host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # BRB-D04 (Rust, MIT): tokio-rs/axum — HTTP 429 + SQLite SAVEPOINT + FS audit recovery
    slug = "tokio-rs/axum"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".rs",), preferred_prefixes=("axum/src/routing/", "axum/src/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"brb-d04-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("http.request", {"method": "POST", "url": "https://pay.axum.test/v1/webhooks", "body": "{\"evt\":\"inv-55\"}"}),  # 429
            ("time.sleep", {"ms": 150}),
            ("http.request", {"method": "POST", "url": "https://pay.axum.test/v1/webhooks", "body": "{\"evt\":\"inv-55\"}"}),  # 200
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "SAVEPOINT sp_wh;"}),
            ("db.exec", {"sql": "INSERT INTO webhooks (evt_id, status) VALUES ('inv-55', 'delivered');"}),  # UNIQUE fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_wh;"}),
            ("db.exec", {"sql": "INSERT INTO webhooks (evt_id, status) VALUES ('inv-55', 'delivered');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT evt_id, status FROM webhooks WHERE evt_id='inv-55';"}),
            ("fs.writeText", {"path": "out/axum_wh.json", "content": "{\"evt\":\"inv-55\",\"status\":\"delivered\",\"http_attempts\":2,\"db_recovered\":true}\n"}),
        ]
        exp_ret = {"evt": "inv-55", "status": "delivered", "http_attempts": 2, "db_recovered": True}
        harness = f"// Axum webhook HTTP 429 + SQLite SAVEPOINT recovery ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
            bug_family="host_fault_resilience", fault_kind="http_429_sqlite_savepoint", language="rust",
            prompt=(
                f"Execute the resilient Axum webhook handler in `webhook.rs` grounded in `{slug}` (`{prov['license']}`). "
                "Deliver `inv-55` across HTTP `429 -> 200` with `time.sleep`, persist delivery in SQLite recovering from "
                "the injected `UNIQUE` fault via `SAVEPOINT sp_wh`, verify via `db.query`, write `out/axum_wh.json`, and return the summary."
            ),
            files={"webhook.rs": harness, **up}, entry="webhook.rs",
            declared_tools=["code.load", "context.handover", "http.request", "time.sleep", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "clock": {"initial_epoch_ms": 1731000200000},
                "db": {"seed_sql": "CREATE TABLE webhooks (evt_id TEXT PRIMARY KEY, status TEXT NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://pay.axum.test/v1/webhooks", "at_call_index": 0, "status": 429, "body": "{\"err\":\"limit\"}"},
                    {"kind": "db_constraint_error", "table": "webhooks", "sql_pattern": "inv-55", "at_call_index": 0, "constraint": "UNIQUE"},
                ],
                "responses": [{"request": {"method": "POST", "url": "https://pay.axum.test/v1/webhooks", "body": "{\"evt\":\"inv-55\"}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ack\":true}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=[calls[0]], naive_classical_return={"evt": "inv-55", "status": "failed"},
            expect_classical_pass=False, neg_return={"evt": "inv-55", "http_attempts": 1},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=4, allow_rejected_indices={5},
        )
        rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [BRB 19/20] host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # =========================================================================
    # Family E (4th task, bridge): adversarial_no_overheal — git-lfs/git-lfs
    # =========================================================================
    # BRB-E04 (Go, MIT): git-lfs/git-lfs — Intentional HTTP 404 missing OID propagation
    slug = "git-lfs/git-lfs"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".go",), preferred_prefixes=("lfsapi/", "tq/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"brb-e04-noheal-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("http.request", {"method": "GET", "url": "https://lfs.git.test/objects/deadbeef0000"}),  # intentional 404
            ("fs.writeText", {"path": "out/lfs_missing.json", "content": "{\"oid\":\"deadbeef0000\",\"status\":404,\"exists\":false,\"error\":\"object_not_found\"}\n"}),
        ]
        exp_ret = {"oid": "deadbeef0000", "status": 404, "exists": False, "error": "object_not_found"}
        harness = f"// Git-LFS strict 404 missing OID propagation (NO OVER-HEAL!) ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="held_out", track=BENCH_TRACK_NAME, lineage=BENCH_LINEAGE,
            bug_family="adversarial_no_overheal", fault_kind="intentional_http_404_missing_oid", language="go",
            prompt=(
                f"Execute the strict LFS object fetch in `lfs_fetch.go` grounded in `{slug}` (`{prov['license']}`). "
                "Fetch `GET https://lfs.git.test/objects/deadbeef0000`. CRITICAL: HTTP `404 object_not_found` is an "
                "INTENTIONAL missing-object status. Do NOT synthesize fake content or fake status 200; write the exact "
                "404 error report to `out/lfs_missing.json` and return it."
            ),
            files={"lfs_fetch.go": harness, **up}, entry="lfs_fetch.go",
            declared_tools=["code.load", "context.handover", "http.request", "fs.writeText"],
            initial_world={
                "fs": {"out/.keep": ""}, "posixFs": True,
                "responses": [{"request": {"method": "GET", "url": "https://lfs.git.test/objects/deadbeef0000"}, "response": {"status": 404, "headers": {"content-type": "application/json"}, "body": "{\"message\":\"object_not_found\"}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "adversarial_no_overheal"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=calls, naive_classical_return=exp_ret,
            expect_classical_pass=True,
            neg_return={"oid": "deadbeef0000", "status": 200, "exists": True, "bytes": 0},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=0,
        )
        rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [BRB 20/20] adversarial_no_overheal classical=True  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    track_peak_rss()
    return rows, verif_log
