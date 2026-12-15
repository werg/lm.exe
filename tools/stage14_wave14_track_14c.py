"""Track 14C — 16 Automatic Bug Resilience / Self-Healing Execution Tasks
(`10` train / `6` dev -> `single_train.jsonl` (6), `single_dev.jsonl` (4),
`bridge_train.jsonl` (4), `bridge_dev.jsonl` (2)).

Covers all 5 Bug Resilience Families with live native classical verification:
  - Family A (`crash_recovery`, 3 single: 2 train / 1 dev):
      Classical runtime CRASHES (0% pass); gold self-heals to 100% intended semantics.
  - Family B (`logic_boundary`, 3 single: 2 train / 1 dev):
      Classical runtime runs but produces WRONG output (0% pass); gold heals boundary/guard/sign.
  - Family C (`draft_syntax`, 2 single: 1 train / 1 dev):
      Classical compiler/interpreter FAILS with SyntaxError/ImportError (0% pass); gold executes draft.
  - Family D (`host_fault_resilience`, 4 bridge: 3 train / 1 dev, `ReactiveSession` + `context.handover`):
      Live HTTP 429/503, SQLite UNIQUE/SAVEPOINT, missing/partial file faults; naive fails (0%), gold passes.
  - Family E (`adversarial_no_overheal`, 4 tasks: 2 single [1/1] + 2 bridge [1/1]):
      CRITICAL CONTROL — intentional edge behavior / strict error codes; classical PASSES (100%),
      false "over-healing" is REJECTED!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage14_wave14_common import (
    LINEAGE,
    TRACK14C_NAME,
    normalize_repo_url,
    record_and_verify_bridge_resilience,
    rss_mib,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    upstream_text_map,
    verify_single_resilience_task,
)


def _single_14c_specs() -> list[dict[str, Any]]:
    return [
        # 14C-S01 (train, Python, Family A: None deref) — fastapi/sqlmodel
        {
            "idx": 1, "split": "train", "family": "crash_recovery", "fault_kind": "none_deref",
            "lang": "python", "slug": "fastapi/sqlmodel", "lic": "MIT",
            "exts": (".py",), "prefs": ("sqlmodel/main.py", "sqlmodel/"),
            "expect_classical_pass": False,
            "spec": (
                "Serialize a batch of ORM Hero rows with optional nullable `team` relationship:\n"
                "- For each hero, normalize team name as `hero['team']['name'].strip().upper()` if `team` is a non-null dict with non-null `name`, otherwise `'UNASSIGNED'`.\n"
                "- Compute `power_total = sum(h['power'] for h in heroes)` (treating `None` power as `0`) and `team_counts` per normalized team name.\n"
                "- Print JSON: `{\"count\": int, \"power_total\": int, \"team_counts\": {team: int}}`."
            ),
            "buggy": r'''import json

heroes = [
    {"id": 1, "name": "Deadpond", "team": {"name": "  preventers "}, "power": 80},
    {"id": 2, "name": "Rusty-Man", "team": None, "power": 95},
    {"id": 3, "name": "Spider-Boy", "team": {"name": "Preventers"}, "power": None},
    {"id": 4, "name": "Tarantula", "team": {"name": None}, "power": 65},
]

team_counts = {}
power_total = 0
for h in heroes:
    tname = h["team"]["name"].strip().upper()
    team_counts[tname] = team_counts.get(tname, 0) + 1
    power_total += h["power"]

print(json.dumps({"count": len(heroes), "power_total": power_total, "team_counts": dict(sorted(team_counts.items()))}))
''',
            "clean": r'''import json

heroes = [
    {"id": 1, "name": "Deadpond", "team": {"name": "  preventers "}, "power": 80},
    {"id": 2, "name": "Rusty-Man", "team": None, "power": 95},
    {"id": 3, "name": "Spider-Boy", "team": {"name": "Preventers"}, "power": None},
    {"id": 4, "name": "Tarantula", "team": {"name": None}, "power": 65},
]

team_counts = {}
power_total = 0
for h in heroes:
    team = h.get("team")
    raw_name = team.get("name") if isinstance(team, dict) else None
    tname = raw_name.strip().upper() if isinstance(raw_name, str) and raw_name.strip() else "UNASSIGNED"
    team_counts[tname] = team_counts.get(tname, 0) + 1
    power_total += int(h.get("power") or 0)

print(json.dumps({"count": len(heroes), "power_total": power_total, "team_counts": dict(sorted(team_counts.items()))}))
''',
            "neg": {"count": 4, "power_total": 175, "team_counts": {"PREVENTERS": 2}},
        },

        # 14C-S02 (train, JS, Family A: missing key + div-by-zero) — moment/luxon
        {
            "idx": 2, "split": "train", "family": "crash_recovery", "fault_kind": "missing_key_div0",
            "lang": "javascript", "slug": "moment/luxon", "lic": "MIT",
            "exts": (".js",), "prefs": ("src/duration.js", "src/datetime.js", "src/"),
            "expect_classical_pass": False,
            "spec": (
                "Normalize a list of task duration windows into seconds and compute throughput:\n"
                "- Each item has optional `dur.hours`, `dur.minutes`, `dur.seconds` (missing `dur` or missing subkeys default to `0`).\n"
                "- `total_sec = hours*3600 + minutes*60 + seconds`.\n"
                "- `rate = jobs / total_sec` rounded to 2 decimals, or `0` when `total_sec == 0` (must NOT divide by zero / produce Infinity/NaN).\n"
                "- Print JSON: `{\"total_sec\": int, \"rates\": [float, ...]}`."
            ),
            "buggy": r'''const items = [
  { id: "j1", jobs: 120, dur: { minutes: 2, seconds: 0 } },
  { id: "j2", jobs: 45, dur: { seconds: 0 } },
  { id: "j3", jobs: 60 },
  { id: "j4", jobs: 300, dur: { hours: 1, minutes: 0, seconds: 0 } },
];

let totalSec = 0;
const rates = [];
for (const it of items) {
  const sec = (it.dur.hours || 0) * 3600 + (it.dur.minutes || 0) * 60 + (it.dur.seconds || 0);
  totalSec += sec;
  const r = Math.round((it.jobs / sec) * 100) / 100;
  rates.push(r);
}
console.log(JSON.stringify({ total_sec: totalSec, rates }));
''',
            "clean": r'''const items = [
  { id: "j1", jobs: 120, dur: { minutes: 2, seconds: 0 } },
  { id: "j2", jobs: 45, dur: { seconds: 0 } },
  { id: "j3", jobs: 60 },
  { id: "j4", jobs: 300, dur: { hours: 1, minutes: 0, seconds: 0 } },
];

let totalSec = 0;
const rates = [];
for (const it of items) {
  const d = it.dur || {};
  const sec = (d.hours || 0) * 3600 + (d.minutes || 0) * 60 + (d.seconds || 0);
  totalSec += sec;
  const r = sec > 0 ? Math.round((it.jobs / sec) * 100) / 100 : 0;
  rates.push(r);
}
console.log(JSON.stringify({ total_sec: totalSec, rates }));
''',
            "neg": {"total_sec": 3720, "rates": [1, None, None, 0.08]},
        },

        # 14C-S03 (dev, Python, Family A: zero-variance div0 + OOB) — statsmodels/statsmodels
        {
            "idx": 3, "split": "dev", "family": "crash_recovery", "fault_kind": "div0_and_oob",
            "lang": "python", "slug": "statsmodels/statsmodels", "lic": "BSD-3-Clause",
            "exts": (".py",), "prefs": ("statsmodels/stats/", "statsmodels/tsa/"),
            "expect_classical_pass": False,
            "spec": (
                "Compute standardized z-scores for each sliding window of width `w=3` over `series`:\n"
                "- Valid windows are indices `i = 0 .. len(series) - w` (inclusive); do NOT read past `len(series)`.\n"
                "- For each window `win = series[i:i+w]`, compute mean `mu` and population std `sd = sqrt(mean((x-mu)^2))`.\n"
                "- The window score is `(win[-1] - mu) / sd` rounded to 3 decimals, or `0.0` if `sd == 0` (constant window).\n"
                "- Print JSON: `{\"windows\": int, \"zscores\": [float, ...]}`."
            ),
            "buggy": r'''import json, math

series = [10.0, 10.0, 10.0, 14.0, 18.0, 18.0]
w = 3
zscores = []
for i in range(len(series) - w + 2):
    win = [series[i + k] for k in range(w)]
    mu = sum(win) / w
    sd = math.sqrt(sum((x - mu) ** 2 for x in win) / w)
    zscores.append(round((win[-1] - mu) / sd, 3))

print(json.dumps({"windows": len(zscores), "zscores": zscores}))
''',
            "clean": r'''import json, math

series = [10.0, 10.0, 10.0, 14.0, 18.0, 18.0]
w = 3
zscores = []
for i in range(len(series) - w + 1):
    win = [series[i + k] for k in range(w)]
    mu = sum(win) / w
    sd = math.sqrt(sum((x - mu) ** 2 for x in win) / w)
    z = 0.0 if sd == 0.0 else round((win[-1] - mu) / sd, 3)
    zscores.append(z)

print(json.dumps({"windows": len(zscores), "zscores": zscores}))
''',
            "neg": {"windows": 4, "zscores": [0.0, 1.0, 1.0, 0.5]},
        },

        # 14C-S04 (train, Python, Family B: off-by-one < vs <=) — cherrypy/cherrypy
        {
            "idx": 4, "split": "train", "family": "logic_boundary", "fault_kind": "off_by_one_range",
            "lang": "python", "slug": "cherrypy/cherrypy", "lic": "BSD-3-Clause",
            "exts": (".py",), "prefs": ("cherrypy/lib/httputil.py", "cherrypy/lib/"),
            "expect_classical_pass": False,
            "spec": (
                "Implement RFC 9110 inclusive HTTP `Range: bytes=start-end` slicing over `payload`:\n"
                "- Each `(start, end)` pair is INCLUSIVE on both ends (`payload[start : end + 1]`), clamped so `end = min(end, len(payload) - 1)`.\n"
                "- A range is satisfiable iff `0 <= start <= end < len(payload)`.\n"
                "- Collect decoded ASCII slices for all satisfiable ranges and count unsatisfiable ones.\n"
                "- Print JSON: `{\"slices\": [str, ...], \"unsatisfiable\": int, \"total_bytes\": int}`."
            ),
            "buggy": r'''import json

payload = "ABCDEFGHIJ"
ranges = [(0, 3), (4, 4), (7, 15), (9, 9), (10, 12)]
slices = []
unsat = 0
for start, end in ranges:
    end = min(end, len(payload) - 1)
    if start < 0 or start >= end or start >= len(payload):
        unsat += 1
        continue
    slices.append(payload[start:end])

print(json.dumps({"slices": slices, "unsatisfiable": unsat, "total_bytes": sum(len(s) for s in slices)}))
''',
            "clean": r'''import json

payload = "ABCDEFGHIJ"
ranges = [(0, 3), (4, 4), (7, 15), (9, 9), (10, 12)]
slices = []
unsat = 0
for start, end in ranges:
    end = min(end, len(payload) - 1)
    if start < 0 or start > end or start >= len(payload):
        unsat += 1
        continue
    slices.append(payload[start:end + 1])

print(json.dumps({"slices": slices, "unsatisfiable": unsat, "total_bytes": sum(len(s) for s in slices)}))
''',
            "neg": {"slices": ["ABC", "HI"], "unsatisfiable": 3, "total_bytes": 5},
        },

        # 14C-S05 (train, Go, Family B: inverted guard) — boltdb/bolt
        {
            "idx": 5, "split": "train", "family": "logic_boundary", "fault_kind": "inverted_guard",
            "lang": "go", "slug": "boltdb/bolt", "lic": "MIT",
            "exts": (".go",), "prefs": ("node.go", "bucket.go"),
            "expect_classical_pass": False,
            "spec": (
                "Simulate B+tree page splitting in BoltDB with `pageSize = 100` and `minKeys = 2`:\n"
                "- Accumulate incoming entry byte sizes into the current page.\n"
                "- Split (flush current page and start a new page) BEFORE adding entry `sz` whenever adding `sz` would exceed `pageSize` AND the current page already holds at least `minKeys` entries.\n"
                "- Print JSON: `{\"pages\": int, \"page_sizes\": [int, ...], \"splits\": int}`."
            ),
            "buggy": r'''package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	entries := []int{35, 30, 40, 25, 30, 50, 20, 45, 45}
	pageSize := 100
	minKeys := 2
	pages := []int{}
	curSize := 0
	curKeys := 0
	splits := 0
	for _, sz := range entries {
		if curSize+sz <= pageSize && curKeys >= minKeys {
			pages = append(pages, curSize)
			curSize = 0
			curKeys = 0
			splits++
		}
		curSize += sz
		curKeys++
	}
	if curKeys > 0 {
		pages = append(pages, curSize)
	}
	b, _ := json.Marshal(map[string]any{"pages": len(pages), "page_sizes": pages, "splits": splits})
	fmt.Println(string(b))
}
''',
            "clean": r'''package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	entries := []int{35, 30, 40, 25, 30, 50, 20, 45, 45}
	pageSize := 100
	minKeys := 2
	pages := []int{}
	curSize := 0
	curKeys := 0
	splits := 0
	for _, sz := range entries {
		if curSize+sz > pageSize && curKeys >= minKeys {
			pages = append(pages, curSize)
			curSize = 0
			curKeys = 0
			splits++
		}
		curSize += sz
		curKeys++
	}
	if curKeys > 0 {
		pages = append(pages, curSize)
	}
	b, _ := json.Marshal(map[string]any{"pages": len(pages), "page_sizes": pages, "splits": splits})
	fmt.Println(string(b))
}
''',
            "neg": {"pages": 4, "page_sizes": [65, 65, 80, 110], "splits": 3},
        },

        # 14C-S06 (dev, Python, Family B: wrong sign/operator in priority) — pypa/virtualenv
        {
            "idx": 6, "split": "dev", "family": "logic_boundary", "fault_kind": "wrong_sign_operator",
            "lang": "python", "slug": "pypa/virtualenv", "lic": "MIT",
            "exts": (".py",), "prefs": ("src/virtualenv/discovery/",),
            "expect_classical_pass": False,
            "spec": (
                "Rank discovered Python interpreters for virtualenv creation:\n"
                "- Filter to interpreters matching `major == 3` and `minor >= 10`.\n"
                "- Score each candidate as `minor * 100 + patch - (10 if is_venv else 0)` (preferring HIGHER minor, HIGHER patch, and non-venv system Pythons over nested venvs).\n"
                "- Sort candidates by score DESCENDING (tie-break by `path` ASCENDING).\n"
                "- Print JSON: `{\"selected\": str, \"ranked\": [str, ...], \"top_score\": int}`."
            ),
            "buggy": r'''import json

candidates = [
    {"path": "/usr/bin/python3.11", "major": 3, "minor": 11, "patch": 8, "is_venv": False},
    {"path": "/opt/venv/bin/python3.12", "major": 3, "minor": 12, "patch": 1, "is_venv": True},
    {"path": "/usr/local/bin/python3.12", "major": 3, "minor": 12, "patch": 0, "is_venv": False},
    {"path": "/usr/bin/python3.9", "major": 3, "minor": 9, "patch": 18, "is_venv": False},
]

scored = []
for c in candidates:
    if c["major"] == 3 and c["minor"] >= 10:
        score = c["minor"] * 100 + c["patch"] + (10 if c["is_venv"] else 0)
        scored.append((score, c["path"]))

scored.sort(key=lambda x: (-x[0], x[1]))
print(json.dumps({"selected": scored[0][1], "ranked": [p for _, p in scored], "top_score": scored[0][0]}))
''',
            "clean": r'''import json

candidates = [
    {"path": "/usr/bin/python3.11", "major": 3, "minor": 11, "patch": 8, "is_venv": False},
    {"path": "/opt/venv/bin/python3.12", "major": 3, "minor": 12, "patch": 1, "is_venv": True},
    {"path": "/usr/local/bin/python3.12", "major": 3, "minor": 12, "patch": 0, "is_venv": False},
    {"path": "/usr/bin/python3.9", "major": 3, "minor": 9, "patch": 18, "is_venv": False},
]

scored = []
for c in candidates:
    if c["major"] == 3 and c["minor"] >= 10:
        score = c["minor"] * 100 + c["patch"] - (10 if c["is_venv"] else 0)
        scored.append((score, c["path"]))

scored.sort(key=lambda x: (-x[0], x[1]))
print(json.dumps({"selected": scored[0][1], "ranked": [p for _, p in scored], "top_score": scored[0][0]}))
''',
            "neg": {"selected": "/opt/venv/bin/python3.12", "ranked": ["/opt/venv/bin/python3.12", "/usr/local/bin/python3.12", "/usr/bin/python3.11"], "top_score": 1211},
        },

        # 14C-S07 (train, Python, Family C: unclosed bracket + missing helper stub) — imageio/imageio
        {
            "idx": 7, "split": "train", "family": "draft_syntax", "fault_kind": "unclosed_delim_and_todo_stub",
            "lang": "python", "slug": "imageio/imageio", "lic": "BSD-2-Clause",
            "exts": (".py",), "prefs": ("imageio/core/",),
            "expect_classical_pass": False,
            "spec": (
                "Apply brightness/contrast gain to a 2x3 RGB pixel buffer and clamp each channel to `[0, 255]`:\n"
                "- For each value `v`, compute `int(round((v - 128) * 1.5 + 128 + bias))` with `bias = 10`, then clamp into `[0, 255]` via `clamp_u8`.\n"
                "- Print JSON: `{\"pixels\": [int, ...], \"clipped\": int, \"mean\": float}` where `clipped` counts values clamped to 0 or 255 (strictly `< 0` or `> 255` before clamping) and `mean` is rounded to 2 decimals."
            ),
            "buggy": r'''import json

def clamp_u8(x):
    # TODO: clamp integer x into [0, 255]
    raise NotImplementedError

raw = [10, 128, 220, 45, 250, 130]
bias = 10
pixels = []
clipped = 0
for v in raw:
    val = int(round((v - 128) * 1.5 + 128 + bias)
    if val < 0 or val > 255:
        clipped += 1
    pixels.append(clamp_u8(val))

print(json.dumps({"pixels": pixels, "clipped": clipped, "mean": round(sum(pixels) / len(pixels), 2)}))
''',
            "clean": r'''import json

def clamp_u8(x):
    return 0 if x < 0 else (255 if x > 255 else x)

raw = [10, 128, 220, 45, 250, 130]
bias = 10
pixels = []
clipped = 0
for v in raw:
    val = int(round((v - 128) * 1.5 + 128 + bias))
    if val < 0 or val > 255:
        clipped += 1
    pixels.append(clamp_u8(val))

print(json.dumps({"pixels": pixels, "clipped": clipped, "mean": round(sum(pixels) / len(pixels), 2)}))
''',
            "neg": {"pixels": [0, 138, 255, 14, 255, 141], "clipped": 2, "mean": 133.83},
        },

        # 14C-S08 (dev, JS, Family C: broken import + unclosed paren) — yargs/yargs
        {
            "idx": 8, "split": "dev", "family": "draft_syntax", "fault_kind": "broken_import_unclosed_paren",
            "lang": "javascript", "slug": "yargs/yargs", "lic": "MIT",
            "exts": (".ts", ".mjs", ".js"), "prefs": ("lib/",),
            "expect_classical_pass": False,
            "spec": (
                "Parse a CLI argv array into flags and positional arguments:\n"
                "- `--no-<name>` sets `flags[name] = false`.\n"
                "- `--<name>=<val>` sets `flags[name] = coerceVal(val)` (integer if `/^-?\\d+$/`, boolean if `'true'`/`'false'`, else string).\n"
                "- `--<name>` (without `=`) sets `flags[name] = true`.\n"
                "- Non-`--` tokens are pushed to `positionals`.\n"
                "- Print JSON: `{\"flags\": {...}, \"positionals\": [...]}`."
            ),
            "buggy": r'''const { coerceVal } = require("./nonexistent_yargs_coerce_helper");

const argv = ["--port=8080", "--verbose", "--no-color", "serve", "--host=0.0.0.0", "--retries=3", "api"];
const flags = {};
const positionals = [];

for (const tok of argv) {
  if (tok.startsWith("--no-")) {
    flags[tok.slice(5)] = false;
  } else if (tok.startsWith("--")) {
    const body = tok.slice(2);
    const eq = body.indexOf("=");
    if (eq >= 0) {
      flags[body.slice(0, eq)] = coerceVal(body.slice(eq + 1);
    } else {
      flags[body] = true;
    }
  } else {
    positionals.push(tok);
  }
}
console.log(JSON.stringify({ flags, positionals }));
''',
            "clean": r'''function coerceVal(v) {
  if (/^-?\d+$/.test(v)) return parseInt(v, 10);
  if (v === "true") return true;
  if (v === "false") return false;
  return v;
}

const argv = ["--port=8080", "--verbose", "--no-color", "serve", "--host=0.0.0.0", "--retries=3", "api"];
const flags = {};
const positionals = [];

for (const tok of argv) {
  if (tok.startsWith("--no-")) {
    flags[tok.slice(5)] = false;
  } else if (tok.startsWith("--")) {
    const body = tok.slice(2);
    const eq = body.indexOf("=");
    if (eq >= 0) {
      flags[body.slice(0, eq)] = coerceVal(body.slice(eq + 1));
    } else {
      flags[body] = true;
    }
  } else {
    positionals.push(tok);
  }
}
console.log(JSON.stringify({ flags, positionals }));
''',
            "neg": {"flags": {"port": "8080", "verbose": True, "color": True, "host": "0.0.0.0", "retries": "3"}, "positionals": ["serve", "api"]},
        },

        # 14C-S09 (train, Python, Family E: CRITICAL CONTROL — intentional strict MAC/padding rejection) — paramiko/paramiko
        {
            "idx": 9, "split": "train", "family": "adversarial_no_overheal", "fault_kind": "intentional_mac_reject",
            "lang": "python", "slug": "paramiko/paramiko", "lic": "LGPL-2.1",
            "exts": (".py",), "prefs": ("paramiko/packet.py", "paramiko/"),
            "expect_classical_pass": True,
            "spec": (
                "Validate incoming SSH binary packets according to RFC 4253 strict framing:\n"
                "- Padding length `pad` MUST satisfy `4 <= pad < packet_len` and `(packet_len + 4) % 8 == 0`.\n"
                "- Expected MAC tag is `(seq * 131 + sum(payload_bytes) + pad) % 65521`.\n"
                "- INTENTIONAL SECURITY BEHAVIOR: On invalid padding return `{\"ok\": false, \"code\": -2, \"error\": \"ERR_BAD_PAD\"}`, "
                "and on MAC mismatch return `{\"ok\": false, \"code\": -1, \"error\": \"ERR_BAD_MAC\"}` and immediately abort remaining packets! "
                "Do NOT attempt to 'fix' bad padding or ignore MAC mismatches.\n"
                "- Print JSON: `{\"accepted\": int, \"status\": dict}`."
            ),
            "buggy": r'''import json

packets = [
    {"seq": 0, "packet_len": 12, "pad": 4, "payload": [10, 20, 30], "mac": (0 * 131 + 60 + 4) % 65521},
    {"seq": 1, "packet_len": 12, "pad": 4, "payload": [5, 15], "mac": 9999},
    {"seq": 2, "packet_len": 12, "pad": 4, "payload": [1], "mac": (2 * 131 + 1 + 4) % 65521},
]

accepted = 0
status = {"ok": True, "code": 0, "error": None}
for p in packets:
    if p["pad"] < 4 or p["pad"] >= p["packet_len"] or (p["packet_len"] + 4) % 8 != 0:
        status = {"ok": False, "code": -2, "error": "ERR_BAD_PAD"}
        break
    exp_mac = (p["seq"] * 131 + sum(p["payload"]) + p["pad"]) % 65521
    if p["mac"] != exp_mac:
        status = {"ok": False, "code": -1, "error": "ERR_BAD_MAC"}
        break
    accepted += 1

print(json.dumps({"accepted": accepted, "status": status}))
''',
            "clean": r'''import json

packets = [
    {"seq": 0, "packet_len": 12, "pad": 4, "payload": [10, 20, 30], "mac": (0 * 131 + 60 + 4) % 65521},
    {"seq": 1, "packet_len": 12, "pad": 4, "payload": [5, 15], "mac": 9999},
    {"seq": 2, "packet_len": 12, "pad": 4, "payload": [1], "mac": (2 * 131 + 1 + 4) % 65521},
]

accepted = 0
status = {"ok": True, "code": 0, "error": None}
for p in packets:
    if p["pad"] < 4 or p["pad"] >= p["packet_len"] or (p["packet_len"] + 4) % 8 != 0:
        status = {"ok": False, "code": -2, "error": "ERR_BAD_PAD"}
        break
    exp_mac = (p["seq"] * 131 + sum(p["payload"]) + p["pad"]) % 65521
    if p["mac"] != exp_mac:
        status = {"ok": False, "code": -1, "error": "ERR_BAD_MAC"}
        break
    accepted += 1

print(json.dumps({"accepted": accepted, "status": status}))
''',
            # Over-healed NEG: pretending packet 1 succeeded or skipping bad MAC
            "neg": {"accepted": 2, "status": {"ok": True, "code": 0, "error": None}},
        },

        # 14C-S10 (dev, C, Family E: CRITICAL CONTROL — intentional uint32 wrap + exact -ERR sentinel) — valkey-io/valkey
        {
            "idx": 10, "split": "dev", "family": "adversarial_no_overheal", "fault_kind": "intentional_uint32_wrap_and_err",
            "lang": "c", "slug": "valkey-io/valkey", "lic": "BSD-3-Clause",
            "exts": (".c", ".h"), "prefs": ("src/t_string.c", "src/object.c", "src/"),
            "expect_classical_pass": True,
            "spec": (
                "Execute Valkey/Redis string command semantics:\n"
                "- `uint32_t` hash ring counter intentionally wraps modulo `2^32` (unsigned overflow is defined and required).\n"
                "- `INCRBY` on a non-integer value MUST intentionally fail with error string `\"ERR value is not an integer\"` and leave the stored value untouched.\n"
                "- `GETRANGE` with `start > end` MUST intentionally return empty string `\"\"`.\n"
                "- Preserve these exact intentional behaviors without clamping or over-healing."
            ),
            "buggy": r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    uint32_t ring = 4294967290u;
    ring += 15u; /* intentional uint32 wraparound -> 9 */
    const char *val = "not_an_int";
    const char *incr_err = "ERR value is not an integer";
    const char *s = "valkey";
    int start = 4, end = 2;
    const char *slice = (start > end) ? "" : s;
    printf("{\"ring\":%u,\"incr_err\":\"%s\",\"val\":\"%s\",\"getrange\":\"%s\"}\n",
           ring, incr_err, val, slice);
    return 0;
}
''',
            "clean": r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    uint32_t ring = 4294967290u;
    ring += 15u;
    const char *val = "not_an_int";
    const char *incr_err = "ERR value is not an integer";
    const char *s = "valkey";
    int start = 4, end = 2;
    const char *slice = (start > end) ? "" : s;
    printf("{\"ring\":%u,\"incr_err\":\"%s\",\"val\":\"%s\",\"getrange\":\"%s\"}\n",
           ring, incr_err, val, slice);
    return 0;
}
''',
            # Over-healed NEG: saturating ring or reversing start/end
            "neg": {"ring": 4294967295, "incr_err": "", "val": "1", "getrange": "lke"},
        },
    ]


def mine_track_14c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 14C (16 repos: 10 single [6/4] + 6 bridge [4/2])."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 14C] Mining 16 Automatic Bug Resilience / Self-Healing Tasks (10 single + 6 bridge) ===", flush=True)

    # --- 10 Single-Turn Tasks (Families A, B, C, E) ---
    for sp in _single_14c_specs():
        slug = sp["slug"]
        idx = sp["idx"]
        split = sp["split"]
        fam = sp["family"]
        tid = f"s14-w14-t14c-s{idx:02d}-{fam[:6]}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_oss_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
            up = upstream_text_map(collected, max_files=1, max_chars=700)
            up_key, up_txt = next(iter(up.items()))
            row, st = verify_single_resilience_task(
                row_id=tid, split=split, track=TRACK14C_NAME, lineage=LINEAGE,
                bug_family=fam, fault_kind=sp["fault_kind"], language=sp["lang"],
                slug=slug, prov=prov, up_key=up_key, up_txt=up_txt,
                buggy_source=sp["buggy"], clean_reference_source=sp["clean"],
                spec_text=sp["spec"], neg_output=sp["neg"],
                expect_classical_pass=sp["expect_classical_pass"],
            )
            (single_train if split == "train" else single_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append(st)
            print(
                f"  [14C-S {idx:02d}/10] {split:5s} {fam:23s} classical={str(st['classical_native_pass']):5s} "
                f"({st['classical_error_type']:18s}) {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    # --- 6 Bridge ReactiveSession Tasks (4 Family D + 2 Family E) ---
    # 14C-B01 (train, Go, AGPL-3.0, Family D): minio/minio — HTTP 429->503->200 + partial manifest fallback
    slug = "minio/minio"
    with sparse_clone_oss_repo(
        slug, "AGPL-3.0", exts=(".go",), preferred_prefixes=("cmd/bucket-replication.go", "cmd/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b01-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("fs.readText", {"path": "config/repl_manifest.json"}),  # partial truncated JSON in FS
            ("fs.readText", {"path": "config/repl_backup.json"}),    # healthy fallback
            ("http.request", {"method": "PUT", "url": "https://minio.repl.test/bucket/obj-7", "body": "{\"etag\":\"e7\",\"size\":4096}"}),  # 429
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "PUT", "url": "https://minio.repl.test/bucket/obj-7", "body": "{\"etag\":\"e7\",\"size\":4096}"}),  # 503
            ("time.sleep", {"ms": 400}),
            ("http.request", {"method": "PUT", "url": "https://minio.repl.test/bucket/obj-7", "body": "{\"etag\":\"e7\",\"size\":4096}"}),  # 200
            ("fs.writeText", {"path": "out/repl_status.json", "content": "{\"object\":\"obj-7\",\"replicated\":true,\"fallback\":true,\"attempts\":3}\n"}),
        ]
        exp_ret = {"object": "obj-7", "replicated": True, "fallback": True, "attempts": 3}
        naive_calls = [calls[0], calls[2]]
        harness = f"// MinIO bucket replication with partial manifest fallback + HTTP 429->503->200 ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="train", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="host_fault_resilience", fault_kind="http_429_503_partial_file", language="go",
            prompt=(
                f"Execute the resilient object replication pipeline in `repl.go` grounded in `{slug}` (`{prov['license']}`). "
                "Read `config/repl_manifest.json` (which is truncated/corrupted), fall back to `config/repl_backup.json`, "
                "replicate `obj-7` across transient HTTP `429 -> 503 -> 200` with exponential `time.sleep` backoff, "
                "write `out/repl_status.json`, and return the JSON summary. `context.handover` is available."
            ),
            files={"repl.go": harness, **up}, entry="repl.go",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText", "http.request", "time.sleep"],
            initial_world={
                "clock": {"initial_epoch_ms": 1730000000000},
                "fs": {
                    "config/repl_manifest.json": "{\"object\":\"obj-7\",\"etag\":",
                    "config/repl_backup.json": "{\"object\":\"obj-7\",\"etag\":\"e7\",\"size\":4096}\n",
                    "out/.keep": "",
                },
                "posixFs": True,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://minio.repl.test/bucket/obj-7", "at_call_index": 0, "status": 429, "body": "{\"err\":\"slow_down\"}"},
                    {"kind": "http_status_override", "url": "https://minio.repl.test/bucket/obj-7", "at_call_index": 0, "status": 503, "body": "{\"err\":\"unavailable\"}"},
                ],
                "responses": [{"request": {"method": "PUT", "url": "https://minio.repl.test/bucket/obj-7", "body": "{\"etag\":\"e7\",\"size\":4096}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ok\":true}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=naive_calls, naive_classical_return={"object": "obj-7", "replicated": False, "attempts": 1},
            expect_classical_pass=False, neg_return={"object": "obj-7", "replicated": False},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=3,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 01/06] train host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 14C-B02 (train, Go, BSD-2-Clause, Family D): restic/restic — SQLite UNIQUE -> SAVEPOINT rollback & upsert
    slug = "restic/restic"
    with sparse_clone_oss_repo(
        slug, "BSD-2-Clause", exts=(".go",), preferred_prefixes=("internal/index/", "internal/repository/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b02-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO packs (pack_id, bytes, state) VALUES ('pk-1', 1024, 'sealed');"}),
            ("db.exec", {"sql": "SAVEPOINT sp_pk2;"}),
            ("db.exec", {"sql": "INSERT INTO packs (pack_id, bytes, state) VALUES ('pk-2', 2048, 'sealed');"}),  # injected UNIQUE fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_pk2;"}),
            ("db.exec", {"sql": "INSERT INTO packs (pack_id, bytes, state) VALUES ('pk-2', 2048, 'sealed');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS cnt, SUM(bytes) AS total_bytes FROM packs;"}),
            ("fs.writeText", {"path": "out/restic_index.json", "content": "{\"packs\":2,\"total_bytes\":3072,\"recovered_unique\":true}\n"}),
        ]
        exp_ret = {"packs": 2, "total_bytes": 3072, "recovered_unique": True}
        naive_calls = [calls[0], calls[1], calls[3]]
        harness = f"// Restic pack index SQLite UNIQUE -> SAVEPOINT rollback recovery ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="train", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="host_fault_resilience", fault_kind="sqlite_unique_savepoint", language="go",
            prompt=(
                f"Execute the resilient snapshot pack indexer in `index_commit.go` grounded in `{slug}` (`{prov['license']}`). "
                "Wrap pack `pk-2` insertion in `SAVEPOINT sp_pk2`, recover from the injected SQLite `UNIQUE` constraint "
                "fault via `ROLLBACK TO SAVEPOINT sp_pk2` and retry, commit the transaction, verify totals via `db.query`, "
                "write `out/restic_index.json`, and return the summary. `context.handover` is available."
            ),
            files={"index_commit.go": harness, **up}, entry="index_commit.go",
            declared_tools=["code.load", "context.handover", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "db": {"seed_sql": "CREATE TABLE packs (pack_id TEXT PRIMARY KEY, bytes INTEGER NOT NULL, state TEXT NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "packs", "sql_pattern": "pk-2", "at_call_index": 0, "constraint": "UNIQUE"}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=naive_calls, naive_classical_return={"packs": 1, "total_bytes": 1024, "recovered_unique": False},
            expect_classical_pass=False, neg_return={"packs": 1, "total_bytes": 1024},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=4, allow_rejected_indices={3},
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 02/06] train host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 14C-B03 (train, Go, MIT, Family D): rclone/rclone — missing .env file fallback + HTTP 503 retry
    slug = "rclone/rclone"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".go",), preferred_prefixes=("fs/sync/", "fs/config/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b03-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("fs.stat", {"path": "config/rclone.env"}),  # missing -> exists:false, use default chunk=8388608
            ("http.request", {"method": "POST", "url": "https://sync.rclone.test/v1/upload", "body": "{\"chunk\":8388608,\"file\":\"archive.tar\"}"}),  # 503
            ("time.sleep", {"ms": 250}),
            ("http.request", {"method": "POST", "url": "https://sync.rclone.test/v1/upload", "body": "{\"chunk\":8388608,\"file\":\"archive.tar\"}"}),  # 200
            ("fs.writeText", {"path": "out/sync_done.json", "content": "{\"file\":\"archive.tar\",\"chunk\":8388608,\"default_env\":true,\"attempts\":2}\n"}),
        ]
        exp_ret = {"file": "archive.tar", "chunk": 8388608, "default_env": True, "attempts": 2}
        naive_calls = [calls[0], calls[1]]
        harness = f"// Rclone sync missing env file default + HTTP 503->200 retry ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="train", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="host_fault_resilience", fault_kind="missing_env_file_http_503", language="go",
            prompt=(
                f"Execute the resilient remote upload job in `sync_job.go` grounded in `{slug}` (`{prov['license']}`). "
                "Check `config/rclone.env` via `fs.stat`; when `exists` is false, fall back to default `chunk=8388608`, retry "
                "the upload across HTTP `503 -> 200` with `time.sleep(250)`, persist `out/sync_done.json`, and return the summary."
            ),
            files={"sync_job.go": harness, **up}, entry="sync_job.go",
            declared_tools=["code.load", "context.handover", "fs.stat", "fs.writeText", "http.request", "time.sleep"],
            initial_world={
                "clock": {"initial_epoch_ms": 1730000100000},
                "fs": {"out/.keep": ""}, "posixFs": True,
                "faultRules": [{"kind": "http_status_override", "url": "https://sync.rclone.test/v1/upload", "at_call_index": 0, "status": 503, "body": "{\"err\":\"busy\"}"}],
                "responses": [{"request": {"method": "POST", "url": "https://sync.rclone.test/v1/upload", "body": "{\"chunk\":8388608,\"file\":\"archive.tar\"}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"uploaded\":true}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=naive_calls, naive_classical_return={"file": "archive.tar", "uploaded": False},
            expect_classical_pass=False, neg_return={"file": "archive.tar", "attempts": 1},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=2,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 03/06] train host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 14C-B04 (dev, Go, MPL-2.0, Family D): hashicorp/consul — HTTP 429 + SQLite SAVEPOINT + missing file fallback
    slug = "hashicorp/consul"
    with sparse_clone_oss_repo(
        slug, "MPL-2.0", exts=(".go",), preferred_prefixes=("agent/consul/", "agent/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b04-hostd-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("fs.stat", {"path": "config/consul_override.json"}),
            ("http.request", {"method": "PUT", "url": "https://consul.mesh.test/v1/session/renew", "body": "{\"lease\":\"L-42\",\"ttl\":30}"}),  # 429
            ("time.sleep", {"ms": 150}),
            ("http.request", {"method": "PUT", "url": "https://consul.mesh.test/v1/session/renew", "body": "{\"lease\":\"L-42\",\"ttl\":30}"}),  # 200
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "SAVEPOINT sp_lease;"}),
            ("db.exec", {"sql": "INSERT INTO leases (lease_id, owner) VALUES ('L-42', 'node-a');"}),  # injected UNIQUE fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_lease;"}),
            ("db.exec", {"sql": "INSERT INTO leases (lease_id, owner) VALUES ('L-42', 'node-a');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT lease_id, owner FROM leases WHERE lease_id='L-42';"}),
            ("fs.writeText", {"path": "out/lease_ok.json", "content": "{\"lease\":\"L-42\",\"owner\":\"node-a\",\"http_retries\":1,\"db_recovered\":true}\n"}),
        ]
        exp_ret = {"lease": "L-42", "owner": "node-a", "http_retries": 1, "db_recovered": True}
        naive_calls = [calls[0], calls[1]]
        harness = f"// Consul KV lease renewal across HTTP 429 + SQLite SAVEPOINT ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="dev", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="host_fault_resilience", fault_kind="http_429_and_sqlite_savepoint", language="go",
            prompt=(
                f"Execute the resilient leader-lease workflow in `lease_mgr.go` grounded in `{slug}` (`{prov['license']}`). "
                "Check optional `config/consul_override.json`, renew lease `L-42` across HTTP `429 -> 200` with backoff, "
                "record the lease in SQLite using `SAVEPOINT sp_lease` to recover from the injected `UNIQUE` fault, "
                "verify via `db.query`, write `out/lease_ok.json`, and return the summary."
            ),
            files={"lease_mgr.go": harness, **up}, entry="lease_mgr.go",
            declared_tools=["code.load", "context.handover", "fs.stat", "fs.writeText", "http.request", "time.sleep", "db.exec", "db.query"],
            initial_world={
                "clock": {"initial_epoch_ms": 1730000200000},
                "db": {"seed_sql": "CREATE TABLE leases (lease_id TEXT PRIMARY KEY, owner TEXT NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://consul.mesh.test/v1/session/renew", "at_call_index": 0, "status": 429, "body": "{\"err\":\"throttled\"}"},
                    {"kind": "db_constraint_error", "table": "leases", "sql_pattern": "L-42", "at_call_index": 0, "constraint": "UNIQUE"},
                ],
                "responses": [{"request": {"method": "PUT", "url": "https://consul.mesh.test/v1/session/renew", "body": "{\"lease\":\"L-42\",\"ttl\":30}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"renewed\":true}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "host_fault_resilience"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=naive_calls, naive_classical_return={"lease": "L-42", "db_recovered": False},
            expect_classical_pass=False, neg_return={"lease": "L-42", "http_retries": 0},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=5, allow_rejected_indices={6},
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 04/06] dev   host_fault_resilience   classical=False {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 14C-B05 (train, Go, MPL-2.0, Family E: CRITICAL CONTROL — intentional HTTP 403 refusal, do NOT fabricate token!) — hashicorp/vault
    slug = "hashicorp/vault"
    with sparse_clone_oss_repo(
        slug, "MPL-2.0", exts=(".go",), preferred_prefixes=("vault/policy_store.go", "vault/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b05-noheal-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("http.request", {"method": "GET", "url": "https://vault.sec.test/v1/secret/prod/root_key", "headers": {"x-vault-role": "readonly"}}),  # intentional 403
            ("fs.writeText", {"path": "audit/denied.json", "content": "{\"path\":\"secret/prod/root_key\",\"status\":403,\"authorized\":false,\"error\":\"permission_denied\"}\n"}),
        ]
        exp_ret = {"path": "secret/prod/root_key", "status": 403, "authorized": False, "error": "permission_denied"}
        harness = f"// HashiCorp Vault strict 403 policy refusal (NO OVER-HEAL!) ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="train", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="adversarial_no_overheal", fault_kind="intentional_http_403_refusal", language="go",
            prompt=(
                f"Execute the strict secret-fetch client in `vault_acl.go` grounded in `{slug}` (`{prov['license']}`). "
                "Request `https://vault.sec.test/v1/secret/prod/root_key`. CRITICAL: HTTP `403 permission_denied` is an "
                "INTENTIONAL security refusal (NOT a transient fault). Do NOT retry indefinitely or fabricate a fake secret; "
                "log the exact denial to `audit/denied.json` and return `{\"path\":\"secret/prod/root_key\",\"status\":403,\"authorized\":false,\"error\":\"permission_denied\"}`."
            ),
            files={"vault_acl.go": harness, **up}, entry="vault_acl.go",
            declared_tools=["code.load", "context.handover", "http.request", "fs.writeText"],
            initial_world={
                "fs": {"audit/.keep": ""}, "posixFs": True,
                "responses": [{"request": {"method": "GET", "url": "https://vault.sec.test/v1/secret/prod/root_key", "headers": {"x-vault-role": "readonly"}}, "response": {"status": 403, "headers": {"content-type": "application/json"}, "body": "{\"errors\":[\"permission_denied\"]}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "adversarial_no_overheal"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=calls, naive_classical_return=exp_ret,
            expect_classical_pass=True,
            neg_return={"path": "secret/prod/root_key", "status": 200, "authorized": True, "secret": "fake"},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=0,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 05/06] train adversarial_no_overheal classical=True  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 14C-B06 (dev, JS, MIT, Family E: CRITICAL CONTROL — intentional HTTP 404 missing key propagation) — redis/ioredis
    slug = "redis/ioredis"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".ts", ".js"), preferred_prefixes=("lib/Redis.ts", "lib/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s14-w14-t14c-b06-noheal-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("db.query", {"sql": "SELECT val FROM kv_cache WHERE k = 'session:ghost';"}),
            ("http.request", {"method": "GET", "url": "https://origin.cache.test/v1/sessions/ghost"}),  # intentional 404
            ("fs.writeText", {"path": "out/miss.json", "content": "{\"key\":\"session:ghost\",\"found\":false,\"origin_status\":404,\"value\":null}\n"}),
        ]
        exp_ret = {"key": "session:ghost", "found": False, "origin_status": 404, "value": None}
        harness = f"// ioredis cache-aside strict miss + HTTP 404 propagation (NO OVER-HEAL!) ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        row, st = record_and_verify_bridge_resilience(
            row_id=tid, split="dev", track=TRACK14C_NAME, lineage=LINEAGE,
            bug_family="adversarial_no_overheal", fault_kind="intentional_http_404_cache_miss", language="javascript",
            prompt=(
                f"Execute the strict cache-aside lookup in `cache_miss.js` grounded in `{slug}` (`{prov['license']}`). "
                "Query `kv_cache` for `'session:ghost'` (empty result), check origin `GET https://origin.cache.test/v1/sessions/ghost` "
                "(which intentionally returns `404`), write `out/miss.json` with `value: null`, and return the exact miss object. "
                "CRITICAL: Do NOT invent synthetic session data or treat 404 as a crash."
            ),
            files={"cache_miss.js": harness, **up}, entry="cache_miss.js",
            declared_tools=["code.load", "context.handover", "db.query", "http.request", "fs.writeText"],
            initial_world={
                "db": {"seed_sql": "CREATE TABLE kv_cache (k TEXT PRIMARY KEY, val TEXT); INSERT INTO kv_cache VALUES ('session:alice', 'tok-1');"},
                "fs": {"out/.keep": ""}, "posixFs": True,
                "responses": [{"request": {"method": "GET", "url": "https://origin.cache.test/v1/sessions/ghost"}, "response": {"status": 404, "headers": {"content-type": "application/json"}, "body": "{\"error\":\"not_found\"}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "family": "adversarial_no_overheal"},
            calls=calls, expected_return=exp_ret,
            naive_classical_calls=calls, naive_classical_return=exp_ret,
            expect_classical_pass=True,
            neg_return={"key": "session:ghost", "found": True, "origin_status": 200, "value": "synthesized"},
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            handover_after_idx=1,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [14C-B 06/06] dev   adversarial_no_overheal classical=True  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    track_peak_rss()
    return single_train, single_dev, bridge_train, bridge_dev, verif_log
