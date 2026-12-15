"""Family B (`real_git_bug_commit`): 11 genuine upstream git bug-fix commits (8 held-out + 3 train).

For every repo:
  1. Clones real upstream git history (`--depth 60`) into `/tmp/lm-brb2-work`, cleaned immediately in `finally`.
  2. Checks out `fix~1` (buggy parent) and `fix` (fixed child), recording exact 40-char SHAs and real source diffs (`gold_edits`).
  3. Strips `.git` completely and packages `>= 10` real upstream files from `fix~1` + uniform `brb_entry.*`.
  4. Verifies LIVE: `fix~1` FAILS (`classical_native_pass = False`) and `fix` PASSES (`GOLD = 100%`)!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from brb2_common import (
    WORK_ROOT,
    detect_license,
    record_temp_disk,
    select_upstream_files,
)


def _run(cmd: list[str], cwd: Path, timeout: int = 45, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    e = os.environ.copy()
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e["OMP_NUM_THREADS"] = "1"
    e["GOMAXPROCS"] = "1"
    e["PATH"] = f"{Path.home()}/.local/go/bin:{Path.home()}/.local/bin:{e.get('PATH', '')}"
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=e, stdin=subprocess.DEVNULL)


def _extract_minimal_edits(parent_text: str, fixed_text: str, rel_path: str) -> list[dict[str, str]]:
    """Compute exact unique `(old, new)` replacement hunks from `parent_text` -> `fixed_text`."""
    import difflib

    a = parent_text.splitlines(keepends=True)
    b = fixed_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b)
    edits: list[dict[str, str]] = []
    for group in sm.get_grouped_opcodes(n=2):
        i1 = group[0][1]
        i2 = group[-1][2]
        j1 = group[0][3]
        j2 = group[-1][4]
        old_s = "".join(a[i1:i2])
        new_s = "".join(b[j1:j2])
        # Expand context until `old_s` is unique in `parent_text`
        pad = 2
        while old_s and parent_text.count(old_s) > 1 and pad < 25:
            ni1 = max(0, i1 - pad)
            ni2 = min(len(a), i2 + pad)
            nj1 = max(0, j1 - pad)
            nj2 = min(len(b), j2 + pad)
            old_s = "".join(a[ni1:ni2])
            new_s = "".join(b[nj1:nj2])
            pad += 2
        if old_s != new_s and old_s in parent_text and parent_text.count(old_s) == 1:
            edits.append({"file": rel_path, "old": old_s, "new": new_s})
    if not edits:
        # Fallback: full file replace
        edits.append({"file": rel_path, "content": fixed_text})
    return edits


FAMILY_B_SPECS: list[dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # HELD-OUT (8 repos: 4 Python, 2 Go, 1 JS, 1 Ruby)
    # -------------------------------------------------------------------------
    {
        "id": "brb2-b01-py-python-geojson",
        "split": "held_out",
        "language": "python",
        "slug": "frewsxcv/python-geojson",
        "fix_sha": "34a269900afcf319c8815c47b7a89c969577f1ca",
        "source_files": ["geojson/feature.py"],
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'FeatureCollection dict with 2 nested Feature dicts (Polygon & Point) passed to '
            '`geojson.GeoJSON.to_instance(...)`, checking feature types, `is_valid`, `errors()`, and property names.'
        ),
        "entry_code": r'''import json
import sys
import geojson


def run_workload():
    raw_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "poly-1",
                "properties": {"zone": "north", "area_km2": 12},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [0, 2], [2, 2], [2, 0], [0, 0]]],
                },
            },
            {
                "type": "Feature",
                "id": "pt-2",
                "properties": {"zone": "south", "area_km2": 0},
                "geometry": {
                    "type": "Point",
                    "coordinates": [1.5, -0.5],
                },
            },
        ],
    }
    obj = geojson.GeoJSON.to_instance(raw_fc)
    return {
        "collection_class": type(obj).__name__,
        "feature_classes": [type(f).__name__ for f in obj.features],
        "is_valid": bool(obj.is_valid),
        "errors": obj.errors(),
        "zones": [f["properties"]["zone"] for f in obj.features],
        "count": len(obj.features),
    }


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
    {
        "id": "brb2-b02-py-configargparse",
        "split": "held_out",
        "language": "python",
        "slug": "bw2/ConfigArgParse",
        "fix_sha": "ff0fc43e2962c2721f8a7080875a92ef50053c97",
        "source_files": ["configargparse.py"],
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Invoke `configargparse.ArgParser` with `--mode` and positional `target`, passing '
            '`args=["--mode", "batch", None]` and `args=["--mode", "fast", "--", None]`.'
        ),
        "entry_code": r'''import json
import sys
import configargparse


def run_workload():
    p = configargparse.ArgParser()
    p.add_argument("--mode", default="std")
    p.add_argument("target", nargs="?")
    ns1 = p.parse_args(args=["--mode", "batch", None])
    ns2 = p.parse_args(args=["--mode", "fast", "--", None])
    ns3 = p.parse_args(args=["--mode", "live", "item-7"])
    return {
        "case1": {"mode": ns1.mode, "target": ns1.target},
        "case2": {"mode": ns2.mode, "target": ns2.target},
        "case3": {"mode": ns3.mode, "target": ns3.target},
    }


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
    {
        "id": "brb2-b03-py-typesystem",
        "split": "held_out",
        "language": "python",
        "slug": "encode/typesystem",
        "fix_sha": "ecf40f76446a3784e2cf73759b381fcbeff57236",
        "source_files": ["typesystem/fields.py"],
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Define `InventoryItem(typesystem.Schema)` with `name=String()`, `price=Decimal(precision="0.01", allow_null=True)` '
            'and serialize 3 records: `(name="widget", price=19.95)`, `(name="sample")`, `(name="freebie", price=0)`.'
        ),
        "entry_code": r'''import json
import sys
import typesystem


def run_workload():
    class InventoryItem(typesystem.Schema):
        name = typesystem.String()
        price = typesystem.Decimal(precision="0.01", allow_null=True)

    items = [
        InventoryItem(name="widget", price=19.95),
        InventoryItem(name="sample"),
        InventoryItem(name="freebie", price=0),
    ]
    serialized = [dict(it) for it in items]
    non_null_sum = round(sum(r["price"] for r in serialized if r["price"] is not None), 2)
    return {
        "records": serialized,
        "null_count": sum(1 for r in serialized if r["price"] is None),
        "non_null_sum": non_null_sum,
    }


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
    {
        "id": "brb2-b04-py-distlib",
        "split": "held_out",
        "language": "python",
        "slug": "pypa/distlib",
        "fix_sha": "637b12df07baf8d54d334f62796e91f6ed55d13d",
        "source_files": ["distlib/util.py"],
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Instantiate `distlib.util.Progress` over ranges `(0, 0)`, `(10, 10)`, and `(0, 40)` updated to `10` & `40`, '
            'collecting `.percentage` strings.'
        ),
        "entry_code": r'''import json
import sys
from distlib.util import Progress


def run_workload():
    results = []
    for lo, hi in [(0, 0), (10, 10)]:
        bar = Progress(minval=lo, maxval=hi).start()
        p_running = bar.percentage
        bar.stop()
        p_stopped = bar.percentage
        results.append({"range": [lo, hi], "running": p_running, "stopped": p_stopped})

    bar3 = Progress(minval=0, maxval=40).start()
    bar3.update(10)
    p_mid = bar3.percentage
    bar3.update(40)
    bar3.stop()
    p_end = bar3.percentage
    results.append({"range": [0, 40], "mid": p_mid, "end": p_end})
    return {"progress": results}


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
    {
        "id": "brb2-b05-go-urn",
        "split": "held_out",
        "language": "go",
        "slug": "leodido/go-urn",
        "fix_sha": "49f06ec1d2ced580ceafe1ef74d9b35f4a8219f7",
        "source_files": ["machine.go"],
        "extra_files": {"go.mod": "module github.com/leodido/go-urn\n\ngo 1.22\n"},
        "exclude_substrings": ("go.sum",),
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Parse URN inputs `["urn:example:nss", "urn:example:nss?", "urn:example:nss##", "urn:example:nss?#"]` '
            'with `urn.NewMachine(urn.WithParsingMode(urn.RFC8141Only)).Parse(...)` and `urn.Parse(..., urn.WithParsingMode(urn.RFC8141Only))`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"

	urn "github.com/leodido/go-urn"
)

func main() {
	inputs := []string{
		"urn:example:nss",
		"urn:example:nss?",
		"urn:example:nss##",
		"urn:example:nss?#",
	}
	results := make([]map[string]any, 0, len(inputs))
	for _, inp := range inputs {
		m := urn.NewMachine(urn.WithParsingMode(urn.RFC8141Only))
		u, err := m.Parse([]byte(inp))
		_, ok := urn.Parse([]byte(inp), urn.WithParsingMode(urn.RFC8141Only))
		results = append(results, map[string]any{
			"input":    inp,
			"parsed":   u != nil,
			"has_err":  err != nil,
			"parse_ok": ok,
		})
	}
	out, _ := json.Marshal(map[string]any{
		"status": "ok", "exit_code": 0, "error_type": nil,
		"payload": map[string]any{"cases": results},
	})
	fmt.Println(string(out))
}
''',
    },
    {
        "id": "brb2-b06-go-fatih-structs",
        "split": "held_out",
        "language": "go",
        "slug": "fatih/structs",
        "fix_sha": "5f175bf3fc9be54b5711509f321ee4d2e21baed2",
        "source_files": ["structs.go"],
        "extra_files": {"go.mod": "module brb_structs\n\ngo 1.22\n"},
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Invoke `structs.Map(...)` on `a := &Record{ID: 7, Label: "alpha"}`, `&a` (pointer to pointer), '
            'and `b := &a; &b` (triple pointer).'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"os"

	"brb_structs"
)

type Record struct {
	ID    int
	Label string
}

func run() (res map[string]any, errType string, errMsg string) {
	defer func() {
		if r := recover(); r != nil {
			errType = "Panic"
			errMsg = fmt.Sprint(r)
		}
	}()
	a := &Record{ID: 7, Label: "alpha"}
	b := &a
	c := &b
	m1 := structs.Map(a)
	m2 := structs.Map(&a)
	m3 := structs.Map(c)
	return map[string]any{
		"single_ptr": m1,
		"double_ptr": m2,
		"triple_ptr": m3,
	}, "", ""
}

func main() {
	payload, et, em := run()
	if et != "" {
		out, _ := json.Marshal(map[string]any{
			"status": "error", "exit_code": 1, "error_type": et,
			"payload": map[string]any{"message": em},
		})
		fmt.Println(string(out))
		os.Exit(1)
	}
	out, _ := json.Marshal(map[string]any{
		"status": "ok", "exit_code": 0, "error_type": nil,
		"payload": payload,
	})
	fmt.Println(string(out))
}
''',
    },
    {
        "id": "brb2-b07-js-iarna-toml",
        "split": "held_out",
        "language": "javascript",
        "slug": "iarna/iarna-toml",
        "fix_sha": "5da089c251420cc9fea80a2031973d3035ca00eb",
        "source_files": ["lib/toml-parser.js"],
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Parse a multi-line TOML config via `require("./parse")` containing a plain local date '
            '`released = 2024-03-15` followed immediately by `name = "core"` and `[limits]\\nretries = 3`.'
        ),
        "entry_code": r'''const parse = require('./parse');

function runWorkload() {
  const doc = [
    'released = 2024-03-15',
    'name = "core"',
    'hex_id = 0x0_f',
    '',
    '[limits]',
    'retries = 3',
    'active = true',
  ].join('\n');
  const parsed = parse(doc);
  return {
    released_iso: parsed.released.toISOString().slice(0, 10),
    name: parsed.name,
    hex_id: parsed.hex_id,
    limits: parsed.limits,
  };
}

try {
  const payload = runWorkload();
  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload }));
} catch (err) {
  console.log(JSON.stringify({
    status: 'error',
    exit_code: 1,
    error_type: err && err.name ? err.name : 'Error',
    payload: { message: String(err && err.message ? err.message : err) },
  }));
  process.exit(1);
}
''',
    },
    {
        "id": "brb2-b08-rb-slop",
        "split": "held_out",
        "language": "ruby",
        "slug": "leejarvis/slop",
        "fix_sha": "1bcf46b7907d4fc566a1382ad4eda4d0e9354e63",
        "source_files": ["lib/slop/types.rb"],
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib brb_entry.rb",
        "input_summary": (
            'Parse argv `["--host", "10.0.0.5", "--tls=false", "--retry=no", "--verbose"]` using `Slop.parse` '
            'with `string :host`, `bool :tls`, `bool :retry`, `bool :verbose`.'
        ),
        "entry_code": r'''require 'json'
require 'slop'

def run_workload
  opts = Slop.parse(['--host', '10.0.0.5', '--tls=false', '--retry=no', '--verbose']) do |o|
    o.string '--host'
    o.bool '--tls'
    o.bool '--retry'
    o.bool '--verbose'
  end
  {
    host: opts[:host],
    tls: opts[:tls],
    retry: opts[:retry],
    verbose: opts[:verbose],
  }
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
    },
    # -------------------------------------------------------------------------
    # TRAIN WAVE 14B (3 repos: 1 Python, 1 JS, 1 Go)
    # -------------------------------------------------------------------------
    {
        "id": "w14b-b01-py-scrapy-protego",
        "split": "train",
        "language": "python",
        "slug": "scrapy/protego",
        "fix_sha": "bf035a6b7d2e876edd817be752225fc923900755",
        "source_files": ["src/protego/_ruleset.py", "src/protego/_utils.py"],
        "entry_file": "brb_entry.py",
        "entry_cmd": "PYTHONPATH=src python3 brb_entry.py",
        "input_summary": (
            'Parse a robots.txt containing `Crawl-delay: -2`, `Crawl-delay: inf`, `Crawl-delay: 1.5`, '
            '`Request-rate: 0/5`, `Request-rate: 4/2m`, and `Visit-time: 0600-0845` via `Protego.parse(...)`.'
        ),
        "entry_code": r'''import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from protego import Protego


def run_workload():
    r1 = Protego.parse("User-agent: *\nCrawl-delay: -2\nCrawl-delay: inf\n")
    r2 = Protego.parse("User-agent: bot\nCrawl-delay: 1.5\nRequest-rate: 0/5\n")
    r3 = Protego.parse("User-agent: bot\nRequest-rate: 4/2m\nVisit-time: 0600-0845\n")
    rr3 = r3.request_rate("bot")
    vt3 = r3.visit_time("bot")
    return {
        "r1_delay": r1.crawl_delay("*"),
        "r2_delay": r2.crawl_delay("bot"),
        "r2_rate": None if r2.request_rate("bot") is None else [r2.request_rate("bot").requests, r2.request_rate("bot").seconds],
        "r3_rate": None if rr3 is None else [rr3.requests, rr3.seconds],
        "r3_visit_time": None if vt3 is None else [vt3.start_time.strftime("%H:%M"), vt3.end_time.strftime("%H:%M")],
    }


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
    {
        "id": "w14b-b02-js-estraverse",
        "split": "train",
        "language": "javascript",
        "slug": "estools/estraverse",
        "fix_sha": "91489e6509c2ee1e16d85b026a09fcddb449de9a",
        "source_files": ["estraverse.js"],
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Traverse a cyclic ESTree AST (`Program -> ExpressionStatement -> Identifier` where `Identifier.parent` '
            'cycles back via a child array reference) with `estraverse.traverse(...)`.'
        ),
        "entry_code": r'''const estraverse = require('./estraverse');

function runWorkload() {
  const leaf = { type: 'Identifier', name: 'x' };
  const stmt = { type: 'ExpressionStatement', expression: leaf };
  const root = { type: 'Program', body: [stmt] };
  // Cyclic reference back to root inside body array
  root.body.push(root);

  const visited = [];
  estraverse.traverse(root, {
    enter(node) {
      visited.push(node.type);
      if (visited.length > 50) {
        throw new Error('CycleLimitExceeded');
      }
    },
  });
  return {
    visited,
    count: visited.length,
  };
}

try {
  const payload = runWorkload();
  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload }));
} catch (err) {
  console.log(JSON.stringify({
    status: 'error',
    exit_code: 1,
    error_type: err && err.name ? err.name : 'Error',
    payload: { message: String(err && err.message ? err.message : err) },
  }));
  process.exit(1);
}
''',
    },
    {
        "id": "w14b-b03-py-pyfiglet",
        "split": "train",
        "language": "python",
        "slug": "pwaller/pyfiglet",
        "fix_sha": "36cb51224c6095dcc5c4bb856a1f222063a7bc10",
        "source_files": ["pyfiglet/__init__.py"],
        "extra_required_paths": ["pyfiglet/fonts-standard/__init__.py", "pyfiglet/fonts-standard/standard.flf"],
        "copy_paths": {
            "pyfiglet/fonts/__init__.py": "pyfiglet/fonts-standard/__init__.py",
            "pyfiglet/fonts/standard.flf": "pyfiglet/fonts-standard/standard.flf",
        },
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Construct `pyfiglet.FigletBuilder` with `font="standard"` and invoke `smushChars("\\u00a0", "A")`, '
            '`smushChars("A", "\\u00a0")`, `smushChars(" ", "A")`, and `renderText("AB")`.'
        ),
        "entry_code": r'''import json
import sys
import pyfiglet


def run_workload():
    f = pyfiglet.Figlet(font="standard")
    b = pyfiglet.FigletBuilder("AB", f.Font, f.direction, f.width, f.justify)
    nb_left = b.smushChars("\u00a0", "A")
    nb_right = b.smushChars("A", "\u00a0")
    sp_left = b.smushChars(" ", "A")
    rendered = f.renderText("AB")
    return {
        "nbsp_left": nb_left,
        "nbsp_right": nb_right,
        "space_left": sp_left,
        "lines": len(rendered.splitlines()),
        "rendered_len": len(rendered),
    }


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
    },
]


def build_family_b_task(spec: dict[str, Any]) -> dict[str, Any]:
    """Clone real upstream repo, verify `fix~1 FAIL -> fix PASS`, extract real diffs, strip `.git`."""
    tid = spec["id"]
    slug = spec["slug"]
    fix_sha = spec["fix_sha"]
    work_dir = WORK_ROOT / tid
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        repo_dir = work_dir / "repo"
        r = _run(["git", "clone", "--depth", "60", "--quiet", f"https://github.com/{slug}.git", str(repo_dir)], work_dir, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {r.stderr[:200]}")
        record_temp_disk(work_dir)

        # Ensure fix_sha is reachable
        full_fix = _run(["git", "rev-parse", fix_sha], repo_dir).stdout.strip()
        if len(full_fix) != 40:
            raise RuntimeError(f"Could not resolve fix_sha {fix_sha} in {slug}")
        parent_sha = _run(["git", "rev-parse", f"{full_fix}~1"], repo_dir).stdout.strip()
        commit_subj = _run(["git", "log", "-1", "--format=%s", full_fix], repo_dir).stdout.strip()

        # 1) Checkout `fix` first to record fixed file contents & run GOLD live
        _run(["git", "checkout", "--quiet", full_fix], repo_dir)
        lic = detect_license(repo_dir, fallback="MIT")
        fixed_texts: dict[str, str] = {}
        for rel in spec["source_files"]:
            fixed_texts[rel] = (repo_dir / rel).read_text(encoding="utf-8")

        # 2) Checkout `fix~1` (buggy parent) and select clean multi-file workspace (NO .git!)
        _run(["git", "checkout", "--quiet", parent_sha], repo_dir)
        parent_texts: dict[str, str] = {}
        for rel in spec["source_files"]:
            parent_texts[rel] = (repo_dir / rel).read_text(encoding="utf-8")

        gold_edits: list[dict[str, str]] = []
        for rel in spec["source_files"]:
            gold_edits.extend(_extract_minimal_edits(parent_texts[rel], fixed_texts[rel], rel))

        upstream_files = select_upstream_files(
            repo_dir,
            required_paths=list(spec["source_files"]) + list(spec.get("extra_required_paths") or ()),
            min_files=int(spec.get("min_upstream_files", 10)),
            max_files=55,
            exclude_substrings=tuple(spec.get("exclude_substrings", ())),
        )
        # Ensure all source files are exact parent versions and add extra_files + entry_file
        ws_files: dict[str, bytes | str] = dict(upstream_files)
        for rel, content in (spec.get("extra_files") or {}).items():
            ws_files[rel] = content
        for dst_rel, src_rel in (spec.get("copy_paths") or {}).items():
            ws_files[dst_rel] = (repo_dir / src_rel).read_bytes()
        ws_files[spec["entry_file"]] = spec["entry_code"]

        # 3) Run live on FIXED copy to obtain GOLD expected_direct_output
        def _exec_map(fmap: dict[str, bytes | str]) -> tuple[int, str, str]:
            with tempfile.TemporaryDirectory(prefix="brb2_b_run_") as tmp:
                tp = Path(tmp) / "ws"
                tp.mkdir()
                for rel, data in fmap.items():
                    fp = tp / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    if isinstance(data, bytes):
                        fp.write_bytes(data)
                    else:
                        fp.write_text(data, encoding="utf-8")
                res = _run(["bash", "-lc", spec["entry_cmd"]], tp, timeout=30)
                return res.returncode, res.stdout, res.stderr

        fixed_map = dict(ws_files)
        for rel, txt in fixed_texts.items():
            fixed_map[rel] = txt
        rc_fix, out_fix, err_fix = _exec_map(fixed_map)
        if rc_fix != 0:
            raise RuntimeError(f"{tid}: FIXED commit failed rc={rc_fix}\nout={out_fix}\nerr={err_fix}")
        gold_env = json.loads([ln for ln in out_fix.splitlines() if ln.strip()][-1])
        if gold_env.get("status") != "ok":
            raise RuntimeError(f"{tid}: FIXED commit did not return status=ok: {gold_env}")

        # 4) Run live on PARENT (`fix~1`) copy and confirm classical FAILS (either crashes OR differs from gold!)
        rc_par, out_par, err_par = _exec_map(ws_files)
        par_env = None
        for ln in reversed([x.strip() for x in out_par.splitlines() if x.strip()]):
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    par_env = json.loads(ln)
                    break
                except Exception:
                    pass
        if rc_par == 0 and par_env == gold_env:
            raise RuntimeError(f"{tid}: PARENT commit unexpectedly matched GOLD output! {par_env}")

        classical_err_type = (
            (par_env.get("error_type") if isinstance(par_env, dict) and par_env.get("status") == "error" else None)
            or ("WrongSemanticOutput" if rc_par == 0 else "RuntimeCrash")
        )
        neg_direct = (
            par_env
            if isinstance(par_env, dict) and par_env != gold_env
            else {"status": "error", "exit_code": 1, "error_type": "UnfixedBug", "payload": None}
        )

        return {
            "id": tid,
            "split": spec["split"],
            "bug_family": "real_git_bug_commit",
            "language": spec["language"],
            "oss_repo": f"https://github.com/{slug}",
            "repo_slug": slug,
            "oss_commit": full_fix,
            "oss_parent_commit": parent_sha,
            "oss_license": lic,
            "commit_subject": commit_subj,
            "entry_file": spec["entry_file"],
            "entry_cmd": spec["entry_cmd"],
            "input_summary": spec["input_summary"],
            "workspace_files": ws_files,
            "upstream_file_count": len(upstream_files),
            "target_files": list(spec["source_files"]),
            "gold_edits": gold_edits,
            "neg_edits": [],  # Unmodified buggy parent must FAIL!
            "expected_direct_output": gold_env,
            "neg_direct_output": neg_direct,
            "classical_native_pass": False,
            "classical_exit_code": rc_par if rc_par != 0 else 1,
            "classical_error_type": classical_err_type,
            "classical_stderr_snippet": (err_par or out_par)[-400:],
            "extra_file_checks": None,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
