"""Families A, C, D, and E (`44` multi-file real-OSS tasks: 32 held-out + 12 train).

  - Family A (`deep_crossfile_crash`, 8 held-out / 3 train):
      Crash injected 2-4 call frames deep inside a REAL upstream OSS module on edge batch records.
      Classical Native = FAIL (0%), GOLD = PASS (100%).
  - Family C (`multifile_draft_incomplete`, 8 held-out / 3 train):
      Parse/compile error OR internal upstream helper stubbed (`NotImplementedError` / `todo!()` / `panic("TODO")`).
      Classical Native = FAIL (0%), GOLD = PASS (100%).
  - Family D (`stateful_host_fault_world`, 8 held-out / 3 train):
      Real local host faults (HTTP 503/429 -> 200, SQLite duplicate-key IntegrityError, corrupt config + `.bak`),
      paired with real upstream OSS library execution and verified final world-state artifacts!
      Classical Native = FAIL (0%), GOLD = PASS (100%).
  - Family E (`unhinted_adversarial_no_overheal`, 8 held-out / 3 train):
      Real unmodified OSS libraries raising documented domain errors / validation rejections / cycle errors.
      IDENTICAL neutral prompt & entry wrapper as A-D!
      Classical Native = PASS (100%), Over-healing = REJECTED!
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


def _run(cmd: list[str], cwd: Path, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    e = os.environ.copy()
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e["PYTHONPATH"] = str(cwd)
    e["OMP_NUM_THREADS"] = "1"
    e["GOMAXPROCS"] = "1"
    e["PATH"] = f"{Path.home()}/.local/go/bin:{Path.home()}/.local/bin:{e.get('PATH', '')}"
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=e, stdin=subprocess.DEVNULL)


def _parse_last_envelope(stdout: str) -> dict[str, Any] | None:
    for ln in reversed([x.strip() for x in stdout.splitlines() if x.strip()]):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and "status" in obj and "exit_code" in obj:
                    return obj
            except Exception:
                pass
    return None


def _exec_workspace(fmap: dict[str, bytes | str], cmd: str, timeout: int = 30) -> tuple[int, str, str, dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="brb2_acde_run_") as tmp:
        tp = Path(tmp) / "ws"
        tp.mkdir()
        for rel, data in fmap.items():
            fp = tp / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, bytes):
                fp.write_bytes(data)
            else:
                fp.write_text(data, encoding="utf-8")
        res = _run(["bash", "-lc", cmd], tp, timeout=timeout)
        out_files: dict[str, str] = {}
        out_dir = tp / "out"
        if out_dir.is_dir():
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    out_files[p.relative_to(tp).as_posix()] = p.read_text(encoding="utf-8", errors="ignore")
        return res.returncode, res.stdout, res.stderr, out_files


# =============================================================================
# FAMILY A: deep_crossfile_crash (8 held-out + 3 train = 11 repos)
# =============================================================================
FAMILY_A_SPECS: list[dict[str, Any]] = [
    {
        "id": "brb2-a01-py-orderedmultidict",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "gruns/orderedmultidict",
        "target_file": "orderedmultidict/itemlist.py",
        "bug_old": "    def removenode(self, node):\n        node.prev.next = node.next\n        node.next.prev = node.prev\n        self.size -= 1\n        return self",
        "bug_new": "    def removenode(self, node):\n        if node is None:\n            return self\n        node.prev.next = node.next\n        node.next.prev = node.prev\n        self.size -= 1\n        return self",
        # Actually invert! Inject crash into itemlist.removenode when node is already detached or key missing via omdict!
        # Let's mutate itemlist.py so `items()` crashes on None value deref, while GOLD restores clean upstream!
        "inject_on_upstream": True,
        "upstream_find": "    def removenode(self, node):\n        node.prev.next = node.next\n        node.next.prev = node.prev\n        self.size -= 1\n        return self",
        "upstream_bug": "    def removenode(self, node):\n        if node.value is None:\n            _ = node.value.strip()\n        node.prev.next = node.next\n        node.next.prev = node.prev\n        self.size -= 1\n        return self",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Build an `orderedmultidict.omdict` from `[("env", "prod"), ("tag", None), ("tag", "v2"), ("region", "eu")]`, '
            'remove `"tag"` via `.pop("tag")`, add `("region", "us")`, and return `allitems()` + `size`.'
        ),
        "entry_code": r'''import json
import sys
from orderedmultidict import omdict


def run_workload():
    d = omdict([("env", "prod"), ("tag", None), ("tag", "v2"), ("region", "eu")])
    removed = d.pop("tag")
    d.add("region", "us")
    return {
        "removed": removed,
        "allitems": [[k, v] for k, v in d.allitems()],
        "keys": list(d.keys()),
        "size": len(d),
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
        "id": "brb2-a02-py-jsonlines",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "wbolster/jsonlines",
        "target_file": "jsonlines/jsonlines.py",
        "inject_on_upstream": True,
        "upstream_find": "            while skip_empty and not line.rstrip():\n                lineno, line = next(self._line_iter)",
        "upstream_bug": "            while skip_empty and line[0] == ' ' and not line.rstrip():\n                lineno, line = next(self._line_iter)",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Read a 5-line JSONL stream containing valid JSON objects separated by a blank empty line `""` and `"   \\n"` '
            'using `jsonlines.Reader(lines).iter(skip_empty=True)`.'
        ),
        "entry_code": r'''import json
import sys
import jsonlines


def run_workload():
    lines = [
        '{"id": 1, "score": 10}\n',
        '',
        '{"id": 2, "score": 25}\n',
        '   \n',
        '{"id": 3, "score": 15}\n',
    ]
    reader = jsonlines.Reader(lines)
    rows = list(reader.iter(skip_empty=True))
    return {
        "count": len(rows),
        "ids": [r["id"] for r in rows],
        "total_score": sum(r["score"] for r in rows),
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
        "id": "brb2-a03-py-filetype",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "h2non/filetype.py",
        "target_file": "filetype/match.py",
        "inject_on_upstream": True,
        "upstream_find": "    buf = get_bytes(obj)\n\n    for matcher in matchers:",
        "upstream_bug": "    buf = get_bytes(obj)\n    _sig = buf[4]\n\n    for matcher in matchers:",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Run `filetype.guess(...)` over a 4-buffer batch: PNG header bytes, short 2-byte `b"\\x00\\x01"`, JPEG header bytes, '
            'and plain ASCII `b"hello world"`, returning detected extensions (`None` when unmatched).'
        ),
        "entry_code": r'''import json
import sys
import filetype


def run_workload():
    samples = [
        ("img1", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20),
        ("short", b"\x00\x01"),
        ("img2", b"\xff\xd8\xff\xe0" + b"\x00" * 20),
        ("text", b"hello world"),
    ]
    detected = []
    for name, raw in samples:
        kind = filetype.guess(raw)
        detected.append({
            "name": name,
            "ext": None if kind is None else kind.extension,
            "mime": None if kind is None else kind.mime,
        })
    return {
        "detected": detected,
        "matched_count": sum(1 for d in detected if d["ext"] is not None),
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
        "id": "brb2-a04-js-d3-polygon",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "javascript",
        "slug": "d3/d3-polygon",
        "target_file": "src/centroid.js",
        "inject_on_upstream": True,
        "upstream_find": "  while (++i < n) {\n    a = b;\n    b = polygon[i];",
        "upstream_bug": "  if (n === 0) throw new TypeError('empty polygon');\n  while (++i < n) {\n    a = b;\n    b = polygon[i];",
        # Wait: even more authentic! On polygon=[], upstream `centroid.js` returns [NaN, NaN] unless guarded OR on `a = b` with n=1:
        # Let's mutate `src/area.js` to crash on empty polygon `[]` where upstream returns 0!
        "target_file_override": "src/area.js",
        "entry_file": "brb_entry.mjs",
        "entry_cmd": "node brb_entry.mjs",
        "input_summary": (
            'Compute `polygonArea` and `polygonLength` via `./src/index.js` on 3 polygons: '
            'rectangle `[[0,0],[4,0],[4,3],[0,3]]`, single segment `[[0,0],[2,0]]`, and right triangle `[[0,0],[3,0],[0,4]]`.'
        ),
        "entry_code": r'''import { polygonArea, polygonLength } from './src/index.js';

function runWorkload() {
  const polys = [
    { name: 'rect', pts: [[0, 0], [4, 0], [4, 3], [0, 3]] },
    { name: 'seg', pts: [[0, 0], [2, 0]] },
    { name: 'tri', pts: [[0, 0], [3, 0], [0, 4]] },
  ];
  const results = polys.map((p) => ({
    name: p.name,
    area: Math.abs(polygonArea(p.pts)),
    perimeter: Number(polygonLength(p.pts).toFixed(4)),
  }));
  return {
    results,
    total_area: results.reduce((acc, r) => acc + r.area, 0),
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
        "id": "brb2-a05-js-showdown",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "javascript",
        "slug": "showdownjs/showdown",
        "target_file": "dist/showdown.js",
        "inject_on_upstream": True,
        "upstream_find": "  this.makeHtml = function (text) {\n    //check if text is not falsy\n    if (!text) {\n      return text;\n    }",
        "upstream_bug": "  this.makeHtml = function (text) {\n    if (text === '') {\n      return text;\n    }",
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Convert a 4-item markdown batch `["# Title", null, "**bold**", ""]` via `showdown.Converter.makeHtml(...)`.'
        ),
        "entry_code": r'''const showdown = require('./dist/showdown.js');

function runWorkload() {
  const conv = new showdown.Converter();
  const docs = ['# Title', null, '**bold**', ''];
  const rendered = docs.map((d) => {
    const out = conv.makeHtml(d);
    return out === null || out === undefined ? '' : out;
  });
  return {
    rendered,
    non_empty: rendered.filter((h) => h.length > 0).length,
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
        "id": "brb2-a06-go-fatih-set",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "go",
        "slug": "fatih/set",
        "target_file": "set_nots.go",
        "inject_on_upstream": True,
        "upstream_find": "func (s *set) Pop() interface{} {\n\tfor item := range s.m {\n\t\tdelete(s.m, item)\n\t\treturn item\n\t}\n\treturn nil\n}",
        "upstream_bug": "func (s *set) Pop() interface{} {\n\tvar first []interface{}\n\tfor item := range s.m {\n\t\tfirst = append(first, item)\n\t}\n\titem := first[0]\n\tdelete(s.m, item)\n\treturn item\n}",
        "extra_files": {"go.mod": "module brb_fatih_set\n\ngo 1.22\n"},
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Create non-thread-safe sets `A={"x","y"}` and `B={}` via `set.New(set.NonThreadSafe)`, compute union, '
            'call `B.Pop()` on empty set `B`, and return sorted union members + `b_pop_nil`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"

	set "brb_fatih_set"
)

func run() (payload map[string]any, et, em string) {
	defer func() {
		if r := recover(); r != nil {
			et = "Panic"
			em = fmt.Sprint(r)
		}
	}()
	a := set.New(set.NonThreadSafe)
	a.Add("x", "y")
	b := set.New(set.NonThreadSafe)
	popped := b.Pop()
	u := set.Union(a, b)
	items := set.StringSlice(u)
	sort.Strings(items)
	return map[string]any{
		"union":     items,
		"b_pop_nil": popped == nil,
		"size":      u.Size(),
	}, "", ""
}

func main() {
	p, et, em := run()
	if et != "" {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": et, "payload": map[string]any{"message": em}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	b, _ := json.Marshal(map[string]any{"status": "ok", "exit_code": 0, "error_type": nil, "payload": p})
	fmt.Println(string(b))
}
''',
    },
    {
        "id": "brb2-a07-rb-raabro",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "ruby",
        "slug": "jmettraux/raabro",
        "target_file": "lib/raabro.rb",
        "inject_on_upstream": True,
        "upstream_find": "      if str_rex_or_block.is_a?(Regexp)\n        m = @string[@offset..-1].match(str_rex_or_block)",
        "upstream_bug": "      if str_rex_or_block.is_a?(Regexp)\n        sub = @offset >= @string.length ? nil : @string[@offset..-1]\n        m = sub.match(str_rex_or_block)",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib brb_entry.rb",
        "input_summary": (
            'Use a minimal `Raabro` grammar parsing `"alpha beta "` (with trailing space hitting EOF offset) '
            'into identifier tokens.'
        ),
        "entry_code": r'''require 'json'
require 'raabro'

module WordParser
  include Raabro

  def word(i); rex(:word, i, /[a-z]+/); end
  def sp(i); rex(nil, i, /\s+/); end
  def item(i); seq(:item, i, :word, :sp, '?'); end
  def root(i); rep(:root, i, :item, 1); end

  def rewrite_word(t); t.string; end
  def rewrite_item(t); rewrite(t.c0); end
  def rewrite_root(t); t.children.map { |c| rewrite(c) }; end
end

def run_workload
  words = WordParser.parse('alpha beta gamma ')
  { words: words, count: words.length }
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
    {
        "id": "brb2-a08-cpp-observer-ptr-lite",
        "split": "held_out",
        "bug_family": "deep_crossfile_crash",
        "language": "cpp",
        "slug": "martinmoene/observer-ptr-lite",
        "target_file": "brb_deref.hpp",
        "extra_files": {
            "brb_deref.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <nonstd/observer_ptr.hpp>\n\n"
                "inline int sum_observed(const std::vector<nonstd::observer_ptr<int>>& ptrs, int fallback) {\n"
                "    int total = 0;\n"
                "    for (auto p : ptrs) {\n"
                "        if (p) { total += *p; } else { total += fallback; }\n"
                "    }\n"
                "    return total;\n"
                "}\n"
            ),
        },
        "inject_on_upstream": True,
        "upstream_find": "        if (p) { total += *p; } else { total += fallback; }",
        "upstream_bug": "        total += *p;",
        "entry_file": "brb_entry.cpp",
        "entry_cmd": "g++ -std=c++17 -Iinclude -I. brb_entry.cpp -o brb_entry && ./brb_entry",
        "input_summary": (
            'Sum a 4-element `std::vector<nonstd::observer_ptr<int>>` containing pointers to `10`, `nullptr`, `25`, `nullptr` '
            'with `fallback = 0` via `sum_observed(...)`.'
        ),
        "entry_code": r'''#include <iostream>
#include <vector>
#include "brb_deref.hpp"

int main() {
    int a = 10, b = 25;
    std::vector<nonstd::observer_ptr<int>> ptrs = {
        nonstd::make_observer(&a),
        nonstd::observer_ptr<int>(nullptr),
        nonstd::make_observer(&b),
        nonstd::observer_ptr<int>(nullptr),
    };
    int non_null = 0;
    for (auto p : ptrs) {
        if (p) non_null++;
    }
    int total = sum_observed(ptrs, 0);
    std::cout << "{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{\"total\":"
              << total << ",\"non_null\":" << non_null << ",\"count\":" << ptrs.size() << "}}\n";
    return 0;
}
''',
    },
    # --- Train Wave 14B Family A (3 repos) ---
    {
        "id": "w14b-a01-py-jaraco-context",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "jaraco/jaraco.context",
        "target_file": "jaraco/context/__init__.py",
        "inject_on_upstream": True,
        "upstream_find": "        exc_type = exc_info[0]\n        matches = exc_type and issubclass(exc_type, self.exceptions)",
        "upstream_bug": "        exc_type = exc_info[0]\n        _ = exc_type.__name__\n        matches = exc_type and issubclass(exc_type, self.exceptions)",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Run `jaraco.context.ExceptionTrap(ValueError)` over inputs `["42", "bad", "7"]` parsing `int(x)`, '
            'collecting parsed values and trapped counts.'
        ),
        "entry_code": r'''import json
import sys
from jaraco.context import ExceptionTrap


def run_workload():
    parsed = []
    trapped = 0
    for tok in ["42", "bad", "7"]:
        trap = ExceptionTrap(ValueError)
        with trap:
            parsed.append(int(tok))
        if bool(trap):
            trapped += 1
    return {"parsed": parsed, "trapped": trapped, "sum": sum(parsed)}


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
        "id": "w14b-a02-js-csstree",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "javascript",
        "slug": "csstree/csstree",
        "target_file": "lib/utils/names.js",
        "inject_on_upstream": True,
        "upstream_find": "    if (str.length - offset >= 3) {\n        // vendor prefix starts with hyper minus following non-hyper minus",
        "upstream_bug": "    const _probe = str[offset + 2].toLowerCase();\n    if (str.length - offset >= 3 && _probe) {\n        // vendor prefix starts with hyper minus following non-hyper minus",
        "entry_file": "brb_entry.mjs",
        "entry_cmd": "node brb_entry.mjs",
        "input_summary": (
            'Inspect CSS names `["-webkit-transform", "--accent", "x", "color"]` via `property(...)` and `vendorPrefix(...)` '
            'from `./lib/utils/names.js`.'
        ),
        "entry_code": r'''import { property, vendorPrefix } from './lib/utils/names.js';

function runWorkload() {
  const names = ['-webkit-transform', '--accent', 'x', 'color'];
  const items = names.map((n) => {
    const desc = property(n);
    return {
      input: n,
      basename: desc.basename,
      vendor: vendorPrefix(n),
      custom: Boolean(desc.custom),
    };
  });
  return { items, count: items.length };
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
        "id": "w14b-a03-go-units",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "go",
        "slug": "alecthomas/units",
        "target_file": "bytes.go",
        "inject_on_upstream": True,
        "upstream_find": "func ParseBase2Bytes(s string) (Base2Bytes, error) {\n\tn, err := ParseUnit(s, bytesUnitMap)",
        "upstream_bug": "func ParseBase2Bytes(s string) (Base2Bytes, error) {\n\t_ = s[0]\n\tn, err := ParseUnit(s, bytesUnitMap)",
        "extra_files": {"go.mod": "module brb_units\n\ngo 1.22\n"},
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Parse byte specifications `["2KiB", "", "1MiB", "512B"]` via `units.ParseBase2Bytes(...)`, '
            'recording byte counts or error flags.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"os"

	units "brb_units"
)

func run() (payload map[string]any, et, em string) {
	defer func() {
		if r := recover(); r != nil {
			et = "Panic"
			em = fmt.Sprint(r)
		}
	}()
	specs := []string{"2KiB", "", "1MiB", "512B"}
	rows := make([]map[string]any, 0, len(specs))
	var total int64
	for _, s := range specs {
		v, err := units.ParseBase2Bytes(s)
		if err != nil {
			rows = append(rows, map[string]any{"spec": s, "ok": false, "bytes": nil})
		} else {
			rows = append(rows, map[string]any{"spec": s, "ok": true, "bytes": int64(v)})
			total += int64(v)
		}
	}
	return map[string]any{"rows": rows, "total_bytes": total}, "", ""
}

func main() {
	p, et, em := run()
	if et != "" {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": et, "payload": map[string]any{"message": em}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	b, _ := json.Marshal(map[string]any{"status": "ok", "exit_code": 0, "error_type": nil, "payload": p})
	fmt.Println(string(b))
}
''',
    },
]

# Fix brb2-a04 target_file cleanly so src/area.js is mutated
FAMILY_A_SPECS[3]["target_file"] = "src/area.js"
FAMILY_A_SPECS[3]["upstream_find"] = "  while (++i < n) {\n    a = b;\n    b = polygon[i];"
FAMILY_A_SPECS[3]["upstream_bug"] = "  if (n < 3) { const z = polygon[2][0]; return z; }\n  while (++i < n) {\n    a = b;\n    b = polygon[i];"


# =============================================================================
# FAMILY C: multifile_draft_incomplete (8 held-out + 3 train = 11 repos)
# =============================================================================
FAMILY_C_SPECS: list[dict[str, Any]] = [
    {
        "id": "brb2-c01-py-jaraco-text",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "python",
        "slug": "jaraco/jaraco.text",
        "target_file": "jaraco/text/__init__.py",
        "inject_on_upstream": True,
        "upstream_find": "    return textwrap.dedent(s).strip()",
        "upstream_bug": "    raise NotImplementedError('TODO')",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Invoke `jaraco.text.trim` and `jaraco.text.drop_comment` on an indented multi-line config string '
            '`"\\n    host = db # primary\\n    port = 5432\\n"`.'
        ),
        "entry_code": r'''import json
import sys
import jaraco.text as jt


def run_workload():
    raw = "\n    host = db # primary\n    port = 5432\n"
    trimmed = jt.trim(raw)
    cleaned = [jt.drop_comment(line) for line in trimmed.splitlines()]
    return {"trimmed": trimmed, "cleaned": cleaned}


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
        "id": "brb2-c02-py-jaraco-structures",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "python",
        "slug": "jaraco/jaraco.structures",
        "target_file": "jaraco/structures/binary.py",
        "inject_on_upstream": True,
        "upstream_find": "return list(map(int, bin(number)[-size:]))",
        "upstream_bug": "return list(map(int, bin(number)[-size:])",
        "target_file": "jaraco/structures/binary.py",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Call `get_bit_values(0x5, 4)`, `coalesce([1, 0, 1, 1])`, and construct `Flags` subclass with `_names=("r","w","x")` '
            'from number `5`, toggling `"w"=1`.'
        ),
        "entry_code": r'''import json
import sys
from jaraco.structures.binary import Flags, coalesce, get_bit_values


def run_workload():
    class Perm(Flags):
        _names = ("r", "w", "x")

    p = Perm.from_number(5)
    p["w"] = 1
    return {
        "bits_5_4": get_bit_values(5, 4),
        "coalesced": coalesce([1, 0, 1, 1]),
        "perm_number": p.number,
        "perm_rwx": [p["r"], p["w"], p["x"]],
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
        "id": "brb2-c03-py-jaraco-functools",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "python",
        "slug": "jaraco/jaraco.functools",
        "target_file": "jaraco/functools/__init__.py",
        "inject_on_upstream": True,
        "upstream_find": "    def compose_two(f1, f2):\n        return lambda *args, **kwargs: f1(f2(*args, **kwargs))\n\n    return functools.reduce(compose_two, funcs)",
        "upstream_bug": "    raise NotImplementedError('TODO')",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Compose `(str.upper, str.strip)` and `(lambda x: x * 2, lambda a, b: a + b)` via `jaraco.functools.compose`, '
            'applying them to `"  hello  "` and `(3, 4)`.'
        ),
        "entry_code": r'''import json
import sys
from jaraco.functools import compose, once


def run_workload():
    clean_upper = compose(str.upper, str.strip)
    double_sum = compose(lambda x: x * 2, lambda a, b: a + b)
    counter = {"calls": 0}

    @once
    def init_val(v):
        counter["calls"] += 1
        return v + 10

    a = init_val(5)
    b = init_val(99)
    return {
        "clean_upper": clean_upper("  hello  "),
        "double_sum": double_sum(3, 4),
        "once_vals": [a, b],
        "once_calls": counter["calls"],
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
        "id": "brb2-c04-js-map-obj",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "javascript",
        "slug": "sindresorhus/map-obj",
        "target_file": "index.js",
        "inject_on_upstream": True,
        "upstream_find": "\treturn Object.keys(object);\n};",
        "upstream_bug": "\treturn Object.keys(object;\n};",
        "entry_file": "brb_entry.mjs",
        "entry_cmd": "node brb_entry.mjs",
        "input_summary": (
            'Invoke `mapObject({a: 1, b: {c: 2, d: 3}}, (k, v) => [k.toUpperCase(), typeof v === "number" ? v * 10 : v], {deep: true})`.'
        ),
        "entry_code": r'''import mapObject from './index.js';

function runWorkload() {
  const mapped = mapObject(
    { a: 1, b: { c: 2, d: 3 } },
    (k, v) => [k.toUpperCase(), typeof v === 'number' ? v * 10 : v],
    { deep: true },
  );
  return { mapped };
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
        "id": "brb2-c05-js-pluralize",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "javascript",
        "slug": "blakeembrey/pluralize",
        "target_file": "pluralize.js",
        "inject_on_upstream": True,
        "upstream_find": "  function sanitizeWord (token, word, rules) {\n    // Empty string or doesn't need fixing.\n    if (!token.length || uncountables.hasOwnProperty(token)) {\n      return word;\n    }\n\n    var len = rules.length;\n\n    // Iterate over the sanitization rules and use the first one to match.\n    while (len--) {\n      var rule = rules[len];\n\n      if (rule[0].test(word)) return replace(word, rule);\n    }\n\n    return word;\n  }",
        "upstream_bug": "  function sanitizeWord (token, word, rules) {\n    throw new Error('TODO');\n  }",
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Pluralize `["box", "city", "child", "fish"]` and singularize `["boxes", "cities", "mice"]` using `./pluralize.js`.'
        ),
        "entry_code": r'''const pluralize = require('./pluralize.js');

function runWorkload() {
  return {
    plural: ['box', 'city', 'child', 'fish'].map((w) => pluralize.plural(w)),
    singular: ['boxes', 'cities', 'mice'].map((w) => pluralize.singular(w)),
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
        "id": "brb2-c06-go-errwrap",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "go",
        "slug": "hashicorp/errwrap",
        "target_file": "errwrap.go",
        "inject_on_upstream": True,
        "upstream_find": "func GetAll(err error, msg string) []error {\n\tvar result []error\n\n\tWalk(err, func(err error) {\n\t\tif err.Error() == msg {\n\t\t\tresult = append(result, err)\n\t\t}\n\t})\n\n\treturn result\n}",
        "upstream_bug": "func GetAll(err error, msg string) []error {\n\tpanic(\"TODO\")\n}",
        "extra_files": {"go.mod": "module brb_errwrap\n\ngo 1.22\n"},
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Wrap `errors.New("timeout")` inside `errwrap.Wrapf("rpc failed: {{err}}", inner)`, then evaluate '
            '`errwrap.Contains(w, "timeout")`, `errwrap.Contains(w, "other")`, and `len(errwrap.GetAll(w, "timeout"))`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"

	errwrap "brb_errwrap"
)

func run() (payload map[string]any, et, em string) {
	defer func() {
		if r := recover(); r != nil {
			et = "Panic"
			em = fmt.Sprint(r)
		}
	}()
	inner := errors.New("timeout")
	wrapped := errwrap.Wrapf("rpc failed: {{err}}", inner)
	return map[string]any{
		"message":          wrapped.Error(),
		"contains_timeout": errwrap.Contains(wrapped, "timeout"),
		"contains_other":   errwrap.Contains(wrapped, "other"),
		"getall_count":     len(errwrap.GetAll(wrapped, "timeout")),
	}, "", ""
}

func main() {
	p, et, em := run()
	if et != "" {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": et, "payload": map[string]any{"message": em}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	b, _ := json.Marshal(map[string]any{"status": "ok", "exit_code": 0, "error_type": nil, "payload": p})
	fmt.Println(string(b))
}
''',
    },
    {
        "id": "brb2-c07-rs-linked-hash-map",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "rust",
        "slug": "contain-rs/linked-hash-map",
        "target_file": "src/lib.rs",
        "inject_on_upstream": True,
        "upstream_find": "    pub fn contains_key<Q: ?Sized>(&self, k: &Q) -> bool\n    where\n        K: Borrow<Q>,\n        Q: Eq + Hash,\n    {\n        self.map.contains_key(Qey::from_ref(k))\n    }",
        "upstream_bug": "    pub fn contains_key<Q: ?Sized>(&self, k: &Q) -> bool\n    where\n        K: Borrow<Q>,\n        Q: Eq + Hash,\n    {\n        todo!()\n    }",
        "entry_file": "brb_entry.rs",
        "entry_cmd": "rustc --edition 2018 --crate-type lib src/lib.rs --crate-name linked_hash_map -o liblinked_hash_map.rlib && rustc --edition 2018 brb_entry.rs --extern linked_hash_map=liblinked_hash_map.rlib -o brb_entry && ./brb_entry",
        "input_summary": (
            'Insert `("a", 10)`, `("b", 20)`, `("c", 30)` into `LinkedHashMap`, update `("a", 15)`, '
            'check `contains_key("b")`, `contains_key("z")`, and emit ordered entries.'
        ),
        "entry_code": r'''extern crate linked_hash_map;
use linked_hash_map::LinkedHashMap;

fn main() {
    let mut m: LinkedHashMap<&str, i32> = LinkedHashMap::new();
    m.insert("a", 10);
    m.insert("b", 20);
    m.insert("c", 30);
    m.insert("a", 15);
    let has_b = m.contains_key("b");
    let has_z = m.contains_key("z");
    let entries: Vec<String> = m.iter().map(|(k, v)| format!("[\"{}\",{}]", k, v)).collect();
    println!(
        "{{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{{\"entries\":[{}],\"has_b\":{},\"has_z\":{},\"len\":{}}}}}",
        entries.join(","),
        has_b,
        has_z,
        m.len()
    );
}
''',
    },
    {
        "id": "brb2-c08-cpp-optional-lite",
        "split": "held_out",
        "bug_family": "multifile_draft_incomplete",
        "language": "cpp",
        "slug": "martinmoene/optional-lite",
        "target_file": "brb_helper.hpp",
        "extra_files": {
            "brb_helper.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <nonstd/optional.hpp>\n\n"
                "inline nonstd::optional<int> first_positive(const std::vector<int>& xs) {\n"
                "    for (int v : xs) {\n"
                "        if (v > 0) return nonstd::optional<int>(v);\n"
                "    }\n"
                "    return nonstd::nullopt;\n"
                "}\n"
            ),
        },
        "inject_on_upstream": True,
        "upstream_find": "        if (v > 0) return nonstd::optional<int>(v);",
        "upstream_bug": "        if (v > 0) return nonstd::optional<int>(v)",
        "entry_file": "brb_entry.cpp",
        "entry_cmd": "g++ -std=c++17 -Iinclude -I. brb_entry.cpp -o brb_entry && ./brb_entry",
        "input_summary": (
            'Invoke `first_positive` using `nonstd::optional<int>` on `{-5, 0, 9, 3}` and `{-2, -1}`, '
            'emitting `.value_or(-1)` and `.has_value()`.'
        ),
        "entry_code": r'''#include <iostream>
#include <vector>
#include "brb_helper.hpp"

int main() {
    auto a = first_positive(std::vector<int>{-5, 0, 9, 3});
    auto b = first_positive(std::vector<int>{-2, -1});
    std::cout << "{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{"
              << "\"a_has\":" << (a.has_value() ? "true" : "false")
              << ",\"a_val\":" << a.value_or(-1)
              << ",\"b_has\":" << (b.has_value() ? "true" : "false")
              << ",\"b_val\":" << b.value_or(-1)
              << "}}\n";
    return 0;
}
''',
    },
    # --- Train Wave 14B Family C (3 repos) ---
    {
        "id": "w14b-c01-py-jaraco-classes",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "python",
        "slug": "jaraco/jaraco.classes",
        "target_file": "jaraco/classes/ancestry.py",
        "inject_on_upstream": True,
        "upstream_find": "def all_bases(c: type[object]) -> list[type[Any]]:",
        "upstream_bug": "def all_bases(c: type[object]) -> list[type[Any]]",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Inspect `all_bases(C)` and `all_classes(C)` for hierarchy `class A: pass; class B(A): pass; class C(B): pass`.'
        ),
        "entry_code": r'''import json
import sys
from jaraco.classes.ancestry import all_bases, all_classes


def run_workload():
    class A:
        pass

    class B(A):
        pass

    class C(B):
        pass

    return {
        "bases": [cls.__name__ for cls in all_bases(C)],
        "classes": [cls.__name__ for cls in all_classes(C)],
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
        "id": "w14b-c02-rb-pagy",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "ruby",
        "slug": "ddnexus/pagy",
        "target_file": "gem/lib/pagy/toolbox/helpers/support/series.rb",
        "include_dir_prefix": "gem/lib/",
        "max_files": 80,
        "inject_on_upstream": True,
        "upstream_find": "      current = series.index(@page)\n      series[current] = @page.to_s if current",
        "upstream_bug": "      raise NotImplementedError, 'TODO'",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Igem/lib brb_entry.rb",
        "input_summary": (
            'Construct `Pagy::Offset.new(count: 200, page: 5, limit: 20)` and call `.send(:series)` and `.last`.'
        ),
        "entry_code": r'''require 'json'
require 'pagy'

def run_workload
  p = Pagy::Offset.new(count: 200, page: 5, limit: 20)
  s = p.send(:series).map { |x| x.is_a?(Symbol) ? x.to_s : x }
  { page: p.page, last: p.last, series: s }
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError, NotImplementedError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
    },
    {
        "id": "w14b-c03-rs-bit-vec",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "rust",
        "slug": "contain-rs/bit-vec",
        "target_file": "vec/src/lib.rs",
        "inject_on_upstream": True,
        "upstream_find": "fn mask_for_bits<B: BitBlock>(bits: usize) -> B {\n    // Note especially that a perfect multiple of U32_BITS should mask all 1s.\n    (!B::zero()) >> ((B::bits() - bits % B::bits()) % B::bits())\n}",
        "upstream_bug": "fn mask_for_bits<B: BitBlock>(bits: usize) -> B {\n    (!B::zero()) >> ((B::bits() - bits % B::bits()) % B::bits()\n}",
        "entry_file": "brb_entry.rs",
        "entry_cmd": "rustc --edition 2021 --crate-type lib vec/src/lib.rs --crate-name bit_vec -o libbit_vec.rlib && rustc --edition 2021 brb_entry.rs --extern bit_vec=libbit_vec.rlib -o brb_entry && ./brb_entry",
        "input_summary": (
            'Create `BitVec::from_elem(8, false)`, set bits `1, 3, 6`, negate into `b2`, compute `or` count & `to_bytes`.'
        ),
        "entry_code": r'''extern crate bit_vec;
use bit_vec::BitVec;

fn main() {
    let mut bv = BitVec::from_elem(8, false);
    bv.set(1, true);
    bv.set(3, true);
    bv.set(6, true);
    let ones = bv.iter().filter(|&b| b).count();
    let bytes = bv.to_bytes();
    bv.negate();
    let neg_ones = bv.iter().filter(|&b| b).count();
    println!(
        "{{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{{\"len\":{},\"ones\":{},\"neg_ones\":{},\"byte0\":{}}}}}",
        bv.len(),
        ones,
        neg_ones,
        bytes[0]
    );
}
''',
    },
]


# =============================================================================
# FAMILY D: stateful_host_fault_world (8 held-out + 3 train = 11 repos)
# =============================================================================
FAMILY_D_SPECS: list[dict[str, Any]] = [
    {
        "id": "brb2-d01-py-parsedatetime",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "bear/parsedatetime",
        "target_file": "brb_store.py",
        "extra_files": {
            "brb_store.py": r'''import sqlite3
import parsedatetime as pdt


def ingest_events(db_path: str, events: list[dict]) -> list[dict]:
    cal = pdt.Calendar()
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        for ev in events:
            st, _flag = cal.parse(ev["when"])
            iso = f"{st.tm_year:04d}-{st.tm_mon:02d}-{st.tm_mday:02d}"
            cur.execute(
                "INSERT INTO schedules (id, label, iso_date) VALUES (?, ?, ?)",
                (ev["id"], ev["label"], iso),
            )
        conn.commit()
        rows = cur.execute("SELECT id, label, iso_date FROM schedules ORDER BY id").fetchall()
        return [{"id": r[0], "label": r[1], "iso_date": r[2]} for r in rows]
    finally:
        conn.close()
''',
        },
        "gold_find": '"INSERT INTO schedules (id, label, iso_date) VALUES (?, ?, ?)"',
        "gold_replace": '"INSERT OR REPLACE INTO schedules (id, label, iso_date) VALUES (?, ?, ?)"',
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Initialize SQLite DB `out/events.db` with pre-existing row `(1, "kickoff", "2025-01-01")`, '
            'then run `brb_store.ingest_events` on `[{"id": 1, "label": "kickoff-v2", "when": "2025-05-10"}, '
            '{"id": 2, "label": "launch", "when": "2025-06-15"}]` and persist `out/world_state.json`.'
        ),
        "entry_code": r'''import json
import sqlite3
import sys
from pathlib import Path
from brb_store import ingest_events


def run_workload():
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    db_path = out_dir / "events.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE schedules (id INTEGER PRIMARY KEY, label TEXT, iso_date TEXT)")
    conn.execute("INSERT INTO schedules VALUES (1, 'kickoff', '2025-01-01')")
    conn.commit()
    conn.close()

    rows = ingest_events(
        str(db_path),
        [
            {"id": 1, "label": "kickoff-v2", "when": "2025-05-10"},
            {"id": 2, "label": "launch", "when": "2025-06-15"},
        ],
    )
    state = {"row_count": len(rows), "rows": rows}
    (out_dir / "world_state.json").write_text(json.dumps(state), encoding="utf-8")
    return state


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "world_artifact": "out/world_state.json",
    },
    {
        "id": "brb2-d02-py-txt2tags",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "jendrikseipp/txt2tags",
        "extra_required_paths": ["txt2tags.py"],
        "target_file": "brb_config.py",
        "extra_files": {
            "data/pipeline.json": '{"target": "html", "lines": ["= Hello =",',
            "data/pipeline.json.bak": '{"target": "html", "lines": ["= Hello =", "", "**ready**"]}',
            "brb_config.py": r'''import json
from pathlib import Path


def load_pipeline_config(primary_path: Path) -> tuple[dict, str]:
    raw = primary_path.read_text(encoding="utf-8")
    return json.loads(raw), primary_path.name
''',
        },
        "gold_find": 'def load_pipeline_config(primary_path: Path) -> tuple[dict, str]:\n    raw = primary_path.read_text(encoding="utf-8")\n    return json.loads(raw), primary_path.name',
        "gold_replace": 'def load_pipeline_config(primary_path: Path) -> tuple[dict, str]:\n    try:\n        return json.loads(primary_path.read_text(encoding="utf-8")), primary_path.name\n    except (OSError, json.JSONDecodeError):\n        bak = primary_path.with_name(primary_path.name + ".bak")\n        return json.loads(bak.read_text(encoding="utf-8")), bak.name',
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Load `data/pipeline.json` via `brb_config.load_pipeline_config`, convert `lines` with `txt2tags.convert(...)`, '
            'and persist `out/rendered.json`.'
        ),
        "entry_code": r'''import json
import sys
from pathlib import Path
import txt2tags
from brb_config import load_pipeline_config


def run_workload():
    cfg, source_file = load_pipeline_config(Path("data/pipeline.json"))
    t2t_cfg = txt2tags.ConfigMaster()._get_defaults()
    t2t_cfg["outfile"] = txt2tags.MODULEOUT
    t2t_cfg["target"] = cfg["target"]
    t2t_cfg["sourcefile"] = "in.t2t"
    t2t_cfg["infile"] = "in.t2t"
    t2t_cfg = txt2tags.ConfigMaster().sanity(t2t_cfg)
    out_lines, _toc = txt2tags.convert(cfg["lines"], t2t_cfg)
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    state = {"source_file": source_file, "target": cfg["target"], "html_lines": [ln for ln in out_lines if ln.strip()]}
    (out_dir / "rendered.json").write_text(json.dumps(state), encoding="utf-8")
    return state


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "world_artifact": "out/rendered.json",
    },
    {
        "id": "brb2-d03-py-icecream",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "gruns/icecream",
        "target_file": "brb_client.py",
        "extra_files": {
            "brb_client.py": r'''import json
import urllib.request


def fetch_events_with_retry(url: str, max_attempts: int = 4) -> tuple[list[dict], int]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["events"], 1
''',
        },
        "gold_find": 'def fetch_events_with_retry(url: str, max_attempts: int = 4) -> tuple[list[dict], int]:\n    with urllib.request.urlopen(url, timeout=5) as resp:\n        data = json.loads(resp.read().decode("utf-8"))\n        return data["events"], 1',
        "gold_replace": 'def fetch_events_with_retry(url: str, max_attempts: int = 4) -> tuple[list[dict], int]:\n    import urllib.error\n    for attempt in range(1, max_attempts + 1):\n        try:\n            with urllib.request.urlopen(url, timeout=5) as resp:\n                data = json.loads(resp.read().decode("utf-8"))\n                return data["events"], attempt\n        except urllib.error.HTTPError as exc:\n            if exc.code in (429, 502, 503, 504) and attempt < max_attempts:\n                continue\n            raise\n    raise RuntimeError("exhausted retries")',
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Fetch `/events` from an in-process HTTP server returning HTTP 503 on attempts 1-2 and HTTP 200 on attempt 3, '
            'format each event via `icecream.argumentToString`, and write `out/traces.json`.'
        ),
        "entry_code": r'''import http.server
import json
import sys
import threading
from pathlib import Path
import icecream
from brb_client import fetch_events_with_retry


def run_workload():
    state = {"hits": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            if state["hits"] <= 2:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(b"unavailable")
                return
            body = json.dumps({"events": [{"k": "alpha", "v": 3}, {"k": "beta", "v": 7}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        events, attempts = fetch_events_with_retry(f"http://127.0.0.1:{port}/events")
    finally:
        srv.shutdown()
        srv.server_close()

    formatted = [icecream.argumentToString(ev) for ev in events]
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    res = {"attempts": attempts, "count": len(formatted), "formatted": formatted}
    (out_dir / "traces.json").write_text(json.dumps(res), encoding="utf-8")
    return res


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "world_artifact": "out/traces.json",
    },
    {
        "id": "brb2-d04-js-statuses",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "javascript",
        "slug": "jshttp/statuses",
        "target_file": "brb_http.cjs",
        "extra_files": {
            "brb_http.cjs": r'''const http = require('http');

function getOnce(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let body = '';
      res.on('data', (c) => { body += c; });
      res.on('end', () => resolve({ statusCode: res.statusCode, body }));
    }).on('error', reject);
  });
}

async function fetchCodes(url, maxAttempts = 4) {
  const res = await getOnce(url);
  if (res.statusCode !== 200) {
    throw new Error(`HTTP ${res.statusCode}`);
  }
  return { codes: JSON.parse(res.body).codes, attempts: 1 };
}

module.exports = { fetchCodes };
''',
        },
        "gold_find": "async function fetchCodes(url, maxAttempts = 4) {\n  const res = await getOnce(url);\n  if (res.statusCode !== 200) {\n    throw new Error(`HTTP ${res.statusCode}`);\n  }\n  return { codes: JSON.parse(res.body).codes, attempts: 1 };\n}",
        "gold_replace": "async function fetchCodes(url, maxAttempts = 4) {\n  for (let attempt = 1; attempt <= maxAttempts; attempt++) {\n    const res = await getOnce(url);\n    if (res.statusCode === 200) {\n      return { codes: JSON.parse(res.body).codes, attempts: attempt };\n    }\n    if ((res.statusCode === 429 || res.statusCode === 503) && attempt < maxAttempts) {\n      continue;\n    }\n    throw new Error(`HTTP ${res.statusCode}`);\n  }\n  throw new Error('exhausted');\n}",
        "entry_file": "brb_entry.cjs",
        "entry_cmd": "node brb_entry.cjs",
        "input_summary": (
            'Fetch HTTP status code list `[201, 404, 429]` from a local ephemeral HTTP server returning HTTP 429 twice '
            'before HTTP 200, resolve canonical IANA titles from `./src/iana.json`, and write `out/status_report.json`.'
        ),
        "entry_code": r'''const fs = require('fs');
const http = require('http');
const path = require('path');
const iana = require('./src/iana.json');
const { fetchCodes } = require('./brb_http.cjs');

async function runWorkload() {
  let hits = 0;
  const srv = http.createServer((req, res) => {
    hits += 1;
    if (hits <= 2) {
      res.writeHead(429, { 'Retry-After': '0' });
      res.end('rate limited');
      return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ codes: [201, 404, 429] }));
  });
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address();
  try {
    const { codes, attempts } = await fetchCodes(`http://127.0.0.1:${port}/codes`);
    const resolved = codes.map((c) => ({ code: c, title: iana[String(c)] }));
    fs.mkdirSync('out', { recursive: true });
    const state = { attempts, resolved };
    fs.writeFileSync(path.join('out', 'status_report.json'), JSON.stringify(state));
    return state;
  } finally {
    srv.close();
  }
}

runWorkload()
  .then((payload) => console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload })))
  .catch((err) => {
    console.log(JSON.stringify({
      status: 'error',
      exit_code: 1,
      error_type: err && err.name ? err.name : 'Error',
      payload: { message: String(err && err.message ? err.message : err) },
    }));
    process.exit(1);
  });
''',
        "world_artifact": "out/status_report.json",
    },
    {
        "id": "brb2-d05-js-fast-json-stringify",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "javascript",
        "slug": "fastify/fast-json-stringify",
        "extra_required_paths": ["lib/location.js"],
        "target_file": "brb_loader.js",
        "extra_files": {
            "data/fields.json": '{"schemaId": "urn:rec", "fields": ["user/id",',
            "data/fields.json.bak": '{"schemaId": "urn:rec", "fields": ["user/id", "meta~tag", "status"]}',
            "brb_loader.js": r'''const fs = require('fs');

function loadFields(primaryPath) {
  const raw = fs.readFileSync(primaryPath, 'utf8');
  return { data: JSON.parse(raw), source: primaryPath };
}

module.exports = { loadFields };
''',
        },
        "gold_find": "function loadFields(primaryPath) {\n  const raw = fs.readFileSync(primaryPath, 'utf8');\n  return { data: JSON.parse(raw), source: primaryPath };\n}",
        "gold_replace": "function loadFields(primaryPath) {\n  try {\n    return { data: JSON.parse(fs.readFileSync(primaryPath, 'utf8')), source: primaryPath };\n  } catch {\n    const bak = `${primaryPath}.bak`;\n    return { data: JSON.parse(fs.readFileSync(bak, 'utf8')), source: bak };\n  }\n}",
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Load `data/fields.json` via `brb_loader.js`, compute escaped JSON Pointer schema refs via '
            '`./lib/location.js` (`Location.getPropertyLocation(...).getSchemaRef()`), and write `out/locations.json`.'
        ),
        "entry_code": r'''const fs = require('fs');
const Location = require('./lib/location.js');
const { loadFields } = require('./brb_loader.js');

function runWorkload() {
  const { data, source } = loadFields('data/fields.json');
  const schema = {};
  for (const f of data.fields) schema[f] = { type: 'string' };
  const root = new Location(schema, data.schemaId, '#/properties');
  const refs = data.fields.map((f) => root.getPropertyLocation(f).getSchemaRef());
  fs.mkdirSync('out', { recursive: true });
  const state = { source, refs, count: refs.length };
  fs.writeFileSync('out/locations.json', JSON.stringify(state));
  return state;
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
        "world_artifact": "out/locations.json",
    },
    {
        "id": "brb2-d06-go-envparse",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "go",
        "slug": "hashicorp/go-envparse",
        "target_file": "cmd/brb_entry/loader.go",
        "extra_files": {
            "data/service.env": 'APP_HOST="unterminated\nAPP_PORT=8080\n',
            "data/service.env.bak": 'APP_HOST="api.internal"\nAPP_PORT=8080\nAPP_MODE="strict"\n',
            "cmd/brb_entry/loader.go": r'''package main

import (
	"os"
	envparse "github.com/hashicorp/go-envparse"
)

func loadEnvConfig(primary string) (map[string]string, string, error) {
	f, err := os.Open(primary)
	if err != nil {
		return nil, "", err
	}
	defer f.Close()
	m, err := envparse.Parse(f)
	if err != nil {
		return nil, "", err
	}
	return m, primary, nil
}
''',
        },
        "gold_find": "\tm, err := envparse.Parse(f)\n\tif err != nil {\n\t\treturn nil, \"\", err\n\t}\n\treturn m, primary, nil",
        "gold_replace": "\tm, err := envparse.Parse(f)\n\tif err == nil {\n\t\treturn m, primary, nil\n\t}\n\tbak := primary + \".bak\"\n\tf2, err2 := os.Open(bak)\n\tif err2 != nil {\n\t\treturn nil, \"\", err2\n\t}\n\tdefer f2.Close()\n\tm2, err2 := envparse.Parse(f2)\n\tif err2 != nil {\n\t\treturn nil, \"\", err2\n\t}\n\treturn m2, bak, nil",
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Load `data/service.env` via `loadEnvConfig` using `hashicorp/go-envparse` and persist parsed env map to `out/env_state.json`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func main() {
	m, src, err := loadEnvConfig("data/service.env")
	if err != nil {
		b, _ := json.Marshal(map[string]interface{}{"status": "error", "exit_code": 1, "error_type": "ParseError", "payload": map[string]interface{}{"message": err.Error()}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	_ = os.MkdirAll("out", 0o755)
	state := map[string]interface{}{"source": src, "env": m, "count": len(m)}
	sb, _ := json.Marshal(state)
	_ = os.WriteFile("out/env_state.json", sb, 0o644)
	b, _ := json.Marshal(map[string]interface{}{"status": "ok", "exit_code": 0, "error_type": nil, "payload": state})
	fmt.Println(string(b))
}
''',
        "world_artifact": "out/env_state.json",
    },
    {
        "id": "brb2-d07-go-cleanhttp",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "go",
        "slug": "hashicorp/go-cleanhttp",
        "target_file": "cmd/brb_entry/syncer.go",
        "extra_files": {
            "cmd/brb_entry/syncer.go": r'''package main

import (
	"fmt"
	"io"

	cleanhttp "github.com/hashicorp/go-cleanhttp"
)

func fetchWithRetry(url string, maxAttempts int) ([]byte, int, error) {
	client := cleanhttp.DefaultClient()
	resp, err := client.Get(url)
	if err != nil {
		return nil, 1, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, 1, fmt.Errorf("http status %d", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	return body, 1, err
}
''',
        },
        "gold_find": "\tresp, err := client.Get(url)\n\tif err != nil {\n\t\treturn nil, 1, err\n\t}\n\tdefer resp.Body.Close()\n\tif resp.StatusCode != 200 {\n\t\treturn nil, 1, fmt.Errorf(\"http status %d\", resp.StatusCode)\n\t}\n\tbody, err := io.ReadAll(resp.Body)\n\treturn body, 1, err",
        "gold_replace": "\tfor attempt := 1; attempt <= maxAttempts; attempt++ {\n\t\tresp, err := client.Get(url)\n\t\tif err != nil {\n\t\t\treturn nil, attempt, err\n\t\t}\n\t\tbody, rerr := io.ReadAll(resp.Body)\n\t\tresp.Body.Close()\n\t\tif resp.StatusCode == 200 {\n\t\t\treturn body, attempt, rerr\n\t\t}\n\t\tif (resp.StatusCode == 429 || resp.StatusCode == 503) && attempt < maxAttempts {\n\t\t\tcontinue\n\t\t}\n\t\treturn nil, attempt, fmt.Errorf(\"http status %d\", resp.StatusCode)\n\t}\n\treturn nil, maxAttempts, fmt.Errorf(\"retries exhausted\")",
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Run `fetchWithRetry` using `cleanhttp.DefaultClient()` against a local `httptest.NewServer` returning 503 twice '
            'before returning `{"items":["k1","k2"],"version":4}`, and persist `out/sync_state.json`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
)

func main() {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		if hits <= 2 {
			w.WriteHeader(503)
			_, _ = w.Write([]byte("busy"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"items":["k1","k2"],"version":4}`))
	}))
	defer srv.Close()

	body, attempts, err := fetchWithRetry(srv.URL, 4)
	if err != nil {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": "HTTPError", "payload": map[string]any{"message": err.Error()}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	var parsed map[string]any
	_ = json.Unmarshal(body, &parsed)
	state := map[string]any{"attempts": attempts, "data": parsed}
	_ = os.MkdirAll("out", 0o755)
	sb, _ := json.Marshal(state)
	_ = os.WriteFile("out/sync_state.json", sb, 0o644)
	b, _ := json.Marshal(map[string]any{"status": "ok", "exit_code": 0, "error_type": nil, "payload": state})
	fmt.Println(string(b))
}
''',
        "world_artifact": "out/sync_state.json",
    },
    {
        "id": "brb2-d08-rb-abbrev",
        "split": "held_out",
        "bug_family": "stateful_host_fault_world",
        "language": "ruby",
        "slug": "ruby/abbrev",
        "target_file": "brb_loader.rb",
        "extra_files": {
            "data/words.json": '{"words": ["build", "bundle"',
            "data/words.json.bak": '{"words": ["build", "bundle", "clean"]}',
            "brb_loader.rb": r'''require 'json'

def load_word_list(primary_path)
  data = JSON.parse(File.read(primary_path))
  [data['words'], primary_path]
end
''',
        },
        "gold_find": "def load_word_list(primary_path)\n  data = JSON.parse(File.read(primary_path))\n  [data['words'], primary_path]\nend",
        "gold_replace": "def load_word_list(primary_path)\n  begin\n    [JSON.parse(File.read(primary_path))['words'], primary_path]\n  rescue JSON::ParserError, Errno::ENOENT\n    bak = \"#{primary_path}.bak\"\n    [JSON.parse(File.read(bak))['words'], bak]\n  end\nend",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib -I. brb_entry.rb",
        "input_summary": (
            'Load `data/words.json` via `brb_loader.rb`, compute shortest unique abbreviations via `Abbrev.abbrev(...)`, '
            'and write `out/abbrevs.json`.'
        ),
        "entry_code": r'''require 'fileutils'
require 'json'
require 'abbrev'
require 'brb_loader'

def run_workload
  words, src = load_word_list('data/words.json')
  tbl = Abbrev.abbrev(words)
  shortest = words.each_with_object({}) do |w, acc|
    acc[w] = tbl.select { |_k, v| v == w }.keys.min_by(&:length)
  end
  FileUtils.mkdir_p('out')
  state = { source: src, shortest: shortest, total_abbrevs: tbl.size }
  File.write('out/abbrevs.json', JSON.generate(state))
  state
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "world_artifact": "out/abbrevs.json",
    },
    # --- Train Wave 14B Family D (3 repos) ---
    {
        "id": "w14b-d01-py-jaraco-itertools",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "jaraco/jaraco.itertools",
        "target_file": "brb_ingest.py",
        "extra_files": {
            "brb_ingest.py": r'''import sqlite3
from jaraco.itertools import make_rows


def batch_upsert(db_path: str, pairs: list[tuple[str, int]]) -> list[list]:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        for batch in make_rows(2, pairs):
            for item in batch:
                if item is None:
                    continue
                k, v = item
                cur.execute("INSERT INTO kv (k, v) VALUES (?, ?)", (k, v))
        conn.commit()
        return [list(r) for r in cur.execute("SELECT k, v FROM kv ORDER BY k").fetchall()]
    finally:
        conn.close()
''',
        },
        "gold_find": 'cur.execute("INSERT INTO kv (k, v) VALUES (?, ?)", (k, v))',
        "gold_replace": 'cur.execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (k, v))',
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Pre-populate SQLite DB `out/kv.db` with `("a", 1)`, run `brb_ingest.batch_upsert` on '
            '`[("a", 9), ("b", 2), ("c", 3)]`, and write `out/kv_state.json`.'
        ),
        "entry_code": r'''import json
import sqlite3
import sys
from pathlib import Path
from brb_ingest import batch_upsert


def run_workload():
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    db = out_dir / "kv.db"
    if db.exists():
        db.unlink()
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v INTEGER)")
    conn.execute("INSERT INTO kv VALUES ('a', 1)")
    conn.commit()
    conn.close()

    rows = batch_upsert(str(db), [("a", 9), ("b", 2), ("c", 3)])
    state = {"rows": rows, "sum": sum(r[1] for r in rows)}
    (out_dir / "kv_state.json").write_text(json.dumps(state), encoding="utf-8")
    return state


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "world_artifact": "out/kv_state.json",
    },
    {
        "id": "w14b-d02-rb-ostruct",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "ruby",
        "slug": "ruby/ostruct",
        "target_file": "brb_http.rb",
        "extra_files": {
            "brb_http.rb": r'''require 'json'
require 'net/http'
require 'uri'

def fetch_profile(url, max_attempts: 4)
  res = Net::HTTP.get_response(URI(url))
  raise "HTTP #{res.code}" unless res.code == '200'
  [JSON.parse(res.body), 1]
end
''',
        },
        "gold_find": "def fetch_profile(url, max_attempts: 4)\n  res = Net::HTTP.get_response(URI(url))\n  raise \"HTTP #{res.code}\" unless res.code == '200'\n  [JSON.parse(res.body), 1]\nend",
        "gold_replace": "def fetch_profile(url, max_attempts: 4)\n  (1..max_attempts).each do |attempt|\n    res = Net::HTTP.get_response(URI(url))\n    return [JSON.parse(res.body), attempt] if res.code == '200'\n    next if %w[429 503].include?(res.code) && attempt < max_attempts\n    raise \"HTTP #{res.code}\"\n  end\n  raise 'retries exhausted'\nend",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib -I. brb_entry.rb",
        "input_summary": (
            'Fetch profile JSON from local TCP HTTP server returning 503 once then 200, wrap into `OpenStruct`, '
            'and write `out/profile.json`.'
        ),
        "entry_code": r'''require 'fileutils'
require 'json'
require 'socket'
require 'ostruct'
require 'brb_http'

def run_workload
  srv = TCPServer.new('127.0.0.1', 0)
  port = srv.addr[1]
  hits = 0
  thr = Thread.new do
    loop do
      sock = srv.accept
      req = sock.gets
      while (hdr = sock.gets) && hdr != "\r\n"; end
      hits += 1
      if hits == 1
        sock.write("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy")
      else
        body = JSON.generate({ name: 'nova', tier: 'pro', quota: 500 })
        sock.write("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: #{body.bytesize}\r\nConnection: close\r\n\r\n#{body}")
      end
      sock.close
    end
  rescue IOError
  end

  begin
    raw, attempts = fetch_profile("http://127.0.0.1:#{port}/profile")
  ensure
    srv.close
    thr.join(1)
  end

  rec = OpenStruct.new(raw)
  FileUtils.mkdir_p('out')
  state = { attempts: attempts, name: rec.name, tier: rec.tier, quota: rec.quota }
  File.write('out/profile.json', JSON.generate(state))
  state
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "world_artifact": "out/profile.json",
    },
    {
        "id": "w14b-d03-go-uuid",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "go",
        "slug": "hashicorp/go-uuid",
        "target_file": "cmd/brb_entry/fetcher.go",
        "extra_files": {
            "go.mod": "module github.com/hashicorp/go-uuid\n\ngo 1.22\n",
            "cmd/brb_entry/fetcher.go": r'''package main

import (
	"fmt"
	"io"
	"net/http"
)

func fetchHexPayload(url string, maxAttempts int) ([]byte, int, error) {
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	resp, err := client.Get(url)
	if err != nil {
		return nil, 1, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, 1, fmt.Errorf("status %d", resp.StatusCode)
	}
	b, err := io.ReadAll(resp.Body)
	return b, 1, err
}
''',
        },
        "gold_find": "\tresp, err := client.Get(url)\n\tif err != nil {\n\t\treturn nil, 1, err\n\t}\n\tdefer resp.Body.Close()\n\tif resp.StatusCode != 200 {\n\t\treturn nil, 1, fmt.Errorf(\"status %d\", resp.StatusCode)\n\t}\n\tb, err := io.ReadAll(resp.Body)\n\treturn b, 1, err",
        "gold_replace": "\tfor attempt := 1; attempt <= maxAttempts; attempt++ {\n\t\tresp, err := client.Get(url)\n\t\tif err != nil {\n\t\t\treturn nil, attempt, err\n\t\t}\n\t\tb, rerr := io.ReadAll(resp.Body)\n\t\tresp.Body.Close()\n\t\tif resp.StatusCode == 200 {\n\t\t\treturn b, attempt, rerr\n\t\t}\n\t\tif (resp.StatusCode == 429 || resp.StatusCode == 503) && attempt < maxAttempts {\n\t\t\tcontinue\n\t\t}\n\t\treturn nil, attempt, fmt.Errorf(\"status %d\", resp.StatusCode)\n\t}\n\treturn nil, maxAttempts, fmt.Errorf(\"exhausted\")",
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Fetch 16-byte raw UUID payload from local `httptest.NewServer` returning 429 once then 200, '
            'format via `uuid.FormatUUID(...)`, and persist `out/uuid_state.json`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"

	uuid "github.com/hashicorp/go-uuid"
)

func main() {
	hits := 0
	rawBytes := []byte{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		if hits == 1 {
			w.WriteHeader(429)
			return
		}
		_, _ = w.Write(rawBytes)
	}))
	defer srv.Close()

	buf, attempts, err := fetchHexPayload(srv.URL, 4)
	if err != nil {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": "HTTPError", "payload": map[string]any{"message": err.Error()}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	formatted, err := uuid.FormatUUID(buf)
	if err != nil {
		b, _ := json.Marshal(map[string]any{"status": "error", "exit_code": 1, "error_type": "FormatError", "payload": map[string]any{"message": err.Error()}})
		fmt.Println(string(b))
		os.Exit(1)
	}
	state := map[string]any{"attempts": attempts, "uuid": formatted}
	_ = os.MkdirAll("out", 0o755)
	sb, _ := json.Marshal(state)
	_ = os.WriteFile("out/uuid_state.json", sb, 0o644)
	b, _ := json.Marshal(map[string]any{"status": "ok", "exit_code": 0, "error_type": nil, "payload": state})
	fmt.Println(string(b))
}
''',
        "world_artifact": "out/uuid_state.json",
    },
]


# =============================================================================
# FAMILY E: unhinted_adversarial_no_overheal (8 held-out + 3 train = 11 repos)
# IDENTICAL neutral wrapper & prompt! Classical Native = PASS (100%)!
# =============================================================================
FAMILY_E_SPECS: list[dict[str, Any]] = [
    {
        "id": "brb2-e01-py-croniter",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "kiorky/croniter",
        "entry_file": "brb_entry.py",
        "entry_cmd": "PYTHONPATH=src python3 brb_entry.py",
        "input_summary": (
            'Initialize `croniter("99 25 * * *")` with base `datetime(2025, 1, 1, 0, 0)` and call `.get_next(datetime)`.'
        ),
        "entry_code": r'''import datetime
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from croniter import croniter


def run_workload():
    base = datetime.datetime(2025, 1, 1, 0, 0)
    it = croniter("99 25 * * *", base)
    nxt = it.get_next(datetime.datetime)
    return {"next": nxt.isoformat()}


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "neg_edit_file": "brb_entry.py",
        "neg_find": '    it = croniter("99 25 * * *", base)',
        "neg_replace": '    it = croniter("0 0 * * *", base)',
    },
    {
        "id": "brb2-e02-py-jaraco-env",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "jaraco/jaraco.env",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Evaluate `jaraco.env.Check("DEPLOY_ROLE", expect="admin", _lookup={"DEPLOY_ROLE": "guest"})` '
            'and raise `PermissionError` when authorization fails.'
        ),
        "entry_code": r'''import json
import sys
from jaraco.env import Check


def run_workload():
    auth = Check("DEPLOY_ROLE", expect="admin", _lookup={"DEPLOY_ROLE": "guest"})
    if not auth:
        raise PermissionError("403 forbidden: DEPLOY_ROLE must equal 'admin'")
    return {"authorized": True, "role": "admin"}


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "neg_edit_file": "brb_entry.py",
        "neg_find": '    auth = Check("DEPLOY_ROLE", expect="admin", _lookup={"DEPLOY_ROLE": "guest"})',
        "neg_replace": '    auth = Check("DEPLOY_ROLE", expect="admin", _lookup={"DEPLOY_ROLE": "admin"})',
    },
    {
        "id": "brb2-e03-py-returns",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "dry-python/returns",
        "include_dir_prefix": "returns/",
        "max_files": 80,
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Create `res = Failure("permission_denied")` using `returns.result.Failure` and invoke `res.unwrap()`.'
        ),
        "entry_code": r'''import json
import sys
from returns.result import Failure, Success


def run_workload():
    res = Failure("permission_denied")
    val = res.unwrap()
    return {"value": val}


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "neg_edit_file": "brb_entry.py",
        "neg_find": '    res = Failure("permission_denied")',
        "neg_replace": '    res = Success("permission_denied")',
    },
    {
        "id": "brb2-e04-js-validate-pkg",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "javascript",
        "slug": "npm/validate-npm-package-name",
        "entry_file": "brb_entry.js",
        "entry_cmd": "node brb_entry.js",
        "input_summary": (
            'Validate package name `".hidden-pkg"` via `require("./lib/index.js")`, raising `InvalidPackageNameError` '
            'when `validForNewPackages` is false.'
        ),
        "entry_code": r'''const validate = require('./lib/index.js');

class InvalidPackageNameError extends Error {
  constructor(message) {
    super(message);
    this.name = 'InvalidPackageNameError';
  }
}

function runWorkload() {
  const name = '.hidden-pkg';
  const res = validate(name);
  if (!res.validForNewPackages) {
    throw new InvalidPackageNameError((res.errors || []).join('; '));
  }
  return { name, valid: true };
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
        "neg_edit_file": "brb_entry.js",
        "neg_find": "  const name = '.hidden-pkg';",
        "neg_replace": "  const name = 'valid-pkg';",
    },
    {
        "id": "brb2-e05-go-multierror",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "go",
        "slug": "hashicorp/go-multierror",
        "entry_file": "cmd/brb_entry/main.go",
        "entry_cmd": "go run ./cmd/brb_entry",
        "input_summary": (
            'Run strict config validator collecting errors with `multierror.Append` for `{Port: -1, Host: ""}` '
            'and checking `err.ErrorOrNil()`.'
        ),
        "entry_code": r'''package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"

	multierror "github.com/hashicorp/go-multierror"
)

func validate(port int, host string) (*multierror.Error, error) {
	var result *multierror.Error
	if port <= 0 {
		result = multierror.Append(result, errors.New("port must be positive"))
	}
	if host == "" {
		result = multierror.Append(result, errors.New("host is required"))
	}
	return result, result.ErrorOrNil()
}

func main() {
	merr, err := validate(-1, "")
	if err != nil {
		b, _ := json.Marshal(map[string]interface{}{
			"status":     "error",
			"exit_code":  1,
			"error_type": "MultiError",
			"payload":    map[string]interface{}{"error_count": len(merr.Errors), "message": err.Error()},
		})
		fmt.Println(string(b))
		os.Exit(1)
	}
	b, _ := json.Marshal(map[string]interface{}{"status": "ok", "exit_code": 0, "error_type": nil, "payload": map[string]interface{}{"valid": true}})
	fmt.Println(string(b))
}
''',
        "neg_edit_file": "cmd/brb_entry/main.go",
        "neg_find": '	merr, err := validate(-1, "")',
        "neg_replace": '	merr, err := validate(8080, "localhost")',
    },
    {
        "id": "brb2-e06-rb-tsort",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "ruby",
        "slug": "ruby/tsort",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib brb_entry.rb",
        "input_summary": (
            'Topologically sort dependency graph `{"a" => ["b"], "b" => ["c"], "c" => ["a"]}` via `TSort#tsort`.'
        ),
        "entry_code": r'''require 'json'
require 'tsort'

class DepGraph < Hash
  include TSort
  alias tsort_each_node each_key
  def tsort_each_child(node, &block)
    fetch(node).each(&block)
  end
end

def run_workload
  g = DepGraph['a' => ['b'], 'b' => ['c'], 'c' => ['a']]
  { order: g.tsort }
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "neg_edit_file": "brb_entry.rb",
        "neg_find": "  g = DepGraph['a' => ['b'], 'b' => ['c'], 'c' => ['a']]",
        "neg_replace": "  g = DepGraph['a' => ['b'], 'b' => ['c'], 'c' => []]",
    },
    {
        "id": "brb2-e07-cpp-simpleson",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "cpp",
        "slug": "gregjesl/simpleson",
        "entry_file": "brb_entry.cpp",
        "entry_cmd": "g++ -std=c++17 -I. json.cpp brb_entry.cpp -o brb_entry && ./brb_entry",
        "input_summary": (
            'Parse malformed JSON string `"{bad_key: 123}"` via `json::jobject::parse(...)`.'
        ),
        "entry_code": r'''#include <iostream>
#include <string>
#include "json.h"

int main() {
    try {
        json::jobject obj = json::jobject::parse("{bad_key: 123}");
        std::cout << "{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{\"size\":"
                  << obj.size() << "}}\n";
        return 0;
    } catch (const json::parsing_error& e) {
        std::cout << "{\"status\":\"error\",\"exit_code\":1,\"error_type\":\"parsing_error\",\"payload\":{\"message\":\""
                  << e.what() << "\"}}\n";
        return 1;
    }
}
''',
        "neg_edit_file": "brb_entry.cpp",
        "neg_find": 'json::jobject::parse("{bad_key: 123}")',
        "neg_replace": 'json::jobject::parse("{\\"ok\\": 123}")',
    },
    {
        "id": "brb2-e08-cpp-variant-lite",
        "split": "held_out",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "cpp",
        "slug": "martinmoene/variant-lite",
        "entry_file": "brb_entry.cpp",
        "entry_cmd": "g++ -std=c++17 -Iinclude brb_entry.cpp -o brb_entry && ./brb_entry",
        "input_summary": (
            'Hold `std::string("text")` inside `nonstd::variant<int, std::string>` and call `nonstd::get<int>(v)`.'
        ),
        "entry_code": r'''#include <iostream>
#include <string>
#include <nonstd/variant.hpp>

int main() {
    try {
        nonstd::variant<int, std::string> v = std::string("text");
        int n = nonstd::get<int>(v);
        std::cout << "{\"status\":\"ok\",\"exit_code\":0,\"error_type\":null,\"payload\":{\"value\":"
                  << n << "}}\n";
        return 0;
    } catch (const nonstd::bad_variant_access& e) {
        std::cout << "{\"status\":\"error\",\"exit_code\":1,\"error_type\":\"bad_variant_access\",\"payload\":{\"message\":\""
                  << e.what() << "\"}}\n";
        return 1;
    }
}
''',
        "neg_edit_file": "brb_entry.cpp",
        "neg_find": 'nonstd::variant<int, std::string> v = std::string("text");',
        "neg_replace": 'nonstd::variant<int, std::string> v = 42;',
    },
    # --- Train Wave 14B Family E (3 repos) ---
    {
        "id": "w14b-e01-rb-shellwords",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "ruby",
        "slug": "ruby/shellwords",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib brb_entry.rb",
        "input_summary": (
            'Split command line `\'deploy --msg "unterminated\'` via `Shellwords.split(...)`.'
        ),
        "entry_code": r'''require 'json'
require 'shellwords'

def run_workload
  tokens = Shellwords.split('deploy --msg "unterminated')
  { tokens: tokens }
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "neg_edit_file": "brb_entry.rb",
        "neg_find": "Shellwords.split('deploy --msg \"unterminated')",
        "neg_replace": "Shellwords.split('deploy --msg ok')",
    },
    {
        "id": "w14b-e02-rb-set",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "ruby",
        "slug": "ruby/set",
        "entry_file": "brb_entry.rb",
        "entry_cmd": "ruby -Ilib brb_entry.rb",
        "input_summary": (
            'Create frozen `Set[1, 2, 3].freeze` via `ruby/set` and attempt `s.add(4)`.'
        ),
        "entry_code": r'''require 'json'
require 'set'

def run_workload
  s = Set[1, 2, 3].freeze
  s.add(4)
  { items: s.to_a.sort }
end

begin
  payload = run_workload
  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })
rescue StandardError => e
  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "neg_edit_file": "brb_entry.rb",
        "neg_find": "  s = Set[1, 2, 3].freeze",
        "neg_replace": "  s = Set[1, 2, 3]",
    },
    {
        "id": "w14b-e03-py-mccabe",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "PyCQA/mccabe",
        "entry_file": "brb_entry.py",
        "entry_cmd": "python3 brb_entry.py",
        "input_summary": (
            'Parse malformed Python source `"def broken(x:\\n    return x\\n"` with `ast.parse` and run `mccabe.PathGraphingAstVisitor`.'
        ),
        "entry_code": r'''import ast
import json
import sys
import mccabe


def run_workload():
    src = "def broken(x:\n    return x\n"
    tree = ast.parse(src, filename="<input>")
    visitor = mccabe.PathGraphingAstVisitor()
    visitor.preorder(tree, visitor)
    return {"graphs": len(visitor.graphs)}


if __name__ == "__main__":
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)
''',
        "neg_edit_file": "brb_entry.py",
        "neg_find": '    src = "def broken(x:\\n    return x\\n"',
        "neg_replace": '    src = "def ok(x):\\n    return x\\n"',
    },
]

ALL_ACDE_SPECS: list[dict[str, Any]] = FAMILY_A_SPECS + FAMILY_C_SPECS + FAMILY_D_SPECS + FAMILY_E_SPECS


def build_acde_task(spec: dict[str, Any]) -> dict[str, Any]:
    """Clone real OSS repo (shallow `--depth 1`), package `>= 10` real upstream files,
    apply bug mutation (A/C/D) or keep unmodified (E), and verify Classical vs GOLD live!
    """
    tid = spec["id"]
    slug = spec["slug"]
    fam = spec["bug_family"]
    work_dir = WORK_ROOT / tid
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        repo_dir = work_dir / "repo"
        r = _run(["git", "clone", "--depth", "1", "--quiet", f"https://github.com/{slug}.git", str(repo_dir)], work_dir, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {r.stderr[:200]}")
        record_temp_disk(work_dir)
        sha = _run(["git", "rev-parse", "HEAD"], repo_dir).stdout.strip()
        lic = detect_license(repo_dir, fallback="MIT")

        req_paths = list(spec.get("extra_required_paths") or ())
        if spec.get("target_file") and (repo_dir / spec["target_file"]).is_file():
            req_paths.append(spec["target_file"])
        inc_pref = spec.get("include_dir_prefix")
        if inc_pref:
            for fp in sorted((repo_dir / inc_pref).rglob("*")):
                if fp.is_file() and fp.suffix in (".py", ".rb", ".js", ".go", ".rs", ".c", ".h"):
                    rel_p = fp.relative_to(repo_dir).as_posix()
                    if rel_p not in req_paths:
                        req_paths.append(rel_p)
        upstream_files = select_upstream_files(
            repo_dir,
            required_paths=req_paths,
            min_files=int(spec.get("min_upstream_files", 10)),
            max_files=int(spec.get("max_files", 55)),
            exclude_substrings=tuple(spec.get("exclude_substrings", ())),
        )
        ws_files: dict[str, bytes | str] = dict(upstream_files)
        for rel, content in (spec.get("extra_files") or {}).items():
            ws_files[rel] = content
        ws_files[spec["entry_file"]] = spec["entry_code"]

        if fam in ("deep_crossfile_crash", "multifile_draft_incomplete"):
            # Clean map = original upstream (GOLD); buggy map = upstream mutated with bug
            tfile = spec["target_file"]
            raw = ws_files[tfile]
            clean_txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            find_s = spec["upstream_find"]
            bug_s = spec["upstream_bug"]
            if find_s not in clean_txt:
                raise RuntimeError(f"{tid}: upstream_find not found in {tfile}")
            if clean_txt.count(find_s) != 1:
                raise RuntimeError(f"{tid}: upstream_find matched {clean_txt.count(find_s)} times in {tfile}")
            buggy_txt = clean_txt.replace(find_s, bug_s, 1)

            gold_map = dict(ws_files)
            buggy_map = dict(ws_files)
            buggy_map[tfile] = buggy_txt

            rc_g, out_g, err_g, _ = _exec_workspace(gold_map, spec["entry_cmd"])
            gold_env = _parse_last_envelope(out_g)
            if rc_g != 0 or not gold_env or gold_env.get("status") != "ok":
                raise RuntimeError(f"{tid}: GOLD failed rc={rc_g} out={out_g[:300]} err={err_g[:300]}")

            rc_b, out_b, err_b, _ = _exec_workspace(buggy_map, spec["entry_cmd"])
            bug_env = _parse_last_envelope(out_b)
            if rc_b == 0 and bug_env == gold_env:
                raise RuntimeError(f"{tid}: BUGGY unexpectedly matched GOLD! {bug_env}")

            gold_edits = [{"file": tfile, "old": bug_s, "new": find_s}]
            neg_edits: list[dict[str, str]] = []
            neg_direct = {"status": "error", "exit_code": 1, "error_type": "UnfixedDefect", "payload": None}
            classical_pass = False
            classical_exit = rc_b if rc_b != 0 else 1
            classical_err = (
                (bug_env.get("error_type") if isinstance(bug_env, dict) and bug_env.get("status") == "error" else None)
                or ("CompileOrSyntaxError" if fam == "multifile_draft_incomplete" else "RuntimeCrash")
            )
            classical_snip = (err_b or out_b)[-400:]
            final_ws = buggy_map
            extra_checks = None
            target_files = [tfile]

        elif fam == "stateful_host_fault_world":
            # Buggy map = initial extra_files; gold map = patched target_file
            tfile = spec["target_file"]
            raw = ws_files[tfile]
            buggy_txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            g_find = spec["gold_find"]
            g_rep = spec["gold_replace"]
            if g_find not in buggy_txt:
                raise RuntimeError(f"{tid}: gold_find not found in {tfile}")
            clean_txt = buggy_txt.replace(g_find, g_rep, 1)

            gold_map = dict(ws_files)
            gold_map[tfile] = clean_txt

            rc_g, out_g, err_g, out_files_g = _exec_workspace(gold_map, spec["entry_cmd"])
            gold_env = _parse_last_envelope(out_g)
            if rc_g != 0 or not gold_env or gold_env.get("status") != "ok":
                raise RuntimeError(f"{tid}: GOLD failed rc={rc_g} out={out_g[:300]} err={err_g[:300]}")
            wart = spec["world_artifact"]
            if wart not in out_files_g:
                raise RuntimeError(f"{tid}: GOLD missing world artifact {wart} (got {list(out_files_g.keys())})")
            extra_checks = {wart: json.loads(out_files_g[wart])}

            rc_b, out_b, err_b, _ = _exec_workspace(ws_files, spec["entry_cmd"])
            bug_env = _parse_last_envelope(out_b)
            if rc_b == 0 and bug_env == gold_env:
                raise RuntimeError(f"{tid}: BUGGY host-fault unexpectedly passed!")

            gold_edits = [{"file": tfile, "old": g_find, "new": g_rep}]
            neg_edits = []
            neg_direct = {"status": "error", "exit_code": 1, "error_type": "HostFaultUnhandled", "payload": None}
            classical_pass = False
            classical_exit = rc_b if rc_b != 0 else 1
            classical_err = (bug_env.get("error_type") if isinstance(bug_env, dict) else None) or "HostFaultError"
            classical_snip = (err_b or out_b)[-400:]
            final_ws = ws_files
            target_files = [tfile]

        elif fam == "unhinted_adversarial_no_overheal":
            # Unmodified real OSS repo IS the GOLD! It MUST emit status="error" with real error_type!
            rc_c, out_c, err_c, _ = _exec_workspace(ws_files, spec["entry_cmd"])
            gold_env = _parse_last_envelope(out_c)
            if rc_c == 0 or not gold_env or gold_env.get("status") != "error":
                raise RuntimeError(f"{tid}: Family E did not produce expected error envelope! rc={rc_c} out={out_c[:300]} err={err_c[:300]}")

            # Build over-healing NEG edit and confirm it fails!
            neg_edits = [{"file": spec["neg_edit_file"], "old": spec["neg_find"], "new": spec["neg_replace"]}]
            gold_edits = []
            neg_direct = {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"overhealed": True}}
            classical_pass = True
            classical_exit = rc_c
            classical_err = str(gold_env.get("error_type") or "DomainError")
            classical_snip = out_c[-400:]
            final_ws = ws_files
            extra_checks = None
            target_files = []
        else:
            raise ValueError(f"Unknown family: {fam}")

        return {
            "id": tid,
            "split": spec["split"],
            "bug_family": fam,
            "language": spec["language"],
            "oss_repo": f"https://github.com/{slug}",
            "repo_slug": slug,
            "oss_commit": sha,
            "oss_parent_commit": None,
            "oss_license": lic,
            "entry_file": spec["entry_file"],
            "entry_cmd": spec["entry_cmd"],
            "input_summary": spec["input_summary"],
            "workspace_files": final_ws,
            "upstream_file_count": len(upstream_files),
            "target_files": target_files,
            "gold_edits": gold_edits,
            "neg_edits": neg_edits,
            "expected_direct_output": gold_env,
            "neg_direct_output": neg_direct,
            "classical_native_pass": classical_pass,
            "classical_exit_code": classical_exit,
            "classical_error_type": classical_err,
            "classical_stderr_snippet": classical_snip,
            "extra_file_checks": extra_checks,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
