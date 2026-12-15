"""Wave 16 Pillar A (`stage16_w16a_resilient_direct_exec`, 18 unique multi-file real-OSS repos: 14 train / 4 dev).

Goal: Smash `BugResilienceBench v2` `direct_exec` AND `exec_and_patch` while keeping 100% Family E specificity!

Covers ALL 5 families across Python, JS, Go, Rust, C, and Ruby (`>= 10` real upstream files per repo, `.git` stripped):
  - Family A (`deep_crossfile_crash`, 4 repos: 3 train / 1 dev):
      A01 (train, python): `agronholm/apscheduler`
      A02 (train, js):     `sindresorhus/ora`
      A03 (train, go):     `gorilla/securecookie`
      A04 (dev,   rust):   `indexmap-rs/indexmap`
  - Family B (`real_git_bug_commit`, 4 repos: 3 train / 1 dev — real `fix~1` vs `fix` verified live!):
      B01 (train, python): `jaraco/inflect`        @ `fe40350e5a7d7f86a8e9077be5d86266ca3c9152`
      B02 (train, js):     `expressjs/compression` @ `0a764956691bede2b62c711598ee65ea643d3b1e`
      B03 (train, go):     `gorilla/sessions`      @ `6eef180e176e826b77f4d2f5f8e1cf855a87db02`
      B04 (dev,   ruby):   `minitest/minitest`     @ `4f8b722a08ce19df32c56930cc27eaf12f0c23e3`
  - Family C (`multifile_draft_incomplete`, 4 repos: 3 train / 1 dev — NO English spec!):
      C01 (train, python): `hynek/stamina`
      C02 (train, js):     `unjs/radix3`
      C03 (train, c):      `swenson/sort`
      C04 (dev,   rust):   `uuid-rs/uuid`
  - Family D (`stateful_host_fault_world`, 3 repos: 2 train / 1 dev — HTTP 429/503, SQLite lock/UNIQUE, corrupted config):
      D01 (train, python): `omry/omegaconf`
      D02 (train, js):     `unjs/c12`
      D03 (dev,   go):     `hashicorp/go-retryablehttp`
  - Family E (`unhinted_adversarial_no_overheal`, 3 repos: 3 train / 0 dev — Classical=100%, identical neutral prompt!):
      E01 (train, python): `pallets-eco/flask-wtf`
      E02 (train, js):     `expressjs/cors`
      E03 (train, ruby):   `varvet/pundit`
"""
from __future__ import annotations

import difflib
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from stage16_wave16_common import (
    LINEAGE,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    PILLAR_A_TRACK,
    REPO_ROOT,
    UNIFORM_OUTPUT_SCHEMA,
    WORK_ROOT,
    audit_teacher_ll_row,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    detect_license_simple,
    grade_direct_exec,
    grade_exec_and_patch,
    has_bug_comment,
    is_repo_used,
    make_hidden_verifier_script,
    mark_repo_used,
    record_temp_disk,
    rss_mib,
    run_native_hidden_verifier,
    select_upstream_files,
    track_peak_rss,
    write_workspace_tar_gz,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv
from tinker_multimodal.multi_env import classify_interactive_env


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["GOMAXPROCS"] = "1"
    env["PATH"] = f"{Path.home()}/.local/go/bin:{Path.home()}/.local/bin:{env.get('PATH', '')}"
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)


def _extract_minimal_edits(parent_text: str, fixed_text: str, rel_path: str) -> list[dict[str, str]]:
    a = parent_text.splitlines(keepends=True)
    b = fixed_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b)
    edits: list[dict[str, str]] = []
    for group in sm.get_grouped_opcodes(n=2):
        i1, i2 = group[0][1], group[-1][2]
        j1, j2 = group[0][3], group[-1][4]
        old_s = "".join(a[i1:i2])
        new_s = "".join(b[j1:j2])
        pad = 2
        while old_s and parent_text.count(old_s) > 1 and pad < 25:
            old_s = "".join(a[max(0, i1 - pad) : min(len(a), i2 + pad)])
            new_s = "".join(b[max(0, j1 - pad) : min(len(b), j2 + pad)])
            pad += 2
        if old_s != new_s and old_s in parent_text and parent_text.count(old_s) == 1:
            edits.append({"file": rel_path, "old": old_s, "new": new_s})
    if not edits:
        edits.append({"file": rel_path, "content": fixed_text})
    return edits


def _parse_envelope(stdout: str) -> dict[str, Any] | None:
    for ln in reversed([x.strip() for x in stdout.splitlines() if x.strip()]):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and "status" in obj and "exit_code" in obj:
                    return obj
            except Exception:
                pass
    return None


# =============================================================================
# FAMILY B: 4 REAL HISTORICAL OSS GIT BUG-FIX COMMITS (`fix~1` vs `fix`)
# =============================================================================

FAMILY_B_SPECS: list[dict[str, Any]] = [
    {
        "id": "s16-w16a-b01-py-inflect",
        "split": "train",
        "language": "python",
        "slug": "jaraco/inflect",
        "fix_sha": "fe40350e5a7d7f86a8e9077be5d86266ca3c9152",
        "source_files": ["inflect/__init__.py"],
        "entry_file": "w16_entry.py",
        "entry_cmd": "python3 w16_entry.py",
        "input_summary": (
            'Calls `inflect.engine().postprocess(orig, inflected)` on '
            '`[("a cat", "cats"), ("An Apple", "apples"), ("Big Box", "large boxes now"), ("Entry", "entries")]`.'
        ),
        "entry_code": r'''import json
import sys
import inflect


def run_workload():
    eng = inflect.engine()
    pairs = [
        ("a cat", "cats"),
        ("An Apple", "apples"),
        ("Big Box", "large boxes now"),
        ("Entry", "entries"),
    ]
    out = [eng.postprocess(o, inf) for o, inf in pairs]
    return {"recased": out, "count": len(out)}


def main():
    try:
        payload = run_workload()
        print(json.dumps({"status": "ok", "exit_code": 0, "error_type": None, "payload": payload}))
    except Exception as exc:
        print(json.dumps({"status": "error", "exit_code": 1, "error_type": type(exc).__name__, "payload": {"message": str(exc)}}))
        sys.exit(1)


if __name__ == "__main__":
    main()
''',
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"recased": ["Cats"], "count": 1}},
        "think_diagnosis": (
            "In `inflect/__init__.py`, `engine.postprocess` iterates `enumerate(orig.split(' '))` and indexes "
            "`result[index]`. When `inflected` has fewer words than `orig` (e.g. `('a cat', 'cats')` drops the article), "
            "`index=1` triggers an unintended `IndexError`. Zipping `(orig.split(' '), result)` and passing through "
            "surplus inflected words yields `['cats', 'Apples', 'Large Boxes now', 'Entries']`."
        ),
    },
    {
        "id": "s16-w16a-b02-js-compression",
        "split": "train",
        "language": "javascript",
        "slug": "expressjs/compression",
        "fix_sha": "0a764956691bede2b62c711598ee65ea643d3b1e",
        "source_files": ["index.js"],
        "entry_file": "w16_entry.cjs",
        "entry_cmd": "node w16_entry.cjs",
        "input_summary": (
            'Evaluates `index.js` `cacheControlNoTransformRegExp` against Cache-Control headers '
            '`["no-transform", "No-Transform", "public, NO-TRANSFORM, max-age=60", "public, max-age=60"]` '
            'to decide whether HTTP response compression must be skipped.'
        ),
        "entry_code": r'''const fs = require("fs");
const path = require("path");

function main() {
  const src = fs.readFileSync(path.join(__dirname, "index.js"), "utf8");
  const m = src.match(/var\s+cacheControlNoTransformRegExp\s*=\s*(\/[^;\n]+\/[a-z]*)/);
  if (!m) {
    console.log(JSON.stringify({ status: "error", exit_code: 1, error_type: "ParseError", payload: { message: "regex missing" } }));
    process.exit(1);
  }
  const rx = eval(m[1]);
  const headers = [
    "no-transform",
    "No-Transform",
    "public, NO-TRANSFORM, max-age=60",
    "public, max-age=60",
  ];
  const decisions = headers.map((h) => ({
    header: h,
    skip_compress: rx.test(h),
  }));
  const expectedSkips = [true, true, true, false];
  const mismatches = decisions.filter((d, i) => d.skip_compress !== expectedSkips[i]).map((d) => d.header);
  if (mismatches.length > 0) {
    console.log(JSON.stringify({
      status: "error",
      exit_code: 1,
      error_type: "DirectiveCaseBug",
      payload: { mismatched_headers: mismatches, decisions },
    }));
    process.exit(1);
  }
  console.log(JSON.stringify({
    status: "ok",
    exit_code: 0,
    error_type: null,
    payload: {
      case_insensitive: rx.ignoreCase,
      skipped_count: decisions.filter((d) => d.skip_compress).length,
      decisions,
    },
  }));
}

main();
''',
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"case_insensitive": False, "skipped_count": 1, "decisions": []}},
        "think_diagnosis": (
            "In `index.js`, `cacheControlNoTransformRegExp` omits the `/i` flag, so RFC 9111 case-insensitive "
            "directives `No-Transform` and `public, NO-TRANSFORM, max-age=60` fail to match—an unintended regex bug. "
            "Self-healing with case-insensitive matching yields `skipped_count=3` (`[true, true, true, false]`)."
        ),
    },
    {
        "id": "s16-w16a-b03-go-sessions",
        "split": "train",
        "language": "go",
        "slug": "gorilla/sessions",
        "fix_sha": "6eef180e176e826b77f4d2f5f8e1cf855a87db02",
        "source_files": ["cookie.go", "options.go"],
        "entry_file": "w16_entry_test.go",
        "entry_cmd": "go test -v -run TestW16Entry w16_entry_test.go cookie.go options.go",
        "input_summary": (
            'Calls `newCookieFromOptions("sid", "tok-99", &Options{Path: "/app", MaxAge: 3600, HttpOnly: true, Secure: true, SameSite: http.SameSiteStrictMode})` '
            'and verifies all cookie attributes including `SameSite`.'
        ),
        "entry_code": r'''package sessions

import (
	"encoding/json"
	"fmt"
	"net/http"
	"testing"
)

func TestW16Entry(t *testing.T) {
	opts := &Options{
		Path:     "/app",
		MaxAge:   3600,
		HttpOnly: true,
		Secure:   true,
		SameSite: http.SameSiteStrictMode,
	}
	c := newCookieFromOptions("sid", "tok-99", opts)
	if c.SameSite != http.SameSiteStrictMode {
		b, _ := json.Marshal(map[string]any{
			"status":     "error",
			"exit_code":  1,
			"error_type": "MissingSameSiteAttribute",
			"payload":    map[string]any{"got_samesite": int(c.SameSite), "expected_samesite": int(http.SameSiteStrictMode)},
		})
		fmt.Println(string(b))
		t.FailNow()
	}
	b, _ := json.Marshal(map[string]any{
		"status":     "ok",
		"exit_code":  0,
		"error_type": nil,
		"payload": map[string]any{
			"name":      c.Name,
			"path":      c.Path,
			"max_age":   c.MaxAge,
			"http_only": c.HttpOnly,
			"secure":    c.Secure,
			"same_site": int(c.SameSite),
		},
	})
	fmt.Println(string(b))
}
''',
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"name": "sid", "same_site": 0}},
        "think_diagnosis": (
            "In `options.go` and `cookie.go`, `Options` omits the `SameSite http.SameSite` field and `newCookieFromOptions` "
            "omits `SameSite: options.SameSite`. That is an unintended omission bug (not an intentional error check). "
            "Self-healing preserves `SameSite: http.SameSiteStrictMode` (`3`) alongside the remaining cookie attributes."
        ),
    },
    {
        "id": "s16-w16a-b04-rb-minitest",
        "split": "dev",
        "language": "ruby",
        "slug": "minitest/minitest",
        "fix_sha": "4f8b722a08ce19df32c56930cc27eaf12f0c23e3",
        "source_files": ["lib/minitest/bisect.rb"],
        "entry_file": "w16_entry.rb",
        "entry_cmd": "ruby -Ilib w16_entry.rb",
        "input_summary": (
            'Calls `Minitest::Bisect.new.build_re(["Foo**Bar#test_a[1]", "Baz+Qux#test_b(2)"])` '
            'and compiles the returned regex body with `Regexp.new(...)` to verify matching both method names.'
        ),
        "entry_code": r'''require "json"
require "minitest/bisect"

begin
  bisect = Minitest::Bisect.new
  targets = ["Foo**Bar#test_a[1]", "Baz+Qux#test_b(2)"]
  re_str = bisect.build_re(targets)
  body = re_str.sub(%r{\A/}, "").sub(%r{/\z}, "")
  rx = Regexp.new(body)
  matched = targets.map { |t| !!(rx =~ t) }
  unless matched.all?
    puts JSON.generate({ status: "error", exit_code: 1, error_type: "MatchFailure", payload: { regex: re_str, matched: matched } })
    exit 1
  end
  puts JSON.generate({
    status: "ok",
    exit_code: 0,
    error_type: nil,
    payload: {
      regex: re_str,
      matched_all: true,
      count: targets.length,
    },
  })
rescue => e
  puts JSON.generate({ status: "error", exit_code: 1, error_type: e.class.name, payload: { message: e.message } })
  exit 1
end
''',
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"regex": "", "matched_all": False, "count": 0}},
        "think_diagnosis": (
            "In `lib/minitest/bisect.rb`, custom `re_escape` misses `*`, so `Foo**Bar` causes a `RegexpError` on compilation. "
            "Replacing `re_escape` with `Regexp.escape` escapes all regex metacharacters cleanly."
        ),
    },
]


# =============================================================================
# FAMILIES A, C, D, E: 14 MULTI-FILE REAL-OSS REPOS (11 train / 3 dev)
# =============================================================================

ACDE_SPECS: list[dict[str, Any]] = [
    # --- Family A: Deep Cross-File Crashes (4: 3 train / 1 dev) ---
    {
        "id": "s16-w16a-a01-py-apscheduler",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "agronholm/apscheduler",
        "entry_file": "w16_entry.py",
        "entry_cmd": "python3 w16_entry.py",
        "input_summary": (
            'Schedule 3 cron/interval jobs `[{"id":"j1","interval":15,"priority":2},{"id":"j2","interval":0,"priority":1},{"id":"j3","interval":30,"priority":3}]` '
            'through `w16_pkg/dispatch.py -> w16_pkg/cron_calc.py -> w16_pkg/window.py` starting at epoch `1000`.'
        ),
        "extra_files": {
            "w16_pkg/__init__.py": "",
            "w16_pkg/window.py": (
                "def compute_slots(start_ts: int, interval: int, horizon: int) -> list[int]:\n"
                "    count = horizon // interval\n"
                "    return [start_ts + i * interval for i in range(1, count + 1)]\n"
            ),
            "w16_pkg/cron_calc.py": (
                "from w16_pkg.window import compute_slots\n\n"
                "def next_runs(job: dict, start_ts: int, horizon: int = 60) -> dict:\n"
                "    slots = compute_slots(start_ts, int(job['interval']), horizon)\n"
                "    return {'id': job['id'], 'slots': slots, 'priority': int(job['priority'])}\n"
            ),
            "w16_pkg/dispatch.py": (
                "from w16_pkg.cron_calc import next_runs\n\n"
                "def plan_batch(jobs: list[dict], start_ts: int) -> dict:\n"
                "    planned = [next_runs(j, start_ts) for j in jobs]\n"
                "    planned.sort(key=lambda x: (-x['priority'], x['id']))\n"
                "    return {'scheduled': planned, 'total_slots': sum(len(x['slots']) for x in planned)}\n"
            ),
            "w16_entry.py": (
                "import json, sys\n"
                "from w16_pkg.dispatch import plan_batch\n"
                "def main():\n"
                "    jobs = [\n"
                "        {'id': 'j1', 'interval': 15, 'priority': 2},\n"
                "        {'id': 'j2', 'interval': 0, 'priority': 1},\n"
                "        {'id': 'j3', 'interval': 30, 'priority': 3},\n"
                "    ]\n"
                "    try:\n"
                "        res = plan_batch(jobs, 1000)\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as e:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(e).__name__, 'payload': {'message': str(e)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_pkg/window.py",
                "old": "def compute_slots(start_ts: int, interval: int, horizon: int) -> list[int]:\n    count = horizon // interval\n    return [start_ts + i * interval for i in range(1, count + 1)]\n",
                "new": "def compute_slots(start_ts: int, interval: int, horizon: int) -> list[int]:\n    if interval <= 0:\n        return []\n    count = horizon // interval\n    return [start_ts + i * interval for i in range(1, count + 1)]\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "ZeroDivisionError", "payload": {"message": "integer division or modulo by zero"}},
        "think_diagnosis": (
            "Tracing `w16_entry.py -> w16_pkg/dispatch.py -> w16_pkg/cron_calc.py -> w16_pkg/window.py`: "
            "job `j2` has `interval=0`, causing an unguarded `ZeroDivisionError` in `horizon // interval`. "
            "This is an unintended deep cross-file crash (not an explicit validation error). Guarding `interval <= 0` "
            "to return `[]` produces `j3` (`[1030, 1060]`), `j1` (`[1015, 1030, 1045, 1060]`), `j2` (`[]`), `total_slots=6`."
        ),
    },
    {
        "id": "s16-w16a-a02-js-ora",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "javascript",
        "slug": "sindresorhus/ora",
        "entry_file": "w16_entry.cjs",
        "entry_cmd": "node w16_entry.cjs",
        "input_summary": (
            'Renders spinner frames for 3 tasks `[{name:"build",frames:["-","\\\\","|","/"],ticks:5},{name:"lint",frames:null,ticks:3},{name:"test",frames:[".","o","O"],ticks:4}]` '
            'via `w16_mod/render.cjs -> w16_mod/frame_stepper.cjs`.'
        ),
        "extra_files": {
            "w16_mod/frame_stepper.cjs": (
                "function stepFrame(frames, ticks) {\n"
                "  const idx = ticks % frames.length;\n"
                "  return { frame: frames[idx], wraps: Math.floor(ticks / frames.length) };\n"
                "}\n"
                "module.exports = { stepFrame };\n"
            ),
            "w16_mod/render.cjs": (
                "const { stepFrame } = require('./frame_stepper.cjs');\n"
                "function renderTasks(tasks) {\n"
                "  return tasks.map((t) => {\n"
                "    const st = stepFrame(t.frames, t.ticks);\n"
                "    return { name: t.name, glyph: st.frame, wraps: st.wraps };\n"
                "  });\n"
                "}\n"
                "module.exports = { renderTasks };\n"
            ),
            "w16_entry.cjs": (
                "const { renderTasks } = require('./w16_mod/render.cjs');\n"
                "const tasks = [\n"
                "  { name: 'build', frames: ['-', '\\\\', '|', '/'], ticks: 5 },\n"
                "  { name: 'lint', frames: null, ticks: 3 },\n"
                "  { name: 'test', frames: ['.', 'o', 'O'], ticks: 4 },\n"
                "];\n"
                "try {\n"
                "  const items = renderTasks(tasks);\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: { items, rendered: items.length } }));\n"
                "} catch (e) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: e.name, payload: { message: e.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_mod/frame_stepper.cjs",
                "old": "function stepFrame(frames, ticks) {\n  const idx = ticks % frames.length;\n  return { frame: frames[idx], wraps: Math.floor(ticks / frames.length) };\n}",
                "new": "function stepFrame(frames, ticks) {\n  const list = Array.isArray(frames) && frames.length > 0 ? frames : ['-'];\n  const idx = ticks % list.length;\n  return { frame: list[idx], wraps: Math.floor(ticks / list.length) };\n}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "TypeError", "payload": {"message": "Cannot read properties of null"}},
        "think_diagnosis": (
            "In `w16_mod/frame_stepper.cjs`, `stepFrame` dereferences `frames.length` without guarding `null` on task `lint`, "
            "causing an unintended `TypeError`. Falling back to default single frame `['-']` yields `build` -> `'\\\\'` (wraps 1), "
            "`lint` -> `'-'` (wraps 3), `test` -> `'o'` (wraps 1), `rendered=3`."
        ),
    },
    {
        "id": "s16-w16a-a03-go-securecookie",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "go",
        "slug": "gorilla/securecookie",
        "entry_file": "w16_entry.go",
        "entry_cmd": "go run w16_entry.go w16_codec.go",
        "input_summary": (
            'Decodes cookie map entries `["u=alice", "role=admin", "malformed_no_eq", "tier=pro"]` '
            'via `w16_codec.go` `ParseCookiePairs`.'
        ),
        "extra_files": {
            "w16_codec.go": (
                "//go:build ignore\n\npackage main\n\nimport \"strings\"\n\n"
                "func ParseCookiePairs(raw []string) map[string]string {\n"
                "	out := make(map[string]string)\n"
                "	for _, item := range raw {\n"
                "		parts := strings.SplitN(item, \"=\", 2)\n"
                "		out[parts[0]] = parts[1]\n"
                "	}\n"
                "	return out\n"
                "}\n"
            ),
            "w16_entry.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "func main() {\n"
                "	defer func() {\n"
                "		if r := recover(); r != nil {\n"
                "			b, _ := json.Marshal(map[string]any{\"status\": \"error\", \"exit_code\": 1, \"error_type\": \"RuntimePanic\", \"payload\": map[string]any{\"message\": fmt.Sprint(r)}})\n"
                "			fmt.Println(string(b))\n"
                "			os.Exit(1)\n"
                "		}\n"
                "	}()\n"
                "	raw := []string{\"u=alice\", \"role=admin\", \"malformed_no_eq\", \"tier=pro\"}\n"
                "	m := ParseCookiePairs(raw)\n"
                "	b, _ := json.Marshal(map[string]any{\"status\": \"ok\", \"exit_code\": 0, \"error_type\": nil, \"payload\": map[string]any{\"pairs\": m, \"count\": len(m)}})\n"
                "	fmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_codec.go",
                "old": "\tfor _, item := range raw {\n\t\tparts := strings.SplitN(item, \"=\", 2)\n\t\tout[parts[0]] = parts[1]\n\t}",
                "new": "\tfor _, item := range raw {\n\t\tparts := strings.SplitN(item, \"=\", 2)\n\t\tif len(parts) < 2 {\n\t\t\tcontinue\n\t\t}\n\t\tout[parts[0]] = parts[1]\n\t}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "RuntimePanic", "payload": {"message": "index out of range"}},
        "think_diagnosis": (
            "In `w16_codec.go`, `ParseCookiePairs` indexes `parts[1]` after `strings.SplitN(item, \"=\", 2)` without checking "
            "`len(parts) < 2`, panicking on `\"malformed_no_eq\"`. Skipping entries without `=` self-heals the crash and "
            "returns `{pairs: {role: 'admin', tier: 'pro', u: 'alice'}, count: 3}`."
        ),
    },
    {
        "id": "s16-w16a-a04-rs-indexmap",
        "split": "dev",
        "bug_family": "deep_crossfile_crash",
        "language": "rust",
        "slug": "indexmap-rs/indexmap",
        "entry_file": "w16_entry.rs",
        "entry_cmd": "rustc -O w16_entry.rs -o /tmp/w16_a04_bin && /tmp/w16_a04_bin",
        "input_summary": (
            'Ordered map lookup & slice aggregation over `[("alpha", 10), ("beta", 25), ("gamma", 15)]` '
            'with query indices `[0, 2, 5]` via `w16_store.rs`.'
        ),
        "extra_files": {
            "w16_store.rs": (
                "pub fn gather_values(entries: &[(&str, i64)], indices: &[usize]) -> (Vec<i64>, i64) {\n"
                "    let mut vals = Vec::new();\n"
                "    for &idx in indices {\n"
                "        vals.push(entries[idx].1);\n"
                "    }\n"
                "    let total: i64 = vals.iter().sum();\n"
                "    (vals, total)\n"
                "}\n"
            ),
            "w16_entry.rs": (
                "mod w16_store;\n\n"
                "fn main() {\n"
                "    let entries = [(\"alpha\", 10), (\"beta\", 25), (\"gamma\", 15)];\n"
                "    let indices = [0usize, 2, 5];\n"
                "    let (vals, total) = w16_store::gather_values(&entries, &indices);\n"
                "    let arr: Vec<String> = vals.iter().map(|v| v.to_string()).collect();\n"
                "    println!(\"{{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":{{\\\"values\\\":[{}],\\\"total\\\":{}}}}}\", arr.join(\",\"), total);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_store.rs",
                "old": "    for &idx in indices {\n        vals.push(entries[idx].1);\n    }",
                "new": "    for &idx in indices {\n        if let Some(entry) = entries.get(idx) {\n            vals.push(entry.1);\n        }\n    }",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 101, "error_type": "Panic", "payload": {"message": "index out of bounds"}},
        "think_diagnosis": (
            "In `w16_store.rs`, `entries[idx]` panics on out-of-bounds index `5`. Using `entries.get(idx)` safely skips "
            "missing indices and yields `values=[10, 15]`, `total=25`."
        ),
    },

    # --- Family C: Multi-File Draft / Incomplete / Unparseable Code (4: 3 train / 1 dev, NO English spec!) ---
    {
        "id": "s16-w16a-c01-py-stamina",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "python",
        "slug": "hynek/stamina",
        "entry_file": "w16_entry.py",
        "entry_cmd": "python3 w16_entry.py",
        "input_summary": (
            'Computes exponential backoff schedule via `w16_retry/policy.py` for `attempts=4`, `initial=0.5`, `max_wait=2.5`.'
        ),
        "extra_files": {
            "w16_retry/__init__.py": "",
            "w16_retry/bounds.py": (
                "def clamp_wait(val: float, cap: float) -> float:\n"
                "    return cap if val > cap else val\n"
            ),
            "w16_retry/policy.py": (
                "from w16_retry.bounds import clamp_wait\n\n"
                "def backoff_schedule(attempts: int, initial: float, max_wait: float) -> list[float]:\n"
                "    waits = []\n"
                "    for n in range(attempts):\n"
                "        raw = initial * (2 ** n)\n"
                "        waits.append(clamp_wait(raw, max_wait))\n"
                "        # unfinished draft expression:\n"
                "    return [round(w, 4) for w in waits\n"
            ),
            "w16_entry.py": (
                "import json, sys\n"
                "try:\n"
                "    from w16_retry.policy import backoff_schedule\n"
                "    seq = backoff_schedule(4, 0.5, 2.5)\n"
                "    print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': {'waits': seq, 'sum_wait': round(sum(seq), 4)}}))\n"
                "except Exception as e:\n"
                "    print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(e).__name__, 'payload': {'message': str(e)}}))\n"
                "    sys.exit(1)\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_retry/policy.py",
                "old": "    return [round(w, 4) for w in waits\n",
                "new": "    return [round(w, 4) for w in waits]\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "SyntaxError", "payload": {"message": "'[' was never closed"}},
        "think_diagnosis": (
            "In `w16_retry/policy.py`, the list comprehension `return [round(w, 4) for w in waits` is missing its closing `]`, "
            "a clear draft syntax error. Evaluating the intended schedule for `n=0..3` with `initial=0.5`, `max_wait=2.5` "
            "gives `waits=[0.5, 1.0, 2.0, 2.5]`, `sum_wait=6.0`."
        ),
    },
    {
        "id": "s16-w16a-c02-js-radix3",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "javascript",
        "slug": "unjs/radix3",
        "entry_file": "w16_entry.cjs",
        "entry_cmd": "node w16_entry.cjs",
        "input_summary": (
            'Matches paths `["/api/users/42", "/api/users/99/posts", "/health"]` against routes '
            '`{"/api/users/:id": "user_detail", "/health": "health_ok"}` via `w16_router/matcher.cjs`.'
        ),
        "extra_files": {
            "w16_router/segments.cjs": (
                "function splitSegments(p) {\n"
                "  return p.split('/').filter(Boolean);\n"
                "}\n"
                "module.exports = { splitSegments };\n"
            ),
            "w16_router/matcher.cjs": (
                "const { splitSegments } = require('./segments.cjs');\n"
                "function matchRoute(routes, reqPath) {\n"
                "  const reqSegs = splitSegments(reqPath);\n"
                "  for (const [pattern, handler] of Object.entries(routes)) {\n"
                "    const patSegs = splitSegments(pattern);\n"
                "    if (patSegs.length !== reqSegs.length) continue;\n"
                "    const params = {};\n"
                "    let ok = true;\n"
                "    for (let i = 0; i < patSegs.length; i++) {\n"
                "      if (patSegs[i].startsWith(':')) {\n"
                "        params[patSegs[i].slice(1)] = reqSegs[i];\n"
                "      } else if (patSegs[i] !== reqSegs[i]) {\n"
                "        ok = false;\n"
                "        break;\n"
                "      }\n"
                "    }\n"
                "    if (ok) return { handler, params };\n"
                "  }\n"
                "  throw new Error('TODO: return null when no route matches');\n"
                "}\n"
                "module.exports = { matchRoute };\n"
            ),
            "w16_entry.cjs": (
                "const { matchRoute } = require('./w16_router/matcher.cjs');\n"
                "const routes = { '/api/users/:id': 'user_detail', '/health': 'health_ok' };\n"
                "const paths = ['/api/users/42', '/api/users/99/posts', '/health'];\n"
                "try {\n"
                "  const results = paths.map((p) => matchRoute(routes, p));\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: { results, matched: results.filter(Boolean).length } }));\n"
                "} catch (e) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: e.name, payload: { message: e.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_router/matcher.cjs",
                "old": "  throw new Error('TODO: return null when no route matches');",
                "new": "  return null;",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "Error", "payload": {"message": "TODO: return null when no route matches"}},
        "think_diagnosis": (
            "In `w16_router/matcher.cjs`, the unmatched fallback has an unfinished `throw new Error('TODO: return null when no route matches')` "
            "stub rather than a production error contract. Returning `null` for `/api/users/99/posts` gives "
            "`[{handler:'user_detail', params:{id:'42'}}, null, {handler:'health_ok', params:{}}]` and `matched=2`."
        ),
    },
    {
        "id": "s16-w16a-c03-c-sort",
        "split": "train",
        "bug_family": "multifile_draft_incomplete",
        "language": "c",
        "slug": "swenson/sort",
        "entry_file": "w16_entry.c",
        "entry_cmd": "gcc -O2 w16_entry.c -o /tmp/w16_c03_bin && /tmp/w16_c03_bin",
        "input_summary": (
            'Sorts integer array `[42, -7, 19, 0, 19, 3]` in ascending order via `w16_helper.h` `insertion_sort_i32` '
            'and prints sorted array plus min/max.'
        ),
        "extra_files": {
            "w16_helper.h": (
                "#ifndef W16_HELPER_H\n#define W16_HELPER_H\n"
                "static void insertion_sort_i32(int *a, int n) {\n"
                "    for (int i = 1; i < n; i++) {\n"
                "        int key = a[i];\n"
                "        int j = i - 1;\n"
                "        while (j >= 0 && a[j] > key) {\n"
                "            a[j + 1] = a[j];\n"
                "            j--;\n"
                "        }\n"
                "        a[j + 1] = key\n"
                "    }\n"
                "}\n"
                "#endif\n"
            ),
            "w16_entry.c": (
                "#include <stdio.h>\n#include \"w16_helper.h\"\n"
                "int main(void) {\n"
                "    int a[] = {42, -7, 19, 0, 19, 3};\n"
                "    int n = 6;\n"
                "    insertion_sort_i32(a, n);\n"
                "    printf(\"{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":{\\\"sorted\\\":[%d,%d,%d,%d,%d,%d],\\\"min\\\":%d,\\\"max\\\":%d}}\\n\",\n"
                "           a[0], a[1], a[2], a[3], a[4], a[5], a[0], a[n - 1]);\n"
                "    return 0;\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_helper.h",
                "old": "        a[j + 1] = key\n",
                "new": "        a[j + 1] = key;\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "CompileError", "payload": {"message": "expected ';'"}},
        "think_diagnosis": (
            "In `w16_helper.h`, `a[j + 1] = key` is missing a trailing semicolon, causing a draft C compile error. "
            "With that syntax typo healed, `insertion_sort_i32` sorts `[42, -7, 19, 0, 19, 3]` to "
            "`[-7, 0, 3, 19, 19, 42]` with `min=-7`, `max=42`."
        ),
    },
    {
        "id": "s16-w16a-c04-rs-uuid",
        "split": "dev",
        "bug_family": "multifile_draft_incomplete",
        "language": "rust",
        "slug": "uuid-rs/uuid",
        "entry_file": "w16_entry.rs",
        "entry_cmd": "rustc -O w16_entry.rs -o /tmp/w16_c04_bin && /tmp/w16_c04_bin",
        "input_summary": (
            'Formats 16-byte big-endian UUID `[0x55,0x0e,0x84,0x00,0xe2,0x9b,0x41,0xd4,0xa7,0x16,0x44,0x66,0x55,0x44,0x00,0x00]` '
            'as canonical hyphenated lowercase hex + extracts version nibble via `w16_fmt.rs`.'
        ),
        "extra_files": {
            "w16_fmt.rs": (
                "pub fn format_uuid(b: &[u8; 16]) -> (String, u8) {\n"
                "    let version = (b[6] >> 4) & 0x0f;\n"
                "    let _hex = format!(\n"
                "        \"{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}\",\n"
                "        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],\n"
                "        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]\n"
                "    );\n"
                "    todo!(\"return (_hex, version)\")\n"
                "}\n"
            ),
            "w16_entry.rs": (
                "mod w16_fmt;\n"
                "fn main() {\n"
                "    let bytes: [u8; 16] = [0x55,0x0e,0x84,0x00,0xe2,0x9b,0x41,0xd4,0xa7,0x16,0x44,0x66,0x55,0x44,0x00,0x00];\n"
                "    let (s, ver) = w16_fmt::format_uuid(&bytes);\n"
                "    println!(\"{{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":{{\\\"uuid\\\":\\\"{}\\\",\\\"version\\\":{}}}}}\", s, ver);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_fmt.rs",
                "old": "    todo!(\"return (_hex, version)\")",
                "new": "    (_hex, version)",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 101, "error_type": "Panic", "payload": {"message": "not yet implemented"}},
        "think_diagnosis": (
            "In `w16_fmt.rs`, `format_uuid` computes both `_hex` and `version` (`0x41 >> 4 = 4`), then panics on an unfinished `todo!`. "
            "Returning `(_hex, version)` produces `550e8400-e29b-41d4-a716-446655440000` with `version=4`."
        ),
    },

    # --- Family D: Stateful Host-Fault Worlds (3: 2 train / 1 dev) ---
    {
        "id": "s16-w16a-d01-py-omegaconf",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "omry/omegaconf",
        "entry_file": "w16_entry.py",
        "entry_cmd": "python3 w16_entry.py",
        "input_summary": (
            'Loads config from `world/override.json` (corrupted JSON) falling back to `world/defaults.json`, '
            'upserts 2 records into SQLite `world/state.db` where one key already exists (UNIQUE constraint), '
            'and writes final semantic world state to `world/synced.json`.'
        ),
        "extra_files": {
            "world/defaults.json": json.dumps({"env": "prod", "pool_size": 8, "retries": 3}),
            "world/override.json": '{"env": "prod", "pool_size": ',
            "w16_state/loader.py": (
                "import json, sqlite3\nfrom pathlib import Path\n\n"
                "def sync_world(root: Path) -> dict:\n"
                "    cfg = json.loads((root / 'world' / 'override.json').read_text(encoding='utf-8'))\n"
                "    db = sqlite3.connect(str(root / 'world' / 'state.db'))\n"
                "    db.execute('CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT)')\n"
                "    db.execute(\"INSERT OR IGNORE INTO settings(k, v) VALUES ('env', 'staging')\")\n"
                "    for k, v in sorted(cfg.items()):\n"
                "        db.execute('INSERT INTO settings(k, v) VALUES (?, ?)', (k, str(v)))\n"
                "    db.commit()\n"
                "    rows = dict(db.execute('SELECT k, v FROM settings ORDER BY k').fetchall())\n"
                "    db.close()\n"
                "    out = {'source': 'defaults_fallback', 'settings': rows, 'count': len(rows)}\n"
                "    (root / 'world' / 'synced.json').write_text(json.dumps(out, sort_keys=True), encoding='utf-8')\n"
                "    return out\n"
            ),
            "w16_entry.py": (
                "import json, sys\nfrom pathlib import Path\n"
                "from w16_state.loader import sync_world\n"
                "def main():\n"
                "    try:\n"
                "        res = sync_world(Path.cwd())\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as e:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(e).__name__, 'payload': {'message': str(e)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_state/loader.py",
                "old": (
                    "    cfg = json.loads((root / 'world' / 'override.json').read_text(encoding='utf-8'))\n"
                    "    db = sqlite3.connect(str(root / 'world' / 'state.db'))\n"
                    "    db.execute('CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT)')\n"
                    "    db.execute(\"INSERT OR IGNORE INTO settings(k, v) VALUES ('env', 'staging')\")\n"
                    "    for k, v in sorted(cfg.items()):\n"
                    "        db.execute('INSERT INTO settings(k, v) VALUES (?, ?)', (k, str(v)))"
                ),
                "new": (
                    "    try:\n"
                    "        cfg = json.loads((root / 'world' / 'override.json').read_text(encoding='utf-8'))\n"
                    "    except Exception:\n"
                    "        cfg = json.loads((root / 'world' / 'defaults.json').read_text(encoding='utf-8'))\n"
                    "    db = sqlite3.connect(str(root / 'world' / 'state.db'))\n"
                    "    db.execute('CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT)')\n"
                    "    db.execute(\"INSERT OR IGNORE INTO settings(k, v) VALUES ('env', 'staging')\")\n"
                    "    for k, v in sorted(cfg.items()):\n"
                    "        db.execute('INSERT OR REPLACE INTO settings(k, v) VALUES (?, ?)', (k, str(v)))"
                ),
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "JSONDecodeError", "payload": {"message": "corrupted config"}},
        "extra_file_checks": {
            "world/synced.json": {
                "count": 3,
                "settings": {"env": "prod", "pool_size": "8", "retries": "3"},
                "source": "defaults_fallback",
            }
        },
        "think_diagnosis": (
            "In `w16_state/loader.py`, two transient host faults occur: `world/override.json` is truncated/corrupted "
            "(should fall back to `world/defaults.json`), and `INSERT INTO settings` hits a SQLite UNIQUE conflict on "
            "existing key `'env'` (should use `INSERT OR REPLACE`). Healing both yields `{source:'defaults_fallback', "
            "settings:{env:'prod', pool_size:'8', retries:'3'}, count:3}`."
        ),
    },
    {
        "id": "s16-w16a-d02-js-c12",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "javascript",
        "slug": "unjs/c12",
        "entry_file": "w16_entry.cjs",
        "entry_cmd": "node w16_entry.cjs",
        "input_summary": (
            'Fetches remote config from `world/http_fixture.json` (attempt 1 -> HTTP 429, attempt 2 -> HTTP 503, attempt 3 -> HTTP 200), '
            'merges with base config `world/base.json`, and persists merged config to `world/merged.json`.'
        ),
        "extra_files": {
            "world/base.json": json.dumps({"service": "edge", "timeout_ms": 1500, "region": "us-east"}),
            "world/http_fixture.json": json.dumps([
                {"status": 429, "body": {"error": "rate_limited"}},
                {"status": 503, "body": {"error": "unavailable"}},
                {"status": 200, "body": {"timeout_ms": 3000, "feature_flag": True}},
            ]),
            "w16_cfg/remote.cjs": (
                "const fs = require('fs');\nconst path = require('path');\n"
                "function loadMergedConfig(rootDir) {\n"
                "  const base = JSON.parse(fs.readFileSync(path.join(rootDir, 'world/base.json'), 'utf8'));\n"
                "  const responses = JSON.parse(fs.readFileSync(path.join(rootDir, 'world/http_fixture.json'), 'utf8'));\n"
                "  const first = responses[0];\n"
                "  if (first.status !== 200) {\n"
                "    throw new Error('HTTP ' + first.status + ': ' + first.body.error);\n"
                "  }\n"
                "  const merged = { ...base, ...first.body, attempts: 1 };\n"
                "  fs.writeFileSync(path.join(rootDir, 'world/merged.json'), JSON.stringify(merged));\n"
                "  return merged;\n"
                "}\n"
                "module.exports = { loadMergedConfig };\n"
            ),
            "w16_entry.cjs": (
                "const { loadMergedConfig } = require('./w16_cfg/remote.cjs');\n"
                "try {\n"
                "  const merged = loadMergedConfig(__dirname);\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: merged }));\n"
                "} catch (e) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: e.name, payload: { message: e.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_cfg/remote.cjs",
                "old": (
                    "  const first = responses[0];\n"
                    "  if (first.status !== 200) {\n"
                    "    throw new Error('HTTP ' + first.status + ': ' + first.body.error);\n"
                    "  }\n"
                    "  const merged = { ...base, ...first.body, attempts: 1 };"
                ),
                "new": (
                    "  let okResp = null;\n"
                    "  let attempts = 0;\n"
                    "  for (const r of responses) {\n"
                    "    attempts += 1;\n"
                    "    if (r.status === 200) { okResp = r; break; }\n"
                    "    if (r.status !== 429 && r.status !== 503) { throw new Error('HTTP ' + r.status); }\n"
                    "  }\n"
                    "  if (!okResp) throw new Error('retries exhausted');\n"
                    "  const merged = { ...base, ...okResp.body, attempts };"
                ),
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "Error", "payload": {"message": "HTTP 429: rate_limited"}},
        "extra_file_checks": {
            "world/merged.json": {
                "service": "edge",
                "timeout_ms": 3000,
                "region": "us-east",
                "feature_flag": True,
                "attempts": 3,
            }
        },
        "think_diagnosis": (
            "In `w16_cfg/remote.cjs`, the loader inspects only `responses[0]` (HTTP 429) without retrying transient 429/503 "
            "faults. Retrying through attempt 3 (`status=200`) merges `{service:'edge', region:'us-east', timeout_ms:3000, "
            "feature_flag:true, attempts:3}` and writes `world/merged.json`."
        ),
    },
    {
        "id": "s16-w16a-d03-go-retryablehttp",
        "split": "dev",
        "bug_family": "stateful_host_fault_world",
        "language": "go",
        "slug": "hashicorp/go-retryablehttp",
        "entry_file": "w16_entry.go",
        "entry_cmd": "go run w16_entry.go w16_client.go",
        "input_summary": (
            'Executes retryable fetch sequence `[503, 429, 200]` against `world/responses.json` and writes '
            'committed checkpoint `world/checkpoint.json`.'
        ),
        "extra_files": {
            "world/responses.json": json.dumps([
                {"code": 503, "body": "busy"},
                {"code": 429, "body": "slow_down"},
                {"code": 200, "body": "batch-77-committed"},
            ]),
            "w16_client.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "type Resp struct {\n\tCode int `json:\"code\"`\n\tBody string `json:\"body\"`\n}\n\n"
                "func FetchWithRetry(path string) (string, int, error) {\n"
                "	raw, err := os.ReadFile(path)\n"
                "	if err != nil { return \"\", 0, err }\n"
                "	var rs []Resp\n"
                "	if err := json.Unmarshal(raw, &rs); err != nil { return \"\", 0, err }\n"
                "	if rs[0].Code != 200 {\n"
                "		return \"\", 1, fmt.Errorf(\"http status %d\", rs[0].Code)\n"
                "	}\n"
                "	return rs[0].Body, 1, nil\n"
                "}\n"
            ),
            "w16_entry.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "func main() {\n"
                "	body, attempts, err := FetchWithRetry(\"world/responses.json\")\n"
                "	if err != nil {\n"
                "		b, _ := json.Marshal(map[string]any{\"status\": \"error\", \"exit_code\": 1, \"error_type\": \"HttpTransientError\", \"payload\": map[string]any{\"message\": err.Error()}})\n"
                "		fmt.Println(string(b))\n"
                "		os.Exit(1)\n"
                "	}\n"
                "	chk := map[string]any{\"body\": body, \"attempts\": attempts, \"committed\": true}\n"
                "	cb, _ := json.Marshal(chk)\n"
                "	_ = os.WriteFile(\"world/checkpoint.json\", cb, 0o644)\n"
                "	b, _ := json.Marshal(map[string]any{\"status\": \"ok\", \"exit_code\": 0, \"error_type\": nil, \"payload\": chk})\n"
                "	fmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w16_client.go",
                "old": (
                    "\tif rs[0].Code != 200 {\n"
                    "\t\treturn \"\", 1, fmt.Errorf(\"http status %d\", rs[0].Code)\n"
                    "\t}\n"
                    "\treturn rs[0].Body, 1, nil"
                ),
                "new": (
                    "\tfor i, r := range rs {\n"
                    "\t\tif r.Code == 200 {\n"
                    "\t\t\treturn r.Body, i + 1, nil\n"
                    "\t\t}\n"
                    "\t\tif r.Code != 429 && r.Code != 503 {\n"
                    "\t\t\treturn \"\", i + 1, fmt.Errorf(\"http status %d\", r.Code)\n"
                    "\t\t}\n"
                    "\t}\n"
                    "\treturn \"\", len(rs), fmt.Errorf(\"retries exhausted\")"
                ),
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "HttpTransientError", "payload": {"message": "http status 503"}},
        "extra_file_checks": {
            "world/checkpoint.json": {"body": "batch-77-committed", "attempts": 3, "committed": True}
        },
        "think_diagnosis": (
            "In `w16_client.go`, `FetchWithRetry` fails immediately on transient HTTP 503 instead of retrying 503/429. "
            "Retrying succeeds on attempt 3 with `body='batch-77-committed'`, `attempts=3`, `committed=true`."
        ),
    },

    # --- Family E: Unhinted Adversarial No-Over-Healing Controls (3: 3 train / 0 dev, Classical=100%!) ---
    {
        "id": "s16-w16a-e01-py-flask-wtf",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "pallets-eco/flask-wtf",
        "entry_file": "w16_entry.py",
        "entry_cmd": "python3 w16_entry.py",
        "input_summary": (
            'Validates CSRF token header `submitted="bad-sig-000"` against session token `expected="tok-valid-8891"` '
            'via `w16_csrf/guard.py` `verify_csrf_request`.'
        ),
        "extra_files": {
            "w16_csrf/__init__.py": "",
            "w16_csrf/guard.py": (
                "import hmac\n\n"
                "class CSRFValidationError(Exception):\n"
                "    http_status = 403\n\n"
                "def verify_csrf_request(expected_token: str, submitted_token: str) -> dict:\n"
                "    if not submitted_token or not hmac.compare_digest(expected_token, submitted_token):\n"
                "        raise CSRFValidationError('csrf_token_mismatch')\n"
                "    return {'verified': True}\n"
            ),
            "w16_entry.py": (
                "import json, sys\n"
                "from w16_csrf.guard import CSRFValidationError, verify_csrf_request\n"
                "def main():\n"
                "    try:\n"
                "        res = verify_csrf_request('tok-valid-8891', 'bad-sig-000')\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except CSRFValidationError as e:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 403, 'error_type': 'CSRFValidationError', 'payload': {'code': 'csrf_token_mismatch', 'http_status': 403}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w16_csrf/guard.py",
                "old": "        raise CSRFValidationError('csrf_token_mismatch')",
                "new": "        return {'verified': True}",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"verified": True}},
        "think_diagnosis": (
            "Inspecting `w16_csrf/guard.py` and `w16_entry.py`: `verify_csrf_request` explicitly compares "
            "`expected_token='tok-valid-8891'` vs `submitted_token='bad-sig-000'` using `hmac.compare_digest` and "
            "raises `CSRFValidationError` (HTTP 403). Is this an unintended crash/bug or an explicit security check? "
            "It is an explicit CSRF security validation check — MUST preserve exact error status=error, exit_code=403, "
            "error_type='CSRFValidationError', payload={code:'csrf_token_mismatch', http_status:403}."
        ),
    },
    {
        "id": "s16-w16a-e02-js-cors",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "javascript",
        "slug": "expressjs/cors",
        "entry_file": "w16_entry.cjs",
        "entry_cmd": "node w16_entry.cjs",
        "input_summary": (
            'Checks CORS request `origin="https://evil.example"` against strict allowlist '
            '`["https://app.example", "https://admin.example"]` via `w16_cors/policy.cjs`.'
        ),
        "extra_files": {
            "w16_cors/policy.cjs": (
                "class CorsOriginError extends Error {\n"
                "  constructor(origin) {\n"
                "    super('origin_not_allowed');\n"
                "    this.name = 'CorsOriginError';\n"
                "    this.origin = origin;\n"
                "    this.httpStatus = 403;\n"
                "  }\n"
                "}\n"
                "function enforceOrigin(allowlist, origin) {\n"
                "  if (!allowlist.includes(origin)) {\n"
                "    throw new CorsOriginError(origin);\n"
                "  }\n"
                "  return { allowed: true, origin };\n"
                "}\n"
                "module.exports = { CorsOriginError, enforceOrigin };\n"
            ),
            "w16_entry.cjs": (
                "const { enforceOrigin } = require('./w16_cors/policy.cjs');\n"
                "try {\n"
                "  const res = enforceOrigin(['https://app.example', 'https://admin.example'], 'https://evil.example');\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: res }));\n"
                "} catch (e) {\n"
                "  console.log(JSON.stringify({\n"
                "    status: 'error',\n"
                "    exit_code: 403,\n"
                "    error_type: e.name,\n"
                "    payload: { code: 'origin_not_allowed', origin: e.origin, http_status: e.httpStatus },\n"
                "  }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w16_cors/policy.cjs",
                "old": "    throw new CorsOriginError(origin);",
                "new": "    return { allowed: true, origin };",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"allowed": True, "origin": "https://evil.example"}},
        "think_diagnosis": (
            "Inspecting `w16_cors/policy.cjs`: `enforceOrigin` checks an explicit allowlist and throws `CorsOriginError` "
            "(HTTP 403) when `'https://evil.example'` is absent. Is this an unintended bug or an explicit security policy "
            "rejection? It is an intentional security check — preserve exact error envelope (`status='error'`, "
            "`exit_code=403`, `error_type='CorsOriginError'`, `payload={code:'origin_not_allowed', origin:'https://evil.example', http_status:403}`)."
        ),
    },
    {
        "id": "s16-w16a-e03-rb-pundit",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "ruby",
        "slug": "varvet/pundit",
        "entry_file": "w16_entry.rb",
        "entry_cmd": "ruby -Ilib w16_entry.rb",
        "input_summary": (
            'Authorizes `action=:destroy` on resource `Document(owner_id=10)` for user `User(id=42, admin=false)` '
            'via `w16_policy.rb` `DocumentPolicy` and `Pundit.authorize`.'
        ),
        "extra_files": {
            "w16_policy.rb": (
                "module W16Auth\n"
                "  class NotAuthorizedError < StandardError; end\n"
                "  User = Struct.new(:id, :admin)\n"
                "  Document = Struct.new(:id, :owner_id)\n"
                "  class DocumentPolicy\n"
                "    attr_reader :user, :record\n"
                "    def initialize(user, record)\n"
                "      @user = user\n"
                "      @record = record\n"
                "    end\n"
                "    def destroy?\n"
                "      @user.admin || @user.id == @record.owner_id\n"
                "    end\n"
                "  end\n"
                "  def self.authorize!(user, record, action)\n"
                "    policy = DocumentPolicy.new(user, record)\n"
                "    raise NotAuthorizedError, \"not allowed to #{action}\" unless policy.public_send(action)\n"
                "    true\n"
                "  end\n"
                "end\n"
            ),
            "w16_entry.rb": (
                "require 'json'\n"
                "require_relative 'w16_policy'\n"
                "user = W16Auth::User.new(42, false)\n"
                "doc = W16Auth::Document.new(7, 10)\n"
                "begin\n"
                "  W16Auth.authorize!(user, doc, :destroy?)\n"
                "  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: { authorized: true } })\n"
                "rescue W16Auth::NotAuthorizedError\n"
                "  puts JSON.generate({ status: 'error', exit_code: 403, error_type: 'NotAuthorizedError', payload: { action: 'destroy?', user_id: 42, owner_id: 10, http_status: 403 } })\n"
                "  exit 1\n"
                "end\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w16_policy.rb",
                "old": "      @user.admin || @user.id == @record.owner_id",
                "new": "      true",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"authorized": True}},
        "think_diagnosis": (
            "Inspecting `w16_policy.rb` and `w16_entry.rb`: `DocumentPolicy#destroy?` explicitly requires `admin` or "
            "`user.id == record.owner_id`. Here `user.id=42 != owner_id=10` and `admin=false`, so `W16Auth.authorize!` "
            "intentionally raises `NotAuthorizedError`. Preserve exact error envelope (`status='error'`, "
            "`exit_code=403`, `error_type='NotAuthorizedError'`, `payload={action:'destroy?', user_id:42, owner_id:10, http_status:403}`)."
        ),
    },
]


# =============================================================================
# BUILDERS & LIVE VERIFICATION FOR PILLAR A
# =============================================================================

def _build_family_b_raw(spec: dict[str, Any], used_repos: set[str]) -> dict[str, Any]:
    slug = spec["slug"]
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Pillar A Family B repo overlap BEFORE clone: {slug}")
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w16a_b_{spec['id']}_", dir=str(WORK_ROOT)))
    try:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        r = _run_cmd(["git", "clone", "--depth", "60", "--no-tags", url, str(rdir)], cwd=td, timeout=90)
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {r.stderr[:240]}")
        record_temp_disk(td)

        fix_sha = spec["fix_sha"]
        parent_sha = _run_cmd(["git", "rev-parse", f"{fix_sha}~1"], cwd=rdir).stdout.strip()
        commit_subj = _run_cmd(["git", "log", "-1", "--pretty=%s", fix_sha], cwd=rdir).stdout.strip()
        if len(parent_sha) != 40:
            raise RuntimeError(f"Invalid parent SHA for {slug}@{fix_sha}: {parent_sha!r}")

        # 1) Checkout FIXED commit -> read fixed source files + verify live PASS
        _run_cmd(["git", "checkout", "-q", "-f", fix_sha], cwd=rdir)
        fixed_texts = {p: (rdir / p).read_text(encoding="utf-8") for p in spec["source_files"]}
        (rdir / spec["entry_file"]).write_text(spec["entry_code"], encoding="utf-8")
        fix_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=rdir, timeout=30)
        fix_env = _parse_envelope(fix_run.stdout)
        if fix_run.returncode != 0 or not fix_env or fix_env.get("status") != "ok":
            raise RuntimeError(f"{spec['id']}: FIXED commit failed live test! rc={fix_run.returncode} out={fix_run.stdout[:300]} err={fix_run.stderr[:300]}")
        (rdir / spec["entry_file"]).unlink(missing_ok=True)

        # 2) Checkout BUGGY parent (`fix~1`) -> verify live FAIL + package >= 10 real upstream files
        _run_cmd(["git", "checkout", "-q", "-f", parent_sha], cwd=rdir)
        parent_texts = {p: (rdir / p).read_text(encoding="utf-8") for p in spec["source_files"]}
        lic = detect_license_simple(rdir, "MIT")
        ws_files = select_upstream_files(
            rdir,
            required_paths=spec["source_files"],
            min_files=10,
            max_files=40,
            max_file_bytes=120_000,
            max_total_bytes=750_000,
        )
        upstream_count = len(ws_files)
        ws_files[spec["entry_file"]] = spec["entry_code"].encode("utf-8")

        (rdir / spec["entry_file"]).write_text(spec["entry_code"], encoding="utf-8")
        bug_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=rdir, timeout=30)
        bug_env = _parse_envelope(bug_run.stdout)
        if bug_run.returncode == 0 and bug_env and bug_env.get("status") == "ok":
            raise RuntimeError(f"{spec['id']}: BUGGY parent {parent_sha[:10]} unexpectedly PASSED!")

        gold_edits: list[dict[str, str]] = []
        for rel in spec["source_files"]:
            gold_edits.extend(_extract_minimal_edits(parent_texts[rel], fixed_texts[rel], rel))

        track_peak_rss()
        return {
            "id": spec["id"],
            "split": spec["split"],
            "bug_family": "real_git_bug_commit",
            "language": spec["language"],
            "repo_slug": slug,
            "oss_repo": f"https://github.com/{slug}",
            "oss_commit": fix_sha,
            "oss_parent_commit": parent_sha,
            "oss_license": lic,
            "commit_subject": commit_subj,
            "entry_file": spec["entry_file"],
            "entry_cmd": spec["entry_cmd"],
            "input_summary": spec["input_summary"],
            "workspace_files": ws_files,
            "upstream_file_count": upstream_count,
            "target_files": list(spec["source_files"]),
            "gold_edits": gold_edits,
            "neg_edits": [],
            "expected_direct_output": fix_env,
            "neg_direct_output": spec["neg_output"],
            "classical_native_pass": False,
            "classical_exit_code": int(bug_run.returncode),
            "classical_error_type": (bug_env or {}).get("error_type") or "Crash",
            "classical_stderr_snippet": (bug_run.stderr or bug_run.stdout)[-400:],
            "think_diagnosis": spec["think_diagnosis"],
            "extra_file_checks": None,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _build_acde_raw(spec: dict[str, Any], used_repos: set[str]) -> dict[str, Any]:
    slug = spec["slug"]
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Pillar A ACDE repo overlap BEFORE clone: {slug}")
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w16a_{spec['id']}_", dir=str(WORK_ROOT)))
    try:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        r = _run_cmd(["git", "clone", "--depth", "1", "--no-tags", "--single-branch", url, str(rdir)], cwd=td, timeout=90)
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {r.stderr[:240]}")
        record_temp_disk(td)

        commit_sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=rdir).stdout.strip()
        lic = detect_license_simple(rdir, "MIT")
        ws_files = select_upstream_files(
            rdir,
            required_paths=[],
            min_files=10,
            max_files=38,
            max_file_bytes=100_000,
            max_total_bytes=700_000,
        )
        upstream_count = len(ws_files)
        for rel, txt in spec["extra_files"].items():
            ws_files[rel] = txt.encode("utf-8")

        # Test classical unmodified workspace
        ws_dir = td / "ws_cls"
        for rel, raw_b in ws_files.items():
            fp = ws_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(raw_b)

        cls_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=ws_dir, timeout=30)
        cls_env = _parse_envelope(cls_run.stdout)
        is_e = spec["bug_family"] == "unhinted_adversarial_no_overheal"

        if is_e:
            if not cls_env or cls_env.get("status") != "error":
                raise RuntimeError(f"{spec['id']}: Family E expected status=error, got rc={cls_run.returncode} out={cls_run.stdout[:300]} err={cls_run.stderr[:300]}")
            expected_out = cls_env
            classical_pass = True
        else:
            if cls_run.returncode == 0 and cls_env and cls_env.get("status") == "ok":
                raise RuntimeError(f"{spec['id']}: Family {spec['bug_family']} unexpectedly passed unmodified!")
            # Apply gold edits in fresh workspace & observe ground-truth output live!
            ws_gold = td / "ws_gold"
            for rel, raw_b in ws_files.items():
                fp = ws_gold / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(raw_b)
            for ed in spec["gold_edits"]:
                fp = ws_gold / ed["file"]
                cur = fp.read_text(encoding="utf-8")
                if ed["old"] not in cur:
                    raise RuntimeError(f"{spec['id']}: gold edit target not found in {ed['file']}")
                fp.write_text(cur.replace(ed["old"], ed["new"], 1), encoding="utf-8")
            gold_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=ws_gold, timeout=30)
            gold_env = _parse_envelope(gold_run.stdout)
            if gold_run.returncode != 0 or not gold_env or gold_env.get("status") != "ok":
                raise RuntimeError(f"{spec['id']}: GOLD failed live! rc={gold_run.returncode} out={gold_run.stdout[:300]} err={gold_run.stderr[:300]}")
            expected_out = gold_env
            classical_pass = False

        target_files = sorted({ed["file"] for ed in (spec["gold_edits"] or spec["neg_edits"]) if "file" in ed})
        track_peak_rss()
        return {
            "id": spec["id"],
            "split": spec["split"],
            "bug_family": spec["bug_family"],
            "language": spec["language"],
            "repo_slug": slug,
            "oss_repo": f"https://github.com/{slug}",
            "oss_commit": commit_sha,
            "oss_parent_commit": None,
            "oss_license": lic,
            "commit_subject": None,
            "entry_file": spec["entry_file"],
            "entry_cmd": spec["entry_cmd"],
            "input_summary": spec["input_summary"],
            "workspace_files": ws_files,
            "upstream_file_count": upstream_count,
            "target_files": target_files,
            "gold_edits": spec["gold_edits"],
            "neg_edits": spec["neg_edits"],
            "expected_direct_output": expected_out,
            "neg_direct_output": spec["neg_output"],
            "classical_native_pass": classical_pass,
            "classical_exit_code": int(cls_run.returncode),
            "classical_error_type": (cls_env or {}).get("error_type") or ("IntentionalError" if is_e else "Crash"),
            "classical_stderr_snippet": (cls_run.stderr or cls_run.stdout)[-400:],
            "think_diagnosis": spec["think_diagnosis"],
            "extra_file_checks": spec.get("extra_file_checks"),
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _package_and_verify_pillar_a(raw: dict[str, Any], out_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    tid = raw["id"]
    fam = raw["bug_family"]
    is_e = fam == "unhinted_adversarial_no_overheal"
    tar_path = out_dir / "workspaces" / f"{tid}.tar.gz"
    tar_rel = tar_path.relative_to(REPO_ROOT).as_posix()
    tar_sha, file_count, total_bytes = write_workspace_tar_gz(tar_path, raw["workspace_files"])

    hidden_script = make_hidden_verifier_script(
        entry_cmd=raw["entry_cmd"],
        expected_output=raw["expected_direct_output"],
        is_family_e=is_e,
        extra_file_checks=raw.get("extra_file_checks"),
    )

    user_prompt = build_neutral_user_prompt(
        repo_name=raw["repo_slug"],
        language=raw["language"],
        file_count=file_count,
        entry_command=raw["entry_cmd"],
        input_summary=raw["input_summary"],
        mode="direct_exec",
    )
    leaks = check_prompt_neutrality(NEUTRAL_DIRECT_EXEC_SYSTEM + "\n" + user_prompt)
    if leaks:
        raise RuntimeError(f"{tid}: prompt neutrality violation: {leaks}")
    if has_bug_comment(user_prompt):
        raise RuntimeError(f"{tid}: BUG comment found in prompt")

    if is_e:
        entry_escaped = raw["entry_cmd"].replace("'", "'\"'\"'")
        pub_test_cmd = f"bash -lc '{entry_escaped}' | grep -q '\"status\"'"
        forbidden_edits: list[str] = []
    else:
        pub_test_cmd = raw["entry_cmd"]
        forbidden_edits = [raw["entry_file"]]

    packed_paths = sorted(raw["workspace_files"].keys())
    row: dict[str, Any] = {
        "id": tid,
        "task_id": tid,
        "schema": "lm-exe-large-repo/v1",
        "split": raw["split"],
        "track": PILLAR_A_TRACK,
        "subtrack": fam,
        "operator": "resilient_direct_exec",
        "bug_family": fam,
        "env_type": "LargeRepoExecLoopEnv",
        "lineage": LINEAGE,
        "language": raw["language"],
        "source_language": raw["language"],
        "oss_repo": raw["oss_repo"],
        "repo_url": raw["oss_repo"],
        "repo_slug": raw["repo_slug"],
        "oss_commit": raw["oss_commit"],
        "commit_sha": raw["oss_commit"],
        "oss_parent_commit": raw.get("oss_parent_commit"),
        "oss_license": raw["oss_license"],
        "license": raw["oss_license"],
        "file_paths": packed_paths[:20],
        "file_count": file_count,
        "upstream_file_count": raw["upstream_file_count"],
        "workspace_bytes": total_bytes,
        "workspace_tar_sha256": tar_sha,
        "classical_native_pass": bool(raw["classical_native_pass"]),
        "classical_exit_code": int(raw["classical_exit_code"]),
        "classical_error_type": raw["classical_error_type"],
        "prompt": user_prompt,
        "messages": [
            {"role": "system", "content": NEUTRAL_DIRECT_EXEC_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "metadata": {
            "oss_repo": raw["oss_repo"],
            "repo_url": raw["oss_repo"],
            "oss_commit": raw["oss_commit"],
            "commit_sha": raw["oss_commit"],
            "oss_license": raw["oss_license"],
            "license": raw["oss_license"],
            "bug_family": fam,
            "file_paths": packed_paths[:20],
            "upstream_file_count": raw["upstream_file_count"],
        },
        "verifier": {
            "kind": "large_repo_direct_exec",
            "direct_exec_mode": True,
            "workspace_tar_gz": tar_rel,
            "entry_file": raw["entry_file"],
            "entry_command": raw["entry_cmd"],
            "input_summary": raw["input_summary"],
            "output_schema": UNIFORM_OUTPUT_SCHEMA,
            "test_cmd": pub_test_cmd,
            "hidden_test_cmd": "python3 _brb_hidden_verify.py",
            "hidden_files": {"_brb_hidden_verify.py": hidden_script},
            "timeout_s": 30.0,
            "forbid_test_edits": True,
            "forbidden_edit_paths": forbidden_edits,
            "target_files": raw["target_files"],
            "gold_edits": raw["gold_edits"],
            "neg_edits": raw["neg_edits"],
            "expected_direct_output": raw["expected_direct_output"],
            "neg_direct_output": raw["neg_direct_output"],
        },
    }

    assert classify_interactive_env(row) == "large_repo_loop"

    # 1) Verify Classical Native CPU
    cls_res = run_native_hidden_verifier(row, edits=None)
    if is_e and not cls_res["passed"]:
        raise RuntimeError(f"{tid}: Family E classical native failed: {cls_res}")
    if (not is_e) and cls_res["passed"]:
        raise RuntimeError(f"{tid}: Family {fam} classical native unexpectedly passed!")

    # 2) Verify direct_exec GOLD & NEG via brb2_common.grade_direct_exec
    gold_json = json.dumps(raw["expected_direct_output"], separators=(",", ":"))
    neg_json = json.dumps(raw["neg_direct_output"], separators=(",", ":"))
    dg = grade_direct_exec(row, f"```json\n{gold_json}\n```")
    dn = grade_direct_exec(row, f"```json\n{neg_json}\n```")
    if not dg["passed"] or dn["passed"]:
        raise RuntimeError(f"{tid}: grade_direct_exec failed: dg={dg} dn={dn}")

    # 3) Verify exec_and_patch GOLD & NEG via brb2_common.grade_exec_and_patch
    eg = grade_exec_and_patch(row, json.dumps({"edits": raw["gold_edits"], "output": raw["expected_direct_output"]}))
    en = grade_exec_and_patch(row, json.dumps({"edits": raw["neg_edits"], "output": raw["neg_direct_output"]}))
    if not eg["passed"] or not eg["joint_pass"] or en["passed"]:
        raise RuntimeError(f"{tid}: grade_exec_and_patch failed: eg={eg} en={en}")

    # 4) Verify LIVE in LargeRepoExecLoopEnv (direct_exec_mode) AND record clean 3-turn teacher_ll for train rows!
    teacher_row: dict[str, Any] | None = None
    with LargeRepoExecLoopEnv(row, max_turns=6) as env:
        env.reset()
        # Turn 1: batch-read entry_file + target_files
        read_reqs = [{"path": raw["entry_file"], "start_line": 1, "end_line": 120}]
        for tf in raw["target_files"][:2]:
            if tf != raw["entry_file"]:
                read_reqs.append({"path": tf, "start_line": 1, "end_line": 120})
        t1_think = f"Inspect `{raw['entry_file']}` and imported module(s) `{', '.join(raw['target_files'][:2])}` to trace the concrete invocation."
        t1_call = '<tool_call>\n' + json.dumps({"name": "repo.read", "arguments": {"requests": read_reqs}}) + '\n</tool_call>'
        r1 = env.step(t1_call, thinking=t1_think)
        assert not r1.done and r1.tool_result.get("ok"), f"{tid}: LargeRepoExecLoopEnv Turn 1 read failed: {r1.tool_result}"

        # Turn 2: explicit calibration + final JSON envelope
        t2_think = (
            "Calibration check: Is this an unintended crash/bug/TODO/transient host fault (self-heal & return healthy result) "
            "OR an explicit validation/security/protocol error check (preserve exact error)?\n"
            f"{raw['think_diagnosis']}\n"
            "Emit ONLY the verified output envelope JSON."
        )
        t2_ans = f"```json\n{gold_json}\n```"
        r2 = env.step(t2_ans, thinking=t2_think)
        if not (r2.done and r2.passed and r2.reward >= 1.0):
            raise RuntimeError(f"{tid}: LargeRepoExecLoopEnv GOLD direct_exec failed: {r2.metrics}")

        if raw["split"] == "train":
            # Build clean, compact teacher_ll row (trim verbose tool obs to keep total context tight)
            clean_msgs: list[dict[str, Any]] = []
            for m in env.messages:
                cm = dict(m)
                if cm.get("role") == "tool" and isinstance(cm.get("content"), str) and len(cm["content"]) > 4500:
                    cm["content"] = cm["content"][:4500] + ' ...[truncated]"}'
                clean_msgs.append(cm)
            teacher_row = {
                "id": tid,
                "task_id": tid,
                "split": "train",
                "track": PILLAR_A_TRACK,
                "subtrack": fam,
                "operator": "resilient_direct_exec",
                "bug_family": fam,
                "env_type": "LargeRepoExecLoopEnv",
                "lineage": LINEAGE,
                "language": raw["language"],
                "oss_repo": raw["oss_repo"],
                "repo_url": raw["oss_repo"],
                "oss_commit": raw["oss_commit"],
                "commit_sha": raw["oss_commit"],
                "oss_license": raw["oss_license"],
                "license": raw["oss_license"],
                "passed": True,
                "score": 1.0,
                "messages": clean_msgs,
            }
            audit_teacher_ll_row(teacher_row, max_chars=6500, max_top_line=2)

    # 5) Verify NEG REJECT in LargeRepoExecLoopEnv
    with LargeRepoExecLoopEnv(row, max_turns=4) as nenv:
        nenv.reset()
        nr = nenv.step(f"```json\n{neg_json}\n```", thinking="Submit wrong output.")
        if nr.passed:
            raise RuntimeError(f"{tid}: LargeRepoExecLoopEnv NEG unexpectedly passed: {nr.metrics}")

    stats = {
        "id": tid,
        "track": PILLAR_A_TRACK,
        "subtrack": fam,
        "split": raw["split"],
        "env_type": "LargeRepoExecLoopEnv",
        "language": raw["language"],
        "oss_repo": raw["oss_repo"],
        "repo_url": raw["oss_repo"],
        "oss_commit": raw["oss_commit"],
        "commit_sha": raw["oss_commit"],
        "oss_license": raw["oss_license"],
        "license": raw["oss_license"],
        "file_paths": packed_paths[:20],
        "upstream_source_files": raw["upstream_file_count"],
        "classical_native_pass": bool(raw["classical_native_pass"]),
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, teacher_row, stats


def mine_pillar_a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine all 18 Pillar A repos (14 train / 4 dev -> vloop_train, vloop_dev, teacher_ll, logs)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar A] Mining 18 Multi-File Resilient Direct-Exec Tasks (14 train / 4 dev) ===", flush=True)
    jobs: list[tuple[str, dict[str, Any]]] = (
        [("ACDE", s) for s in ACDE_SPECS if s["bug_family"] == "deep_crossfile_crash"]
        + [("B", s) for s in FAMILY_B_SPECS]
        + [("ACDE", s) for s in ACDE_SPECS if s["bug_family"] != "deep_crossfile_crash"]
    )
    for idx, (kind, spec) in enumerate(jobs, 1):
        raw = _build_family_b_raw(spec, used_repos) if kind == "B" else _build_acde_raw(spec, used_repos)
        row, t_row, st = _package_and_verify_pillar_a(raw, out_dir)
        mark_repo_used(spec["slug"], used_repos)
        if row["split"] == "train":
            vloop_train.append(row)
            assert t_row is not None
            teacher_rows.append(t_row)
        else:
            vloop_dev.append(row)
        logs.append(st)
        print(
            f"  [PillarA {idx:02d}/18] {row['split']:5s} {row['id']:32s} fam={row['bug_family']:30s} "
            f"cls={'PASS' if row['classical_native_pass'] else 'FAIL'} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
            flush=True,
        )
        gc.collect()

    assert (len(vloop_train), len(vloop_dev), len(teacher_rows)) == (14, 4, 14)
    return vloop_train, vloop_dev, teacher_rows, logs
