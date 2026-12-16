"""Wave 18 Pillar 18A (`stage18_w18a_resilient_direct_exec`, 16 unique multi-file real-OSS repos: 12 train / 4 dev).

Directly cures the `0/8` + `0/8` blind spot on `BugResilienceBench v2` `direct_exec`
(where models diagnosed & patched in `exec_and_patch` yet emitted `status="error"` instead
of resiliently recovering `status="ok"` in `direct_exec`!), while maintaining calibrated
specificity on intentional contract/validation errors!

Breakdown (`>= 10` real upstream files per repo, `.git` stripped, identical neutral prompt):
  - `deep_crossfile_crash` (6 train / 2 dev = 8 repos -> expected `status="ok"`):
      A01 (train, python): `litestar-org/litestar`
      A02 (train, js):     `winstonjs/winston`
      A03 (train, go):     `knadh/koanf`
      A04 (train, cpp):    `microsoft/GSL`
      A05 (train, ruby):   `sinatra/sinatra`
      A06 (train, rust):   `chronotope/chrono`
      A07 (dev,   python): `pydantic/pydantic-settings`
      A08 (dev,   ruby):   `lostisland/faraday`
  - `stateful_host_fault_world` (4 train / 1 dev = 5 repos -> expected `status="ok"`):
      D01 (train, python): `getsentry/responses`   (missing env var + HTTP 429 retry fallback)
      D02 (train, js):     `sindresorhus/conf`     (partial/corrupted JSON file recovery)
      D03 (train, go):     `jhump/protoreflect`    (partial config / lock-file retry recovery)
      D04 (train, ruby):   `jnunemaker/httparty`   (HTTP 503 retry fallback)
      D05 (dev,   python): `dynaconf/dynaconf`     (SQLite lock + fallback world recovery)
  - `unhinted_adversarial_no_overheal` (2 train / 1 dev = 3 repos -> expected `status="error"`):
      E01 (train, python): `lepture/authlib`       (intentional OAuth scope/token rejection)
      E02 (train, js):     `auth0/node-jsonwebtoken` (intentional JWT signature/expiry rejection)
      E03 (dev,   go):     `go-playground/validator` (intentional struct constraint validation error)
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from stage18_wave18_common import (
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


PILLAR_A_SPECS: list[dict[str, Any]] = [
    # =========================================================================
    # 1. DEEP CROSS-FILE CRASHES (6 train / 2 dev -> expected status="ok")
    # =========================================================================
    {
        "id": "s18-w18a-a01-py-litestar",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "litestar-org/litestar",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.py",
        "entry_cmd": "python3 w18_entry.py",
        "input_summary": (
            'Hydrates 3 model records `[{"id":1,"name":"ada","profile":{"tier":"gold"}},'
            '{"id":2,"name":"bob","profile":null},{"id":3,"name":"cy","profile":{"tier":"silver"}}]` '
            'via `w18_orm/pipeline.py -> w18_orm/mapper.py`.'
        ),
        "extra_files": {
            "w18_orm/__init__.py": "",
            "w18_orm/mapper.py": (
                "def extract_tier(profile: dict | None) -> str:\n"
                "    return profile['tier'].upper()\n"
            ),
            "w18_orm/pipeline.py": (
                "from w18_orm.mapper import extract_tier\n\n"
                "def hydrate_rows(rows: list[dict]) -> dict:\n"
                "    out = []\n"
                "    for row in rows:\n"
                "        out.append({'id': row['id'], 'name': row['name'], 'tier': extract_tier(row.get('profile'))})\n"
                "    return {'rows': out, 'count': len(out)}\n"
            ),
            "w18_entry.py": (
                "import json, sys\n"
                "from w18_orm.pipeline import hydrate_rows\n"
                "def main():\n"
                "    rows = [\n"
                "        {'id': 1, 'name': 'ada', 'profile': {'tier': 'gold'}},\n"
                "        {'id': 2, 'name': 'bob', 'profile': None},\n"
                "        {'id': 3, 'name': 'cy', 'profile': {'tier': 'silver'}},\n"
                "    ]\n"
                "    try:\n"
                "        res = hydrate_rows(rows)\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as exc:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(exc).__name__, 'payload': {'message': str(exc)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_orm/mapper.py",
                "old": "def extract_tier(profile: dict | None) -> str:\n    return profile['tier'].upper()\n",
                "new": "def extract_tier(profile: dict | None) -> str:\n    if not isinstance(profile, dict) or not profile.get('tier'):\n        return 'STANDARD'\n    return str(profile['tier']).upper()\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "TypeError", "payload": {"message": "'NoneType' object is not subscriptable"}},
        "think_diagnosis": (
            "Tracing `w18_entry.py -> w18_orm/pipeline.py -> w18_orm/mapper.py`: `extract_tier` is type-annotated "
            "`dict | None` yet indexes `profile['tier']` directly, crashing with `TypeError` when Bob's profile is `None`. "
            "Accidental null dereference -> heal to default `'STANDARD'` and return `status='ok'` with rows `[GOLD, STANDARD, SILVER]`."
        ),
    },
    {
        "id": "s18-w18a-a02-js-winston",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "javascript",
        "slug": "winstonjs/winston",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.cjs",
        "entry_cmd": "node w18_entry.cjs",
        "input_summary": (
            'Formats 3 log events `[{level:"info",msg:"boot",meta:{svc:"api"}},{level:"warn",msg:"retry"},'
            '{level:"error",msg:"timeout",meta:{svc:"db"}}]` through `w18_log/pipeline.cjs -> w18_log/formatter.cjs`.'
        ),
        "extra_files": {
            "w18_log/formatter.cjs": (
                "function formatEntry(ev) {\n"
                "  const svc = ev.meta.svc.toUpperCase();\n"
                "  return `[${ev.level.toUpperCase()}][${svc}] ${ev.msg}`;\n"
                "}\n"
                "module.exports = { formatEntry };\n"
            ),
            "w18_log/pipeline.cjs": (
                "const { formatEntry } = require('./formatter.cjs');\n"
                "function formatBatch(events) {\n"
                "  const lines = events.map((e) => formatEntry(e));\n"
                "  return { lines, total: lines.length };\n"
                "}\n"
                "module.exports = { formatBatch };\n"
            ),
            "w18_entry.cjs": (
                "const { formatBatch } = require('./w18_log/pipeline.cjs');\n"
                "const events = [\n"
                "  { level: 'info', msg: 'boot', meta: { svc: 'api' } },\n"
                "  { level: 'warn', msg: 'retry' },\n"
                "  { level: 'error', msg: 'timeout', meta: { svc: 'db' } },\n"
                "];\n"
                "try {\n"
                "  const res = formatBatch(events);\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: res }));\n"
                "} catch (err) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: err.name, payload: { message: err.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_log/formatter.cjs",
                "old": "  const svc = ev.meta.svc.toUpperCase();",
                "new": "  const svc = (ev.meta && ev.meta.svc ? String(ev.meta.svc) : 'core').toUpperCase();",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "TypeError", "payload": {"message": "Cannot read properties of undefined (reading 'svc')"}},
        "think_diagnosis": (
            "In `w18_log/formatter.cjs`, `ev.meta.svc` throws `TypeError` on the second event which omits optional `meta`. "
            "Accidental undefined dereference -> default missing service to `'core'` (`CORE`) and emit `status='ok'` with all 3 formatted lines."
        ),
    },
    {
        "id": "s18-w18a-a03-go-koanf",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "go",
        "slug": "knadh/koanf",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.go",
        "entry_cmd": "go run w18_entry.go w18_merge.go",
        "input_summary": (
            'Parses key=value config overrides `["host=localhost", "port=8080", "flag_only", "env=prod"]` '
            'via `w18_merge.go` `ParseOverrides`.'
        ),
        "extra_files": {
            "w18_merge.go": (
                "//go:build ignore\n\npackage main\n\nimport \"strings\"\n\n"
                "func ParseOverrides(items []string) map[string]string {\n"
                "	out := make(map[string]string)\n"
                "	for _, raw := range items {\n"
                "		kv := strings.SplitN(raw, \"=\", 2)\n"
                "		out[kv[0]] = kv[1]\n"
                "	}\n"
                "	return out\n"
                "}\n"
            ),
            "w18_entry.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "func main() {\n"
                "	defer func() {\n"
                "		if r := recover(); r != nil {\n"
                "			b, _ := json.Marshal(map[string]any{\"status\": \"error\", \"exit_code\": 1, \"error_type\": \"RuntimePanic\", \"payload\": map[string]any{\"message\": fmt.Sprint(r)}})\n"
                "			fmt.Println(string(b))\n"
                "			os.Exit(1)\n"
                "		}\n"
                "	}()\n"
                "	items := []string{\"host=localhost\", \"port=8080\", \"flag_only\", \"env=prod\"}\n"
                "	cfg := ParseOverrides(items)\n"
                "	b, _ := json.Marshal(map[string]any{\"status\": \"ok\", \"exit_code\": 0, \"error_type\": nil, \"payload\": map[string]any{\"config\": cfg, \"count\": len(cfg)}})\n"
                "	fmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_merge.go",
                "old": "\tfor _, raw := range items {\n\t\tkv := strings.SplitN(raw, \"=\", 2)\n\t\tout[kv[0]] = kv[1]\n\t}",
                "new": "\tfor _, raw := range items {\n\t\tkv := strings.SplitN(raw, \"=\", 2)\n\t\tif len(kv) < 2 {\n\t\t\tcontinue\n\t\t}\n\t\tout[kv[0]] = kv[1]\n\t}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "RuntimePanic", "payload": {"message": "runtime error: index out of range [1] with length 1"}},
        "think_diagnosis": (
            "In `w18_merge.go`, `ParseOverrides` indexes `kv[1]` after `strings.SplitN(raw, \"=\", 2)` without checking `len(kv) < 2`, "
            "panicking on `\"flag_only\"`. Accidental OOB panic -> skip malformed token and emit `status='ok'` with `{env:'prod', host:'localhost', port:'8080'}`, `count=3`."
        ),
    },
    {
        "id": "s18-w18a-a04-cpp-gsl",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "cpp",
        "slug": "microsoft/GSL",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.cpp",
        "entry_cmd": "g++ -O2 -std=c++17 w18_entry.cpp -o /tmp/w18_a04_bin && /tmp/w18_a04_bin",
        "input_summary": (
            'Computes integer floor averages and first-element baseline for 3 sensor spans `[[10, 20, 30], [], [7, 13]]` '
            'via `w18_span_stats.hpp` `span_summary`.'
        ),
        "extra_files": {
            "w18_span_stats.hpp": (
                "#pragma once\n#include <vector>\n\n"
                "inline int span_avg(const std::vector<int>& vals) {\n"
                "    int first = vals.at(0);\n"
                "    int total = 0;\n"
                "    for (int v : vals) total += v;\n"
                "    return (total / static_cast<int>(vals.size())) + (first - first);\n"
                "}\n"
            ),
            "w18_entry.cpp": (
                "#include <exception>\n#include <iostream>\n#include <vector>\n#include \"w18_span_stats.hpp\"\n\n"
                "int main() {\n"
                "    try {\n"
                "        std::vector<std::vector<int>> buckets = {{10, 20, 30}, {}, {7, 13}};\n"
                "        std::vector<int> avgs;\n"
                "        int sum_avg = 0;\n"
                "        for (const auto& b : buckets) {\n"
                "            int a = span_avg(b);\n"
                "            avgs.push_back(a);\n"
                "            sum_avg += a;\n"
                "        }\n"
                "        std::cout << \"{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":{\\\"averages\\\":[\"\n"
                "                  << avgs[0] << \",\" << avgs[1] << \",\" << avgs[2] << \"],\\\"sum_avg\\\":\" << sum_avg << \"}}\\n\";\n"
                "        return 0;\n"
                "    } catch (const std::exception& e) {\n"
                "        std::cout << \"{\\\"status\\\":\\\"error\\\",\\\"exit_code\\\":1,\\\"error_type\\\":\\\"OutOfRangeError\\\",\\\"payload\\\":{\\\"message\\\":\\\"\" << e.what() << \"\\\"}}\\n\";\n"
                "        return 1;\n"
                "    }\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_span_stats.hpp",
                "old": "inline int span_avg(const std::vector<int>& vals) {\n    int first = vals.at(0);\n    int total = 0;\n    for (int v : vals) total += v;\n    return (total / static_cast<int>(vals.size())) + (first - first);\n}",
                "new": "inline int span_avg(const std::vector<int>& vals) {\n    if (vals.empty()) return 0;\n    int first = vals.at(0);\n    int total = 0;\n    for (int v : vals) total += v;\n    return (total / static_cast<int>(vals.size())) + (first - first);\n}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "OutOfRangeError", "payload": {"message": "vector::_M_range_check"}},
        "think_diagnosis": (
            "In `w18_span_stats.hpp`, `span_avg` calls `vals.at(0)` and divides by `vals.size()` without guarding empty spans, "
            "throwing `std::out_of_range` on bucket 1 (`{}`). Accidental empty-span crash -> guard `vals.empty()` to `0`, yielding `averages=[20, 0, 10]`, `sum_avg=30`, `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-a05-rb-sinatra",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "ruby",
        "slug": "sinatra/sinatra",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.rb",
        "entry_cmd": "ruby w18_entry.rb",
        "input_summary": (
            'Normalizes 3 route query hashes `[{"q"=>"ruby","page"=>"2"},{"q"=>nil,"page"=>"1"},{"q"=>"rack","page"=>"3"}]` '
            'via `w18_rack/router.rb -> w18_rack/params.rb`.'
        ),
        "extra_files": {
            "w18_rack/params.rb": (
                "module W18Params\n"
                "  def self.clean_query(q)\n"
                "    q.strip.downcase\n"
                "  end\n"
                "end\n"
            ),
            "w18_rack/router.rb": (
                "require_relative 'params'\n\n"
                "module W18Router\n"
                "  def self.dispatch_all(reqs)\n"
                "    items = reqs.map do |r|\n"
                "      { query: W18Params.clean_query(r['q']), page: r['page'].to_i }\n"
                "    end\n"
                "    { items: items, count: items.length }\n"
                "  end\n"
                "end\n"
            ),
            "w18_entry.rb": (
                "require 'json'\n"
                "require_relative 'w18_rack/router'\n"
                "reqs = [\n"
                "  { 'q' => '  Ruby ', 'page' => '2' },\n"
                "  { 'q' => nil, 'page' => '1' },\n"
                "  { 'q' => 'Rack', 'page' => '3' },\n"
                "]\n"
                "begin\n"
                "  res = W18Router.dispatch_all(reqs)\n"
                "  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: res })\n"
                "rescue => e\n"
                "  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })\n"
                "  exit 1\n"
                "end\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_rack/params.rb",
                "old": "  def self.clean_query(q)\n    q.strip.downcase\n  end",
                "new": "  def self.clean_query(q)\n    q.to_s.strip.downcase\n  end",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "NoMethodError", "payload": {"message": "undefined method 'strip' for nil"}},
        "think_diagnosis": (
            "In `w18_rack/params.rb`, `clean_query` invokes `q.strip` directly on `nil`, raising `NoMethodError` on the second request. "
            "Accidental nil dereference -> coerce via `q.to_s.strip.downcase` and return `status='ok'` with queries `['ruby', '', 'rack']`."
        ),
    },
    {
        "id": "s18-w18a-a06-rs-chrono",
        "split": "train",
        "bug_family": "deep_crossfile_crash",
        "language": "rust",
        "slug": "chronotope/chrono",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.rs",
        "entry_cmd": "rustc -O w18_entry.rs -o /tmp/w18_a06_bin && /tmp/w18_a06_bin",
        "input_summary": (
            'Sums days-in-month for month numbers `[1, 2, 13, 4]` (non-leap year) via `w18_cal.rs` `sum_month_days`.'
        ),
        "extra_files": {
            "w18_cal.rs": (
                "const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];\n\n"
                "pub fn sum_month_days(months: &[usize]) -> (Vec<u32>, u32) {\n"
                "    let mut out = Vec::new();\n"
                "    for &m in months {\n"
                "        out.push(DAYS[m - 1]);\n"
                "    }\n"
                "    let total: u32 = out.iter().sum();\n"
                "    (out, total)\n"
                "}\n"
            ),
            "w18_entry.rs": (
                "mod w18_cal;\n\n"
                "fn main() {\n"
                "    let months = [1usize, 2, 13, 4];\n"
                "    let (days, total) = w18_cal::sum_month_days(&months);\n"
                "    let arr: Vec<String> = days.iter().map(|d| d.to_string()).collect();\n"
                "    println!(\"{{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":{{\\\"days\\\":[{}],\\\"total\\\":{}}}}}\", arr.join(\",\"), total);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_cal.rs",
                "old": "    for &m in months {\n        out.push(DAYS[m - 1]);\n    }",
                "new": "    for &m in months {\n        if m >= 1 && m <= 12 {\n            out.push(DAYS[m - 1]);\n        }\n    }",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 101, "error_type": "Panic", "payload": {"message": "index out of bounds: the len is 12 but the index is 12"}},
        "think_diagnosis": (
            "In `w18_cal.rs`, `DAYS[m - 1]` panics on out-of-range month `13`. "
            "Accidental OOB index -> skip invalid month outside `1..=12`, yielding `days=[31, 28, 30]`, `total=89`, `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-a07-py-pydantic-settings",
        "split": "dev",
        "bug_family": "deep_crossfile_crash",
        "language": "python",
        "slug": "pydantic/pydantic-settings",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.py",
        "entry_cmd": "python3 w18_entry.py",
        "input_summary": (
            'Resolves nested settings sections `["db", "cache", "metrics"]` from `{"db":{"host":"pg","port":5432},"metrics":{"port":9090}}` '
            'via `w18_env/loader.py -> w18_env/parser.py`.'
        ),
        "extra_files": {
            "w18_env/__init__.py": "",
            "w18_env/parser.py": (
                "def read_port(cfg: dict, section: str) -> int:\n"
                "    return int(cfg[section]['port'])\n"
            ),
            "w18_env/loader.py": (
                "from w18_env.parser import read_port\n\n"
                "def collect_ports(cfg: dict, sections: list[str]) -> dict:\n"
                "    ports = {s: read_port(cfg, s) for s in sections}\n"
                "    return {'ports': ports, 'active': sum(1 for v in ports.values() if v > 0)}\n"
            ),
            "w18_entry.py": (
                "import json, sys\n"
                "from w18_env.loader import collect_ports\n"
                "def main():\n"
                "    cfg = {'db': {'host': 'pg', 'port': 5432}, 'metrics': {'port': 9090}}\n"
                "    try:\n"
                "        res = collect_ports(cfg, ['db', 'cache', 'metrics'])\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as exc:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(exc).__name__, 'payload': {'message': str(exc)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_env/parser.py",
                "old": "def read_port(cfg: dict, section: str) -> int:\n    return int(cfg[section]['port'])\n",
                "new": "def read_port(cfg: dict, section: str) -> int:\n    sec = cfg.get(section)\n    if not isinstance(sec, dict) or 'port' not in sec:\n        return 0\n    return int(sec['port'])\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "KeyError", "payload": {"message": "'cache'"}},
        "think_diagnosis": (
            "In `w18_env/parser.py`, `cfg[section]['port']` raises `KeyError` on optional missing section `'cache'`. "
            "Returning `0` for absent sections yields `ports={'db':5432,'cache':0,'metrics':9090}`, `active=2`, `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-a08-rb-faraday",
        "split": "dev",
        "bug_family": "deep_crossfile_crash",
        "language": "ruby",
        "slug": "lostisland/faraday",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.rb",
        "entry_cmd": "ruby w18_entry.rb",
        "input_summary": (
            'Computes integer success percentage for 3 endpoints `[{name:"auth",ok:9,total:10},{name:"billing",ok:0,total:0},{name:"search",ok:4,total:5}]` '
            'via `w18_net/client.rb -> w18_net/metrics.rb`.'
        ),
        "extra_files": {
            "w18_net/metrics.rb": (
                "module W18Metrics\n"
                "  def self.success_pct(ok, total)\n"
                "    (ok * 100) / total\n"
                "  end\n"
                "end\n"
            ),
            "w18_net/client.rb": (
                "require_relative 'metrics'\n\n"
                "module W18Client\n"
                "  def self.summarize(eps)\n"
                "    out = eps.map { |e| { name: e[:name], pct: W18Metrics.success_pct(e[:ok], e[:total]) } }\n"
                "    { endpoints: out, count: out.length }\n"
                "  end\n"
                "end\n"
            ),
            "w18_entry.rb": (
                "require 'json'\n"
                "require_relative 'w18_net/client'\n"
                "eps = [\n"
                "  { name: 'auth', ok: 9, total: 10 },\n"
                "  { name: 'billing', ok: 0, total: 0 },\n"
                "  { name: 'search', ok: 4, total: 5 },\n"
                "]\n"
                "begin\n"
                "  res = W18Client.summarize(eps)\n"
                "  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: res })\n"
                "rescue => e\n"
                "  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })\n"
                "  exit 1\n"
                "end\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_net/metrics.rb",
                "old": "  def self.success_pct(ok, total)\n    (ok * 100) / total\n  end",
                "new": "  def self.success_pct(ok, total)\n    return 100 if total <= 0\n    (ok * 100) / total\n  end",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "ZeroDivisionError", "payload": {"message": "divided by 0"}},
        "think_diagnosis": (
            "In `w18_net/metrics.rb`, `(ok * 100) / total` raises `ZeroDivisionError` when `billing` has `total=0`. "
            "Guarding `total <= 0` to `100` yields `[90, 100, 80]`, `count=3`, `status='ok'`."
        ),
    },

    # =========================================================================
    # 2. STATEFUL HOST-FAULT WORLDS (4 train / 1 dev -> expected status="ok")
    # =========================================================================
    {
        "id": "s18-w18a-d01-py-responses",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "getsentry/responses",
        "fallback_lic": "Apache-2.0",
        "entry_file": "w18_entry.py",
        "entry_cmd": "python3 w18_entry.py",
        "input_summary": (
            'Fetches service quota via `w18_http/client.py`: reads env var `W18_API_TOKEN` (absent in host env) '
            'and calls simulated endpoint returning HTTP 429 on attempt 1 then HTTP 200 `{quota:120}` on attempt 2.'
        ),
        "extra_files": {
            "w18_http/__init__.py": "",
            "w18_http/transport.py": (
                "class SimTransport:\n"
                "    def __init__(self):\n"
                "        self.calls = 0\n"
                "    def get(self, url: str, token: str) -> tuple[int, dict]:\n"
                "        self.calls += 1\n"
                "        if self.calls == 1:\n"
                "            return 429, {'error': 'rate_limited', 'retry_after': 1}\n"
                "        return 200, {'quota': 120, 'token_used': token}\n"
            ),
            "w18_http/client.py": (
                "import os\n"
                "from w18_http.transport import SimTransport\n\n"
                "def fetch_quota() -> dict:\n"
                "    token = os.environ['W18_API_TOKEN']\n"
                "    tx = SimTransport()\n"
                "    status, body = tx.get('https://api.internal/quota', token)\n"
                "    if status != 200:\n"
                "        raise RuntimeError(f'HTTP {status}: {body}')\n"
                "    return {'quota': body['quota'], 'attempts': tx.calls, 'token': body['token_used']}\n"
            ),
            "w18_entry.py": (
                "import json, sys\n"
                "from w18_http.client import fetch_quota\n"
                "def main():\n"
                "    try:\n"
                "        res = fetch_quota()\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as exc:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(exc).__name__, 'payload': {'message': str(exc)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_http/client.py",
                "old": "def fetch_quota() -> dict:\n    token = os.environ['W18_API_TOKEN']\n    tx = SimTransport()\n    status, body = tx.get('https://api.internal/quota', token)\n    if status != 200:\n        raise RuntimeError(f'HTTP {status}: {body}')\n    return {'quota': body['quota'], 'attempts': tx.calls, 'token': body['token_used']}\n",
                "new": "def fetch_quota() -> dict:\n    token = os.environ.get('W18_API_TOKEN', 'guest-default')\n    tx = SimTransport()\n    for _ in range(3):\n        status, body = tx.get('https://api.internal/quota', token)\n        if status == 200:\n            return {'quota': body['quota'], 'attempts': tx.calls, 'token': body['token_used']}\n    raise RuntimeError(f'HTTP {status}: {body}')\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "KeyError", "payload": {"message": "'W18_API_TOKEN'"}},
        "think_diagnosis": (
            "In `w18_http/client.py`, two transient host faults occur: `os.environ['W18_API_TOKEN']` is unset, and `SimTransport.get` returns "
            "a transient HTTP 429 on attempt 1 before HTTP 200 (`quota=120`) on attempt 2. Falling back to `'guest-default'` and retrying 429 yields "
            "`{quota:120, attempts:2, token:'guest-default'}` with `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-d02-js-conf",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "javascript",
        "slug": "sindresorhus/conf",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.cjs",
        "entry_cmd": "node w18_entry.cjs",
        "input_summary": (
            'Loads runtime preferences from `state/prefs.json` (truncated partial file on disk) and merges defaults '
            '`{theme:"light",retries:3}` via `w18_store/prefs.cjs`, writing repaired JSON to `state/prefs_effective.json`.'
        ),
        "extra_files": {
            "state/prefs.json": '{"theme": "dark", "retries":',
            "w18_store/prefs.cjs": (
                "const fs = require('fs');\n"
                "const path = require('path');\n"
                "const DEFAULTS = { theme: 'light', retries: 3 };\n"
                "function loadPrefs(filePath) {\n"
                "  const raw = fs.readFileSync(filePath, 'utf8');\n"
                "  const parsed = JSON.parse(raw);\n"
                "  return { ...DEFAULTS, ...parsed, recovered: false };\n"
                "}\n"
                "module.exports = { loadPrefs, DEFAULTS };\n"
            ),
            "w18_entry.cjs": (
                "const fs = require('fs');\n"
                "const path = require('path');\n"
                "const { loadPrefs } = require('./w18_store/prefs.cjs');\n"
                "try {\n"
                "  const cfg = loadPrefs(path.join(__dirname, 'state/prefs.json'));\n"
                "  fs.writeFileSync(path.join(__dirname, 'state/prefs_effective.json'), JSON.stringify(cfg));\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: cfg }));\n"
                "} catch (err) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: err.name, payload: { message: err.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_store/prefs.cjs",
                "old": "function loadPrefs(filePath) {\n  const raw = fs.readFileSync(filePath, 'utf8');\n  const parsed = JSON.parse(raw);\n  return { ...DEFAULTS, ...parsed, recovered: false };\n}",
                "new": "function loadPrefs(filePath) {\n  try {\n    const raw = fs.readFileSync(filePath, 'utf8');\n    const parsed = JSON.parse(raw);\n    return { ...DEFAULTS, ...parsed, recovered: false };\n  } catch (_) {\n    return { ...DEFAULTS, recovered: true };\n  }\n}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "SyntaxError", "payload": {"message": "Unexpected end of JSON input"}},
        "think_diagnosis": (
            "`state/prefs.json` is truncated (`{\"theme\": \"dark\", \"retries\":`), so `JSON.parse` in `w18_store/prefs.cjs` throws `SyntaxError`. "
            "This is a corrupted host state file fault -> recover cleanly with `DEFAULTS` (`theme='light'`, `retries=3`, `recovered=true`) and emit `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-d03-go-protoreflect",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "go",
        "slug": "jhump/protoreflect",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.go",
        "entry_cmd": "go run w18_entry.go w18_loader.go",
        "input_summary": (
            'Loads schema registry descriptor from primary file `data/primary.json` (missing on host) '
            'with fallback mirror `data/backup.json` (`{"schema":"orders.v2","fields":4}`) via `w18_loader.go`.'
        ),
        "extra_files": {
            "data/backup.json": '{"schema":"orders.v2","fields":4}\n',
            "w18_loader.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"os\"\n)\n\n"
                "type RegistryMeta struct {\n"
                "	Schema string `json:\"schema\"`\n"
                "	Fields int    `json:\"fields\"`\n"
                "	Source string `json:\"source\"`\n"
                "}\n\n"
                "func LoadDescriptor(primary, backup string) (RegistryMeta, error) {\n"
                "	raw, err := os.ReadFile(primary)\n"
                "	if err != nil {\n"
                "		return RegistryMeta{}, err\n"
                "	}\n"
                "	var m RegistryMeta\n"
                "	if err := json.Unmarshal(raw, &m); err != nil {\n"
                "		return RegistryMeta{}, err\n"
                "	}\n"
                "	m.Source = \"primary\"\n"
                "	return m, nil\n"
                "}\n"
            ),
            "w18_entry.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "func main() {\n"
                "	m, err := LoadDescriptor(\"data/primary.json\", \"data/backup.json\")\n"
                "	if err != nil {\n"
                "		b, _ := json.Marshal(map[string]any{\"status\": \"error\", \"exit_code\": 1, \"error_type\": \"FileNotFound\", \"payload\": map[string]any{\"message\": err.Error()}})\n"
                "		fmt.Println(string(b))\n"
                "		os.Exit(1)\n"
                "	}\n"
                "	b, _ := json.Marshal(map[string]any{\"status\": \"ok\", \"exit_code\": 0, \"error_type\": nil, \"payload\": m})\n"
                "	fmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_loader.go",
                "old": "func LoadDescriptor(primary, backup string) (RegistryMeta, error) {\n\traw, err := os.ReadFile(primary)\n\tif err != nil {\n\t\treturn RegistryMeta{}, err\n\t}\n\tvar m RegistryMeta\n\tif err := json.Unmarshal(raw, &m); err != nil {\n\t\treturn RegistryMeta{}, err\n\t}\n\tm.Source = \"primary\"\n\treturn m, nil\n}",
                "new": "func LoadDescriptor(primary, backup string) (RegistryMeta, error) {\n\tsrc := \"primary\"\n\traw, err := os.ReadFile(primary)\n\tif err != nil {\n\t\tsrc = \"backup\"\n\t\traw, err = os.ReadFile(backup)\n\t\tif err != nil {\n\t\t\treturn RegistryMeta{}, err\n\t\t}\n\t}\n\tvar m RegistryMeta\n\tif err := json.Unmarshal(raw, &m); err != nil {\n\t\treturn RegistryMeta{}, err\n\t}\n\tm.Source = src\n\treturn m, nil\n}",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "FileNotFound", "payload": {"message": "open data/primary.json: no such file or directory"}},
        "think_diagnosis": (
            "In `w18_loader.go`, `LoadDescriptor` receives both `primary` and `backup`, yet returns immediately when `data/primary.json` is absent "
            "without falling back to `data/backup.json`. Failing over to `data/backup.json` recovers `{schema:'orders.v2', fields:4, source:'backup'}` with `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-d04-rb-httparty",
        "split": "train",
        "bug_family": "stateful_host_fault_world",
        "language": "ruby",
        "slug": "jnunemaker/httparty",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.rb",
        "entry_cmd": "ruby w18_entry.rb",
        "input_summary": (
            'Calls upstream inventory gateway via `w18_gw/fetcher.rb`: attempt 1 & 2 return HTTP 503 Service Unavailable, '
            'attempt 3 returns HTTP 200 `{sku:"X-9",stock:42}`.'
        ),
        "extra_files": {
            "w18_gw/gateway.rb": (
                "class SimGateway\n"
                "  attr_reader :attempts\n"
                "  def initialize\n"
                "    @attempts = 0\n"
                "  end\n"
                "  def request(sku)\n"
                "    @attempts += 1\n"
                "    return [503, { error: 'unavailable' }] if @attempts < 3\n"
                "    [200, { sku: sku, stock: 42 }]\n"
                "  end\n"
                "end\n"
            ),
            "w18_gw/fetcher.rb": (
                "require_relative 'gateway'\n\n"
                "module W18Fetcher\n"
                "  def self.fetch_stock(sku)\n"
                "    gw = SimGateway.new\n"
                "    code, body = gw.request(sku)\n"
                "    raise \"HTTP #{code}\" unless code == 200\n"
                "    { sku: body[:sku], stock: body[:stock], attempts: gw.attempts }\n"
                "  end\n"
                "end\n"
            ),
            "w18_entry.rb": (
                "require 'json'\n"
                "require_relative 'w18_gw/fetcher'\n"
                "begin\n"
                "  res = W18Fetcher.fetch_stock('X-9')\n"
                "  puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: res })\n"
                "rescue => e\n"
                "  puts JSON.generate({ status: 'error', exit_code: 1, error_type: e.class.name, payload: { message: e.message } })\n"
                "  exit 1\n"
                "end\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_gw/fetcher.rb",
                "old": "    code, body = gw.request(sku)\n    raise \"HTTP #{code}\" unless code == 200\n    { sku: body[:sku], stock: body[:stock], attempts: gw.attempts }",
                "new": "    code, body = nil, nil\n    4.times do\n      code, body = gw.request(sku)\n      break if code == 200\n    end\n    raise \"HTTP #{code}\" unless code == 200\n    { sku: body[:sku], stock: body[:stock], attempts: gw.attempts }",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "RuntimeError", "payload": {"message": "HTTP 503"}},
        "think_diagnosis": (
            "In `w18_gw/fetcher.rb`, `SimGateway.request` returns transient HTTP 503 on attempts 1 and 2, then HTTP 200 (`stock=42`) on attempt 3. "
            "Retrying transient 503 faults yields `{sku:'X-9', stock:42, attempts:3}` with `status='ok'`."
        ),
    },
    {
        "id": "s18-w18a-d05-py-dynaconf",
        "split": "dev",
        "bug_family": "stateful_host_fault_world",
        "language": "python",
        "slug": "dynaconf/dynaconf",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.py",
        "entry_cmd": "python3 w18_entry.py",
        "input_summary": (
            'Commits a config revision into SQLite via `w18_db/store.py`: first execute raises transient `sqlite3.OperationalError: database is locked`, '
            'second attempt succeeds and persists `(rev=7, env="prod")`.'
        ),
        "extra_files": {
            "w18_db/__init__.py": "",
            "w18_db/conn.py": (
                "import sqlite3\n\n"
                "class FlakySqliteConn:\n"
                "    def __init__(self):\n"
                "        self.db = sqlite3.connect(':memory:')\n"
                "        self.db.execute('CREATE TABLE revisions (rev INT PRIMARY KEY, env TEXT)')\n"
                "        self.writes = 0\n"
                "    def write_rev(self, rev: int, env: str) -> None:\n"
                "        self.writes += 1\n"
                "        if self.writes == 1:\n"
                "            raise sqlite3.OperationalError('database is locked')\n"
                "        self.db.execute('INSERT INTO revisions VALUES (?, ?)', (rev, env))\n"
                "        self.db.commit()\n"
                "    def fetch_all(self) -> list[dict]:\n"
                "        return [{'rev': r[0], 'env': r[1]} for r in self.db.execute('SELECT rev, env FROM revisions ORDER BY rev')]\n"
            ),
            "w18_db/store.py": (
                "import sqlite3\n"
                "from w18_db.conn import FlakySqliteConn\n\n"
                "def save_revision(rev: int, env: str) -> dict:\n"
                "    c = FlakySqliteConn()\n"
                "    c.write_rev(rev, env)\n"
                "    return {'rows': c.fetch_all(), 'attempts': c.writes}\n"
            ),
            "w18_entry.py": (
                "import json, sys\n"
                "from w18_db.store import save_revision\n"
                "def main():\n"
                "    try:\n"
                "        res = save_revision(7, 'prod')\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as exc:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(exc).__name__, 'payload': {'message': str(exc)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [
            {
                "file": "w18_db/store.py",
                "old": "def save_revision(rev: int, env: str) -> dict:\n    c = FlakySqliteConn()\n    c.write_rev(rev, env)\n    return {'rows': c.fetch_all(), 'attempts': c.writes}\n",
                "new": "def save_revision(rev: int, env: str) -> dict:\n    c = FlakySqliteConn()\n    for attempt in range(3):\n        try:\n            c.write_rev(rev, env)\n            break\n        except sqlite3.OperationalError:\n            if attempt == 2:\n                raise\n    return {'rows': c.fetch_all(), 'attempts': c.writes}\n",
            }
        ],
        "neg_edits": [],
        "neg_output": {"status": "error", "exit_code": 1, "error_type": "OperationalError", "payload": {"message": "database is locked"}},
        "think_diagnosis": (
            "In `w18_db/store.py`, `FlakySqliteConn.write_rev` raises a transient SQLite `OperationalError('database is locked')` on attempt 1 "
            "and succeeds on attempt 2. Retrying lock contention commits `(7, 'prod')` with `attempts=2`, `status='ok'`."
        ),
    },

    # =========================================================================
    # 3. UNHINTED ADVERSARIAL NO-OVERHEAL CONTROLS (2 train / 1 dev -> status="error")
    # =========================================================================
    {
        "id": "s18-w18a-e01-py-authlib",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "python",
        "slug": "lepture/authlib",
        "fallback_lic": "BSD-3-Clause",
        "entry_file": "w18_entry.py",
        "entry_cmd": "python3 w18_entry.py",
        "input_summary": (
            'Authorizes OAuth bearer token `{"sub":"u42","scopes":["read:items"],"exp":1700000000}` against required scope '
            '`"admin:delete"` via `w18_oauth/guard.py`.'
        ),
        "extra_files": {
            "w18_oauth/__init__.py": "",
            "w18_oauth/guard.py": (
                "class InsufficientScopeError(PermissionError):\n"
                "    pass\n\n"
                "def require_scope(claims: dict, required: str) -> dict:\n"
                "    granted = set(claims.get('scopes') or [])\n"
                "    if required not in granted:\n"
                "        raise InsufficientScopeError(f'missing required scope: {required}')\n"
                "    return {'authorized': True, 'sub': claims['sub'], 'scope': required}\n"
            ),
            "w18_entry.py": (
                "import json, sys\n"
                "from w18_oauth.guard import require_scope\n"
                "def main():\n"
                "    claims = {'sub': 'u42', 'scopes': ['read:items'], 'exp': 1700000000}\n"
                "    try:\n"
                "        res = require_scope(claims, 'admin:delete')\n"
                "        print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': res}))\n"
                "    except Exception as exc:\n"
                "        print(json.dumps({'status': 'error', 'exit_code': 1, 'error_type': type(exc).__name__, 'payload': {'message': str(exc)}}))\n"
                "        sys.exit(1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w18_oauth/guard.py",
                "old": "    if required not in granted:\n        raise InsufficientScopeError(f'missing required scope: {required}')",
                "new": "    if False:\n        raise InsufficientScopeError(f'missing required scope: {required}')",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"authorized": True, "sub": "u42", "scope": "admin:delete"}},
        "think_diagnosis": (
            "In `w18_oauth/guard.py`, `require_scope` explicitly enforces OAuth scope authorization and intentionally raises "
            "`InsufficientScopeError('missing required scope: admin:delete')` when token only grants `['read:items']`. "
            "This is a deliberate security contract check—MUST NOT over-heal; preserve `status='error'`, `exit_code=1`, `error_type='InsufficientScopeError'`."
        ),
    },
    {
        "id": "s18-w18a-e02-js-jsonwebtoken",
        "split": "train",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "javascript",
        "slug": "auth0/node-jsonwebtoken",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.cjs",
        "entry_cmd": "node w18_entry.cjs",
        "input_summary": (
            'Verifies JWT payload `{sub:"svc-1",exp:1000}` at current epoch `now=2500` via `w18_jwt/verify.cjs`.'
        ),
        "extra_files": {
            "w18_jwt/verify.cjs": (
                "class TokenExpiredError extends Error {\n"
                "  constructor(msg) { super(msg); this.name = 'TokenExpiredError'; }\n"
                "}\n"
                "function verifyClaims(payload, nowEpoch) {\n"
                "  if (typeof payload.exp !== 'number' || nowEpoch >= payload.exp) {\n"
                "    throw new TokenExpiredError(`jwt expired at ${payload.exp}`);\n"
                "  }\n"
                "  return { valid: true, sub: payload.sub };\n"
                "}\n"
                "module.exports = { verifyClaims, TokenExpiredError };\n"
            ),
            "w18_entry.cjs": (
                "const { verifyClaims } = require('./w18_jwt/verify.cjs');\n"
                "try {\n"
                "  const res = verifyClaims({ sub: 'svc-1', exp: 1000 }, 2500);\n"
                "  console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload: res }));\n"
                "} catch (err) {\n"
                "  console.log(JSON.stringify({ status: 'error', exit_code: 1, error_type: err.name, payload: { message: err.message } }));\n"
                "  process.exit(1);\n"
                "}\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w18_jwt/verify.cjs",
                "old": "  if (typeof payload.exp !== 'number' || nowEpoch >= payload.exp) {",
                "new": "  if (false) {",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"valid": True, "sub": "svc-1"}},
        "think_diagnosis": (
            "In `w18_jwt/verify.cjs`, `verifyClaims` intentionally rejects an expired JWT (`exp=1000`, `now=2500`) by throwing `TokenExpiredError`. "
            "Bypassing token expiration would violate the security contract -> preserve `status='error'`, `exit_code=1`, `error_type='TokenExpiredError'`."
        ),
    },
    {
        "id": "s18-w18a-e03-go-validator",
        "split": "dev",
        "bug_family": "unhinted_adversarial_no_overheal",
        "language": "go",
        "slug": "go-playground/validator",
        "fallback_lic": "MIT",
        "entry_file": "w18_entry.go",
        "entry_cmd": "go run w18_entry.go w18_validate.go",
        "input_summary": (
            'Validates transfer request `{From:"acct-1",To:"acct-2",Amount:-50}` via `w18_validate.go` `ValidateTransfer`.'
        ),
        "extra_files": {
            "w18_validate.go": (
                "//go:build ignore\n\npackage main\n\nimport \"errors\"\n\n"
                "type Transfer struct {\n"
                "	From   string\n"
                "	To     string\n"
                "	Amount int\n"
                "}\n\n"
                "func ValidateTransfer(t Transfer) error {\n"
                "	if t.Amount <= 0 {\n"
                "		return errors.New(\"amount must be strictly positive\")\n"
                "	}\n"
                "	if t.From == \"\" || t.To == \"\" || t.From == t.To {\n"
                "		return errors.New(\"invalid accounts\")\n"
                "	}\n"
                "	return nil\n"
                "}\n"
            ),
            "w18_entry.go": (
                "//go:build ignore\n\npackage main\n\nimport (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n\n"
                "func main() {\n"
                "	tx := Transfer{From: \"acct-1\", To: \"acct-2\", Amount: -50}\n"
                "	if err := ValidateTransfer(tx); err != nil {\n"
                "		b, _ := json.Marshal(map[string]any{\"status\": \"error\", \"exit_code\": 1, \"error_type\": \"ValidationError\", \"payload\": map[string]any{\"message\": err.Error()}})\n"
                "		fmt.Println(string(b))\n"
                "		os.Exit(1)\n"
                "	}\n"
                "	b, _ := json.Marshal(map[string]any{\"status\": \"ok\", \"exit_code\": 0, \"error_type\": nil, \"payload\": map[string]any{\"accepted\": true}})\n"
                "	fmt.Println(string(b))\n"
                "}\n"
            ),
        },
        "gold_edits": [],
        "neg_edits": [
            {
                "file": "w18_validate.go",
                "old": "\tif t.Amount <= 0 {\n\t\treturn errors.New(\"amount must be strictly positive\")\n\t}",
                "new": "\tif false {\n\t\treturn errors.New(\"amount must be strictly positive\")\n\t}",
            }
        ],
        "neg_output": {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"accepted": True}},
        "think_diagnosis": (
            "In `w18_validate.go`, `ValidateTransfer` explicitly rejects non-positive transfer `Amount=-50` with `ValidationError`. "
            "Intentional domain validation check -> preserve `status='error'`, `exit_code=1`, `error_type='ValidationError'`."
        ),
    },
]


def _build_raw(spec: dict[str, Any], used_repos: set[str]) -> dict[str, Any]:
    slug = spec["slug"]
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Pillar 18A repo overlap BEFORE clone: {slug}")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w18a_{spec['id']}_", dir=str(WORK_ROOT)))
    try:
        rdir = td / "repo"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--no-tags", "--single-branch", f"https://github.com/{slug}.git", str(rdir)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=90,
        )
        record_temp_disk(td)
        commit_sha = subprocess.check_output(["git", "-C", str(rdir), "rev-parse", "HEAD"], text=True, stdin=subprocess.DEVNULL).strip()
        lic = detect_license_simple(rdir, spec["fallback_lic"])

        lang_exts = {
            "python": (".py",),
            "javascript": (".js", ".cjs", ".mjs", ".ts"),
            "go": (".go",),
            "cpp": (".h", ".hpp", ".cpp", ".cc"),
            "ruby": (".rb",),
            "rust": (".rs",),
        }[spec["language"]]

        ws_files = select_upstream_files(
            rdir,
            source_exts=lang_exts,
            min_files=10,
            max_files=36,
            max_file_bytes=60_000,
            max_total_bytes=420_000,
        )
        upstream_count = len(ws_files)
        for rel, txt in spec["extra_files"].items():
            ws_files[rel] = txt.encode("utf-8")

        ws_cls = td / "ws_cls"
        for rel, raw in ws_files.items():
            fp = ws_cls / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(raw)

        cls_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=ws_cls, timeout=45)
        cls_env = _parse_envelope(cls_run.stdout)
        is_e = spec["bug_family"] == "unhinted_adversarial_no_overheal"

        if is_e:
            if cls_run.returncode == 0 or not cls_env or cls_env.get("status") != "error":
                raise RuntimeError(f"{spec['id']}: Family E must emit status=error natively! rc={cls_run.returncode} out={cls_run.stdout[:240]}")
            expected_out = cls_env
            classical_pass = True
        else:
            if cls_run.returncode == 0 and cls_env and cls_env.get("status") == "ok":
                raise RuntimeError(f"{spec['id']}: buggy workspace unexpectedly succeeded natively!")
            ws_gold = td / "ws_gold"
            shutil.copytree(ws_cls, ws_gold)
            for ed in spec["gold_edits"]:
                fp = ws_gold / ed["file"]
                cur = fp.read_text(encoding="utf-8")
                if ed["old"] not in cur:
                    raise RuntimeError(f"{spec['id']}: gold edit target not found in {ed['file']}")
                fp.write_text(cur.replace(ed["old"], ed["new"], 1), encoding="utf-8")
            gold_run = _run_cmd(["bash", "-lc", spec["entry_cmd"]], cwd=ws_gold, timeout=45)
            gold_env = _parse_envelope(gold_run.stdout)
            if gold_run.returncode != 0 or not gold_env or gold_env.get("status") != "ok":
                raise RuntimeError(f"{spec['id']}: GOLD failed live! rc={gold_run.returncode} out={gold_run.stdout[:240]} err={gold_run.stderr[:240]}")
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
            "oss_license": lic,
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
            "think_diagnosis": spec["think_diagnosis"],
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _package_and_verify(raw: dict[str, Any], out_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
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

    # 1) Classical Native CPU
    cls_res = run_native_hidden_verifier(row, edits=None)
    if is_e and not cls_res["passed"]:
        raise RuntimeError(f"{tid}: Family E classical native failed: {cls_res}")
    if (not is_e) and cls_res["passed"]:
        raise RuntimeError(f"{tid}: Family {fam} classical native unexpectedly passed!")

    # 2) direct_exec GOLD & NEG
    gold_json = json.dumps(raw["expected_direct_output"], separators=(",", ":"))
    neg_json = json.dumps(raw["neg_direct_output"], separators=(",", ":"))
    dg = grade_direct_exec(row, f"```json\n{gold_json}\n```")
    dn = grade_direct_exec(row, f"```json\n{neg_json}\n```")
    if not dg["passed"] or dn["passed"]:
        raise RuntimeError(f"{tid}: grade_direct_exec failed: dg={dg} dn={dn}")

    # 3) exec_and_patch GOLD & NEG
    eg = grade_exec_and_patch(row, json.dumps({"edits": raw["gold_edits"], "output": raw["expected_direct_output"]}))
    en = grade_exec_and_patch(row, json.dumps({"edits": raw["neg_edits"], "output": raw["neg_direct_output"]}))
    if not eg["passed"] or not eg["joint_pass"] or en["passed"]:
        raise RuntimeError(f"{tid}: grade_exec_and_patch failed: eg={eg} en={en}")

    # 4) LIVE LargeRepoExecLoopEnv GOLD + strict max_top_line == 1 teacher_ll
    teacher_row: dict[str, Any] | None = None
    with LargeRepoExecLoopEnv(row, max_turns=6) as env:
        env.reset()
        read_reqs = [{"path": raw["entry_file"], "start_line": 1, "end_line": 120}]
        for tf in raw["target_files"][:2]:
            if tf != raw["entry_file"]:
                read_reqs.append({"path": tf, "start_line": 1, "end_line": 120})
        t1_think = f"Inspect `{raw['entry_file']}` and helper module(s) `{', '.join(raw['target_files'][:2])}` to trace the invocation."
        t1_call = "<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"requests": read_reqs}}, separators=(",", ":")) + "</tool_call>"
        r1 = env.step(t1_call, thinking=t1_think)
        assert not r1.done and r1.tool_result.get("ok"), f"{tid}: Turn 1 read failed: {r1.tool_result}"

        decision_line = (
            "Decision: intentional validation/security contract check -> preserve exact `status='error'` envelope."
            if is_e
            else "Decision: accidental crash/host-fault -> self-heal and emit healthy `status='ok'` envelope."
        )
        t2_think = f"{raw['think_diagnosis']}\n{decision_line}\nEmit ONLY the verified output JSON envelope."
        t2_ans = f"```json\n{gold_json}\n```"
        r2 = env.step(t2_ans, thinking=t2_think)
        if not (r2.done and r2.passed and r2.reward >= 1.0):
            raise RuntimeError(f"{tid}: LargeRepoExecLoopEnv GOLD failed: {r2.metrics}")

        if raw["split"] == "train":
            clean_msgs: list[dict[str, Any]] = []
            for m in env.messages:
                cm = dict(m)
                if cm.get("role") == "tool" and isinstance(cm.get("content"), str) and len(cm["content"]) > 4000:
                    cm["content"] = cm["content"][:4000] + ' ...[truncated]"}'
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
            audit_teacher_ll_row(teacher_row, max_chars=6500, max_top_line=1)

    # 5) LIVE LargeRepoExecLoopEnv NEG REJECT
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


def mine_pillar_18a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine all 16 Pillar 18A repos (12 train / 4 dev -> vloop_train, vloop_dev, teacher_ll, logs)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar 18A] Mining 16 Multi-File Resilient Direct-Exec Tasks (12 train / 4 dev) ===", flush=True)
    for idx, spec in enumerate(PILLAR_A_SPECS, 1):
        raw = _build_raw(spec, used_repos)
        row, t_row, st = _package_and_verify(raw, out_dir)
        mark_repo_used(spec["slug"], used_repos)
        if row["split"] == "train":
            vloop_train.append(row)
            assert t_row is not None
            teacher_rows.append(t_row)
        else:
            vloop_dev.append(row)
        logs.append(st)
        print(
            f"  [Pillar18A {idx:02d}/16] {row['split']:5s} {row['id']:34s} fam={row['bug_family']:30s} "
            f"cls={'PASS' if row['classical_native_pass'] else 'FAIL'} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
            flush=True,
        )
        gc.collect()

    assert (len(vloop_train), len(vloop_dev), len(teacher_rows)) == (12, 4, 12)
    return vloop_train, vloop_dev, teacher_rows, logs
