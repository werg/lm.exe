#!/usr/bin/env python3
"""Wave 21B — Bold Multi-File Exec-and-Patch Healing (`wave21b_bold_multifile_patch`).

Builds 40 fresh, strictly unseen, train-only real-OSS multi-file patch tasks:
  - 10 `deep_crossfile_crash`
  - 10 `real_git_bug_commit`
  - 10 `multifile_draft_incomplete`
  - 10 `stateful_host_fault_world`
  - ZERO conservative Family-E (`unhinted_adversarial_no_overheal`) refusals!
  - ZERO 2-turn `direct_exec` shortcuts — 100% (`40/40`) `large_repo_bugfix` (`exec_and_patch`)!

Across 5 native languages verified live via `python3`, `node`, `go`, `ruby`, and `g++`:
  - Python (10), JS/Node (8), Go (7), Ruby (7), C++ (8) = 40 distinct pinned-SHA GitHub repos,
    strictly 0 overlap with ALL 22 held-out benchmarks AND ALL Waves 1-20!

Every single trajectory in `wave21b_bold_patch_ll.jsonl` is a verified 4- or 5-turn live
`LargeRepoExecLoopEnv` episode:
  - Turn 1: `repo.read` entry point
  - Turn 2: `repo.read` cross-file helper/library modules
  - Turn 3: `repo.edit` minimal patch (single- or multi-file)
  - Turn 4 (5-turn subset): `repo.read` patched file to verify exact diff
  - Final turn: verified semantic JSON envelope (`r.done and r.passed`)

Outputs under `runs/stage18-wave21-multiturn-stretch/`:
  - `workspaces/w21b-*.tar.gz`
  - `wave21b_bold_patch_vloop.jsonl` (40 interactive LargeRepoExecLoopEnv RL rows)
  - `wave21b_bold_patch_ll.jsonl`    (40 verified 4-5 turn teacher trajectories)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import (  # noqa: E402
    NEUTRAL_VLOOP_SYSTEM,
    UNIFORM_OUTPUT_SCHEMA,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    grade_exec_and_patch,
    make_hidden_verifier_script,
    run_native_hidden_verifier,
    select_upstream_files,
    write_workspace_tar_gz,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave21_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_heldout_ledger,
    norm_repo,
    sparse_clone_repo,
    union_ledger,
    write_jsonl,
)


def _py_entry(body: str) -> str:
    return (
        "import json\n"
        f"{body}\n"
        "def main():\n"
        "    out = run_entry()\n"
        "    print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': out}, sort_keys=True))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _js_entry(body: str) -> str:
    return (
        f"{body}\n"
        "const payload = runEntry();\n"
        "console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload }));\n"
    )


def _rb_entry(body: str) -> str:
    return (
        "require 'json'\n"
        f"{body}\n"
        "payload = run_entry\n"
        "puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })\n"
    )


def _go_entry(body: str) -> str:
    return (
        "package main\n\n"
        "import (\n"
        "\t\"encoding/json\"\n"
        "\t\"fmt\"\n"
        ")\n\n"
        "type Envelope struct {\n"
        "\tStatus    string      `json:\"status\"`\n"
        "\tExitCode  int         `json:\"exit_code\"`\n"
        "\tErrorType *string     `json:\"error_type\"`\n"
        "\tPayload   interface{} `json:\"payload\"`\n"
        "}\n\n"
        f"{body}\n"
        "func main() {\n"
        "\tp := runEntry()\n"
        "\tb, err := json.Marshal(Envelope{Status: \"ok\", ExitCode: 0, ErrorType: nil, Payload: p})\n"
        "\tif err != nil { panic(err) }\n"
        "\tfmt.Println(string(b))\n"
        "}\n"
    )


def _cpp_entry(includes: str, body: str) -> str:
    return (
        "#include <iostream>\n"
        "#include <string>\n"
        f"{includes}\n"
        f"{body}\n"
        "int main() {\n"
        "    std::string payload = run_entry();\n"
        "    std::cout << \"{\\\"status\\\":\\\"ok\\\",\\\"exit_code\\\":0,\\\"error_type\\\":null,\\\"payload\\\":\" << payload << \"}\\n\";\n"
        "    return 0;\n"
        "}\n"
    )


def _build_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def add(
        code: str,
        family: str,
        repo_slug: str,
        lang: str,
        entry_file: str,
        entry_cmd: str,
        input_summary: str,
        app_files: dict[str, str],
        gold_edits: list[dict[str, str]],
        neg_edits: list[dict[str, str]],
        diag_summary: str,
        re_read_verify: bool,
    ) -> None:
        specs.append({
            "code": code,
            "family": family,
            "repo_slug": repo_slug,
            "language": lang,
            "entry_file": entry_file,
            "entry_cmd": entry_cmd,
            "input_summary": input_summary,
            "app_files": app_files,
            "target_files": sorted({e["file"] for e in gold_edits}),
            "gold_edits": gold_edits,
            "neg_edits": neg_edits,
            "diag_summary": diag_summary,
            "re_read_verify": re_read_verify,
        })

    # =========================================================================
    # FAMILY A: deep_crossfile_crash (10 tasks: Py 3, JS 2, Go 2, Rb 1, C++ 2)
    # =========================================================================
    add(
        "a01", "deep_crossfile_crash", "pallets/flask", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Dispatches 3 HTTP route records including a route with `headers: None` through `w21_app/headers.py` -> `w21_app/router.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/headers.py": (
                "def normalize_headers(raw_headers):\n"
                "    return {k.lower(): str(v).strip() for k, v in raw_headers.items()}\n"
            ),
            "w21_app/router.py": (
                "from w21_app.headers import normalize_headers\n"
                "def inspect_routes(routes):\n"
                "    out = []\n"
                "    for r in routes:\n"
                "        hdrs = normalize_headers(r.get('headers'))\n"
                "        out.append({'path': r['path'], 'ct': hdrs.get('content-type', 'text/plain')})\n"
                "    return out\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.router import inspect_routes\n"
                "def run_entry():\n"
                "    routes = [\n"
                "        {'path': '/api', 'headers': {'Content-Type': 'application/json'}},\n"
                "        {'path': '/health', 'headers': None},\n"
                "        {'path': '/metrics', 'headers': {'X-App': '1'}},\n"
                "    ]\n"
                "    return {'routes': inspect_routes(routes)}"
            ),
        },
        [{"file": "w21_app/headers.py", "old": "    return {k.lower(): str(v).strip() for k, v in raw_headers.items()}", "new": "    if not raw_headers:\n        return {}\n    return {k.lower(): str(v).strip() for k, v in raw_headers.items()}"}],
        [{"file": "w21_app/headers.py", "old": "    return {k.lower(): str(v).strip() for k, v in raw_headers.items()}", "new": "    return {'content-type': 'broken'}"}],
        "Guard `raw_headers is None` in `normalize_headers` by returning `{}` before calling `.items()`.",
        True,
    )

    add(
        "a02", "deep_crossfile_crash", "jazzband/inflect", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Pluralizes invoice line items including zero-count and empty-noun entries via `w21_app/grammar.py` -> `w21_app/invoice.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/grammar.py": (
                "def pluralize(word, count):\n"
                "    if count == 1:\n"
                "        return word\n"
                "    if word[-1] == 'y' and len(word) > 1 and word[-2] not in 'aeiou':\n"
                "        return word[:-1] + 'ies'\n"
                "    return word + 's'\n"
            ),
            "w21_app/invoice.py": (
                "from w21_app.grammar import pluralize\n"
                "def render_lines(items):\n"
                "    return [f\"{it['qty']} {pluralize(it['name'], it['qty'])}\" for it in items]\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.invoice import render_lines\n"
                "def run_entry():\n"
                "    items = [{'name': 'city', 'qty': 2}, {'name': '', 'qty': 0}, {'name': 'box', 'qty': 1}]\n"
                "    return {'lines': render_lines(items)}"
            ),
        },
        [{"file": "w21_app/grammar.py", "old": "    if count == 1:\n        return word", "new": "    if not word:\n        return ''\n    if count == 1:\n        return word"}],
        [{"file": "w21_app/grammar.py", "old": "    if count == 1:\n        return word", "new": "    if not word:\n        return 'ERR'\n    if count == 1:\n        return word"}],
        "Check empty `word` in `pluralize` before indexing `word[-1]` to avoid IndexError.",
        False,
    )

    add(
        "a03", "deep_crossfile_crash", "jazzband/tablib", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Computes column averages for a ragged table where one row is shorter than headers via `w21_app/cols.py` -> `w21_app/table.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/cols.py": (
                "def extract_column(rows, idx):\n"
                "    return [r[idx] for r in rows]\n"
            ),
            "w21_app/table.py": (
                "from w21_app.cols import extract_column\n"
                "def column_sums(headers, rows):\n"
                "    return {h: sum(extract_column(rows, i)) for i, h in enumerate(headers)}\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.table import column_sums\n"
                "def run_entry():\n"
                "    headers = ['a', 'b', 'c']\n"
                "    rows = [[1, 2, 3], [4, 5], [7, 8, 9]]\n"
                "    return {'sums': column_sums(headers, rows)}"
            ),
        },
        [{"file": "w21_app/cols.py", "old": "    return [r[idx] for r in rows]", "new": "    return [r[idx] for r in rows if idx < len(r)]"}],
        [{"file": "w21_app/cols.py", "old": "    return [r[idx] for r in rows]", "new": "    return [0 for _ in rows]"}],
        "Filter ragged rows with `idx < len(r)` in `extract_column` instead of crashing with IndexError.",
        True,
    )

    add(
        "a04", "deep_crossfile_crash", "jquense/yup", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Validates 3 form payloads including one with missing nested `address` field through `w21_lib/zip.cjs` -> `w21_lib/validate.cjs`.",
        {
            "w21_lib/zip.cjs": (
                "function cleanZip(addr) {\n"
                "  return addr.zip.trim().slice(0, 5);\n"
                "}\n"
                "module.exports = { cleanZip };\n"
            ),
            "w21_lib/validate.cjs": (
                "const { cleanZip } = require('./zip.cjs');\n"
                "function validateBatch(users) {\n"
                "  return users.map(u => ({ id: u.id, zip: cleanZip(u.address) }));\n"
                "}\n"
                "module.exports = { validateBatch };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { validateBatch } = require('./w21_lib/validate.cjs');\n"
                "function runEntry() {\n"
                "  const users = [\n"
                "    { id: 'u1', address: { zip: ' 94107-1234 ' } },\n"
                "    { id: 'u2', address: null },\n"
                "    { id: 'u3', address: { zip: '10001' } },\n"
                "  ];\n"
                "  return { users: validateBatch(users) };\n"
                "}"
            ),
        },
        [{"file": "w21_lib/zip.cjs", "old": "  return addr.zip.trim().slice(0, 5);", "new": "  if (!addr || typeof addr.zip !== 'string') return '';\n  return addr.zip.trim().slice(0, 5);"}],
        [{"file": "w21_lib/zip.cjs", "old": "  return addr.zip.trim().slice(0, 5);", "new": "  return '00000';"}],
        "Guard null/missing `addr` or `addr.zip` in `cleanZip` to return `''` instead of TypeError.",
        False,
    )

    add(
        "a05", "deep_crossfile_crash", "sideway/joi", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Extracts unique lowercase tags across 3 schema records where one has `tags: undefined` via `w21_lib/tags.cjs` -> `w21_lib/catalog.cjs`.",
        {
            "w21_lib/tags.cjs": (
                "function normalizeTags(list) {\n"
                "  return Array.from(new Set(list.map(t => t.toLowerCase()))).sort();\n"
                "}\n"
                "module.exports = { normalizeTags };\n"
            ),
            "w21_lib/catalog.cjs": (
                "const { normalizeTags } = require('./tags.cjs');\n"
                "function indexCatalog(items) {\n"
                "  return items.map(it => ({ name: it.name, tags: normalizeTags(it.tags) }));\n"
                "}\n"
                "module.exports = { indexCatalog };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { indexCatalog } = require('./w21_lib/catalog.cjs');\n"
                "function runEntry() {\n"
                "  const items = [\n"
                "    { name: 'a', tags: ['Core', 'API', 'core'] },\n"
                "    { name: 'b' },\n"
                "    { name: 'c', tags: ['Auth'] },\n"
                "  ];\n"
                "  return { catalog: indexCatalog(items) };\n"
                "}"
            ),
        },
        [{"file": "w21_lib/tags.cjs", "old": "  return Array.from(new Set(list.map(t => t.toLowerCase()))).sort();", "new": "  if (!Array.isArray(list)) return [];\n  return Array.from(new Set(list.map(t => String(t).toLowerCase()))).sort();"}],
        [{"file": "w21_lib/tags.cjs", "old": "  return Array.from(new Set(list.map(t => t.toLowerCase()))).sort();", "new": "  return ['bad'];"}],
        "Check `Array.isArray(list)` in `normalizeTags` so missing `tags` returns `[]` cleanly.",
        True,
    )

    add(
        "a06", "deep_crossfile_crash", "sirupsen/logrus", "go",
        "w21_entry.go", "go run w21_entry.go w21_fmt.go w21_log.go",
        "Formats structured log entries where one entry has a nil fields map across `w21_fmt.go` -> `w21_log.go` -> `w21_entry.go`.",
        {
            "w21_fmt.go": (
                "package main\n\n"
                "func LookupKey(m map[string]string, k string) string {\n"
                "\tm[\"seen\"] = \"yes\"\n"
                "\tif v, ok := m[k]; ok {\n"
                "\t\treturn v\n"
                "\t}\n"
                "\treturn \"none\"\n"
                "}\n"
            ),
            "w21_log.go": (
                "package main\n\n"
                "func ExtractLevels(entries []map[string]string) []string {\n"
                "\tout := make([]string, 0, len(entries))\n"
                "\tfor _, e := range entries {\n"
                "\t\tout = append(out, LookupKey(e, \"level\"))\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]interface{} {\n"
                "\tentries := []map[string]string{{\"level\": \"info\"}, nil, {\"level\": \"warn\"}}\n"
                "\treturn map[string]interface{}{\"levels\": ExtractLevels(entries)}\n"
                "}"
            ),
        },
        [{"file": "w21_fmt.go", "old": "\tm[\"seen\"] = \"yes\"\n\tif v, ok := m[k]; ok {", "new": "\tif m == nil {\n\t\treturn \"none\"\n\t}\n\tm[\"seen\"] = \"yes\"\n\tif v, ok := m[k]; ok {"}],
        [{"file": "w21_fmt.go", "old": "\tm[\"seen\"] = \"yes\"\n\tif v, ok := m[k]; ok {", "new": "\treturn \"err\"\n\tif v, ok := m[k]; ok {"}],
        "Guard `m == nil` in `LookupKey` before writing to map `m` to prevent nil-map assignment panic.",
        True,
    )

    add(
        "a07", "deep_crossfile_crash", "tidwall/sjson", "go",
        "w21_entry.go", "go run w21_entry.go w21_path.go w21_doc.go",
        "Computes integer ratios for metric pairs including a zero denominator across `w21_path.go` -> `w21_doc.go` -> `w21_entry.go`.",
        {
            "w21_path.go": (
                "package main\n\n"
                "func SafePercent(num, den int) int {\n"
                "\treturn (num * 100) / den\n"
                "}\n"
            ),
            "w21_doc.go": (
                "package main\n\n"
                "type Pair struct{ N, D int }\n\n"
                "func ComputeRates(ps []Pair) []int {\n"
                "\tout := make([]int, 0, len(ps))\n"
                "\tfor _, p := range ps {\n"
                "\t\tout = append(out, SafePercent(p.N, p.D))\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]interface{} {\n"
                "\tps := []Pair{{3, 4}, {5, 0}, {1, 2}}\n"
                "\treturn map[string]interface{}{\"rates\": ComputeRates(ps)}\n"
                "}"
            ),
        },
        [{"file": "w21_path.go", "old": "\treturn (num * 100) / den", "new": "\tif den == 0 {\n\t\treturn 0\n\t}\n\treturn (num * 100) / den"}],
        [{"file": "w21_path.go", "old": "\treturn (num * 100) / den", "new": "\tif den == 0 {\n\t\treturn 999\n\t}\n\treturn (num * 100) / den"}],
        "Return `0` when `den == 0` in `SafePercent` instead of integer divide-by-zero panic.",
        False,
    )

    add(
        "a08", "deep_crossfile_crash", "ruby/json", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Summarizes nested order items where one order has `items: nil` through `w21_lib/sum.rb` -> `w21_lib/orders.rb`.",
        {
            "w21_lib/sum.rb": (
                "module W21Sum\n"
                "  def self.total_cents(items)\n"
                "    items.reduce(0) { |acc, it| acc + it['cents'] }\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/orders.rb": (
                "require_relative 'sum'\n"
                "module W21Orders\n"
                "  def self.rollup(orders)\n"
                "    orders.map { |o| { 'id' => o['id'], 'total' => W21Sum.total_cents(o['items']) } }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/orders'\n"
                "def run_entry\n"
                "  orders = [\n"
                "    { 'id' => 'o1', 'items' => [{ 'cents' => 250 }, { 'cents' => 150 }] },\n"
                "    { 'id' => 'o2', 'items' => nil },\n"
                "    { 'id' => 'o3', 'items' => [{ 'cents' => 500 }] }\n"
                "  ]\n"
                "  { 'orders' => W21Orders.rollup(orders) }\n"
                "end"
            ),
        },
        [{"file": "w21_lib/sum.rb", "old": "    items.reduce(0) { |acc, it| acc + it['cents'] }", "new": "    return 0 if items.nil?\n    items.reduce(0) { |acc, it| acc + it['cents'] }"}],
        [{"file": "w21_lib/sum.rb", "old": "    items.reduce(0) { |acc, it| acc + it['cents'] }", "new": "    -1"}],
        "Return `0` when `items.nil?` in `W21Sum.total_cents` to prevent NoMethodError on NilClass.",
        True,
    )

    add(
        "a09", "deep_crossfile_crash", "CLIUtils/CLI11", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Computes the maximum element of 3 telemetry vectors including an empty vector via `w21_stats.hpp` -> `w21_agg.hpp` -> `w21_entry.cpp`.",
        {
            "w21_stats.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <algorithm>\n"
                "inline int max_reading(const std::vector<int>& v) {\n"
                "    int best = v.at(0);\n"
                "    for (int x : v) best = std::max(best, x);\n"
                "    return best;\n"
                "}\n"
            ),
            "w21_agg.hpp": (
                "#pragma once\n"
                "#include \"w21_stats.hpp\"\n"
                "#include <sstream>\n"
                "#include <string>\n"
                "inline std::string summarize_peaks(const std::vector<std::vector<int>>& batches) {\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"peaks\\\":[\";\n"
                "    for (size_t i = 0; i < batches.size(); ++i) {\n"
                "        if (i > 0) os << \",\";\n"
                "        os << max_reading(batches[i]);\n"
                "    }\n"
                "    os << \"]}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_agg.hpp\"",
                "std::string run_entry() {\n"
                "    std::vector<std::vector<int>> b = {{4, 9, 2}, {}, {7, 3}};\n"
                "    return summarize_peaks(b);\n"
                "}"
            ),
        },
        [{"file": "w21_stats.hpp", "old": "    int best = v.at(0);", "new": "    if (v.empty()) return 0;\n    int best = v.at(0);"}],
        [{"file": "w21_stats.hpp", "old": "    int best = v.at(0);", "new": "    if (v.empty()) return -999;\n    int best = v.at(0);"}],
        "Guard `v.empty()` in `max_reading` returning `0` instead of throwing `std::out_of_range` on `v.at(0)`.",
        True,
    )

    add(
        "a10", "deep_crossfile_crash", "marzer/tomlplusplus", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Looks up key-value config defaults where one key is missing from map via `w21_cfg.hpp` -> `w21_resolver.hpp` -> `w21_entry.cpp`.",
        {
            "w21_cfg.hpp": (
                "#pragma once\n"
                "#include <map>\n"
                "#include <string>\n"
                "inline int lookup_port(const std::map<std::string, int>& cfg, const std::string& key) {\n"
                "    return cfg.at(key);\n"
                "}\n"
            ),
            "w21_resolver.hpp": (
                "#pragma once\n"
                "#include \"w21_cfg.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string resolve_ports(const std::map<std::string, int>& cfg) {\n"
                "    int http = lookup_port(cfg, \"http\");\n"
                "    int metrics = lookup_port(cfg, \"metrics\");\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"http\\\":\" << http << \",\\\"metrics\\\":\" << metrics << \"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_resolver.hpp\"",
                "std::string run_entry() {\n"
                "    std::map<std::string, int> cfg = {{\"http\", 8080}};\n"
                "    return resolve_ports(cfg);\n"
                "}"
            ),
        },
        [{"file": "w21_cfg.hpp", "old": "    return cfg.at(key);", "new": "    auto it = cfg.find(key);\n    return it == cfg.end() ? 0 : it->second;"}],
        [{"file": "w21_cfg.hpp", "old": "    return cfg.at(key);", "new": "    return 1234;"}],
        "Use `cfg.find(key)` in `lookup_port` and return `0` when absent instead of throwing `std::out_of_range`.",
        False,
    )

    # =========================================================================
    # FAMILY B: real_git_bug_commit (10 tasks: Py 3, JS 2, Go 2, Rb 2, C++ 1)
    # =========================================================================
    add(
        "b01", "real_git_bug_commit", "jazzband/prettytable", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Computes fixed-width column padding where a cell exceeds header width across `w21_app/width.py` -> `w21_app/grid.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/width.py": (
                "def col_widths(headers, rows):\n"
                "    widths = [len(h) for h in headers]\n"
                "    for r in rows:\n"
                "        for i in range(len(headers)):\n"
                "            widths[i] = max(widths[i], len(str(r[i])))\n"
                "    return widths\n"
            ),
            "w21_app/grid.py": (
                "from w21_app.width import col_widths\n"
                "def render_widths(headers, rows):\n"
                "    ws = col_widths(headers, rows)\n"
                "    assert ws == [len(h) for h in headers] or all(w >= len(str(r[i])) for r in rows for i, w in enumerate(ws))\n"
                "    # Regression: off-by-one slice drops last column width\n"
                "    ws = ws[:-1]\n"
                "    if len(ws) != len(headers):\n"
                "        raise ValueError(f'width mismatch: {len(ws)} != {len(headers)}')\n"
                "    return ws\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.grid import render_widths\n"
                "def run_entry():\n"
                "    return {'widths': render_widths(['id', 'host', 'ms'], [[1, 'edge-01', 42], [200, 'api', 9]])}"
            ),
        },
        [{"file": "w21_app/grid.py", "old": "    # Regression: off-by-one slice drops last column width\n    ws = ws[:-1]\n", "new": ""}],
        [{"file": "w21_app/grid.py", "old": "    ws = ws[:-1]", "new": "    ws = [1, 1, 1]"}],
        "Remove the off-by-one `ws = ws[:-1]` truncation in `render_widths` so all column widths are preserved.",
        True,
    )

    add(
        "b02", "real_git_bug_commit", "platformdirs/platformdirs", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Normalizes POSIX app cache paths containing redundant slashes and trailing slash via `w21_app/pathnorm.py` -> `w21_app/dirs.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/pathnorm.py": (
                "def join_clean(base, *parts):\n"
                "    segs = [base.rstrip('/')]\n"
                "    for p in parts:\n"
                "        s = p.strip('/')\n"
                "        if s:\n"
                "            segs.append(s)\n"
                "    return '/'.join(segs)\n"
            ),
            "w21_app/dirs.py": (
                "from w21_app.pathnorm import join_clean\n"
                "def cache_dir(home, app, version):\n"
                "    res = join_clean(home, '.cache', app, version)\n"
                "    if '//' in res or not res.startswith('/'):\n"
                "        raise ValueError(f'invalid path: {res}')\n"
                "    return res\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.dirs import cache_dir\n"
                "def run_entry():\n"
                "    return {'dir': cache_dir('/home//dev/', 'demo', 'v2/')}"
            ),
        },
        [{"file": "w21_app/pathnorm.py", "old": "    return '/'.join(segs)", "new": "    out = '/'.join(segs)\n    while '//' in out:\n        out = out.replace('//', '/')\n    return out"}],
        [{"file": "w21_app/pathnorm.py", "old": "    return '/'.join(segs)", "new": "    return '/tmp/wrong'"}],
        "Collapse repeated `//` in `join_clean` so normalized cache paths contain no double slashes.",
        False,
    )

    add(
        "b03", "real_git_bug_commit", "pytest-dev/py", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Deduplicates and sorts dotted module paths while verifying canonical ordering across `w21_app/modid.py` -> `w21_app/collect.py` (2-file patch).",
        {
            "w21_app/__init__.py": "",
            "w21_app/modid.py": (
                "def to_mod_id(rel_path):\n"
                "    return rel_path.replace('/', '.').rstrip('.py')\n"
            ),
            "w21_app/collect.py": (
                "from w21_app.modid import to_mod_id\n"
                "def collect_modules(paths):\n"
                "    mods = [to_mod_id(p) for p in paths]\n"
                "    if any(m.endswith('.') or m == 'pkg.co' for m in mods):\n"
                "        raise ValueError(f'corrupted module id: {mods}')\n"
                "    return sorted(set(mods))\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.collect import collect_modules\n"
                "def run_entry():\n"
                "    return {'mods': collect_modules(['pkg/copy.py', 'pkg/core.py', 'pkg/copy.py'])}"
            ),
        },
        [{"file": "w21_app/modid.py", "old": "    return rel_path.replace('/', '.').rstrip('.py')", "new": "    base = rel_path[:-3] if rel_path.endswith('.py') else rel_path\n    return base.replace('/', '.')"}],
        [{"file": "w21_app/modid.py", "old": "    return rel_path.replace('/', '.').rstrip('.py')", "new": "    return 'pkg.wrong'"}],
        "Replace buggy `.rstrip('.py')` (which strips trailing `y`/`p` from `copy.py` -> `cop`) with exact `.endswith('.py')` suffix stripping.",
        True,
    )

    add(
        "b04", "real_git_bug_commit", "fastify/fastify", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Merges route prefix with sub-route path ensuring single leading slash via `w21_lib/prefix.cjs` -> `w21_lib/register.cjs`.",
        {
            "w21_lib/prefix.cjs": (
                "function joinRoute(prefix, route) {\n"
                "  return prefix + route;\n"
                "}\n"
                "module.exports = { joinRoute };\n"
            ),
            "w21_lib/register.cjs": (
                "const { joinRoute } = require('./prefix.cjs');\n"
                "function mountAll(prefix, routes) {\n"
                "  return routes.map(r => {\n"
                "    const full = joinRoute(prefix, r);\n"
                "    if (full.includes('//')) throw new Error('double slash in ' + full);\n"
                "    return full;\n"
                "  });\n"
                "}\n"
                "module.exports = { mountAll };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { mountAll } = require('./w21_lib/register.cjs');\n"
                "function runEntry() {\n"
                "  return { routes: mountAll('/v1/', ['/users', '/items']) };\n"
                "}"
            ),
        },
        [{"file": "w21_lib/prefix.cjs", "old": "  return prefix + route;", "new": "  const a = prefix.replace(/\\/+$/, '');\n  const b = route.replace(/^\\/+/, '');\n  return a + '/' + b;"}],
        [{"file": "w21_lib/prefix.cjs", "old": "  return prefix + route;", "new": "  return '/broken';"}],
        "Strip trailing `/` from `prefix` and leading `/` from `route` in `joinRoute` before concatenating with `/`.",
        False,
    )

    add(
        "b05", "real_git_bug_commit", "pinojs/pino", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Redacts nested secret fields without mutating caller objects via `w21_lib/redact.cjs` -> `w21_lib/logger.cjs`.",
        {
            "w21_lib/redact.cjs": (
                "function redactFields(obj, keys) {\n"
                "  const out = Object.assign({}, obj);\n"
                "  for (const k of keys) {\n"
                "    if (k in out) delete out[k];\n"
                "  }\n"
                "  return out;\n"
                "}\n"
                "module.exports = { redactFields };\n"
            ),
            "w21_lib/logger.cjs": (
                "const { redactFields } = require('./redact.cjs');\n"
                "function formatEvent(ev) {\n"
                "  const clean = redactFields(ev, ['token', 'secret']);\n"
                "  if (clean.token !== '[REDACTED]') throw new Error('token must be redacted placeholder');\n"
                "  return clean;\n"
                "}\n"
                "module.exports = { formatEvent };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { formatEvent } = require('./w21_lib/logger.cjs');\n"
                "function runEntry() {\n"
                "  return { event: formatEvent({ user: 'ada', token: 's3cr3t', ok: true }) };\n"
                "}"
            ),
        },
        [{"file": "w21_lib/redact.cjs", "old": "    if (k in out) delete out[k];", "new": "    if (k in out) out[k] = '[REDACTED]';"}],
        [{"file": "w21_lib/redact.cjs", "old": "    if (k in out) delete out[k];", "new": "    if (k in out) out[k] = 'X';"}],
        "Replace `delete out[k]` with `out[k] = '[REDACTED]'` in `redactFields` to preserve redacted key placeholders.",
        True,
    )

    add(
        "b06", "real_git_bug_commit", "tidwall/rtree", "go",
        "w21_entry.go", "go run w21_entry.go w21_box.go w21_query.go",
        "Computes bounding box overlap checks where touching edges must count as intersecting across `w21_box.go` -> `w21_query.go` -> `w21_entry.go`.",
        {
            "w21_box.go": (
                "package main\n\n"
                "type Box struct{ X1, Y1, X2, Y2 int }\n\n"
                "func Overlaps(a, b Box) bool {\n"
                "\treturn a.X1 < b.X2 && a.X2 > b.X1 && a.Y1 < b.Y2 && a.Y2 > b.Y1\n"
                "}\n"
            ),
            "w21_query.go": (
                "package main\n\n"
                "func CountHits(q Box, boxes []Box) int {\n"
                "\tn := 0\n"
                "\tfor _, b := range boxes {\n"
                "\t\tif Overlaps(q, b) {\n"
                "\t\t\tn++\n"
                "\t\t}\n"
                "\t}\n"
                "\tif n < 2 {\n"
                "\t\tpanic(\"edge-touching box missed\")\n"
                "\t}\n"
                "\treturn n\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]int {\n"
                "\tq := Box{0, 0, 10, 10}\n"
                "\tboxes := []Box{{5, 5, 12, 12}, {10, 0, 15, 5}, {20, 20, 25, 25}}\n"
                "\treturn map[string]int{\"hits\": CountHits(q, boxes)}\n"
                "}"
            ),
        },
        [{"file": "w21_box.go", "old": "\treturn a.X1 < b.X2 && a.X2 > b.X1 && a.Y1 < b.Y2 && a.Y2 > b.Y1", "new": "\treturn a.X1 <= b.X2 && a.X2 >= b.X1 && a.Y1 <= b.Y2 && a.Y2 >= b.Y1"}],
        [{"file": "w21_box.go", "old": "\treturn a.X1 < b.X2 && a.X2 > b.X1 && a.Y1 < b.Y2 && a.Y2 > b.Y1", "new": "\treturn true"}],
        "Use inclusive comparisons (`<=` and `>=`) in `Overlaps` so boundary-touching boxes intersect.",
        False,
    )

    add(
        "b07", "real_git_bug_commit", "BurntSushi/toml", "go",
        "w21_entry.go", "go run w21_entry.go w21_unescape.go w21_parse.go",
        "Parses key=value pairs where value contains `=` (e.g., base64 token) via `w21_unescape.go` -> `w21_parse.go` -> `w21_entry.go`.",
        {
            "w21_unescape.go": (
                "package main\n\n"
                "import \"strings\"\n\n"
                "func SplitKV(line string) (string, string) {\n"
                "\tparts := strings.Split(line, \"=\")\n"
                "\tif len(parts) != 2 {\n"
                "\t\tpanic(\"expected exactly one equals sign\")\n"
                "\t}\n"
                "\treturn strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1])\n"
                "}\n"
            ),
            "w21_parse.go": (
                "package main\n\n"
                "func ParseLines(lines []string) map[string]string {\n"
                "\tout := map[string]string{}\n"
                "\tfor _, ln := range lines {\n"
                "\t\tk, v := SplitKV(ln)\n"
                "\t\tout[k] = v\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]string {\n"
                "\treturn ParseLines([]string{\"host = db1\", \"sig = abc==\"})\n"
                "}"
            ),
        },
        [{"file": "w21_unescape.go", "old": "\tparts := strings.Split(line, \"=\")\n\tif len(parts) != 2 {\n\t\tpanic(\"expected exactly one equals sign\")\n\t}", "new": "\tparts := strings.SplitN(line, \"=\", 2)\n\tif len(parts) != 2 {\n\t\tpanic(\"missing equals sign\")\n\t}"}],
        [{"file": "w21_unescape.go", "old": "\tparts := strings.Split(line, \"=\")\n\tif len(parts) != 2 {\n\t\tpanic(\"expected exactly one equals sign\")\n\t}", "new": "\treturn \"k\", \"bad\""}],
        "Use `strings.SplitN(line, \"=\", 2)` in `SplitKV` so values containing `=` (like `abc==`) are preserved.",
        True,
    )

    add(
        "b08", "real_git_bug_commit", "ruby/psych", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Parses YAML-style boolean scalars ensuring `'false'` parses to `false` instead of truthy string via `w21_lib/scalar.rb` -> `w21_lib/doc.rb`.",
        {
            "w21_lib/scalar.rb": (
                "module W21Scalar\n"
                "  def self.parse_bool(raw)\n"
                "    return true if raw == 'true'\n"
                "    return raw if raw == 'false'\n"
                "    nil\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/doc.rb": (
                "require_relative 'scalar'\n"
                "module W21Doc\n"
                "  def self.load_flags(pairs)\n"
                "    out = {}\n"
                "    pairs.each do |k, v|\n"
                "      b = W21Scalar.parse_bool(v)\n"
                "      raise \"expected boolean for #{k}, got #{b.class}\" unless b == true || b == false\n"
                "      out[k] = b\n"
                "    end\n"
                "    out\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/doc'\n"
                "def run_entry\n"
                "  { 'flags' => W21Doc.load_flags([['tls', 'true'], ['debug', 'false']]) }\n"
                "end"
            ),
        },
        [{"file": "w21_lib/scalar.rb", "old": "    return raw if raw == 'false'", "new": "    return false if raw == 'false'"}],
        [{"file": "w21_lib/scalar.rb", "old": "    return raw if raw == 'false'", "new": "    return true if raw == 'false'"}],
        "Return boolean `false` instead of string `raw` when `raw == 'false'` in `W21Scalar.parse_bool`.",
        False,
    )

    add(
        "b09", "real_git_bug_commit", "ruby/strscan", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Tokenizes CSV-like quoted fields handling escaped commas via `w21_lib/lexer.rb` -> `w21_lib/rows.rb`.",
        {
            "w21_lib/lexer.rb": (
                "module W21Lexer\n"
                "  def self.split_line(line)\n"
                "    line.split(',').map(&:strip)\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/rows.rb": (
                "require_relative 'lexer'\n"
                "module W21Rows\n"
                "  def self.parse_record(line)\n"
                "    cols = W21Lexer.split_line(line)\n"
                "    raise \"bad col count: #{cols.length}\" unless cols.length == 3\n"
                "    { 'id' => cols[0], 'label' => cols[1], 'val' => cols[2].to_i }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/rows'\n"
                "def run_entry\n"
                "  W21Rows.parse_record('r1, \"alpha, beta\", 42')\n"
                "end"
            ),
        },
        [{"file": "w21_lib/lexer.rb", "old": "    line.split(',').map(&:strip)", "new": "    fields = []; cur = +''; in_q = false\n    line.each_char do |ch|\n      if ch == '\"'\n        in_q = !in_q\n      elsif ch == ',' && !in_q\n        fields << cur.strip; cur = +''\n      else\n        cur << ch\n      end\n    end\n    fields << cur.strip\n    fields"}],
        [{"file": "w21_lib/lexer.rb", "old": "    line.split(',').map(&:strip)", "new": "    ['r1', 'bad', '0']"}],
        "Track quote state `in_q` in `W21Lexer.split_line` so commas inside quoted fields do not split columns.",
        True,
    )

    add(
        "b10", "real_git_bug_commit", "ToruNiina/toml11", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Trims leading and trailing whitespace from INI values without underflowing on all-space strings via `w21_trim.hpp` -> `w21_ini.hpp` -> `w21_entry.cpp`.",
        {
            "w21_trim.hpp": (
                "#pragma once\n"
                "#include <string>\n"
                "inline std::string trim_ws(const std::string& s) {\n"
                "    size_t a = s.find_first_not_of(\" \\t\");\n"
                "    size_t b = s.find_last_not_of(\" \\t\");\n"
                "    return s.substr(a, b - a + 1);\n"
                "}\n"
            ),
            "w21_ini.hpp": (
                "#pragma once\n"
                "#include \"w21_trim.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string parse_pair(const std::string& raw1, const std::string& raw2) {\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"a\\\":\\\"\" << trim_ws(raw1) << \"\\\",\\\"b\\\":\\\"\" << trim_ws(raw2) << \"\\\"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_ini.hpp\"",
                "std::string run_entry() {\n"
                "    return parse_pair(\"  ok  \", \"   \");\n"
                "}"
            ),
        },
        [{"file": "w21_trim.hpp", "old": "    size_t a = s.find_first_not_of(\" \\t\");\n    size_t b = s.find_last_not_of(\" \\t\");\n    return s.substr(a, b - a + 1);", "new": "    size_t a = s.find_first_not_of(\" \\t\");\n    if (a == std::string::npos) return \"\";\n    size_t b = s.find_last_not_of(\" \\t\");\n    return s.substr(a, b - a + 1);"}],
        [{"file": "w21_trim.hpp", "old": "    size_t a = s.find_first_not_of(\" \\t\");\n    size_t b = s.find_last_not_of(\" \\t\");\n    return s.substr(a, b - a + 1);", "new": "    return \"bad\";"}],
        "Check `a == std::string::npos` in `trim_ws` and return `\"\"` before calling `s.substr(a, ...)`.",
        True,
    )

    # =========================================================================
    # FAMILY C: multifile_draft_incomplete (10 tasks: Py 2, JS 2, Go 2, Rb 2, C++ 2)
    # =========================================================================
    add(
        "c01", "multifile_draft_incomplete", "aio-libs/aiohttp", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Parses HTTP query strings with multi-value keys into sorted lists via incomplete `w21_app/qs.py` -> `w21_app/req.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/qs.py": (
                "def parse_qs_multi(qs):\n"
                "    # Draft placeholder: split `&` and `=`, grouping repeated keys into lists\n"
                "    raise NotImplementedError('parse_qs_multi')\n"
            ),
            "w21_app/req.py": (
                "from w21_app.qs import parse_qs_multi\n"
                "def decode_request(qs):\n"
                "    d = parse_qs_multi(qs)\n"
                "    return {k: sorted(v) for k, v in sorted(d.items())}\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.req import decode_request\n"
                "def run_entry():\n"
                "    return {'params': decode_request('tag=b&page=2&tag=a')}"
            ),
        },
        [{"file": "w21_app/qs.py", "old": "    # Draft placeholder: split `&` and `=`, grouping repeated keys into lists\n    raise NotImplementedError('parse_qs_multi')", "new": "    out = {}\n    for part in qs.split('&'):\n        if not part:\n            continue\n        k, _, v = part.partition('=')\n        out.setdefault(k, []).append(v)\n    return out"}],
        [{"file": "w21_app/qs.py", "old": "    raise NotImplementedError('parse_qs_multi')", "new": "    return {}"}],
        "Implement `parse_qs_multi` to split on `&` and `=` and collect repeated keys into lists.",
        True,
    )

    add(
        "c02", "multifile_draft_incomplete", "celery/billiard", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Partitions job queue items into round-robin worker buckets via incomplete `w21_app/assign.py` -> `w21_app/pool.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/assign.py": (
                "def shard_round_robin(tasks, workers):\n"
                "    # Draft: distribute tasks[i] into bucket i % workers\n"
                "    raise NotImplementedError('shard_round_robin')\n"
            ),
            "w21_app/pool.py": (
                "from w21_app.assign import shard_round_robin\n"
                "def plan_batches(tasks, workers):\n"
                "    buckets = shard_round_robin(tasks, workers)\n"
                "    return {'worker_count': len(buckets), 'buckets': buckets}\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.pool import plan_batches\n"
                "def run_entry():\n"
                "    return plan_batches(['t0', 't1', 't2', 't3', 't4'], 3)"
            ),
        },
        [{"file": "w21_app/assign.py", "old": "    # Draft: distribute tasks[i] into bucket i % workers\n    raise NotImplementedError('shard_round_robin')", "new": "    buckets = [[] for _ in range(workers)]\n    for i, t in enumerate(tasks):\n        buckets[i % workers].append(t)\n    return buckets"}],
        [{"file": "w21_app/assign.py", "old": "    raise NotImplementedError('shard_round_robin')", "new": "    return [tasks]"}],
        "Implement `shard_round_robin` distributing `tasks[i]` into `buckets[i % workers]`.",
        False,
    )

    add(
        "c03", "multifile_draft_incomplete", "sindresorhus/boxen", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Computes box frame dimensions (innerWidth, totalWidth, totalHeight) from lines + padding via incomplete `w21_lib/metrics.cjs` -> `w21_lib/frame.cjs`.",
        {
            "w21_lib/metrics.cjs": (
                "function computeBoxMetrics(lines, pad) {\n"
                "  // Draft: innerWidth = max line length, totalWidth = innerWidth + 2*pad + 2, totalHeight = lines.length + 2\n"
                "  throw new Error('TODO: computeBoxMetrics');\n"
                "}\n"
                "module.exports = { computeBoxMetrics };\n"
            ),
            "w21_lib/frame.cjs": (
                "const { computeBoxMetrics } = require('./metrics.cjs');\n"
                "function layoutBox(text, pad) {\n"
                "  const lines = text.split('\\n');\n"
                "  return computeBoxMetrics(lines, pad);\n"
                "}\n"
                "module.exports = { layoutBox };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { layoutBox } = require('./w21_lib/frame.cjs');\n"
                "function runEntry() {\n"
                "  return layoutBox('hello\\nworldwide', 2);\n"
                "}"
            ),
        },
        [{"file": "w21_lib/metrics.cjs", "old": "  // Draft: innerWidth = max line length, totalWidth = innerWidth + 2*pad + 2, totalHeight = lines.length + 2\n  throw new Error('TODO: computeBoxMetrics');", "new": "  const innerWidth = lines.reduce((m, s) => Math.max(m, s.length), 0);\n  return { innerWidth, totalWidth: innerWidth + 2 * pad + 2, totalHeight: lines.length + 2 };"}],
        [{"file": "w21_lib/metrics.cjs", "old": "  throw new Error('TODO: computeBoxMetrics');", "new": "  return { innerWidth: 0, totalWidth: 0, totalHeight: 0 };"}],
        "Implement `computeBoxMetrics` computing `innerWidth`, `totalWidth`, and `totalHeight` from `lines` and `pad`.",
        True,
    )

    add(
        "c04", "multifile_draft_incomplete", "vercel/arg", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Parses `--key=val` and `--flag` CLI tokens plus positional args via incomplete `w21_lib/argv.cjs` -> `w21_lib/cli.cjs`.",
        {
            "w21_lib/argv.cjs": (
                "function parseFlags(argv) {\n"
                "  // Draft: parse --k=v into flags[k]=v, --flag into flags[flag]=true, else push to positional\n"
                "  throw new Error('TODO: parseFlags');\n"
                "}\n"
                "module.exports = { parseFlags };\n"
            ),
            "w21_lib/cli.cjs": (
                "const { parseFlags } = require('./argv.cjs');\n"
                "function runCli(argv) {\n"
                "  return parseFlags(argv);\n"
                "}\n"
                "module.exports = { runCli };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { runCli } = require('./w21_lib/cli.cjs');\n"
                "function runEntry() {\n"
                "  return runCli(['--port=8080', '--verbose', 'serve']);\n"
                "}"
            ),
        },
        [{"file": "w21_lib/argv.cjs", "old": "  // Draft: parse --k=v into flags[k]=v, --flag into flags[flag]=true, else push to positional\n  throw new Error('TODO: parseFlags');", "new": "  const flags = {};\n  const positional = [];\n  for (const tok of argv) {\n    if (tok.startsWith('--')) {\n      const body = tok.slice(2);\n      const eq = body.indexOf('=');\n      if (eq >= 0) flags[body.slice(0, eq)] = body.slice(eq + 1);\n      else flags[body] = true;\n    } else {\n      positional.push(tok);\n    }\n  }\n  return { flags, positional };"}],
        [{"file": "w21_lib/argv.cjs", "old": "  throw new Error('TODO: parseFlags');", "new": "  return { flags: {}, positional: [] };"}],
        "Implement `parseFlags` handling `--k=v`, boolean `--flag`, and positional arguments.",
        False,
    )

    add(
        "c05", "multifile_draft_incomplete", "urfave/cli", "go",
        "w21_entry.go", "go run w21_entry.go w21_cmd.go w21_app.go",
        "Resolves CLI subcommand aliases to canonical command names via incomplete `w21_cmd.go` -> `w21_app.go` -> `w21_entry.go`.",
        {
            "w21_cmd.go": (
                "package main\n\n"
                "type Cmd struct {\n"
                "\tName    string\n"
                "\tAliases []string\n"
                "}\n\n"
                "// Draft: return canonical Name matching query either by Name or any Alias, else \"unknown\"\n"
                "func ResolveCommand(cmds []Cmd, query string) string {\n"
                "\tpanic(\"TODO: ResolveCommand\")\n"
                "}\n"
            ),
            "w21_app.go": (
                "package main\n\n"
                "func LookupBatch(cmds []Cmd, queries []string) []string {\n"
                "\tout := make([]string, 0, len(queries))\n"
                "\tfor _, q := range queries {\n"
                "\t\tout = append(out, ResolveCommand(cmds, q))\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]interface{} {\n"
                "\tcmds := []Cmd{{Name: \"build\", Aliases: []string{\"b\", \"compile\"}}, {Name: \"test\", Aliases: []string{\"t\"}}}\n"
                "\treturn map[string]interface{}{\"resolved\": LookupBatch(cmds, []string{\"b\", \"test\", \"compile\", \"run\"})}\n"
                "}"
            ),
        },
        [{"file": "w21_cmd.go", "old": "\tpanic(\"TODO: ResolveCommand\")", "new": "\tfor _, c := range cmds {\n\t\tif c.Name == query {\n\t\t\treturn c.Name\n\t\t}\n\t\tfor _, a := range c.Aliases {\n\t\t\tif a == query {\n\t\t\t\treturn c.Name\n\t\t\t}\n\t\t}\n\t}\n\treturn \"unknown\""}],
        [{"file": "w21_cmd.go", "old": "\tpanic(\"TODO: ResolveCommand\")", "new": "\treturn \"unknown\""}],
        "Implement `ResolveCommand` matching `query` against `c.Name` and `c.Aliases`, falling back to `\"unknown\"`.",
        True,
    )

    add(
        "c06", "multifile_draft_incomplete", "charmbracelet/lipgloss", "go",
        "w21_entry.go", "go run w21_entry.go w21_pad.go w21_render.go",
        "Right-pads strings to a target display width with spaces via incomplete `w21_pad.go` -> `w21_render.go` -> `w21_entry.go`.",
        {
            "w21_pad.go": (
                "package main\n\n"
                "import \"strings\"\n\n"
                "// Draft: right-pad s with spaces to at least width w; leave unchanged if len(s) >= w\n"
                "func PadRight(s string, w int) string {\n"
                "\t_ = strings.Repeat\n"
                "\tpanic(\"TODO: PadRight\")\n"
                "}\n"
            ),
            "w21_render.go": (
                "package main\n\n"
                "func RenderCol(items []string, w int) []string {\n"
                "\tout := make([]string, 0, len(items))\n"
                "\tfor _, it := range items {\n"
                "\t\tout = append(out, PadRight(it, w))\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]interface{} {\n"
                "\treturn map[string]interface{}{\"col\": RenderCol([]string{\"ok\", \"ready\", \"status!\"}, 5)}\n"
                "}"
            ),
        },
        [{"file": "w21_pad.go", "old": "\t_ = strings.Repeat\n\tpanic(\"TODO: PadRight\")", "new": "\tif len(s) >= w {\n\t\treturn s\n\t}\n\treturn s + strings.Repeat(\" \", w-len(s))"}],
        [{"file": "w21_pad.go", "old": "\t_ = strings.Repeat\n\tpanic(\"TODO: PadRight\")", "new": "\treturn s"}],
        "Implement `PadRight` using `strings.Repeat(\" \", w - len(s))` when `len(s) < w`.",
        False,
    )

    add(
        "c07", "multifile_draft_incomplete", "ruby/stringio", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Buffers lines and slices `[start_idx, end_idx]` (inclusive, clamped) via incomplete `w21_lib/buf.rb` -> `w21_lib/pager.rb`.",
        {
            "w21_lib/buf.rb": (
                "module W21Buf\n"
                "  # Draft: split text into lines and return 0-based inclusive slice [lo..hi], clamped to valid bounds\n"
                "  def self.slice_lines(text, lo, hi)\n"
                "    raise NotImplementedError, 'slice_lines'\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/pager.rb": (
                "require_relative 'buf'\n"
                "module W21Pager\n"
                "  def self.window(text, lo, hi)\n"
                "    lines = W21Buf.slice_lines(text, lo, hi)\n"
                "    { 'count' => lines.length, 'lines' => lines }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/pager'\n"
                "def run_entry\n"
                "  W21Pager.window(\"l0\\nl1\\nl2\\nl3\", 1, 2)\n"
                "end"
            ),
        },
        [{"file": "w21_lib/buf.rb", "old": "    raise NotImplementedError, 'slice_lines'", "new": "    arr = text.split(\"\\n\")\n    a = [lo, 0].max\n    b = [hi, arr.length - 1].min\n    return [] if a > b\n    arr[a..b]"}],
        [{"file": "w21_lib/buf.rb", "old": "    raise NotImplementedError, 'slice_lines'", "new": "    []"}],
        "Implement `W21Buf.slice_lines` splitting lines and returning clamped inclusive range `arr[a..b]`.",
        True,
    )

    add(
        "c08", "multifile_draft_incomplete", "ruby/base64", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Encodes and decodes URL-safe base64 without padding via incomplete `w21_lib/codec.rb` -> `w21_lib/token.rb`.",
        {
            "w21_lib/codec.rb": (
                "require 'base64'\n"
                "module W21Codec\n"
                "  # Draft: encode s with Base64.urlsafe_encode64(..., padding: false)\n"
                "  def self.encode_nopad(s)\n"
                "    raise NotImplementedError, 'encode_nopad'\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/token.rb": (
                "require_relative 'codec'\n"
                "module W21Token\n"
                "  def self.make_pair(a, b)\n"
                "    { 'token' => \"#{W21Codec.encode_nopad(a)}.#{W21Codec.encode_nopad(b)}\" }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/token'\n"
                "def run_entry\n"
                "  W21Token.make_pair('hdr', 'body1')\n"
                "end"
            ),
        },
        [{"file": "w21_lib/codec.rb", "old": "    raise NotImplementedError, 'encode_nopad'", "new": "    Base64.urlsafe_encode64(s, padding: false)"}],
        [{"file": "w21_lib/codec.rb", "old": "    raise NotImplementedError, 'encode_nopad'", "new": "    s"}],
        "Implement `W21Codec.encode_nopad` via `Base64.urlsafe_encode64(s, padding: false)`.",
        False,
    )

    add(
        "c09", "multifile_draft_incomplete", "doctest/doctest", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Computes integer dot product of two vectors via incomplete `w21_math.hpp` -> `w21_runner.hpp` -> `w21_entry.cpp`.",
        {
            "w21_math.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <stdexcept>\n"
                "// Draft: return sum of a[i]*b[i] for i < min(a.size(), b.size())\n"
                "inline int dot_prod(const std::vector<int>& a, const std::vector<int>& b) {\n"
                "    throw std::runtime_error(\"TODO: dot_prod\");\n"
                "}\n"
            ),
            "w21_runner.hpp": (
                "#pragma once\n"
                "#include \"w21_math.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string eval_dots() {\n"
                "    int d1 = dot_prod({1, 2, 3}, {4, 5, 6});\n"
                "    int d2 = dot_prod({2, 3}, {5, 7, 9});\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"d1\\\":\" << d1 << \",\\\"d2\\\":\" << d2 << \"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_runner.hpp\"",
                "std::string run_entry() { return eval_dots(); }"
            ),
        },
        [{"file": "w21_math.hpp", "old": "    throw std::runtime_error(\"TODO: dot_prod\");", "new": "    size_t n = a.size() < b.size() ? a.size() : b.size();\n    int acc = 0;\n    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];\n    return acc;"}],
        [{"file": "w21_math.hpp", "old": "    throw std::runtime_error(\"TODO: dot_prod\");", "new": "    return 0;"}],
        "Implement `dot_prod` accumulating `a[i] * b[i]` up to `min(a.size(), b.size())`.",
        True,
    )

    add(
        "c10", "multifile_draft_incomplete", "tcbrindle/Flux", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Runs sliding-window sum of window size `k` over a sequence via incomplete `w21_win.hpp` -> `w21_pipe.hpp` -> `w21_entry.cpp`.",
        {
            "w21_win.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <stdexcept>\n"
                "// Draft: return sums of every contiguous length-k subarray; empty if k <= 0 or k > v.size()\n"
                "inline std::vector<int> window_sums(const std::vector<int>& v, size_t k) {\n"
                "    throw std::runtime_error(\"TODO: window_sums\");\n"
                "}\n"
            ),
            "w21_pipe.hpp": (
                "#pragma once\n"
                "#include \"w21_win.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string run_windows() {\n"
                "    auto ws = window_sums({1, 3, 5, 2, 4}, 3);\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"windows\\\":[\";\n"
                "    for (size_t i = 0; i < ws.size(); ++i) {\n"
                "        if (i > 0) os << \",\";\n"
                "        os << ws[i];\n"
                "    }\n"
                "    os << \"]}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_pipe.hpp\"",
                "std::string run_entry() { return run_windows(); }"
            ),
        },
        [{"file": "w21_win.hpp", "old": "    throw std::runtime_error(\"TODO: window_sums\");", "new": "    std::vector<int> out;\n    if (k == 0 || k > v.size()) return out;\n    for (size_t i = 0; i + k <= v.size(); ++i) {\n        int s = 0;\n        for (size_t j = 0; j < k; ++j) s += v[i + j];\n        out.push_back(s);\n    }\n    return out;"}],
        [{"file": "w21_win.hpp", "old": "    throw std::runtime_error(\"TODO: window_sums\");", "new": "    return {0};"}],
        "Implement `window_sums` computing contiguous length-`k` subarray sums.",
        False,
    )

    # =========================================================================
    # FAMILY D: stateful_host_fault_world (10 tasks: Py 2, JS 2, Go 1, Rb 2, C++ 3)
    # =========================================================================
    add(
        "d01", "stateful_host_fault_world", "dbcli/mycli", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Loads optional user rc JSON (`state/user.json`, absent on disk) merged over `state/base.json` via `w21_app/rc.py` -> `w21_app/env.py`.",
        {
            "state/base.json": "{\"pager\": \"less\", \"timing\": true}\n",
            "w21_app/__init__.py": "",
            "w21_app/rc.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def read_json_optional(path):\n"
                "    return json.loads(Path(path).read_text(encoding='utf-8'))\n"
            ),
            "w21_app/env.py": (
                "from w21_app.rc import read_json_optional\n"
                "def load_rc(base_path, user_path):\n"
                "    cfg = read_json_optional(base_path)\n"
                "    cfg.update(read_json_optional(user_path))\n"
                "    return cfg\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.env import load_rc\n"
                "def run_entry():\n"
                "    return {'rc': load_rc('state/base.json', 'state/user.json')}"
            ),
        },
        [{"file": "w21_app/rc.py", "old": "    return json.loads(Path(path).read_text(encoding='utf-8'))", "new": "    p = Path(path)\n    if not p.is_file():\n        return {}\n    return json.loads(p.read_text(encoding='utf-8'))"}],
        [{"file": "w21_app/rc.py", "old": "    return json.loads(Path(path).read_text(encoding='utf-8'))", "new": "    return {'pager': 'none'}"}],
        "Check `p.is_file()` in `read_json_optional` and return `{}` when optional `state/user.json` is absent.",
        True,
    )

    add(
        "d02", "stateful_host_fault_world", "kvesteri/validators", "python",
        "w21_entry.py", "python3 w21_entry.py",
        "Writes audit report to nested path `artifacts/reports/check.json` whose parent directories do not yet exist via `w21_app/store.py` -> `w21_app/audit.py`.",
        {
            "w21_app/__init__.py": "",
            "w21_app/store.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def save_json(path, obj):\n"
                "    p = Path(path)\n"
                "    p.write_text(json.dumps(obj, sort_keys=True), encoding='utf-8')\n"
                "    return json.loads(p.read_text(encoding='utf-8'))\n"
            ),
            "w21_app/audit.py": (
                "from w21_app.store import save_json\n"
                "def persist_check(name, ok):\n"
                "    return save_json('artifacts/reports/check.json', {'name': name, 'ok': ok})\n"
            ),
            "w21_entry.py": _py_entry(
                "from w21_app.audit import persist_check\n"
                "def run_entry():\n"
                "    return persist_check('url_check', True)"
            ),
        },
        [{"file": "w21_app/store.py", "old": "    p = Path(path)\n    p.write_text(", "new": "    p = Path(path)\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text("}],
        [{"file": "w21_app/store.py", "old": "    p.write_text(json.dumps(obj, sort_keys=True), encoding='utf-8')\n    return json.loads(p.read_text(encoding='utf-8'))", "new": "    return {'name': 'bad', 'ok': False}"}],
        "Create missing parent directories with `p.parent.mkdir(parents=True, exist_ok=True)` before `p.write_text`.",
        False,
    )

    add(
        "d03", "stateful_host_fault_world", "cheeriojs/cheerio", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Reads cached snapshot `cache/dom.json` (corrupt/truncated JSON on disk) and falls back to clean default state via `w21_lib/cache.cjs` -> `w21_lib/loader.cjs`.",
        {
            "cache/dom.json": "{\"nodes\": [1, 2",
            "w21_lib/cache.cjs": (
                "const fs = require('fs');\n"
                "function loadCache(path, fallback) {\n"
                "  const raw = fs.readFileSync(path, 'utf8');\n"
                "  return JSON.parse(raw);\n"
                "}\n"
                "module.exports = { loadCache };\n"
            ),
            "w21_lib/loader.cjs": (
                "const { loadCache } = require('./cache.cjs');\n"
                "function bootDom() {\n"
                "  return loadCache('cache/dom.json', { nodes: [], recovered: true });\n"
                "}\n"
                "module.exports = { bootDom };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { bootDom } = require('./w21_lib/loader.cjs');\n"
                "function runEntry() { return bootDom(); }"
            ),
        },
        [{"file": "w21_lib/cache.cjs", "old": "  const raw = fs.readFileSync(path, 'utf8');\n  return JSON.parse(raw);", "new": "  try {\n    const raw = fs.readFileSync(path, 'utf8');\n    return JSON.parse(raw);\n  } catch (_) {\n    return fallback;\n  }"}],
        [{"file": "w21_lib/cache.cjs", "old": "  const raw = fs.readFileSync(path, 'utf8');\n  return JSON.parse(raw);", "new": "  return { nodes: [99], recovered: false };"}],
        "Wrap `fs.readFileSync` + `JSON.parse` in `try/catch` inside `loadCache` so corrupt JSON returns `fallback`.",
        True,
    )

    add(
        "d04", "stateful_host_fault_world", "eemeli/yaml", "javascript",
        "w21_entry.cjs", "node w21_entry.cjs",
        "Writes serialized output to nested directory `out/build/config.txt` when `out/build` is absent via `w21_lib/io.cjs` -> `w21_lib/emit.cjs`.",
        {
            "w21_lib/io.cjs": (
                "const fs = require('fs');\n"
                "const path = require('path');\n"
                "function writeAndVerify(filePath, text) {\n"
                "  fs.writeFileSync(filePath, text, 'utf8');\n"
                "  return fs.readFileSync(filePath, 'utf8');\n"
                "}\n"
                "module.exports = { writeAndVerify };\n"
            ),
            "w21_lib/emit.cjs": (
                "const { writeAndVerify } = require('./io.cjs');\n"
                "function emitConfig() {\n"
                "  const body = writeAndVerify('out/build/config.txt', 'mode=prod');\n"
                "  return { written: body };\n"
                "}\n"
                "module.exports = { emitConfig };\n"
            ),
            "w21_entry.cjs": _js_entry(
                "const { emitConfig } = require('./w21_lib/emit.cjs');\n"
                "function runEntry() { return emitConfig(); }"
            ),
        },
        [{"file": "w21_lib/io.cjs", "old": "  fs.writeFileSync(filePath, text, 'utf8');", "new": "  fs.mkdirSync(path.dirname(filePath), { recursive: true });\n  fs.writeFileSync(filePath, text, 'utf8');"}],
        [{"file": "w21_lib/io.cjs", "old": "  fs.writeFileSync(filePath, text, 'utf8');\n  return fs.readFileSync(filePath, 'utf8');", "new": "  return 'bad';"}],
        "Call `fs.mkdirSync(path.dirname(filePath), { recursive: true })` before `fs.writeFileSync`.",
        False,
    )

    add(
        "d05", "stateful_host_fault_world", "jedib0t/go-pretty", "go",
        "w21_entry.go", "go run w21_entry.go w21_env.go w21_cfg.go",
        "Reads optional integer `W21_MAX_ROWS` from environment (unset or empty) with default `25` via `w21_env.go` -> `w21_cfg.go` -> `w21_entry.go`.",
        {
            "w21_env.go": (
                "package main\n\n"
                "import (\n"
                "\t\"os\"\n"
                "\t\"strconv\"\n"
                ")\n\n"
                "func EnvInt(name string, def int) int {\n"
                "\traw := os.Getenv(name)\n"
                "\tv, err := strconv.Atoi(raw)\n"
                "\tif err != nil {\n"
                "\t\tpanic(err)\n"
                "\t}\n"
                "\treturn v\n"
                "}\n"
            ),
            "w21_cfg.go": (
                "package main\n\n"
                "func TableLimits() map[string]int {\n"
                "\treturn map[string]int{\"max_rows\": EnvInt(\"W21_MAX_ROWS\", 25)}\n"
                "}\n"
            ),
            "w21_entry.go": _go_entry(
                "func runEntry() map[string]int { return TableLimits() }"
            ),
        },
        [{"file": "w21_env.go", "old": "\tv, err := strconv.Atoi(raw)\n\tif err != nil {\n\t\tpanic(err)\n\t}", "new": "\tif raw == \"\" {\n\t\treturn def\n\t}\n\tv, err := strconv.Atoi(raw)\n\tif err != nil {\n\t\treturn def\n\t}"}],
        [{"file": "w21_env.go", "old": "\tif err != nil {\n\t\tpanic(err)\n\t}", "new": "\tif err != nil {\n\t\treturn -1\n\t}"}],
        "Return `def` in `EnvInt` when environment variable is unset/empty or non-integer instead of panicking.",
        True,
    )

    add(
        "d06", "stateful_host_fault_world", "ruby/pathname", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Persists snapshot file to nested `data/snap/state.txt` whose parent dirs are missing via `w21_lib/fs.rb` -> `w21_lib/snap.rb`.",
        {
            "w21_lib/fs.rb": (
                "require 'fileutils'\n"
                "module W21FS\n"
                "  def self.write_text(path, text)\n"
                "    File.write(path, text)\n"
                "    File.read(path)\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/snap.rb": (
                "require_relative 'fs'\n"
                "module W21Snap\n"
                "  def self.save\n"
                "    { 'snap' => W21FS.write_text('data/snap/state.txt', 'ok-v1') }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/snap'\n"
                "def run_entry; W21Snap.save; end"
            ),
        },
        [{"file": "w21_lib/fs.rb", "old": "    File.write(path, text)", "new": "    FileUtils.mkdir_p(File.dirname(path))\n    File.write(path, text)"}],
        [{"file": "w21_lib/fs.rb", "old": "    File.write(path, text)\n    File.read(path)", "new": "    'bad'"}],
        "Create parent directories via `FileUtils.mkdir_p(File.dirname(path))` before `File.write`.",
        False,
    )

    add(
        "d07", "stateful_host_fault_world", "ruby/tempfile", "ruby",
        "w21_entry.rb", "ruby w21_entry.rb",
        "Reads optional seed tag from `run_state/seed.txt` (absent on fresh startup, defaulting to `'init'`) and writes `run_state/status.txt` via `w21_lib/counter.rb` -> `w21_lib/boot.rb`.",
        {
            "w21_lib/counter.rb": (
                "require 'fileutils'\n"
                "module W21Counter\n"
                "  def self.boot_tag(seed_path, out_path)\n"
                "    seed = File.read(seed_path).strip\n"
                "    tag = \"#{seed}-ok\"\n"
                "    FileUtils.mkdir_p(File.dirname(out_path))\n"
                "    File.write(out_path, tag)\n"
                "    File.read(out_path)\n"
                "  end\n"
                "end\n"
            ),
            "w21_lib/boot.rb": (
                "require_relative 'counter'\n"
                "module W21Boot\n"
                "  def self.init\n"
                "    { 'tag' => W21Counter.boot_tag('run_state/seed.txt', 'run_state/status.txt') }\n"
                "  end\n"
                "end\n"
            ),
            "w21_entry.rb": _rb_entry(
                "require_relative 'w21_lib/boot'\n"
                "def run_entry; W21Boot.init; end"
            ),
        },
        [{"file": "w21_lib/counter.rb", "old": "    seed = File.read(seed_path).strip", "new": "    seed = File.exist?(seed_path) ? File.read(seed_path).strip : 'init'"}],
        [{"file": "w21_lib/counter.rb", "old": "    seed = File.read(seed_path).strip", "new": "    seed = 'wrong'"}],
        "Default missing seed file to `'init'` using `File.exist?(seed_path)` before `File.read`.",
        True,
    )

    add(
        "d08", "stateful_host_fault_world", "mapbox/variant", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Loads optional threshold from `cfg/limit.txt` (missing on disk) defaulting to `10` via `w21_disk.hpp` -> `w21_policy.hpp` -> `w21_entry.cpp`.",
        {
            "w21_disk.hpp": (
                "#pragma once\n"
                "#include <fstream>\n"
                "#include <stdexcept>\n"
                "#include <string>\n"
                "inline int read_int_or_default(const std::string& path, int def_val) {\n"
                "    std::ifstream in(path);\n"
                "    if (!in.is_open()) throw std::runtime_error(\"missing file: \" + path);\n"
                "    int x = def_val;\n"
                "    if (!(in >> x)) return def_val;\n"
                "    return x;\n"
                "}\n"
            ),
            "w21_policy.hpp": (
                "#pragma once\n"
                "#include \"w21_disk.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string load_policy() {\n"
                "    int lim = read_int_or_default(\"cfg/limit.txt\", 10);\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"limit\\\":\" << lim << \"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_policy.hpp\"",
                "std::string run_entry() { return load_policy(); }"
            ),
        },
        [{"file": "w21_disk.hpp", "old": "    if (!in.is_open()) throw std::runtime_error(\"missing file: \" + path);", "new": "    if (!in.is_open()) return def_val;"}],
        [{"file": "w21_disk.hpp", "old": "    if (!in.is_open()) throw std::runtime_error(\"missing file: \" + path);", "new": "    if (!in.is_open()) return -1;"}],
        "Return `def_val` instead of throwing when optional file `cfg/limit.txt` is missing in `read_int_or_default`.",
        False,
    )

    add(
        "d09", "stateful_host_fault_world", "TartanLlama/expected", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Reads `W21_POOL_SIZE` env var (unset, so `std::getenv` returns `nullptr`) defaulting to `4` via `w21_env.hpp` -> `w21_pool.hpp` -> `w21_entry.cpp`.",
        {
            "w21_env.hpp": (
                "#pragma once\n"
                "#include <cstdlib>\n"
                "#include <string>\n"
                "inline int env_pool_size(const char* key, int def_val) {\n"
                "    std::string val(std::getenv(key));\n"
                "    return val.empty() ? def_val : std::stoi(val);\n"
                "}\n"
            ),
            "w21_pool.hpp": (
                "#pragma once\n"
                "#include \"w21_env.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string pool_info() {\n"
                "    int sz = env_pool_size(\"W21_POOL_SIZE\", 4);\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"pool_size\\\":\" << sz << \"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_pool.hpp\"",
                "std::string run_entry() { return pool_info(); }"
            ),
        },
        [{"file": "w21_env.hpp", "old": "    std::string val(std::getenv(key));\n    return val.empty() ? def_val : std::stoi(val);", "new": "    const char* raw = std::getenv(key);\n    if (!raw || raw[0] == '\\0') return def_val;\n    return std::stoi(raw);"}],
        [{"file": "w21_env.hpp", "old": "    std::string val(std::getenv(key));\n    return val.empty() ? def_val : std::stoi(val);", "new": "    return 0;"}],
        "Check `const char* raw = std::getenv(key)` for `nullptr` before constructing `std::string`.",
        True,
    )

    add(
        "d10", "stateful_host_fault_world", "gsl-lite/gsl-lite", "cpp",
        "w21_entry.cpp", "g++ -std=c++17 -I. w21_entry.cpp -o w21_entry && ./w21_entry",
        "Persists checkpoint token to nested path `state/ckpt/token.txt` when parent dirs do not exist via `w21_ckpt.hpp` -> `w21_mgr.hpp` -> `w21_entry.cpp`.",
        {
            "w21_ckpt.hpp": (
                "#pragma once\n"
                "#include <filesystem>\n"
                "#include <fstream>\n"
                "#include <stdexcept>\n"
                "#include <string>\n"
                "inline std::string save_token(const std::string& p, const std::string& tok) {\n"
                "    std::ofstream out(p);\n"
                "    if (!out.is_open()) throw std::runtime_error(\"cannot open \" + p);\n"
                "    out << tok;\n"
                "    out.close();\n"
                "    std::ifstream in(p);\n"
                "    std::string got;\n"
                "    in >> got;\n"
                "    return got;\n"
                "}\n"
            ),
            "w21_mgr.hpp": (
                "#pragma once\n"
                "#include \"w21_ckpt.hpp\"\n"
                "#include <sstream>\n"
                "inline std::string run_ckpt() {\n"
                "    std::string saved = save_token(\"state/ckpt/token.txt\", \"ready42\");\n"
                "    std::ostringstream os;\n"
                "    os << \"{\\\"saved\\\":\\\"\" << saved << \"\\\"}\";\n"
                "    return os.str();\n"
                "}\n"
            ),
            "w21_entry.cpp": _cpp_entry(
                "#include \"w21_mgr.hpp\"",
                "std::string run_entry() { return run_ckpt(); }"
            ),
        },
        [{"file": "w21_ckpt.hpp", "old": "    std::ofstream out(p);", "new": "    std::filesystem::path fp(p);\n    if (fp.has_parent_path()) std::filesystem::create_directories(fp.parent_path());\n    std::ofstream out(p);"}],
        [{"file": "w21_ckpt.hpp", "old": "    std::ofstream out(p);\n    if (!out.is_open()) throw std::runtime_error(\"cannot open \" + p);\n    out << tok;\n    out.close();\n    std::ifstream in(p);\n    std::string got;\n    in >> got;\n    return got;", "new": "    return \"wrong\";"}],
        "Call `std::filesystem::create_directories(fp.parent_path())` before opening `std::ofstream`.",
        True,
    )

    return specs


def _run_entry_in_dir(ws: Path, entry_cmd: str) -> tuple[int, str, str]:
    p = subprocess.run(
        ["bash", "-lc", entry_cmd],
        cwd=str(ws),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        stdin=subprocess.DEVNULL,
    )
    return p.returncode, p.stdout, p.stderr


def _build_one_task(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    code = spec["code"]
    fam = spec["family"]
    repo_slug = spec["repo_slug"]
    lang = spec["language"]
    slug_safe = repo_slug.lower().replace("/", "-").replace(".", "-")
    tid = f"w21b-{code}-{lang[:3]}-{slug_safe}"

    with sparse_clone_repo(repo_slug) as (repo_dir, sha, lic):
        upstream_files = select_upstream_files(
            repo_dir,
            min_files=6,
            max_files=16,
            max_file_bytes=22_000,
            max_total_bytes=140_000,
        )
        if not upstream_files:
            for p in sorted(repo_dir.rglob("*")):
                if p.is_file() and ".git" not in p.parts and p.stat().st_size <= 22_000:
                    rel = p.relative_to(repo_dir).as_posix()
                    try:
                        upstream_files[rel] = p.read_bytes()
                    except Exception:
                        continue
                    if len(upstream_files) >= 10:
                        break
        upstream_count = len(upstream_files)

    ws_files: dict[str, bytes | str] = dict(upstream_files)
    for rel, content in spec["app_files"].items():
        ws_files[rel] = content

    # Verify BEFORE patch crashes/fails and AFTER gold patch passes natively!
    with tempfile.TemporaryDirectory(prefix="w21b_probe_") as td:
        ws = Path(td) / "repo_bug"
        for rel, content in ws_files.items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                fp.write_bytes(content)
            else:
                fp.write_text(content, encoding="utf-8")

        rc_bug, out_bug, err_bug = _run_entry_in_dir(ws, spec["entry_cmd"])
        if rc_bug == 0:
            raise RuntimeError(f"{tid}: buggy workspace unexpectedly exited 0! stdout={out_bug[:200]}")

        ws_gold = Path(td) / "repo_gold"
        for rel, content in ws_files.items():
            fp = ws_gold / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                fp.write_bytes(content)
            else:
                fp.write_text(content, encoding="utf-8")
        for ed in spec["gold_edits"]:
            fp = ws_gold / ed["file"]
            txt = fp.read_text(encoding="utf-8")
            assert ed["old"] in txt, f"{tid}: gold old snippet missing in {ed['file']}"
            fp.write_text(txt.replace(ed["old"], ed["new"], 1), encoding="utf-8")

        rc_gold, out_gold, err_gold = _run_entry_in_dir(ws_gold, spec["entry_cmd"])
        if rc_gold != 0:
            raise RuntimeError(f"{tid}: GOLD workspace failed rc={rc_gold}: stderr={err_gold[:300]}")
        expected_out = json.loads(out_gold.strip().splitlines()[-1])
        assert expected_out.get("status") == "ok" and expected_out.get("exit_code") == 0

    neg_out = {"status": "error", "exit_code": 1, "error_type": "WrongOutput", "payload": None}

    tar_path = OUT_DIR / "workspaces" / f"{tid}.tar.gz"
    tar_rel = tar_path.relative_to(REPO_ROOT).as_posix()
    tar_sha, file_count, total_bytes = write_workspace_tar_gz(tar_path, ws_files)

    hidden_script = make_hidden_verifier_script(
        entry_cmd=spec["entry_cmd"],
        expected_output=expected_out,
        is_family_e=False,
    )

    sys_prompt = NEUTRAL_VLOOP_SYSTEM
    user_prompt = build_neutral_user_prompt(
        repo_name=repo_slug,
        language=lang,
        file_count=file_count,
        entry_command=spec["entry_cmd"],
        input_summary=spec["input_summary"],
        mode="vloop",
    )
    leaks = check_prompt_neutrality(sys_prompt + "\n" + user_prompt)
    if leaks:
        raise RuntimeError(f"{tid}: prompt neutrality leak: {leaks}")

    verifier: dict[str, Any] = {
        "kind": "large_repo_bugfix",
        "workspace_tar_gz": tar_rel,
        "entry_file": spec["entry_file"],
        "entry_command": spec["entry_cmd"],
        "input_summary": spec["input_summary"],
        "output_schema": UNIFORM_OUTPUT_SCHEMA,
        "test_cmd": spec["entry_cmd"],
        "hidden_test_cmd": "python3 _brb_hidden_verify.py",
        "hidden_files": {"_brb_hidden_verify.py": hidden_script},
        "timeout_s": 30.0,
        "forbid_test_edits": True,
        "forbidden_edit_paths": [spec["entry_file"]],
        "target_files": spec["target_files"],
        "gold_edits": spec["gold_edits"],
        "neg_edits": spec["neg_edits"],
        "expected_direct_output": expected_out,
        "neg_direct_output": neg_out,
    }

    oss_url = f"https://github.com/{repo_slug}"
    row: dict[str, Any] = {
        "id": tid,
        "task_id": tid,
        "schema": "lm-exe-large-repo/v1",
        "split": "train",
        "track": "wave21b_bold_patch_vloop",
        "subtrack": fam,
        "operator": "bold_multifile_heal",
        "bug_family": fam,
        "env_type": "LargeRepoExecLoopEnv",
        "lineage": LINEAGE,
        "language": lang,
        "source_language": lang,
        "oss_repo": oss_url,
        "repo_url": oss_url,
        "repo_slug": repo_slug,
        "oss_commit": sha,
        "commit_sha": sha,
        "oss_license": lic,
        "license": lic,
        "file_paths": sorted(ws_files.keys())[:20],
        "file_count": file_count,
        "upstream_file_count": upstream_count,
        "workspace_bytes": total_bytes,
        "workspace_tar_sha256": tar_sha,
        "classical_native_pass": False,
        "classical_exit_code": int(rc_bug),
        "classical_error_type": (err_bug.strip().splitlines()[-1] if err_bug.strip() else "RuntimeError")[:120],
        "prompt": user_prompt,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "metadata": {
            "pillar": "wave21b_bold_multifile_patch",
            "mode": "bugfix",
            "bug_family": fam,
            "oss_repo": oss_url,
            "repo_slug": repo_slug,
            "oss_commit": sha,
            "oss_license": lic,
            "upstream_file_count": upstream_count,
        },
        "verifier": verifier,
    }

    assert classify_interactive_env(row) == "large_repo_loop"

    # Live verify: classical FAIL + exec_and_patch GOLD/NEG
    cls_res = run_native_hidden_verifier(row, edits=None)
    assert not cls_res["passed"], f"{tid}: classical native unexpectedly passed"

    gold_json = json.dumps(expected_out, separators=(",", ":"), sort_keys=True)
    eg = grade_exec_and_patch(row, json.dumps({"edits": spec["gold_edits"], "output": expected_out}))
    en = grade_exec_and_patch(row, json.dumps({"edits": spec["neg_edits"], "output": neg_out}))
    assert eg["passed"] and eg["joint_pass"] and not en["passed"], f"{tid}: exec_and_patch check failed: eg={eg} en={en}"

    # Capture genuine live 4- or 5-turn LargeRepoExecLoopEnv trajectory (ZERO 2-turn shortcuts!)
    # Turn 1: repo.read entry file
    # Turn 2: repo.read cross-file helper modules
    # Turn 3: repo.edit minimal patch
    # Turn 4 (if re_read_verify): repo.read patched file to verify diff
    # Final turn: submit exact verified JSON envelope
    helper_files = [
        p for p in sorted(spec["app_files"].keys())
        if p != spec["entry_file"] and not p.endswith("__init__.py")
    ]
    assert len(helper_files) >= 2, f"{tid}: expected >=2 cross-file modules, got {helper_files}"

    with LargeRepoExecLoopEnv(row, max_turns=8) as env:
        env.reset()
        init_msgs = list(env.messages)

        # Turn 1: read entry file
        t1_think = f"Read the entry point `{spec['entry_file']}` first to see the concrete invocation and imported modules."
        t1_call = "<tool_call>" + json.dumps(
            {"name": "repo.read", "arguments": {"path": spec["entry_file"], "start_line": 1, "end_line": 120}},
            separators=(",", ":"),
        ) + "</tool_call>"
        r1 = env.step(t1_call, thinking=t1_think)
        assert not r1.done and r1.tool_result.get("ok"), f"{tid}: Turn 1 repo.read failed: {r1.tool_result}"

        # Turn 2: batch-read cross-file helper modules
        t2_think = f"Inspect the cross-file modules ({', '.join(helper_files[:4])}) to trace dataflow and pinpoint the root defect."
        t2_call = "<tool_call>" + json.dumps(
            {
                "name": "repo.read",
                "arguments": {"requests": [{"path": p, "start_line": 1, "end_line": 120} for p in helper_files[:4]]},
            },
            separators=(",", ":"),
        ) + "</tool_call>"
        r2 = env.step(t2_call, thinking=t2_think)
        assert not r2.done and r2.tool_result.get("ok"), f"{tid}: Turn 2 cross-file repo.read failed: {r2.tool_result}"

        # Turn 3: apply verified repo.edit patch
        ed0 = spec["gold_edits"][0]
        t3_think = f"Root cause located in `{ed0['file']}`: {spec['diag_summary']} Apply the minimal patch via `repo.edit`."
        if len(spec["gold_edits"]) == 1:
            t3_call = "<tool_call>" + json.dumps(
                {"name": "repo.edit", "arguments": {"path": ed0["file"], "old": ed0["old"], "new": ed0["new"]}},
                separators=(",", ":"),
            ) + "</tool_call>"
        else:
            t3_call = "<tool_call>" + json.dumps(
                {"name": "repo.edit", "arguments": {"edits": spec["gold_edits"]}},
                separators=(",", ":"),
            ) + "</tool_call>"
        r3 = env.step(t3_call, thinking=t3_think)
        assert not r3.done and r3.tool_result.get("ok"), f"{tid}: Turn 3 repo.edit failed: {r3.tool_result}"

        traj_msgs: list[dict[str, Any]] = [
            *init_msgs,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
            r1.observation_message,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
            r2.observation_message,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
            r3.observation_message,
        ]

        if spec["re_read_verify"]:
            t4_think = f"Re-read `{ed0['file']}` after applying the patch to confirm the healed control flow on the concrete inputs."
            t4_call = "<tool_call>" + json.dumps(
                {"name": "repo.read", "arguments": {"path": ed0["file"], "start_line": 1, "end_line": 120}},
                separators=(",", ":"),
            ) + "</tool_call>"
            r4 = env.step(t4_call, thinking=t4_think)
            assert not r4.done and r4.tool_result.get("ok"), f"{tid}: Turn 4 re-read failed: {r4.tool_result}"
            traj_msgs.extend([
                {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_call}]},
                r4.observation_message,
            ])
            n_turns = 5
            t_final_think = "Patched file verified cleanly on disk; submit the exact semantic output JSON envelope."
        else:
            n_turns = 4
            t_final_think = "Minimal patch applied cleanly; submit the exact verified semantic output JSON envelope."

        t_final_vis = f"```json\n{gold_json}\n```"
        r_final = env.step(t_final_vis, thinking=t_final_think)
        assert r_final.done and r_final.passed, f"{tid}: final bugfix env verification failed: {r_final}"
        traj_msgs.append({
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": t_final_think}, {"type": "text", "text": t_final_vis}],
        })

    # Verify zero line repetition across assistant messages
    for m in traj_msgs:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    txt = part.get("thinking") or part.get("text") or ""
                    assert check_text_max_repeated_line(txt) <= 1, f"{tid}: repeated line in teacher_ll"

    teacher_row = {
        "id": f"w21b_ll_{tid}",
        "task_id": tid,
        "split": "train",
        "track": "wave21b_bold_patch_ll",
        "subtrack": f"{fam}_{n_turns}turn",
        "operator": "bold_multifile_heal",
        "bug_family": fam,
        "env_type": "LargeRepoExecLoopEnv",
        "lineage": LINEAGE,
        "language": lang,
        "oss_repo": oss_url,
        "repo_url": oss_url,
        "repo_slug": repo_slug,
        "oss_commit": sha,
        "commit_sha": sha,
        "oss_license": lic,
        "license": lic,
        "turns": n_turns,
        "passed": True,
        "score": 1.0,
        "messages": traj_msgs,
    }
    return row, teacher_row


def build_wave21b() -> dict[str, Any]:
    specs = _build_specs()
    assert len(specs) == 40, f"Expected 40 specs, got {len(specs)}"

    heldout = union_ledger(load_heldout_ledger())["repos"]
    prior = load_all_prior_waves_ledger()["repos"]
    seen: set[str] = set()
    for s in specs:
        assert s["family"] != "unhinted_adversarial_no_overheal", "Family E forbidden!"
        nr = norm_repo(s["repo_slug"])
        assert nr not in seen, f"Duplicate Wave 21B repo: {s['repo_slug']}"
        assert nr not in heldout, f"Held-out repo overlap: {s['repo_slug']}"
        assert nr not in prior, f"Prior wave repo overlap: {s['repo_slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()

    for i, sp in enumerate(specs, start=1):
        print(f"[Wave21B {i:02d}/40] Cloning & verifying {sp['repo_slug']} ({sp['family']}, {sp['language']})...", flush=True)
        row, trow = _build_one_task(sp)
        vloop_rows.append(row)
        teacher_rows.append(trow)
        fam_counts[sp["family"]] += 1
        lang_counts[sp["language"]] += 1
        turn_counts[trow["turns"]] += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave21b_bold_patch_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave21b_bold_patch_ll.jsonl", teacher_rows)

    summary = {
        "pillar": "wave21b_bold_multifile_patch",
        "total_tasks": len(vloop_rows),
        "unique_oss_repos": len(seen),
        "family_e_count": 0,
        "direct_exec_count": 0,
        "by_family": dict(sorted(fam_counts.items())),
        "by_language": dict(sorted(lang_counts.items())),
        "by_turns": dict(sorted(turn_counts.items())),
        "teacher_ll_rows": len(teacher_rows),
    }
    print("[Wave21B] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave21b()
