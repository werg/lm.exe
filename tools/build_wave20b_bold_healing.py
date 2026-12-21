#!/usr/bin/env python3
"""Wave 20B — Bold Multi-File Semantic Healing (`wave20b_bold_healing`).

Builds 44 fresh, zero-contamination, train-only real-OSS multi-file healing tasks:
  - 11 `deep_crossfile_crash`
  - 11 `real_git_bug_commit`
  - 11 `multifile_draft_incomplete`
  - 11 `stateful_host_fault_world`
  - ZERO conservative Family-E (`unhinted_adversarial_no_overheal`) refusals!

44 distinct pinned-SHA real-OSS GitHub repositories across Python, JS/Node, Ruby, and Go,
strictly disjoint from BugResilienceBench v2 & v1, PromptableSoftwareBench, Canary Gate v2,
all other held-out benchmarks, AND prior training waves (14b/17/18/19).

Split of interactive RL environments:
  - 24 `large_repo_bugfix`      (6 per family A-D) -> trains `exec_and_patch`
  - 20 `large_repo_direct_exec` (5 per family A-D) -> trains `direct_exec`
  - 44 `teacher_ll`             (verified clean `top1 <= 1` multi-turn traces)

Outputs under `runs/stage17-wave20-frontier-stretch/`:
  - `workspaces/w20b-*.tar.gz`
  - `wave20b_bold_healing_vloop.jsonl`      (44 interactive LargeRepoExecLoopEnv rows)
  - `wave20b_bold_healing_teacher_ll.jsonl` (44 verified teacher_ll rows)
"""
from __future__ import annotations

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
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_VLOOP_SYSTEM,
    UNIFORM_OUTPUT_SCHEMA,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    grade_direct_exec,
    grade_exec_and_patch,
    make_hidden_verifier_script,
    run_native_hidden_verifier,
    select_upstream_files,
    write_workspace_tar_gz,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave20_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_heldout_ledger,
    load_prior_train_ledger,
    norm_repo,
    sparse_clone_repo,
    union_ledger,
    write_jsonl,
)


def _py_entry(call_expr: str) -> str:
    return (
        "import json, sys\n"
        f"{call_expr}\n"
        "def main():\n"
        "    out = run_entry()\n"
        "    print(json.dumps({'status': 'ok', 'exit_code': 0, 'error_type': None, 'payload': out}, sort_keys=True))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _js_entry(import_and_call: str) -> str:
    return (
        f"{import_and_call}\n"
        "const payload = runEntry();\n"
        "console.log(JSON.stringify({ status: 'ok', exit_code: 0, error_type: null, payload }));\n"
    )


def _rb_entry(require_and_call: str) -> str:
    return (
        "require 'json'\n"
        f"{require_and_call}\n"
        "payload = run_entry\n"
        "puts JSON.generate({ status: 'ok', exit_code: 0, error_type: nil, payload: payload })\n"
    )


def _go_entry(go_body: str) -> str:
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
        f"{go_body}\n"
        "func main() {\n"
        "\tp := runEntry()\n"
        "\tb, err := json.Marshal(Envelope{Status: \"ok\", ExitCode: 0, ErrorType: nil, Payload: p})\n"
        "\tif err != nil { panic(err) }\n"
        "\tfmt.Println(string(b))\n"
        "}\n"
    )


def _build_specs() -> list[dict[str, Any]]:
    """Return 44 distinct bold multi-file healing task specs (11 per family A-D, 0 Family E)."""
    specs: list[dict[str, Any]] = []

    def add(
        slug_code: str,
        family: str,
        repo_slug: str,
        lang: str,
        entry_file: str,
        entry_cmd: str,
        input_summary: str,
        app_files: dict[str, str],
        target_file: str,
        old_snip: str,
        new_snip: str,
        neg_snip: str,
        diag_summary: str,
        mode: str,  # "bugfix" or "direct_exec"
    ) -> None:
        specs.append({
            "code": slug_code,
            "family": family,
            "repo_slug": repo_slug,
            "language": lang,
            "entry_file": entry_file,
            "entry_cmd": entry_cmd,
            "input_summary": input_summary,
            "app_files": app_files,
            "target_file": target_file,
            "gold_edits": [{"file": target_file, "old": old_snip, "new": new_snip}],
            "neg_edits": [{"file": target_file, "old": old_snip, "new": neg_snip}],
            "diag_summary": diag_summary,
            "mode": mode,
        })

    # =========================================================================
    # FAMILY A: deep_crossfile_crash (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================
    add(
        "a01", "deep_crossfile_crash", "more-itertools/more-itertools", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Aggregates 4 telemetry batches including an empty batch `[]` through `w20_app/stats.py` -> `w20_app/report.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/stats.py": (
                "def batch_mean(values):\n"
                "    total = sum(values)\n"
                "    return round(total / len(values), 2)\n"
            ),
            "w20_app/report.py": (
                "from w20_app.stats import batch_mean\n"
                "def summarize(batches):\n"
                "    return [{'name': b['name'], 'mean': batch_mean(b['vals'])} for b in batches]\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.report import summarize\n"
                "def run_entry():\n"
                "    batches = [{'name':'a','vals':[10,20,30]},{'name':'b','vals':[]},{'name':'c','vals':[4,6]}]\n"
                "    return {'batches': summarize(batches)}"
            ),
        },
        "w20_app/stats.py",
        "    return round(total / len(values), 2)",
        "    if not values:\n        return 0.0\n    return round(total / len(values), 2)",
        "    return round(total / max(len(values), 1), 2) + 1.0",
        "Guard empty `values` list in `batch_mean` to return `0.0` instead of raising ZeroDivisionError.",
        "bugfix",
    )

    add(
        "a02", "deep_crossfile_crash", "pytoolz/toolz", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Normalizes 3 user accounts where user `u2` has `meta: null` via `w20_app/extract.py` -> `w20_app/pipeline.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/extract.py": (
                "def read_region(user):\n"
                "    meta = user.get('meta')\n"
                "    return meta['region'].upper()\n"
            ),
            "w20_app/pipeline.py": (
                "from w20_app.extract import read_region\n"
                "def build_index(users):\n"
                "    return [{'id': u['id'], 'region': read_region(u)} for u in users]\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.pipeline import build_index\n"
                "def run_entry():\n"
                "    users = [{'id':'u1','meta':{'region':'us'}},{'id':'u2','meta':None},{'id':'u3','meta':{'region':'eu'}}]\n"
                "    return {'users': build_index(users)}"
            ),
        },
        "w20_app/extract.py",
        "    meta = user.get('meta')\n    return meta['region'].upper()",
        "    meta = user.get('meta') or {}\n    return str(meta.get('region') or 'UNKNOWN').upper()",
        "    meta = user.get('meta') or {}\n    return str(meta.get('region') or 'ERR').lower()",
        "Handle `meta is None` in `read_region` by defaulting missing region to `'UNKNOWN'`.",
        "direct_exec",
    )

    add(
        "a03", "deep_crossfile_crash", "mahmoud/boltons", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Merges nested overrides `[{'db':{'port':5432}}, {'db':{'host':'db1','tls':True}}, {'cache':{'ttl':60}}]` via `w20_app/merge.py` -> `w20_app/loader.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/merge.py": (
                "def deep_merge(base, patch):\n"
                "    out = dict(base)\n"
                "    for k, v in patch.items():\n"
                "        if isinstance(v, dict):\n"
                "            out[k] = deep_merge(out[k], v)\n"
                "        else:\n"
                "            out[k] = v\n"
                "    return out\n"
            ),
            "w20_app/loader.py": (
                "from w20_app.merge import deep_merge\n"
                "def fold_configs(layers):\n"
                "    acc = {}\n"
                "    for layer in layers:\n"
                "        acc = deep_merge(acc, layer)\n"
                "    return acc\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.loader import fold_configs\n"
                "def run_entry():\n"
                "    layers = [{'db':{'port':5432}}, {'db':{'host':'db1','tls':True}}, {'cache':{'ttl':60}}]\n"
                "    return fold_configs(layers)"
            ),
        },
        "w20_app/merge.py",
        "        if isinstance(v, dict):\n            out[k] = deep_merge(out[k], v)",
        "        if isinstance(v, dict) and isinstance(out.get(k), dict):\n            out[k] = deep_merge(out[k], v)",
        "        if isinstance(v, dict):\n            out[k] = {}",
        "Check `isinstance(out.get(k), dict)` before recursing into `out[k]` to prevent KeyError when merging a new nested section.",
        "bugfix",
    )

    add(
        "a04", "deep_crossfile_crash", "mahmoud/glom", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Parses 4 metric rows including one numeric string `'42'` and one blank `''` via `w20_app/coerce.py` -> `w20_app/tally.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/coerce.py": (
                "def to_int(raw, default=0):\n"
                "    return int(raw.strip())\n"
            ),
            "w20_app/tally.py": (
                "from w20_app.coerce import to_int\n"
                "def sum_rows(rows):\n"
                "    vals = [to_int(r['qty']) for r in rows]\n"
                "    return {'values': vals, 'total': sum(vals)}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.tally import sum_rows\n"
                "def run_entry():\n"
                "    rows = [{'qty':' 12 '},{'qty':''},{'qty':'42'},{'qty':'7'}]\n"
                "    return sum_rows(rows)"
            ),
        },
        "w20_app/coerce.py",
        "    return int(raw.strip())",
        "    s = '' if raw is None else str(raw).strip()\n    return int(s) if s else default",
        "    return 1",
        "Handle empty strings in `to_int` by returning `default` (`0`) instead of raising ValueError.",
        "direct_exec",
    )

    add(
        "a05", "deep_crossfile_crash", "keleshev/schema", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Extracts first/last tags from 3 documents where one doc has `tags: []` via `w20_app/tags.py` -> `w20_app/index.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/tags.py": (
                "def tag_bounds(tags):\n"
                "    ordered = sorted(set(tags))\n"
                "    return {'first': ordered[0], 'last': ordered[-1], 'count': len(ordered)}\n"
            ),
            "w20_app/index.py": (
                "from w20_app.tags import tag_bounds\n"
                "def index_docs(docs):\n"
                "    return {d['id']: tag_bounds(d['tags']) for d in docs}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.index import index_docs\n"
                "def run_entry():\n"
                "    docs = [{'id':'d1','tags':['py','ml','py']},{'id':'d2','tags':[]},{'id':'d3','tags':['go']}]\n"
                "    return index_docs(docs)"
            ),
        },
        "w20_app/tags.py",
        "    return {'first': ordered[0], 'last': ordered[-1], 'count': len(ordered)}",
        "    if not ordered:\n        return {'first': None, 'last': None, 'count': 0}\n    return {'first': ordered[0], 'last': ordered[-1], 'count': len(ordered)}",
        "    return {'first': '', 'last': '', 'count': -1}",
        "Return `{first: None, last: None, count: 0}` when `ordered` is empty to prevent IndexError.",
        "bugfix",
    )

    add(
        "a06", "deep_crossfile_crash", "sindresorhus/p-limit", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Computes discount totals for 3 orders where order 2 omits `coupon` via `w20_lib/pricing.mjs` -> `w20_lib/checkout.mjs`.",
        {
            "w20_lib/pricing.mjs": (
                "export function couponDiscount(order) {\n"
                "  return Math.round(order.subtotal * order.coupon.pct / 100);\n"
                "}\n"
            ),
            "w20_lib/checkout.mjs": (
                "import { couponDiscount } from './pricing.mjs';\n"
                "export function finalizeOrders(orders) {\n"
                "  return orders.map(o => {\n"
                "    const disc = couponDiscount(o);\n"
                "    return { id: o.id, total: o.subtotal - disc };\n"
                "  });\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { finalizeOrders } from './w20_lib/checkout.mjs';\n"
                "function runEntry() {\n"
                "  return { orders: finalizeOrders([\n"
                "    { id: 'o1', subtotal: 200, coupon: { pct: 10 } },\n"
                "    { id: 'o2', subtotal: 150 },\n"
                "    { id: 'o3', subtotal: 80, coupon: { pct: 25 } },\n"
                "  ]) };\n"
                "}"
            ),
        },
        "w20_lib/pricing.mjs",
        "  return Math.round(order.subtotal * order.coupon.pct / 100);",
        "  if (!order.coupon || !order.coupon.pct) return 0;\n  return Math.round(order.subtotal * order.coupon.pct / 100);",
        "  return 1;",
        "Guard missing `order.coupon` in `couponDiscount` to return `0` instead of throwing TypeError.",
        "direct_exec",
    )

    add(
        "a07", "deep_crossfile_crash", "sindresorhus/p-queue", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Normalizes HTTP headers from 3 requests including a missing `headers` map via `w20_lib/headers.mjs` -> `w20_lib/router.mjs`.",
        {
            "w20_lib/headers.mjs": (
                "export function getContentType(req) {\n"
                "  const key = Object.keys(req.headers).find(k => k.toLowerCase() === 'content-type');\n"
                "  return key ? req.headers[key].split(';')[0].trim() : 'application/octet-stream';\n"
                "}\n"
            ),
            "w20_lib/router.mjs": (
                "import { getContentType } from './headers.mjs';\n"
                "export function classify(reqs) {\n"
                "  return reqs.map(r => ({ path: r.path, mime: getContentType(r) }));\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { classify } from './w20_lib/router.mjs';\n"
                "function runEntry() {\n"
                "  return { routes: classify([\n"
                "    { path: '/a', headers: { 'Content-Type': 'application/json; charset=utf-8' } },\n"
                "    { path: '/b', headers: null },\n"
                "    { path: '/c', headers: { 'content-type': 'text/plain' } },\n"
                "  ]) };\n"
                "}"
            ),
        },
        "w20_lib/headers.mjs",
        "  const key = Object.keys(req.headers).find(k => k.toLowerCase() === 'content-type');",
        "  const hdrs = req.headers || {};\n  const key = Object.keys(hdrs).find(k => k.toLowerCase() === 'content-type');\n  if (!key) return 'application/octet-stream';\n  return String(hdrs[key]).split(';')[0].trim();",
        "  return 'text/html';",
        "Default `req.headers` to `{}` when null/undefined in `getContentType`.",
        "bugfix",
    )

    add(
        "a08", "deep_crossfile_crash", "lukeed/dequal", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Evaluates postfix expression tokens `['3','4','+','2','*']` and empty input `[]` via `w20_lib/eval.mjs` -> `w20_lib/batch.mjs`.",
        {
            "w20_lib/eval.mjs": (
                "export function evalRpn(tokens) {\n"
                "  const st = [];\n"
                "  for (const t of tokens) {\n"
                "    if (t === '+') st.push(st.pop() + st.pop());\n"
                "    else if (t === '*') st.push(st.pop() * st.pop());\n"
                "    else st.push(Number(t));\n"
                "  }\n"
                "  if (st.length === 0) throw new Error('empty expression');\n"
                "  return st[st.length - 1];\n"
                "}\n"
            ),
            "w20_lib/batch.mjs": (
                "import { evalRpn } from './eval.mjs';\n"
                "export function evalAll(exprs) {\n"
                "  return exprs.map(e => evalRpn(e));\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { evalAll } from './w20_lib/batch.mjs';\n"
                "function runEntry() {\n"
                "  return { results: evalAll([['3','4','+','2','*'], [], ['5','6','+']]) };\n"
                "}"
            ),
        },
        "w20_lib/eval.mjs",
        "  if (st.length === 0) throw new Error('empty expression');",
        "  if (st.length === 0) return 0;",
        "  if (st.length === 0) return -999;",
        "Return `0` on empty RPN token sequence instead of throwing `'empty expression'`.",
        "direct_exec",
    )

    add(
        "a09", "deep_crossfile_crash", "ruby/csv", "ruby",
        "w20_entry.rb", "ruby w20_entry.rb",
        "Formats 3 contact records where record 2 has `phone: nil` via `w20_lib/format.rb` -> `w20_lib/export.rb`.",
        {
            "w20_lib/format.rb": (
                "module W20Format\n"
                "  def self.clean_phone(raw)\n"
                "    raw.gsub(/[^0-9]/, '')\n"
                "  end\n"
                "end\n"
            ),
            "w20_lib/export.rb": (
                "require_relative 'format'\n"
                "module W20Export\n"
                "  def self.normalize(rows)\n"
                "    rows.map { |r| { name: r[:name], digits: W20Format.clean_phone(r[:phone]) } }\n"
                "  end\n"
                "end\n"
            ),
            "w20_entry.rb": _rb_entry(
                "require_relative 'w20_lib/export'\n"
                "def run_entry\n"
                "  rows = [{ name: 'ada', phone: '555-0101' }, { name: 'bob', phone: nil }, { name: 'cy', phone: '(555) 0199' }]\n"
                "  { contacts: W20Export.normalize(rows) }\n"
                "end"
            ),
        },
        "w20_lib/format.rb",
        "    raw.gsub(/[^0-9]/, '')",
        "    return '' if raw.nil?\n    raw.to_s.gsub(/[^0-9]/, '')",
        "    '000'",
        "Guard `raw.nil?` in `W20Format.clean_phone` to return `''` instead of NoMethodError.",
        "bugfix",
    )

    add(
        "a10", "deep_crossfile_crash", "spf13/cast", "go",
        "w20_entry.go", "go run w20_entry.go w20_helper.go",
        "Computes average latency across 3 service windows including an empty window in `w20_helper.go` -> `w20_entry.go`.",
        {
            "w20_helper.go": (
                "package main\n\n"
                "type Window struct {\n"
                "\tName string\n"
                "\tSamples []int\n"
                "}\n\n"
                "func AvgMs(xs []int) int {\n"
                "\tsum := 0\n"
                "\tfor _, v := range xs { sum += v }\n"
                "\treturn sum / len(xs)\n"
                "}\n"
            ),
            "w20_entry.go": _go_entry(
                "func runEntry() map[string]int {\n"
                "\twins := []Window{\n"
                "\t\t{Name: \"api\", Samples: []int{20, 40, 60}},\n"
                "\t\t{Name: \"idle\", Samples: []int{}},\n"
                "\t\t{Name: \"db\", Samples: []int{10, 30}},\n"
                "\t}\n"
                "\tout := map[string]int{}\n"
                "\tfor _, w := range wins { out[w.Name] = AvgMs(w.Samples) }\n"
                "\treturn out\n"
                "}"
            ),
        },
        "w20_helper.go",
        "\treturn sum / len(xs)",
        "\tif len(xs) == 0 { return 0 }\n\treturn sum / len(xs)",
        "\treturn -1",
        "Guard `len(xs) == 0` in `AvgMs` to return `0` instead of integer divide-by-zero panic.",
        "bugfix",
    )

    add(
        "a11", "deep_crossfile_crash", "pkg/errors", "go",
        "w20_entry.go", "go run w20_entry.go w20_lookup.go",
        "Resolves tenant quotas for `['acme', 'beta', 'gamma']` where `beta` has nil overrides in `w20_lookup.go` -> `w20_entry.go`.",
        {
            "w20_lookup.go": (
                "package main\n\n"
                "type Tenant struct {\n"
                "\tID string\n"
                "\tOverride *int\n"
                "}\n\n"
                "func ResolveLimit(t Tenant, base int) int {\n"
                "\treturn *t.Override\n"
                "}\n"
            ),
            "w20_entry.go": _go_entry(
                "func runEntry() map[string]int {\n"
                "\tv1, v3 := 500, 250\n"
                "\tts := []Tenant{{ID: \"acme\", Override: &v1}, {ID: \"beta\", Override: nil}, {ID: \"gamma\", Override: &v3}}\n"
                "\tout := map[string]int{}\n"
                "\tfor _, t := range ts { out[t.ID] = ResolveLimit(t, 100) }\n"
                "\treturn out\n"
                "}"
            ),
        },
        "w20_lookup.go",
        "\treturn *t.Override",
        "\tif t.Override == nil { return base }\n\treturn *t.Override",
        "\treturn 0",
        "Check `t.Override == nil` before dereferencing and fall back to `base`.",
        "direct_exec",
    )

    # =========================================================================
    # FAMILY B: real_git_bug_commit (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================
    add(
        "b01", "real_git_bug_commit", "pallets/itsdangerous", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Paginates 7 items with page_size=3 and requests pages 1..3 via `w20_app/paginate.py` -> `w20_app/view.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/paginate.py": (
                "def slice_page(items, page, size):\n"
                "    start = page * size\n"
                "    end = start + size\n"
                "    if start >= len(items):\n"
                "        raise IndexError('page out of range')\n"
                "    return items[start:end]\n"
            ),
            "w20_app/view.py": (
                "from w20_app.paginate import slice_page\n"
                "def render_all(items, size):\n"
                "    pages = (len(items) + size - 1) // size\n"
                "    return [slice_page(items, p, size) for p in range(1, pages + 1)]\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.view import render_all\n"
                "def run_entry():\n"
                "    return {'pages': render_all(['a','b','c','d','e','f','g'], 3)}"
            ),
        },
        "w20_app/paginate.py",
        "    start = page * size",
        "    start = (page - 1) * size",
        "    start = 0",
        "Fix 1-indexed page offset bug (`(page - 1) * size` instead of `page * size`).",
        "bugfix",
    )

    add(
        "b02", "real_git_bug_commit", "pallets/markupsafe", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Escapes HTML strings containing `&`, `<`, `>` in `w20_app/escape.py` and checks double-escape invariant in `w20_app/render.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/escape.py": (
                "def escape_html(text):\n"
                "    s = text.replace('<', '&lt;').replace('>', '&gt;')\n"
                "    s = s.replace('&', '&amp;')\n"
                "    return s\n"
            ),
            "w20_app/render.py": (
                "from w20_app.escape import escape_html\n"
                "def render_tag(tag, body):\n"
                "    esc = escape_html(body)\n"
                "    assert '&amp;lt;' not in esc, 'double escaped entity'\n"
                "    return f'<{tag}>{esc}</{tag}>'\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.render import render_tag\n"
                "def run_entry():\n"
                "    return {'html': render_tag('p', 'a < b & c > d')}"
            ),
        },
        "w20_app/escape.py",
        "    s = text.replace('<', '&lt;').replace('>', '&gt;')\n    s = s.replace('&', '&amp;')",
        "    s = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')",
        "    s = text",
        "Escape `&` BEFORE `<` and `>` so `&lt;` is not double-escaped into `&amp;lt;`.",
        "direct_exec",
    )

    add(
        "b03", "real_git_bug_commit", "aio-libs/yarl", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Parses query string `a=1&b=x=y&c=3` where value contains `=` via `w20_app/qs.py` -> `w20_app/url.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/qs.py": (
                "def parse_qs(qs):\n"
                "    out = {}\n"
                "    for pair in qs.split('&'):\n"
                "        if not pair: continue\n"
                "        k, v = pair.split('=')\n"
                "        out[k] = v\n"
                "    return out\n"
            ),
            "w20_app/url.py": (
                "from w20_app.qs import parse_qs\n"
                "def extract_params(url):\n"
                "    _, _, q = url.partition('?')\n"
                "    return parse_qs(q)\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.url import extract_params\n"
                "def run_entry():\n"
                "    return {'params': extract_params('https://example.org/api?a=1&token=k=v==&c=3')}"
            ),
        },
        "w20_app/qs.py",
        "        k, v = pair.split('=')",
        "        k, v = pair.split('=', 1)",
        "        k, v = pair, ''",
        "Split query key/value on the first `=` only (`pair.split('=', 1)`) so base64/equation values don't crash unpacking.",
        "bugfix",
    )

    add(
        "b04", "real_git_bug_commit", "pytest-dev/iniconfig", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Parses INI text with inline comments and `key = val` spacing via `w20_app/ini.py` -> `w20_app/cfg.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/ini.py": (
                "def parse_ini(text):\n"
                "    sec = 'DEFAULT'\n"
                "    data = {sec: {}}\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.strip()\n"
                "        if not line or line.startswith('#'): continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            sec = line[1:-1]\n"
                "            data.setdefault(sec, {})\n"
                "        else:\n"
                "            k, v = line.split('=', 1)\n"
                "            data[sec][k] = v\n"
                "    return data\n"
            ),
            "w20_app/cfg.py": (
                "from w20_app.ini import parse_ini\n"
                "def load_port(text):\n"
                "    cfg = parse_ini(text)\n"
                "    return {'host': cfg['server']['host'], 'port': int(cfg['server']['port'])}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.cfg import load_port\n"
                "def run_entry():\n"
                "    src = '[server]\\nhost = 127.0.0.1\\nport = 8080\\n'\n"
                "    return load_port(src)"
            ),
        },
        "w20_app/ini.py",
        "            data[sec][k] = v",
        "            data[sec][k.strip()] = v.strip()",
        "            data[sec][k.strip()] = ''",
        "Strip whitespace around INI keys and values (`k.strip()`, `v.strip()`) so `cfg['server']['host']` resolves without KeyError.",
        "direct_exec",
    )

    add(
        "b05", "real_git_bug_commit", "pypa/packaging", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Sorts semantic versions `['1.10.0', '1.2.0', '1.9.1', '2.0.0']` numerically via `w20_app/semver.py` -> `w20_app/release.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/semver.py": (
                "def version_key(v):\n"
                "    return tuple(v.split('.'))\n"
            ),
            "w20_app/release.py": (
                "from w20_app.semver import version_key\n"
                "def latest_order(versions):\n"
                "    ordered = sorted(versions, key=version_key)\n"
                "    assert ordered.index('1.10.0') > ordered.index('1.9.1'), 'lexicographic version bug'\n"
                "    return ordered\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.release import latest_order\n"
                "def run_entry():\n"
                "    return {'ordered': latest_order(['1.10.0', '1.2.0', '1.9.1', '2.0.0'])}"
            ),
        },
        "w20_app/semver.py",
        "    return tuple(v.split('.'))",
        "    return tuple(int(p) for p in v.split('.'))",
        "    return (0,)",
        "Convert version components to integers in `version_key` so `1.10.0` sorts after `1.9.1`.",
        "bugfix",
    )

    add(
        "b06", "real_git_bug_commit", "hukkin/tomli", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Applies per-tenant default tags without shared mutable list aliasing via `w20_app/defaults.py` -> `w20_app/tenants.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/defaults.py": (
                "def make_profile(name, tag, tags=[]):\n"
                "    tags.append(tag)\n"
                "    return {'name': name, 'tags': list(tags)}\n"
            ),
            "w20_app/tenants.py": (
                "from w20_app.defaults import make_profile\n"
                "def build_profiles(items):\n"
                "    res = [make_profile(n, t) for n, t in items]\n"
                "    assert all(len(r['tags']) == 1 for r in res), 'mutable default leaked across tenants'\n"
                "    return res\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.tenants import build_profiles\n"
                "def run_entry():\n"
                "    return {'profiles': build_profiles([('t1','alpha'),('t2','beta'),('t3','gamma')])}"
            ),
        },
        "w20_app/defaults.py",
        "def make_profile(name, tag, tags=[]):\n    tags.append(tag)",
        "def make_profile(name, tag, tags=None):\n    tags = [] if tags is None else list(tags)\n    tags.append(tag)",
        "def make_profile(name, tag, tags=None):\n    tags = ['wrong']",
        "Replace mutable default argument `tags=[]` with `tags=None` to stop cross-tenant state leakage.",
        "direct_exec",
    )

    add(
        "b07", "real_git_bug_commit", "unjs/pathe", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Joins URL path segments `['https://api.dev/', '/v1/', '/users']` without collapsing scheme `://` via `w20_lib/url.mjs` -> `w20_lib/client.mjs`.",
        {
            "w20_lib/url.mjs": (
                "export function joinUrl(base, ...parts) {\n"
                "  return [base, ...parts].join('/').replace(/\\/+/g, '/');\n"
                "}\n"
            ),
            "w20_lib/client.mjs": (
                "import { joinUrl } from './url.mjs';\n"
                "export function buildEndpoints() {\n"
                "  const u = joinUrl('https://api.dev/', '/v1/', '/users');\n"
                "  if (!u.startsWith('https://')) throw new Error('corrupted scheme: ' + u);\n"
                "  return { users: u };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { buildEndpoints } from './w20_lib/client.mjs';\n"
                "function runEntry() { return buildEndpoints(); }"
            ),
        },
        "w20_lib/url.mjs",
        "  return [base, ...parts].join('/').replace(/\\/+/g, '/');",
        "  const cleanBase = base.replace(/\\/+$/, '');\n  const cleanParts = parts.map(p => p.replace(/^\\/+|\\/+$/g, '')).filter(Boolean);\n  return [cleanBase, ...cleanParts].join('/');",
        "  return 'http://broken';",
        "Preserve `https://` scheme by trimming boundary slashes per segment instead of collapsing all `//`.",
        "bugfix",
    )

    add(
        "b08", "real_git_bug_commit", "isaacs/node-lru-cache", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Simulates a 2-slot LRU cache (`put a, put b, get a, put c`) checking that `a` survives eviction via `w20_lib/lru.mjs` -> `w20_lib/sim.mjs`.",
        {
            "w20_lib/lru.mjs": (
                "export class MiniLRU {\n"
                "  constructor(cap) { this.cap = cap; this.map = new Map(); }\n"
                "  get(k) {\n"
                "    if (!this.map.has(k)) return null;\n"
                "    return this.map.get(k);\n"
                "  }\n"
                "  put(k, v) {\n"
                "    if (this.map.has(k)) this.map.delete(k);\n"
                "    this.map.set(k, v);\n"
                "    if (this.map.size > this.cap) {\n"
                "      const oldest = this.map.keys().next().value;\n"
                "      this.map.delete(oldest);\n"
                "    }\n"
                "  }\n"
                "}\n"
            ),
            "w20_lib/sim.mjs": (
                "import { MiniLRU } from './lru.mjs';\n"
                "export function runCacheTrace() {\n"
                "  const c = new MiniLRU(2);\n"
                "  c.put('a', 1); c.put('b', 2); c.get('a'); c.put('c', 3);\n"
                "  if (c.get('a') !== 1) throw new Error('recently used key a was evicted');\n"
                "  return { keys: Array.from(c.map.keys()), a: c.get('a'), b: c.get('b'), c: c.get('c') };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { runCacheTrace } from './w20_lib/sim.mjs';\n"
                "function runEntry() { return runCacheTrace(); }"
            ),
        },
        "w20_lib/lru.mjs",
        "    if (!this.map.has(k)) return null;\n    return this.map.get(k);",
        "    if (!this.map.has(k)) return null;\n    const v = this.map.get(k);\n    this.map.delete(k);\n    this.map.set(k, v);\n    return v;",
        "    return 1;",
        "Refresh recency order on `get(k)` by deleting and re-inserting `k` into the Map.",
        "direct_exec",
    )

    add(
        "b09", "real_git_bug_commit", "lukeed/mri", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Parses CLI flags `['--port=9000', '--verbose', '--host', '0.0.0.0']` via `w20_lib/flags.mjs` -> `w20_lib/cli.mjs`.",
        {
            "w20_lib/flags.mjs": (
                "export function parseFlags(argv) {\n"
                "  const out = {};\n"
                "  for (let i = 0; i < argv.length; i++) {\n"
                "    const a = argv[i];\n"
                "    if (a.startsWith('--')) {\n"
                "      const body = a.slice(2);\n"
                "      if (body.includes('=')) {\n"
                "        const [k, v] = body.split('=');\n"
                "        out[k] = v;\n"
                "      } else {\n"
                "        out[body] = argv[++i];\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  return out;\n"
                "}\n"
            ),
            "w20_lib/cli.mjs": (
                "import { parseFlags } from './flags.mjs';\n"
                "export function bootConfig(argv) {\n"
                "  const f = parseFlags(argv);\n"
                "  if (f.verbose !== true || f.host !== '0.0.0.0') throw new Error('boolean flag consumed next flag');\n"
                "  return { port: Number(f.port), verbose: f.verbose, host: f.host };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { bootConfig } from './w20_lib/cli.mjs';\n"
                "function runEntry() { return bootConfig(['--port=9000', '--verbose', '--host', '0.0.0.0']); }"
            ),
        },
        "w20_lib/flags.mjs",
        "      } else {\n        out[body] = argv[++i];\n      }",
        "      } else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {\n        out[body] = argv[++i];\n      } else {\n        out[body] = true;\n      }",
        "      } else {\n        out[body] = false;\n      }",
        "Treat `--flag` as boolean `true` when the next token is another `--option` or end-of-argv.",
        "bugfix",
    )

    add(
        "b10", "real_git_bug_commit", "ruby/optparse", "ruby",
        "w20_entry.rb", "ruby w20_entry.rb",
        "Deduplicates preserve-order tag list `['b','a','b','c','a']` via `w20_lib/uniq.rb` -> `w20_lib/tags.rb`.",
        {
            "w20_lib/uniq.rb": (
                "module W20Uniq\n"
                "  def self.keep_first(items)\n"
                "    items.sort.uniq\n"
                "  end\n"
                "end\n"
            ),
            "w20_lib/tags.rb": (
                "require_relative 'uniq'\n"
                "module W20Tags\n"
                "  def self.plan(tags)\n"
                "    res = W20Uniq.keep_first(tags)\n"
                "    raise 'order lost' unless res == ['b', 'a', 'c']\n"
                "    { ordered_unique: res }\n"
                "  end\n"
                "end\n"
            ),
            "w20_entry.rb": _rb_entry(
                "require_relative 'w20_lib/tags'\n"
                "def run_entry; W20Tags.plan(['b', 'a', 'b', 'c', 'a']); end"
            ),
        },
        "w20_lib/uniq.rb",
        "    items.sort.uniq",
        "    items.uniq",
        "    []",
        "Remove `.sort` in `keep_first` so deduplication preserves first-seen order.",
        "direct_exec",
    )

    add(
        "b11", "real_git_bug_commit", "tidwall/gjson", "go",
        "w20_entry.go", "go run w20_entry.go w20_clamp.go",
        "Clamps sensor readings `[-5, 12, 105, 50]` into `[0, 100]` via `w20_clamp.go` -> `w20_entry.go`.",
        {
            "w20_clamp.go": (
                "package main\n\n"
                "func Clamp(v, lo, hi int) int {\n"
                "\tif v < lo { return hi }\n"
                "\tif v > hi { return lo }\n"
                "\treturn v\n"
                "}\n"
            ),
            "w20_entry.go": _go_entry(
                "func runEntry() []int {\n"
                "\tin := []int{-5, 12, 105, 50}\n"
                "\tout := make([]int, len(in))\n"
                "\tfor i, v := range in { out[i] = Clamp(v, 0, 100) }\n"
                "\tif out[0] != 0 || out[2] != 100 { panic(\"clamp bounds swapped\") }\n"
                "\treturn out\n"
                "}"
            ),
        },
        "w20_clamp.go",
        "\tif v < lo { return hi }\n\tif v > hi { return lo }",
        "\tif v < lo { return lo }\n\tif v > hi { return hi }",
        "\treturn v",
        "Fix inverted clamp branches (`v < lo -> lo`, `v > hi -> hi`).",
        "bugfix",
    )

    # =========================================================================
    # FAMILY C: multifile_draft_incomplete (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================
    add(
        "c01", "multifile_draft_incomplete", "python-attrs/attrs", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Merges overlapping intervals `[[1,3],[2,6],[8,10],[10,12],[15,18]]` via `w20_app/intervals.py` -> `w20_app/schedule.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/intervals.py": (
                "def merge_intervals(spans):\n"
                "    raise NotImplementedError('merge overlapping closed [start, end] intervals in sorted order')\n"
            ),
            "w20_app/schedule.py": (
                "from w20_app.intervals import merge_intervals\n"
                "def compact_windows(spans):\n"
                "    merged = merge_intervals(spans)\n"
                "    total = sum(b - a for a, b in merged)\n"
                "    return {'merged': merged, 'coverage': total}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.schedule import compact_windows\n"
                "def run_entry():\n"
                "    return compact_windows([[8,10],[1,3],[15,18],[2,6],[10,12]])"
            ),
        },
        "w20_app/intervals.py",
        "    raise NotImplementedError('merge overlapping closed [start, end] intervals in sorted order')",
        "    if not spans:\n        return []\n    ordered = sorted([list(s) for s in spans])\n    out = [ordered[0]]\n    for a, b in ordered[1:]:\n        if a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out",
        "    return []",
        "Implement closed-interval sorting and coalescing in `merge_intervals`.",
        "bugfix",
    )

    add(
        "c02", "multifile_draft_incomplete", "hynek/structlog", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Run-length encodes `'aaabbcdddd'` and decodes back via `w20_app/rle.py` -> `w20_app/codec.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/rle.py": (
                "def encode_rle(text):\n"
                "    raise NotImplementedError('return list of [char, count] runs')\n"
            ),
            "w20_app/codec.py": (
                "from w20_app.rle import encode_rle\n"
                "def roundtrip(text):\n"
                "    runs = encode_rle(text)\n"
                "    rebuilt = ''.join(ch * n for ch, n in runs)\n"
                "    assert rebuilt == text\n"
                "    return {'runs': runs, 'rebuilt': rebuilt}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.codec import roundtrip\n"
                "def run_entry():\n"
                "    return roundtrip('aaabbcdddd')"
            ),
        },
        "w20_app/rle.py",
        "    raise NotImplementedError('return list of [char, count] runs')",
        "    out = []\n    for ch in text:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return out",
        "    return [['x', 1]]",
        "Implement run-length encoding returning `[char, count]` pairs in `encode_rle`.",
        "direct_exec",
    )

    add(
        "c03", "multifile_draft_incomplete", "lepture/mistune", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Resolves JSON pointer paths `['/a/b/1', '/a/c']` on nested dict via `w20_app/jptr.py` -> `w20_app/query.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/jptr.py": (
                "def resolve_pointer(doc, ptr):\n"
                "    raise NotImplementedError('traverse /seg1/seg2 path across dicts and integer list indices')\n"
            ),
            "w20_app/query.py": (
                "from w20_app.jptr import resolve_pointer\n"
                "def extract(doc, ptrs):\n"
                "    return {p: resolve_pointer(doc, p) for p in ptrs}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.query import extract\n"
                "def run_entry():\n"
                "    doc = {'a': {'b': ['x', 'y', 'z'], 'c': 99}}\n"
                "    return extract(doc, ['/a/b/1', '/a/c'])"
            ),
        },
        "w20_app/jptr.py",
        "    raise NotImplementedError('traverse /seg1/seg2 path across dicts and integer list indices')",
        "    cur = doc\n    for seg in ptr.lstrip('/').split('/'):\n        if not seg: continue\n        cur = cur[int(seg)] if isinstance(cur, list) else cur[seg]\n    return cur",
        "    return None",
        "Implement RFC-6901 style `/seg` traversal supporting both dict keys and list integer indices.",
        "bugfix",
    )

    add(
        "c04", "multifile_draft_incomplete", "jd/tenacity", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Computes lexicographically smallest topological order of DAG `{a:[b,c], b:[d], c:[d], d:[]}` via `w20_app/topo.py` -> `w20_app/plan.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/topo.py": (
                "def kahn_lex_order(graph):\n"
                "    raise NotImplementedError('Kahn topological sort choosing lexicographically smallest ready node')\n"
            ),
            "w20_app/plan.py": (
                "from w20_app.topo import kahn_lex_order\n"
                "def build_plan(graph):\n"
                "    return {'order': kahn_lex_order(graph)}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.plan import build_plan\n"
                "def run_entry():\n"
                "    g = {'a':['c','b'], 'b':['d'], 'c':['d'], 'd':[]}\n"
                "    return build_plan(g)"
            ),
        },
        "w20_app/topo.py",
        "    raise NotImplementedError('Kahn topological sort choosing lexicographically smallest ready node')",
        "    indeg = {u: 0 for u in graph}\n    for u, vs in graph.items():\n        for v in vs:\n            indeg[v] = indeg.get(v, 0) + 1\n    ready = sorted(u for u, d in indeg.items() if d == 0)\n    out = []\n    while ready:\n        u = ready.pop(0)\n        out.append(u)\n        for v in graph.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                ready.append(v)\n                ready.sort()\n    return out",
        "    return []",
        "Implement deterministic lexicographic Kahn topological sort in `kahn_lex_order`.",
        "direct_exec",
    )

    add(
        "c05", "multifile_draft_incomplete", "pytest-dev/pluggy", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Flattens nested dict `{'a':{'b':1,'c':{'d':2}},'e':3}` into dot-separated keys via `w20_app/flat.py` -> `w20_app/export.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/flat.py": (
                "def flatten_dict(obj, prefix=''):\n"
                "    raise NotImplementedError('flatten nested dicts with dot-separated keys')\n"
            ),
            "w20_app/export.py": (
                "from w20_app.flat import flatten_dict\n"
                "def export_env(cfg):\n"
                "    return {'flat': flatten_dict(cfg)}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.export import export_env\n"
                "def run_entry():\n"
                "    return export_env({'a':{'b':1,'c':{'d':2}},'e':3})"
            ),
        },
        "w20_app/flat.py",
        "    raise NotImplementedError('flatten nested dicts with dot-separated keys')",
        "    out = {}\n    for k, v in obj.items():\n        key = f'{prefix}.{k}' if prefix else k\n        if isinstance(v, dict):\n            out.update(flatten_dict(v, key))\n        else:\n            out[key] = v\n    return out",
        "    return {}",
        "Implement recursive dot-key flattening in `flatten_dict`.",
        "bugfix",
    )

    add(
        "c06", "multifile_draft_incomplete", "un33k/python-slugify", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Converts titles `['Hello, World!!', '  Foo---Bar 2026  ']` into lowercase hyphen slugs via `w20_app/slug.py` -> `w20_app/cms.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/slug.py": (
                "import re\n"
                "def make_slug(text):\n"
                "    raise NotImplementedError('lowercase alphanumeric runs joined by single hyphen')\n"
            ),
            "w20_app/cms.py": (
                "from w20_app.slug import make_slug\n"
                "def build_slugs(titles):\n"
                "    return {'slugs': [make_slug(t) for t in titles]}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.cms import build_slugs\n"
                "def run_entry():\n"
                "    return build_slugs(['Hello, World!!', '  Foo---Bar 2026  '])"
            ),
        },
        "w20_app/slug.py",
        "    raise NotImplementedError('lowercase alphanumeric runs joined by single hyphen')",
        "    return '-'.join(re.findall(r'[a-z0-9]+', text.lower()))",
        "    return text",
        "Implement lowercase alphanumeric hyphen slugifier in `make_slug`.",
        "direct_exec",
    )

    add(
        "c07", "multifile_draft_incomplete", "lukeed/dset", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Chunks `[1,2,3,4,5,6,7]` into size-3 slices via `w20_lib/chunk.mjs` -> `w20_lib/batch.mjs`.",
        {
            "w20_lib/chunk.mjs": (
                "export function chunkArray(arr, size) {\n"
                "  throw new Error('TODO: split arr into consecutive subarrays of length size');\n"
                "}\n"
            ),
            "w20_lib/batch.mjs": (
                "import { chunkArray } from './chunk.mjs';\n"
                "export function batchSums(arr, size) {\n"
                "  const chunks = chunkArray(arr, size);\n"
                "  return { chunks, sums: chunks.map(c => c.reduce((a, b) => a + b, 0)) };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { batchSums } from './w20_lib/batch.mjs';\n"
                "function runEntry() { return batchSums([1,2,3,4,5,6,7], 3); }"
            ),
        },
        "w20_lib/chunk.mjs",
        "  throw new Error('TODO: split arr into consecutive subarrays of length size');",
        "  const out = [];\n  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));\n  return out;",
        "  return [];",
        "Implement fixed-size array chunking in `chunkArray`.",
        "bugfix",
    )

    add(
        "c08", "multifile_draft_incomplete", "unjs/defu", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Groups transaction amounts by category and sums each group via `w20_lib/group.mjs` -> `w20_lib/ledger.mjs`.",
        {
            "w20_lib/group.mjs": (
                "export function sumByKey(rows, keyField, valField) {\n"
                "  throw new Error('TODO: aggregate numeric totals per key');\n"
                "}\n"
            ),
            "w20_lib/ledger.mjs": (
                "import { sumByKey } from './group.mjs';\n"
                "export function report(txns) {\n"
                "  return { totals: sumByKey(txns, 'cat', 'amt') };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { report } from './w20_lib/ledger.mjs';\n"
                "function runEntry() {\n"
                "  return report([{cat:'ops',amt:12},{cat:'dev',amt:30},{cat:'ops',amt:8},{cat:'dev',amt:5}]);\n"
                "}"
            ),
        },
        "w20_lib/group.mjs",
        "  throw new Error('TODO: aggregate numeric totals per key');",
        "  const acc = {};\n  for (const r of rows) acc[r[keyField]] = (acc[r[keyField]] || 0) + r[valField];\n  return acc;",
        "  return {};",
        "Implement key-grouped numeric summation in `sumByKey`.",
        "direct_exec",
    )

    add(
        "c09", "multifile_draft_incomplete", "lukeed/clsx", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Validates balanced brackets on `['([]{})', '([)]', '{[()]}']` via `w20_lib/brackets.mjs` -> `w20_lib/check.mjs`.",
        {
            "w20_lib/brackets.mjs": (
                "export function isBalanced(s) {\n"
                "  throw new Error('TODO: stack-based balanced (), [], {} validator');\n"
                "}\n"
            ),
            "w20_lib/check.mjs": (
                "import { isBalanced } from './brackets.mjs';\n"
                "export function checkAll(items) {\n"
                "  return { verdicts: items.map(x => isBalanced(x)) };\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { checkAll } from './w20_lib/check.mjs';\n"
                "function runEntry() { return checkAll(['([]{})', '([)]', '{[()]}']); }"
            ),
        },
        "w20_lib/brackets.mjs",
        "  throw new Error('TODO: stack-based balanced (), [], {} validator');",
        "  const pairs = { ')': '(', ']': '[', '}': '{' };\n  const st = [];\n  for (const ch of s) {\n    if (ch === '(' || ch === '[' || ch === '{') st.push(ch);\n    else if (pairs[ch]) { if (st.pop() !== pairs[ch]) return false; }\n  }\n  return st.length === 0;",
        "  return false;",
        "Implement stack-based bracket matching in `isBalanced`.",
        "bugfix",
    )

    add(
        "c10", "multifile_draft_incomplete", "ruby/uri", "ruby",
        "w20_entry.rb", "ruby w20_entry.rb",
        "Computes word frequencies (lowercased, sorted by key) for `'Go ruby go GO'` via `w20_lib/freq.rb` -> `w20_lib/stats.rb`.",
        {
            "w20_lib/freq.rb": (
                "module W20Freq\n"
                "  def self.count_words(text)\n"
                "    raise NotImplementedError, 'count lowercase words sorted by word'\n"
                "  end\n"
                "end\n"
            ),
            "w20_lib/stats.rb": (
                "require_relative 'freq'\n"
                "module W20Stats\n"
                "  def self.analyze(text)\n"
                "    { counts: W20Freq.count_words(text) }\n"
                "  end\n"
                "end\n"
            ),
            "w20_entry.rb": _rb_entry(
                "require_relative 'w20_lib/stats'\n"
                "def run_entry; W20Stats.analyze('Go ruby go GO'); end"
            ),
        },
        "w20_lib/freq.rb",
        "    raise NotImplementedError, 'count lowercase words sorted by word'",
        "    h = Hash.new(0)\n    text.downcase.scan(/[a-z]+/) { |w| h[w] += 1 }\n    h.sort.to_h",
        "    {}",
        "Implement case-insensitive word frequency tally sorted by key in `W20Freq.count_words`.",
        "direct_exec",
    )

    add(
        "c11", "multifile_draft_incomplete", "samber/lo", "go",
        "w20_entry.go", "go run w20_entry.go w20_prefix.go",
        "Computes running prefix sums of `[3, 1, 4, 1, 5]` in `w20_prefix.go` -> `w20_entry.go`.",
        {
            "w20_prefix.go": (
                "package main\n\n"
                "func PrefixSums(xs []int) []int {\n"
                "\tpanic(\"unimplemented: return running prefix sums\")\n"
                "}\n"
            ),
            "w20_entry.go": _go_entry(
                "func runEntry() map[string]interface{} {\n"
                "\treturn map[string]interface{}{\"prefix\": PrefixSums([]int{3, 1, 4, 1, 5})}\n"
                "}"
            ),
        },
        "w20_prefix.go",
        "\tpanic(\"unimplemented: return running prefix sums\")",
        "\tout := make([]int, len(xs))\n\trun := 0\n\tfor i, v := range xs { run += v; out[i] = run }\n\treturn out",
        "\treturn []int{}",
        "Implement cumulative prefix sums in `PrefixSums`.",
        "bugfix",
    )

    # =========================================================================
    # FAMILY D: stateful_host_fault_world (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================
    add(
        "d01", "stateful_host_fault_world", "untitaker/python-atomicwrites", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Writes checkpoint JSON to nested `var/state/ckpt.json` when `var/state/` does not yet exist via `w20_app/store.py` -> `w20_entry.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/store.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def save_and_reload(rel_path, data):\n"
                "    p = Path(rel_path)\n"
                "    p.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')\n"
                "    return json.loads(p.read_text(encoding='utf-8'))\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.store import save_and_reload\n"
                "def run_entry():\n"
                "    return {'saved': save_and_reload('var/state/ckpt.json', {'epoch': 4, 'ok': True})}"
            ),
        },
        "w20_app/store.py",
        "    p = Path(rel_path)\n    p.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')",
        "    p = Path(rel_path)\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')",
        "    return {}",
        "Create missing parent directories with `p.parent.mkdir(parents=True, exist_ok=True)` before writing checkpoint.",
        "bugfix",
    )

    add(
        "d02", "stateful_host_fault_world", "Delgan/loguru", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Replays WAL file `data/events.wal` containing 2 valid JSON lines plus a crash-truncated final line via `w20_app/wal.py` -> `w20_entry.py`.",
        {
            "data/events.wal": (
                "{\"seq\":1,\"op\":\"credit\",\"amt\":50}\n"
                "{\"seq\":2,\"op\":\"debit\",\"amt\":15}\n"
                "{\"seq\":3,\"op\":\"cre\n"
            ),
            "w20_app/__init__.py": "",
            "w20_app/wal.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def replay_wal(path):\n"
                "    bal = 0\n"
                "    applied = 0\n"
                "    for ln in Path(path).read_text(encoding='utf-8').splitlines():\n"
                "        if not ln.strip(): continue\n"
                "        rec = json.loads(ln)\n"
                "        bal += rec['amt'] if rec['op'] == 'credit' else -rec['amt']\n"
                "        applied += 1\n"
                "    return {'balance': bal, 'applied': applied}\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.wal import replay_wal\n"
                "def run_entry():\n"
                "    return replay_wal('data/events.wal')"
            ),
        },
        "w20_app/wal.py",
        "        rec = json.loads(ln)\n        bal += rec['amt'] if rec['op'] == 'credit' else -rec['amt']\n        applied += 1",
        "        try:\n            rec = json.loads(ln)\n        except json.JSONDecodeError:\n            break\n        bal += rec['amt'] if rec['op'] == 'credit' else -rec['amt']\n        applied += 1",
        "        applied += 0",
        "Stop cleanly at crash-truncated trailing JSONL record (`except json.JSONDecodeError: break`) during WAL replay.",
        "direct_exec",
    )

    add(
        "d03", "stateful_host_fault_world", "pallets/click", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Loads cold-start state from empty 0-byte `data/cache.json` and persists initialized key `'hits': 1` to `data/cache_out.json` via `w20_app/cache.py` -> `w20_entry.py`.",
        {
            "data/cache.json": "",
            "w20_app/__init__.py": "",
            "w20_app/cache.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def increment_counter(in_path, out_path, key):\n"
                "    p = Path(in_path)\n"
                "    state = json.loads(p.read_text(encoding='utf-8'))\n"
                "    state[key] = state.get(key, 0) + 1\n"
                "    Path(out_path).write_text(json.dumps(state, sort_keys=True), encoding='utf-8')\n"
                "    return state\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.cache import increment_counter\n"
                "def run_entry():\n"
                "    return {'state': increment_counter('data/cache.json', 'data/cache_out.json', 'hits')}"
            ),
        },
        "w20_app/cache.py",
        "    state = json.loads(p.read_text(encoding='utf-8'))",
        "    raw = p.read_text(encoding='utf-8').strip() if p.exists() else ''\n    state = json.loads(raw) if raw else {}",
        "    state = {'hits': 99}",
        "Initialize `{}` when `cache.json` is empty or missing instead of crashing with JSONDecodeError.",
        "bugfix",
    )

    add(
        "d04", "stateful_host_fault_world", "jpadilla/pyjwt", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Inserts 2 job rows into a fresh SQLite DB `var/jobs.db` where table `jobs` was not created yet via `w20_app/db.py` -> `w20_entry.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/db.py": (
                "import sqlite3\n"
                "from pathlib import Path\n"
                "def record_jobs(db_path, rows):\n"
                "    Path(db_path).parent.mkdir(parents=True, exist_ok=True)\n"
                "    con = sqlite3.connect(db_path)\n"
                "    try:\n"
                "        for jid, st in rows:\n"
                "            con.execute('INSERT INTO jobs(id, status) VALUES (?, ?)', (jid, st))\n"
                "        con.commit()\n"
                "        cur = con.execute('SELECT id, status FROM jobs ORDER BY id')\n"
                "        return [{'id': r[0], 'status': r[1]} for r in cur.fetchall()]\n"
                "    finally:\n"
                "        con.close()\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.db import record_jobs\n"
                "def run_entry():\n"
                "    return {'jobs': record_jobs('var/jobs.db', [('j1','done'),('j2','queued')])}"
            ),
        },
        "w20_app/db.py",
        "        for jid, st in rows:\n            con.execute('INSERT INTO jobs(id, status) VALUES (?, ?)', (jid, st))",
        "        con.execute('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, status TEXT)')\n        for jid, st in rows:\n            con.execute('INSERT OR REPLACE INTO jobs(id, status) VALUES (?, ?)', (jid, st))",
        "        return []",
        "Ensure `CREATE TABLE IF NOT EXISTS jobs(...)` and idempotent upsert before inserting rows.",
        "direct_exec",
    )

    add(
        "d05", "stateful_host_fault_world", "yaml/pyyaml", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Loads layered config from `cfg/base.json` and optional absent `cfg/local.json` via `w20_app/config.py` -> `w20_entry.py`.",
        {
            "cfg/base.json": "{\"workers\": 4, \"mode\": \"prod\"}\n",
            "w20_app/__init__.py": "",
            "w20_app/config.py": (
                "import json\n"
                "from pathlib import Path\n"
                "def load_layered(base_p, local_p):\n"
                "    cfg = json.loads(Path(base_p).read_text(encoding='utf-8'))\n"
                "    ov = json.loads(Path(local_p).read_text(encoding='utf-8'))\n"
                "    cfg.update(ov)\n"
                "    return cfg\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.config import load_layered\n"
                "def run_entry():\n"
                "    return {'config': load_layered('cfg/base.json', 'cfg/local.json')}"
            ),
        },
        "w20_app/config.py",
        "    ov = json.loads(Path(local_p).read_text(encoding='utf-8'))",
        "    lp = Path(local_p)\n    ov = json.loads(lp.read_text(encoding='utf-8')) if lp.is_file() else {}",
        "    ov = {'workers': 0}",
        "Treat absent optional `cfg/local.json` as `{}` instead of failing with FileNotFoundError.",
        "bugfix",
    )

    add(
        "d06", "stateful_host_fault_world", "pallets/werkzeug", "python",
        "w20_entry.py", "python3 w20_entry.py",
        "Upserts duplicate user keys `[('u1','a'),('u1','b'),('u2','c')]` into SQLite `var/users.db` via `w20_app/users.py` -> `w20_entry.py`.",
        {
            "w20_app/__init__.py": "",
            "w20_app/users.py": (
                "import sqlite3\n"
                "from pathlib import Path\n"
                "def sync_users(db_path, pairs):\n"
                "    Path(db_path).parent.mkdir(parents=True, exist_ok=True)\n"
                "    con = sqlite3.connect(db_path)\n"
                "    try:\n"
                "        con.execute('CREATE TABLE IF NOT EXISTS users(uid TEXT PRIMARY KEY, role TEXT)')\n"
                "        for uid, role in pairs:\n"
                "            con.execute('INSERT INTO users(uid, role) VALUES (?, ?)', (uid, role))\n"
                "        con.commit()\n"
                "        return dict(con.execute('SELECT uid, role FROM users ORDER BY uid').fetchall())\n"
                "    finally:\n"
                "        con.close()\n"
            ),
            "w20_entry.py": _py_entry(
                "from w20_app.users import sync_users\n"
                "def run_entry():\n"
                "    return {'users': sync_users('var/users.db', [('u1','viewer'),('u1','admin'),('u2','editor')])}"
            ),
        },
        "w20_app/users.py",
        "            con.execute('INSERT INTO users(uid, role) VALUES (?, ?)', (uid, role))",
        "            con.execute('INSERT OR REPLACE INTO users(uid, role) VALUES (?, ?)', (uid, role))",
        "            pass",
        "Use `INSERT OR REPLACE` so repeated `uid` updates overwrite cleanly instead of raising sqlite3.IntegrityError.",
        "direct_exec",
    )

    add(
        "d07", "stateful_host_fault_world", "isaacs/rimraf", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Acquires stale lock `data/run.lock` (marked `stale:true`) and writes updated snapshot `data/ledger_next.json` from `data/ledger.json` via `w20_lib/lock.mjs` -> `w20_entry.mjs`.",
        {
            "data/run.lock": "{\"pid\":999999,\"stale\":true}\n",
            "data/ledger.json": "{\"count\":5}\n",
            "w20_lib/lock.mjs": (
                "import fs from 'node:fs';\n"
                "export function bumpWithLock(lockPath, ledgerPath, outPath) {\n"
                "  if (fs.existsSync(lockPath)) {\n"
                "    throw new Error('lock file already exists');\n"
                "  }\n"
                "  const data = JSON.parse(fs.readFileSync(ledgerPath, 'utf8'));\n"
                "  data.count += 1;\n"
                "  fs.writeFileSync(outPath, JSON.stringify(data));\n"
                "  return data;\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { bumpWithLock } from './w20_lib/lock.mjs';\n"
                "function runEntry() { return bumpWithLock('data/run.lock', 'data/ledger.json', 'data/ledger_next.json'); }"
            ),
        },
        "w20_lib/lock.mjs",
        "  if (fs.existsSync(lockPath)) {\n    throw new Error('lock file already exists');\n  }",
        "  if (fs.existsSync(lockPath)) {\n    const meta = JSON.parse(fs.readFileSync(lockPath, 'utf8'));\n    if (meta.stale) fs.unlinkSync(lockPath);\n    else throw new Error('lock file already exists');\n  }",
        "  return { count: 0 };",
        "Inspect `run.lock` and clear it when `meta.stale` is true before updating `ledger.json`.",
        "bugfix",
    )

    add(
        "d08", "stateful_host_fault_world", "chalk/chalk", "javascript",
        "w20_entry.mjs", "node w20_entry.mjs",
        "Writes audit log line into nested `logs/2026/audit.log` without pre-existing `logs/2026/` directory via `w20_lib/audit.mjs` -> `w20_entry.mjs`.",
        {
            "w20_lib/audit.mjs": (
                "import fs from 'node:fs';\n"
                "import path from 'node:path';\n"
                "export function appendAudit(filePath, line) {\n"
                "  fs.writeFileSync(filePath, line + '\\n', 'utf8');\n"
                "  return fs.readFileSync(filePath, 'utf8').trim().split('\\n');\n"
                "}\n"
            ),
            "w20_entry.mjs": _js_entry(
                "import { appendAudit } from './w20_lib/audit.mjs';\n"
                "function runEntry() { return { lines: appendAudit('logs/2026/audit.log', 'deploy:ok') }; }"
            ),
        },
        "w20_lib/audit.mjs",
        "  fs.writeFileSync(filePath, line + '\\n', 'utf8');",
        "  fs.mkdirSync(path.dirname(filePath), { recursive: true });\n  fs.writeFileSync(filePath, line + '\\n', 'utf8');",
        "  return [];",
        "Call `fs.mkdirSync(path.dirname(filePath), { recursive: true })` before appending to `audit.log`.",
        "direct_exec",
    )

    add(
        "d09", "stateful_host_fault_world", "ruby/pstore", "ruby",
        "w20_entry.rb", "ruby w20_entry.rb",
        "Reads KV store `data/kv.txt` with a corrupted blank/malformed line and computes key map via `w20_lib/kv.rb` -> `w20_entry.rb`.",
        {
            "data/kv.txt": "alpha=10\nBROKEN_LINE_NO_EQ\nbeta=25\n",
            "w20_lib/kv.rb": (
                "module W20KV\n"
                "  def self.load_map(path)\n"
                "    out = {}\n"
                "    File.readlines(path, chomp: true).each do |ln|\n"
                "      next if ln.empty?\n"
                "      raise 'malformed kv line' unless ln.include?('=')\n"
                "      k, v = ln.split('=', 2)\n"
                "      out[k] = v.to_i\n"
                "    end\n"
                "    out\n"
                "  end\n"
                "end\n"
            ),
            "w20_entry.rb": _rb_entry(
                "require_relative 'w20_lib/kv'\n"
                "def run_entry; { kv: W20KV.load_map('data/kv.txt') }; end"
            ),
        },
        "w20_lib/kv.rb",
        "      raise 'malformed kv line' unless ln.include?('=')",
        "      next unless ln.include?('=')",
        "      return {}",
        "Skip malformed lines without `=` when recovering `data/kv.txt` instead of aborting.",
        "bugfix",
    )

    add(
        "d10", "stateful_host_fault_world", "ruby/delegate", "ruby",
        "w20_entry.rb", "ruby w20_entry.rb",
        "Loads optional override file `cfg/override.json` (absent on disk) over `cfg/defaults.json` via `w20_lib/cfg.rb` -> `w20_entry.rb`.",
        {
            "cfg/defaults.json": "{\"retries\":3,\"timeout\":15}\n",
            "w20_lib/cfg.rb": (
                "require 'json'\n"
                "module W20Cfg\n"
                "  def self.load_all(base_path, ov_path)\n"
                "    base = JSON.parse(File.read(base_path))\n"
                "    ov = JSON.parse(File.read(ov_path))\n"
                "    base.merge(ov)\n"
                "  end\n"
                "end\n"
            ),
            "w20_entry.rb": _rb_entry(
                "require_relative 'w20_lib/cfg'\n"
                "def run_entry; { cfg: W20Cfg.load_all('cfg/defaults.json', 'cfg/override.json') }; end"
            ),
        },
        "w20_lib/cfg.rb",
        "    ov = JSON.parse(File.read(ov_path))",
        "    ov = File.exist?(ov_path) ? JSON.parse(File.read(ov_path)) : {}",
        "    ov = { 'retries' => 0 }",
        "Check `File.exist?(ov_path)` before reading optional `cfg/override.json`.",
        "direct_exec",
    )

    add(
        "d11", "stateful_host_fault_world", "spf13/afero", "go",
        "w20_entry.go", "go run w20_entry.go w20_state.go",
        "Persists JSON state to `tmp_state/out/status.json` when parent dirs are missing in `w20_state.go` -> `w20_entry.go`.",
        {
            "w20_state.go": (
                "package main\n\n"
                "import (\n"
                "\t\"os\"\n"
                "\t\"path/filepath\"\n"
                ")\n\n"
                "func SaveAndRead(p string, body string) string {\n"
                "\t_ = filepath.Dir(p)\n"
                "\tif err := os.WriteFile(p, []byte(body), 0644); err != nil { panic(err) }\n"
                "\tb, err := os.ReadFile(p)\n"
                "\tif err != nil { panic(err) }\n"
                "\treturn string(b)\n"
                "}\n"
            ),
            "w20_entry.go": _go_entry(
                "func runEntry() map[string]string {\n"
                "\treturn map[string]string{\"saved\": SaveAndRead(\"tmp_state/out/status.json\", \"ready\")}\n"
                "}"
            ),
        },
        "w20_state.go",
        "\t_ = filepath.Dir(p)",
        "\tif err := os.MkdirAll(filepath.Dir(p), 0755); err != nil { panic(err) }",
        "\treturn \"bad\"",
        "Call `os.MkdirAll(filepath.Dir(p), 0755)` before `os.WriteFile` in `SaveAndRead`.",
        "bugfix",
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
    mode = spec["mode"]
    slug_safe = repo_slug.lower().replace("/", "-").replace(".", "-")
    tid = f"w20b-{code}-{lang[:2]}-{slug_safe}"

    # 1. Sparse clone real OSS repo & select genuine compact upstream files
    with sparse_clone_repo(repo_slug) as (repo_dir, sha, lic):
        upstream_files = select_upstream_files(
            repo_dir,
            min_files=6,
            max_files=18,
            max_file_bytes=24_000,
            max_total_bytes=160_000,
        )
        if not upstream_files:
            # Fallback: grab top-level text/source files
            for p in sorted(repo_dir.rglob("*")):
                if p.is_file() and ".git" not in p.parts and p.stat().st_size <= 24_000:
                    rel = p.relative_to(repo_dir).as_posix()
                    try:
                        upstream_files[rel] = p.read_bytes()
                    except Exception:
                        continue
                    if len(upstream_files) >= 12:
                        break
        upstream_count = len(upstream_files)

    # 2. Compose workspace (real upstream files + multi-file app modules)
    ws_files: dict[str, bytes | str] = dict(upstream_files)
    for rel, content in spec["app_files"].items():
        ws_files[rel] = content

    # 3. Verify buggy workspace FAILS classically, and patched workspace PASSES natively to capture exact ground-truth JSON!
    with tempfile.TemporaryDirectory(prefix="w20b_probe_") as td:
        ws = Path(td) / "repo"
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

        # Apply gold edits to capture exact expected output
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

    # 4. Package workspace tar.gz under runs/stage17-wave20-frontier-stretch/workspaces/
    tar_path = OUT_DIR / "workspaces" / f"{tid}.tar.gz"
    tar_rel = tar_path.relative_to(REPO_ROOT).as_posix()
    tar_sha, file_count, total_bytes = write_workspace_tar_gz(tar_path, ws_files)

    hidden_script = make_hidden_verifier_script(
        entry_cmd=spec["entry_cmd"],
        expected_output=expected_out,
        is_family_e=False,
    )

    is_direct = mode == "direct_exec"
    sys_prompt = NEUTRAL_DIRECT_EXEC_SYSTEM if is_direct else NEUTRAL_VLOOP_SYSTEM
    user_prompt = build_neutral_user_prompt(
        repo_name=repo_slug,
        language=lang,
        file_count=file_count,
        entry_command=spec["entry_cmd"],
        input_summary=spec["input_summary"],
        mode="direct_exec" if is_direct else "vloop",
    )
    leaks = check_prompt_neutrality(sys_prompt + "\n" + user_prompt)
    if leaks:
        raise RuntimeError(f"{tid}: prompt neutrality leak: {leaks}")

    verifier: dict[str, Any] = {
        "kind": "large_repo_direct_exec" if is_direct else "large_repo_bugfix",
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
        "target_files": [spec["target_file"]],
        "gold_edits": spec["gold_edits"],
        "neg_edits": spec["neg_edits"],
        "expected_direct_output": expected_out,
        "neg_direct_output": neg_out,
    }
    if is_direct:
        verifier["direct_exec_mode"] = True

    oss_url = f"https://github.com/{repo_slug}"
    row: dict[str, Any] = {
        "id": tid,
        "task_id": tid,
        "schema": "lm-exe-large-repo/v1",
        "split": "train",
        "track": f"wave20b_bold_healing_{mode}",
        "subtrack": fam,
        "operator": "resilient_direct_exec" if is_direct else "bold_multifile_heal",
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
            "pillar": "wave20b_bold_healing",
            "mode": mode,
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

    # 5. Live verify: Classical FAIL + direct_exec GOLD/NEG + exec_and_patch GOLD/NEG
    cls_res = run_native_hidden_verifier(row, edits=None)
    assert not cls_res["passed"], f"{tid}: classical native unexpectedly passed"

    gold_json = json.dumps(expected_out, separators=(",", ":"), sort_keys=True)
    neg_json = json.dumps(neg_out, separators=(",", ":"), sort_keys=True)
    dg = grade_direct_exec(row, f"```json\n{gold_json}\n```")
    dn = grade_direct_exec(row, f"```json\n{neg_json}\n```")
    assert dg["passed"] and not dn["passed"], f"{tid}: direct_exec check failed: dg={dg} dn={dn}"

    eg = grade_exec_and_patch(row, json.dumps({"edits": spec["gold_edits"], "output": expected_out}))
    en = grade_exec_and_patch(row, json.dumps({"edits": spec["neg_edits"], "output": neg_out}))
    assert eg["passed"] and eg["joint_pass"] and not en["passed"], f"{tid}: exec_and_patch check failed: eg={eg} en={en}"

    # 6. Capture genuine live LargeRepoExecLoopEnv teacher trajectory (`top1 <= 1`)
    with LargeRepoExecLoopEnv(row, max_turns=6) as env:
        env.reset()
        init_msgs = list(env.messages)
        read_reqs = [{"path": spec["entry_file"], "start_line": 1, "end_line": 120}]
        for app_f in sorted(spec["app_files"].keys()):
            if app_f != spec["entry_file"] and not app_f.endswith("__init__.py") and len(read_reqs) < 4:
                read_reqs.append({"path": app_f, "start_line": 1, "end_line": 120})
        t1_think = f"Inspect `{spec['entry_file']}` and `{spec['target_file']}` to trace the concrete invocation and identify the root defect."
        t1_call = "<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"requests": read_reqs}}, separators=(",", ":")) + "</tool_call>"
        r1 = env.step(t1_call, thinking=t1_think)
        assert not r1.done and r1.tool_result.get("ok"), f"{tid}: Turn 1 repo.read failed: {r1.tool_result}"

        traj_msgs: list[dict[str, Any]] = [
            *init_msgs,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t1_think},
                    {"type": "text", "text": t1_call},
                ],
            },
            r1.observation_message,
        ]

        if is_direct:
            t2_think = (
                f"Root defect in `{spec['target_file']}`: {spec['diag_summary']} "
                f"Semantically healing this defect on the concrete inputs yields the exact output envelope."
            )
            t2_vis = f"```json\n{gold_json}\n```"
            r2 = env.step(t2_vis, thinking=t2_think)
            assert r2.done and r2.passed, f"{tid}: direct_exec env GOLD failed: {r2}"
            traj_msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t2_think},
                    {"type": "text", "text": t2_vis},
                ],
            })
        else:
            ed = spec["gold_edits"][0]
            t2_think = f"Root defect in `{ed['file']}`: {spec['diag_summary']} Apply minimal patch via `repo.edit`."
            t2_call = "<tool_call>" + json.dumps(
                {"name": "repo.edit", "arguments": {"path": ed["file"], "old": ed["old"], "new": ed["new"]}},
                separators=(",", ":"),
            ) + "</tool_call>"
            r2 = env.step(t2_call, thinking=t2_think)
            assert not r2.done and r2.tool_result.get("ok"), f"{tid}: Turn 2 repo.edit failed: {r2.tool_result}"
            traj_msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t2_think},
                    {"type": "text", "text": t2_call},
                ],
            })
            traj_msgs.append(r2.observation_message)

            t3_think = "Minimal patch applied cleanly; submit the exact verified semantic JSON output envelope."
            t3_vis = f"```json\n{gold_json}\n```"
            r3 = env.step(t3_vis, thinking=t3_think)
            assert r3.done and r3.passed, f"{tid}: bugfix env GOLD failed: {r3}"
            traj_msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t3_think},
                    {"type": "text", "text": t3_vis},
                ],
            })

    # Assert zero line repetition in assistant messages
    for m in traj_msgs:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    txt = part.get("thinking") or part.get("text") or ""
                    assert check_text_max_repeated_line(txt) <= 1, f"{tid}: repeated line in teacher_ll"

    teacher_row = {
        "id": f"w20b_ll_{tid}",
        "task_id": tid,
        "split": "train",
        "track": f"wave20b_bold_healing_{mode}_ll",
        "subtrack": fam,
        "operator": row["operator"],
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
        "passed": True,
        "score": 1.0,
        "messages": traj_msgs,
    }
    return row, teacher_row


def build_wave20b() -> dict[str, Any]:
    specs = _build_specs()
    assert len(specs) == 44, f"Expected 44 specs, got {len(specs)}"

    heldout = union_ledger(load_heldout_ledger())["repos"]
    prior = load_prior_train_ledger()["repos"]
    seen: set[str] = set()
    for s in specs:
        assert s["family"] != "unhinted_adversarial_no_overheal", "Family E forbidden in Wave 20B"
        nr = norm_repo(s["repo_slug"])
        assert nr not in seen, f"Duplicate Wave 20B repo: {s['repo_slug']}"
        assert nr not in heldout, f"Held-out repo contamination: {s['repo_slug']}"
        assert nr not in prior, f"Prior train repo overlap: {s['repo_slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    lang_counts: dict[str, int] = {}

    for i, sp in enumerate(specs, start=1):
        print(f"[Wave20B {i:02d}/44] Cloning & verifying {sp['repo_slug']} ({sp['family']}, {sp['mode']}, {sp['language']})...", flush=True)
        row, trow = _build_one_task(sp)
        vloop_rows.append(row)
        teacher_rows.append(trow)
        fam_counts[sp["family"]] = fam_counts.get(sp["family"], 0) + 1
        mode_counts[sp["mode"]] = mode_counts.get(sp["mode"], 0) + 1
        lang_counts[sp["language"]] = lang_counts.get(sp["language"], 0) + 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave20b_bold_healing_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave20b_bold_healing_teacher_ll.jsonl", teacher_rows)

    summary = {
        "pillar": "wave20b_bold_healing",
        "total_tasks": len(vloop_rows),
        "unique_oss_repos": len(seen),
        "family_e_count": 0,
        "by_family": fam_counts,
        "by_mode": mode_counts,
        "by_language": lang_counts,
        "teacher_ll_rows": len(teacher_rows),
    }
    print("[Wave20B] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave20b()
