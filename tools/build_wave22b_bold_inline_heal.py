#!/usr/bin/env python3
"""Wave 22B — Bold Multi-File Inline-Patch & Direct Semantic Healing (`wave22b_bold_inline_heal_rl`).

Targets Stage 19n (`c0e96fff`) BugResilienceBench v2 Bold Families A–D weaknesses:
  - `exec_and_patch` Native (`17/32 = 53.1%`): `7` `empty_patch_on_buggy_repo`, `3` `edit_old_snippet_not_found`.
  - `direct_exec` (`12/32 = 37.5%`): `10` `payload_mismatch`, `6` `status_not_ok:error`.

Builds 44 fresh, zero-leakage, permissive pinned-SHA real-OSS multi-file healing tasks:
  - 11 `deep_crossfile_crash`       (6 inline-patch `large_repo_bugfix`, 5 bold `large_repo_direct_exec`)
  - 11 `real_git_bug_commit`        (6 inline-patch `large_repo_bugfix`, 5 bold `large_repo_direct_exec`)
  - 11 `multifile_draft_incomplete` (6 inline-patch `large_repo_bugfix`, 5 bold `large_repo_direct_exec`)
  - 11 `stateful_host_fault_world`  (6 inline-patch `large_repo_bugfix`, 5 bold `large_repo_direct_exec`)
  - ZERO conservative Family E (`unhinted_adversarial_no_overheal`)!

44 distinct unseen real-OSS GitHub repos across 5 native languages verified live:
  - Python (12), JavaScript/Node (10), Ruby (10), Go (6), C++ (6) = 44 repos!
  - Strictly ZERO overlap with Wave 22A, ALL held-out benchmarks, AND ALL prior Waves 1–21!

EXACT native `wave20b_bold_healing_vloop` + `inline_patch` schema:
  - ZERO `repo.edit` tool calls anywhere (NEVER uses the broken `repo.edit` schema of `wave21b_bold_patch`!).
  - `large_repo_bugfix` rows use `NEUTRAL_EXEC_AND_PATCH_SYSTEM` + `build_neutral_user_prompt(..., mode="exec_and_patch")`
    + read-only/inline-patch contract, submitting fenced ````json\n{"edits": [...], "output": {...}}\n````.
  - `large_repo_direct_exec` rows use `NEUTRAL_DIRECT_EXEC_SYSTEM` + `build_neutral_user_prompt(..., mode="direct_exec")`,
    submitting fenced ````json\n{"status":"ok","exit_code":0,"error_type":null,"payload":...}\n````.
  - 100% live build-time verification: Classical FAIL, empty-patch FAIL, wrong-patch FAIL,
    `grade_direct_exec` GOLD/NEG, `grade_exec_and_patch` GOLD/NEG, and live `LargeRepoExecLoopEnv` GOLD PASS!

Outputs under `runs/stage20-wave22-psb-and-bold-inline/`:
  - `workspaces/w22b-*.tar.gz`
  - `wave22b_bold_inline_heal_rl.jsonl` (44 `LargeRepoExecLoopEnv` RL rows)
  - `wave22b_bold_inline_heal_ll.jsonl` (44 verified inline-patch / direct-exec teacher LL rows, `top1 <= 1`)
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
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_EXEC_AND_PATCH_SYSTEM,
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
from wave22_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_wave22_heldout_ledger,
    norm_repo,
    sparse_clone_repo,
    union_ledger,
    write_jsonl,
)

INLINE_PATCH_TOOL_CONTRACT = (
    "Interactive repository tools (budget: 8 turns total):\n"
    'Emit ONE tool call per turn wrapped verbatim in `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`:\n'
    '- `repo.list`: `{"glob": "**/*", "offset": 0, "max_results": 80}` — list matching files with line counts & byte sizes.\n'
    '- `repo.search`: `{"pattern": "regex", "glob": "*", "max_results": 40}` — search file contents (returns `file:line: snippet`).\n'
    '- `repo.read`: `{"path": "rel/path", "start_line": 1, "end_line": 220}` (or batch `{"requests": [{"path": "...", "start_line": 1, "end_line": 180}, ...]}`) — read line-numbered source.\n'
    'When finished, respond WITHOUT `<tool_call>` with a fenced ```json object containing BOTH `"edits"` and `"output"`.'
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
        '\t"encoding/json"\n'
        '\t"fmt"\n'
        ")\n\n"
        "type Envelope struct {\n"
        '\tStatus    string      `json:"status"`\n'
        '\tExitCode  int         `json:"exit_code"`\n'
        '\tErrorType *string     `json:"error_type"`\n'
        '\tPayload   interface{} `json:"payload"`\n'
        "}\n\n"
        f"{body}\n"
        "func main() {\n"
        "\tp := runEntry()\n"
        '\tb, err := json.Marshal(Envelope{Status: "ok", ExitCode: 0, ErrorType: nil, Payload: p})\n'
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
        '    std::cout << "{\\"status\\":\\"ok\\",\\"exit_code\\":0,\\"error_type\\":null,\\"payload\\":" << payload << "}\\n";\n'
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
        target_file: str,
        old_snip: str,
        new_snip: str,
        neg_snip: str,
        diag_summary: str,
        mode: str,  # "bugfix" or "direct_exec"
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
            "target_file": target_file,
            "gold_edits": [{"file": target_file, "old": old_snip, "new": new_snip}],
            "neg_edits": [{"file": target_file, "old": old_snip, "new": neg_snip}],
            "diag_summary": diag_summary,
            "mode": mode,
        })

    # =========================================================================
    # FAMILY A: deep_crossfile_crash (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================

    # A01 (Py, bugfix)
    add(
        "a01", "deep_crossfile_crash", "asottile/pyupgrade", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Upgrades 3 format-call AST records including one with `args: None` via `w22_app/fmt.py` -> `w22_app/rewriter.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/fmt.py": (
                "def rewrite_placeholders(tpl, args):\n"
                "    count = len(args)\n"
                "    out = tpl\n"
                "    for i in range(count):\n"
                "        out = out.replace('{' + str(i) + '}', '{}')\n"
                "    return out\n"
            ),
            "w22_app/rewriter.py": (
                "from w22_app.fmt import rewrite_placeholders\n"
                "def rewrite_all(records):\n"
                "    return [{'id': r['id'], 'tpl': rewrite_placeholders(r['tpl'], r['args'])} for r in records]\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.rewriter import rewrite_all\n"
                "def run_entry():\n"
                "    recs = [{'id':'r1','tpl':'{0}-{1}','args':['a','b']},{'id':'r2','tpl':'plain','args':None},{'id':'r3','tpl':'{0}!','args':['x']}]\n"
                "    return {'rewritten': rewrite_all(recs)}"
            ),
        },
        "w22_app/fmt.py",
        "    count = len(args)",
        "    if not args:\n        return tpl\n    count = len(args)",
        "    if not args:\n        return ''\n    count = len(args)",
        "Guard `args is None` in `rewrite_placeholders` by returning `tpl` unchanged.",
        "bugfix",
    )

    # A02 (Py, direct_exec)
    add(
        "a02", "deep_crossfile_crash", "asottile/yesqa", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Prunes unused noqa codes from 3 source lines including a line with `codes: []` via `w22_app/noqa.py` -> `w22_app/cleaner.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/noqa.py": (
                "def first_kept_code(active, declared):\n"
                "    kept = [c for c in declared if c in active]\n"
                "    return kept[0]\n"
            ),
            "w22_app/cleaner.py": (
                "from w22_app.noqa import first_kept_code\n"
                "def summarize_lines(lines):\n"
                "    return [{'line': x['line'], 'keep': first_kept_code(set(x['active']), x['declared'])} for x in lines]\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.cleaner import summarize_lines\n"
                "def run_entry():\n"
                "    rows = [{'line':1,'active':['F401'],'declared':['F401','E501']},{'line':2,'active':[],'declared':['F401']},{'line':3,'active':['E501'],'declared':['E501']}]\n"
                "    return {'lines': summarize_lines(rows)}"
            ),
        },
        "w22_app/noqa.py",
        "    return kept[0]",
        "    return kept[0] if kept else None",
        "    return kept[0] if kept else 'NONE'",
        "Return `None` when `kept` is empty instead of indexing `kept[0]`.",
        "direct_exec",
    )

    # A03 (Py, bugfix)
    add(
        "a03", "deep_crossfile_crash", "asottile/reorder-python-imports", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Partitions 4 import entries including a relative import with `module: None` via `w22_app/classify.py` -> `w22_app/sorter.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/classify.py": (
                "STDLIB = {'os', 'sys', 'json'}\n"
                "def bucket_for(entry):\n"
                "    root = entry['module'].split('.')[0]\n"
                "    if root in STDLIB:\n"
                "        return 'stdlib'\n"
                "    return 'third_party'\n"
            ),
            "w22_app/sorter.py": (
                "from w22_app.classify import bucket_for\n"
                "def group_imports(entries):\n"
                "    out = {'stdlib': [], 'third_party': [], 'local': []}\n"
                "    for e in entries:\n"
                "        out[bucket_for(e)].append(e['name'])\n"
                "    return out\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.sorter import group_imports\n"
                "def run_entry():\n"
                "    ents = [{'name':'os','module':'os'},{'name':'util','module':None},{'name':'req','module':'requests.api'},{'name':'sys','module':'sys'}]\n"
                "    return group_imports(ents)"
            ),
        },
        "w22_app/classify.py",
        "    root = entry['module'].split('.')[0]",
        "    if not entry.get('module'):\n        return 'local'\n    root = entry['module'].split('.')[0]",
        "    if not entry.get('module'):\n        return 'stdlib'\n    root = entry['module'].split('.')[0]",
        "Classify entries with `module is None` as `'local'` before calling `.split('.')`.",
        "bugfix",
    )

    # A04 (JS, bugfix)
    add(
        "a04", "deep_crossfile_crash", "alexreardon/tiny-warning", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Evaluates 3 warning checks where check 2 has `meta: null` via `w22_app/format.cjs` -> `w22_app/warn.cjs`.",
        {
            "w22_app/format.cjs": (
                "function formatScope(meta) {\n"
                "  return meta.scope.toUpperCase();\n"
                "}\n"
                "module.exports = { formatScope };\n"
            ),
            "w22_app/warn.cjs": (
                "const { formatScope } = require('./format.cjs');\n"
                "function collectWarnings(items) {\n"
                "  return items.filter((x) => !x.ok).map((x) => formatScope(x.meta) + ':' + x.msg);\n"
                "}\n"
                "module.exports = { collectWarnings };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { collectWarnings } = require('./w22_app/warn.cjs');\n"
                "function runEntry() {\n"
                "  const items = [\n"
                "    { ok: true, meta: { scope: 'ui' }, msg: 'ok' },\n"
                "    { ok: false, meta: null, msg: 'missing prop' },\n"
                "    { ok: false, meta: { scope: 'api' }, msg: 'deprecated' }\n"
                "  ];\n"
                "  return { warnings: collectWarnings(items) };\n"
                "}"
            ),
        },
        "w22_app/format.cjs",
        "  return meta.scope.toUpperCase();",
        "  if (!meta || !meta.scope) return 'GLOBAL';\n  return meta.scope.toUpperCase();",
        "  if (!meta || !meta.scope) return 'ERR';\n  return meta.scope.toUpperCase();",
        "Guard null `meta` in `formatScope`, defaulting missing scope to `'GLOBAL'`.",
        "bugfix",
    )

    # A05 (JS, direct_exec)
    add(
        "a05", "deep_crossfile_crash", "isaacs/once", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Invokes 3 guarded callbacks including an entry with `fn: null` via `w22_app/wrap.cjs` -> `w22_app/run.cjs`.",
        {
            "w22_app/wrap.cjs": (
                "function makeOnce(fn) {\n"
                "  let called = false;\n"
                "  let val = null;\n"
                "  return function (x) {\n"
                "    if (!called) {\n"
                "      called = true;\n"
                "      val = fn(x);\n"
                "    }\n"
                "    return val;\n"
                "  };\n"
                "}\n"
                "module.exports = { makeOnce };\n"
            ),
            "w22_app/run.cjs": (
                "const { makeOnce } = require('./wrap.cjs');\n"
                "function execTasks(tasks) {\n"
                "  return tasks.map((t) => {\n"
                "    const w = makeOnce(t.fn);\n"
                "    return { id: t.id, first: w(t.a), second: w(t.b) };\n"
                "  });\n"
                "}\n"
                "module.exports = { execTasks };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { execTasks } = require('./w22_app/run.cjs');\n"
                "function runEntry() {\n"
                "  const tasks = [\n"
                "    { id: 't1', fn: (v) => v * 2, a: 3, b: 9 },\n"
                "    { id: 't2', fn: null, a: 4, b: 8 },\n"
                "    { id: 't3', fn: (v) => v + 1, a: 5, b: 10 }\n"
                "  ];\n"
                "  return { results: execTasks(tasks) };\n"
                "}"
            ),
        },
        "w22_app/wrap.cjs",
        "      val = fn(x);",
        "      val = typeof fn === 'function' ? fn(x) : null;",
        "      val = typeof fn === 'function' ? fn(x) : -1;",
        "Guard non-function `fn` in `makeOnce`, returning `null` instead of throwing TypeError.",
        "direct_exec",
    )

    # A06 (JS, bugfix)
    add(
        "a06", "deep_crossfile_crash", "isaacs/which", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Resolves 3 executable names against PATH dirs where dir list has a `null` entry via `w22_app/pathscan.cjs` -> `w22_app/which.cjs`.",
        {
            "w22_app/pathscan.cjs": (
                "function joinExe(dir, cmd) {\n"
                "  return dir.replace(/\\/+$/, '') + '/' + cmd;\n"
                "}\n"
                "module.exports = { joinExe };\n"
            ),
            "w22_app/which.cjs": (
                "const { joinExe } = require('./pathscan.cjs');\n"
                "function resolveCmds(dirs, bins, cmds) {\n"
                "  const set = new Set(bins);\n"
                "  return cmds.map((c) => {\n"
                "    for (const d of dirs) {\n"
                "      const full = joinExe(d, c);\n"
                "      if (set.has(full)) return full;\n"
                "    }\n"
                "    return null;\n"
                "  });\n"
                "}\n"
                "module.exports = { resolveCmds };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { resolveCmds } = require('./w22_app/which.cjs');\n"
                "function runEntry() {\n"
                "  const dirs = [null, '/usr/bin/', '/bin'];\n"
                "  const bins = ['/usr/bin/git', '/bin/sh'];\n"
                "  return { resolved: resolveCmds(dirs, bins, ['git', 'sh', 'nope']) };\n"
                "}"
            ),
        },
        "w22_app/pathscan.cjs",
        "  return dir.replace(/\\/+$/, '') + '/' + cmd;",
        "  if (!dir) return '';\n  return dir.replace(/\\/+$/, '') + '/' + cmd;",
        "  return '/wrong/' + cmd;",
        "Guard null/empty `dir` in `joinExe` by returning `''` before `.replace(...)`.",
        "bugfix",
    )

    # A07 (Ruby, bugfix)
    add(
        "a07", "deep_crossfile_crash", "ruby/securerandom", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Formats 3 token prefixes including one with `prefix: nil` via `w22_app/token.rb` -> `w22_app/issuer.rb`.",
        {
            "w22_app/token.rb": (
                "module TokenFmt\n"
                "  def self.build(prefix, body)\n"
                "    prefix.strip.downcase + '_' + body\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/issuer.rb": (
                "require_relative 'token'\n"
                "module Issuer\n"
                "  def self.issue(specs)\n"
                "    specs.map { |s| TokenFmt.build(s[:prefix], s[:body]) }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/issuer'\n"
                "def run_entry\n"
                "  specs = [{ prefix: 'API', body: 'aa11' }, { prefix: nil, body: 'bb22' }, { prefix: 'TOK', body: 'cc33' }]\n"
                "  { tokens: Issuer.issue(specs) }\n"
                "end"
            ),
        },
        "w22_app/token.rb",
        "    prefix.strip.downcase + '_' + body",
        "    p = prefix.to_s.strip.downcase\n    p.empty? ? body : p + '_' + body",
        "    p = prefix.to_s.strip.downcase\n    'nil_' + body",
        "Guard `prefix == nil` in `TokenFmt.build` so nil/empty prefix returns `body` without NoMethodError.",
        "bugfix",
    )

    # A08 (Ruby, direct_exec)
    add(
        "a08", "deep_crossfile_crash", "ruby/weakref", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Dereferences 3 weak handles including one reclaimed (`alive: false`) via `w22_app/ref.rb` -> `w22_app/cache.rb`.",
        {
            "w22_app/ref.rb": (
                "module WeakBox\n"
                "  def self.deref(entry)\n"
                "    raise 'RefError' unless entry[:alive]\n"
                "    entry[:val]\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/cache.rb": (
                "require_relative 'ref'\n"
                "module WeakCache\n"
                "  def self.read_all(entries)\n"
                "    entries.map { |e| { id: e[:id], val: WeakBox.deref(e) } }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/cache'\n"
                "def run_entry\n"
                "  ents = [{ id: 'a', alive: true, val: 10 }, { id: 'b', alive: false, val: 20 }, { id: 'c', alive: true, val: 30 }]\n"
                "  { items: WeakCache.read_all(ents) }\n"
                "end"
            ),
        },
        "w22_app/ref.rb",
        "    raise 'RefError' unless entry[:alive]\n    entry[:val]",
        "    return nil unless entry[:alive]\n    entry[:val]",
        "    return -1 unless entry[:alive]\n    entry[:val]",
        "Return `nil` instead of raising `RefError` when a weak cache entry is no longer alive.",
        "direct_exec",
    )

    # A09 (Go, bugfix)
    add(
        "a09", "deep_crossfile_crash", "hashicorp/go-hclog", "go",
        "w22_entry.go", "go run w22_entry.go w22_fmt.go",
        "Formats 3 structured log events including one with a nil `*string` field via `w22_fmt.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_fmt.go": (
                "package main\n\n"
                "type LogEvent struct {\n"
                "\tLevel string\n"
                "\tMsg   *string\n"
                "}\n\n"
                "func formatEvent(ev LogEvent) string {\n"
                "\treturn ev.Level + \":\" + *ev.Msg\n"
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func strPtr(s string) *string { return &s }\n"
                "func runEntry() interface{} {\n"
                "\tevs := []LogEvent{\n"
                '\t\t{Level: "INFO", Msg: strPtr("boot")},\n'
                '\t\t{Level: "WARN", Msg: nil},\n'
                '\t\t{Level: "DEBUG", Msg: strPtr("ready")},\n'
                "\t}\n"
                "\tout := make([]string, 0, len(evs))\n"
                "\tfor _, e := range evs {\n"
                "\t\tout = append(out, formatEvent(e))\n"
                "\t}\n"
                '\treturn map[string]interface{}{"lines": out}\n'
                "}"
            ),
        },
        "w22_fmt.go",
        '\treturn ev.Level + ":" + *ev.Msg',
        '\tif ev.Msg == nil {\n\t\treturn ev.Level + ":<empty>"\n\t}\n\treturn ev.Level + ":" + *ev.Msg',
        '\tif ev.Msg == nil {\n\t\treturn ev.Level + ":ERR"\n\t}\n\treturn ev.Level + ":" + *ev.Msg',
        "Guard nil `ev.Msg` pointer in `formatEvent`, returning `ev.Level + \":<empty>\"` instead of nil-deref panic.",
        "bugfix",
    )

    # A10 (Go, direct_exec)
    add(
        "a10", "deep_crossfile_crash", "kr/pretty", "go",
        "w22_entry.go", "go run w22_entry.go w22_slice.go",
        "Summarizes 3 slice windows including an empty slice `[]int{}` via `w22_slice.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_slice.go": (
                "package main\n\n"
                "func sliceEdges(xs []int) []int {\n"
                "\treturn []int{xs[0], xs[len(xs)-1]}\n"
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func runEntry() interface{} {\n"
                "\tgroups := [][]int{{2, 5, 9}, {}, {7}}\n"
                "\tout := make([][]int, 0, len(groups))\n"
                "\tfor _, g := range groups {\n"
                "\t\tout = append(out, sliceEdges(g))\n"
                "\t}\n"
                '\treturn map[string]interface{}{"edges": out}\n'
                "}"
            ),
        },
        "w22_slice.go",
        "\treturn []int{xs[0], xs[len(xs)-1]}",
        "\tif len(xs) == 0 {\n\t\treturn []int{}\n\t}\n\treturn []int{xs[0], xs[len(xs)-1]}",
        "\tif len(xs) == 0 {\n\t\treturn []int{0, 0}\n\t}\n\treturn []int{xs[0], xs[len(xs)-1]}",
        "Guard empty slice `len(xs) == 0` in `sliceEdges`, returning empty `[]int{}` instead of index panic.",
        "direct_exec",
    )

    # A11 (C++, bugfix)
    add(
        "a11", "deep_crossfile_crash", "martinmoene/span-lite", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_a11 && /tmp/w22_a11",
        "Takes safe subspan prefixes of `[10, 20, 30]` with requested count `5` via `w22_span.hpp` -> `w22_entry.cpp`.",
        {
            "w22_span.hpp": (
                "#pragma once\n"
                "#include <stdexcept>\n"
                "#include <vector>\n"
                "inline int sum_first_n(const std::vector<int>& v, size_t n) {\n"
                "    int acc = 0;\n"
                "    for (size_t i = 0; i < n; ++i) {\n"
                "        acc += v.at(i);\n"
                "    }\n"
                "    return acc;\n"
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_span.hpp"',
                "std::string run_entry() {\n"
                "    std::vector<int> v{10, 20, 30};\n"
                "    int s1 = sum_first_n(v, 2);\n"
                "    int s2 = sum_first_n(v, 5);\n"
                '    return "{\\"s1\\":" + std::to_string(s1) + ",\\"s2\\":" + std::to_string(s2) + "}";\n'
                "}"
            ),
        },
        "w22_span.hpp",
        "    for (size_t i = 0; i < n; ++i) {",
        "    size_t lim = n < v.size() ? n : v.size();\n    for (size_t i = 0; i < lim; ++i) {",
        "    size_t lim = n < v.size() ? n : 1;\n    for (size_t i = 0; i < lim; ++i) {",
        "Clamp loop bound `n` to `v.size()` in `sum_first_n` to prevent `std::out_of_range`.",
        "bugfix",
    )

    # =========================================================================
    # FAMILY B: real_git_bug_commit (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================

    # B01 (Py, bugfix)
    add(
        "b01", "real_git_bug_commit", "asottile/flake8-typing-imports", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Checks typing symbol availability on Python `(3, 10)` vs `(3, 8)` via `w22_app/compat.py` -> `w22_app/checker.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/compat.py": (
                "def version_ge(cur, req):\n"
                "    # String comparison regression: '3.10' < '3.8'\n"
                "    return f'{cur[0]}.{cur[1]}' >= f'{req[0]}.{req[1]}'\n"
            ),
            "w22_app/checker.py": (
                "from w22_app.compat import version_ge\n"
                "def check_symbols(cur_ver, symbols):\n"
                "    return {s['name']: version_ge(cur_ver, tuple(s['min'])) for s in symbols}\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.checker import check_symbols\n"
                "def run_entry():\n"
                "    syms = [{'name':'ParamSpec','min':[3,10]},{'name':'TypedDict','min':[3,8]},{'name':'Self','min':[3,11]}]\n"
                "    res = check_symbols((3, 10), syms)\n"
                "    assert res['TypedDict'] is True\n"
                "    return res"
            ),
        },
        "w22_app/compat.py",
        "    return f'{cur[0]}.{cur[1]}' >= f'{req[0]}.{req[1]}'",
        "    return (cur[0], cur[1]) >= (req[0], req[1])",
        "    return cur[0] > req[0]",
        "Compare numeric `(major, minor)` tuples instead of lexicographic strings in `version_ge`.",
        "bugfix",
    )

    # B02 (Py, direct_exec)
    add(
        "b02", "real_git_bug_commit", "python-trio/sniffio", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Detects active async backend with fallback stack restore via `w22_app/ctx.py` -> `w22_app/detect.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/ctx.py": (
                "def resolve_backend(stack):\n"
                "    # Regression: inspects bottom of stack instead of top\n"
                "    if not stack:\n"
                "        return None\n"
                "    return stack[0]\n"
            ),
            "w22_app/detect.py": (
                "from w22_app.ctx import resolve_backend\n"
                "def trace_backends(ops):\n"
                "    st = []\n"
                "    seen = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'enter': st.append(op[1])\n"
                "        elif op[0] == 'exit' and st: st.pop()\n"
                "        seen.append(resolve_backend(st))\n"
                "    return seen\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.detect import trace_backends\n"
                "def run_entry():\n"
                "    res = trace_backends([('enter','asyncio'),('enter','trio'),('exit',None)])\n"
                "    assert res == ['asyncio', 'trio', 'asyncio']\n"
                "    return {'trace': res}"
            ),
        },
        "w22_app/ctx.py",
        "    return stack[0]",
        "    return stack[-1]",
        "    return stack[0] if len(stack) == 1 else 'unknown'",
        "Inspect top of context stack (`stack[-1]`) instead of `stack[0]` in `resolve_backend`.",
        "direct_exec",
    )

    # B03 (Py, bugfix)
    add(
        "b03", "real_git_bug_commit", "regebro/tzlocal", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Parses `/etc/timezone` style strings with inline comments and whitespace via `w22_app/tzparse.py` -> `w22_app/loader.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/tzparse.py": (
                "def clean_tz(raw):\n"
                "    # Regression: forgets to strip '#' comment before trimming\n"
                "    return raw.strip()\n"
            ),
            "w22_app/loader.py": (
                "from w22_app.tzparse import clean_tz\n"
                "def read_zones(lines):\n"
                "    return [clean_tz(ln) for ln in lines if clean_tz(ln)]\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.loader import read_zones\n"
                "def run_entry():\n"
                "    zones = read_zones(['  Europe/Berlin # local\\n', '# full comment\\n', 'UTC  '])\n"
                "    assert zones == ['Europe/Berlin', 'UTC']\n"
                "    return {'zones': zones}"
            ),
        },
        "w22_app/tzparse.py",
        "    return raw.strip()",
        "    return raw.split('#', 1)[0].strip()",
        "    return raw.replace('#', '').strip()",
        "Strip `#` inline comments before `.strip()` in `clean_tz`.",
        "bugfix",
    )

    # B04 (JS, bugfix)
    add(
        "b04", "real_git_bug_commit", "browserify/resolve", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Coalesces concurrent requests by key and clears key after completion via `w22_app/queue.cjs` -> `w22_app/inflight.cjs`.",
        {
            "w22_app/queue.cjs": (
                "function createTracker() {\n"
                "  const map = {};\n"
                "  return {\n"
                "    add(key, id) {\n"
                "      if (map[key]) { map[key].push(id); return false; }\n"
                "      map[key] = [id];\n"
                "      return true;\n"
                "    },\n"
                "    finish(key) {\n"
                "      const list = map[key] || [];\n"
                "      return list;\n"
                "    }\n"
                "  };\n"
                "}\n"
                "module.exports = { createTracker };\n"
            ),
            "w22_app/inflight.cjs": (
                "const { createTracker } = require('./queue.cjs');\n"
                "function replay() {\n"
                "  const tr = createTracker();\n"
                "  const f1 = tr.add('k1', 'r1');\n"
                "  const f2 = tr.add('k1', 'r2');\n"
                "  const done1 = tr.finish('k1');\n"
                "  const f3 = tr.add('k1', 'r3');\n"
                "  const done2 = tr.finish('k1');\n"
                "  if (!f3) throw new Error('stale_inflight_key');\n"
                "  return { started: [f1, f2, f3], batches: [done1, done2] };\n"
                "}\n"
                "module.exports = { replay };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { replay } = require('./w22_app/inflight.cjs');\n"
                "function runEntry() { return replay(); }"
            ),
        },
        "w22_app/queue.cjs",
        "      const list = map[key] || [];\n      return list;",
        "      const list = map[key] || [];\n      delete map[key];\n      return list;",
        "      const list = map[key] || [];\n      map[key] = [];\n      return list;",
        "Delete `map[key]` in `finish(key)` so subsequent requests with the same key start a fresh flight.",
        "bugfix",
    )

    # B05 (JS, direct_exec)
    add(
        "b05", "real_git_bug_commit", "isaacs/minimatch", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Matches glob patterns with negated `!*.tmp` filter via `w22_app/glob.cjs` -> `w22_app/filter.cjs`.",
        {
            "w22_app/glob.cjs": (
                "function matchSimple(pat, name) {\n"
                "  const neg = pat.startsWith('!');\n"
                "  const core = neg ? pat.slice(1) : pat;\n"
                "  const rx = new RegExp('^' + core.replace(/\\./g, '\\\\.').replace(/\\*/g, '.*') + '$');\n"
                "  const ok = rx.test(name);\n"
                "  return ok;\n"
                "}\n"
                "module.exports = { matchSimple };\n"
            ),
            "w22_app/filter.cjs": (
                "const { matchSimple } = require('./glob.cjs');\n"
                "function filterFiles(pat, files) {\n"
                "  return files.filter((f) => matchSimple(pat, f));\n"
                "}\n"
                "module.exports = { filterFiles };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { filterFiles } = require('./w22_app/filter.cjs');\n"
                "function runEntry() {\n"
                "  const kept = filterFiles('!*.tmp', ['a.js', 'b.tmp', 'c.ts']);\n"
                "  if (kept.includes('b.tmp')) throw new Error('negation_ignored');\n"
                "  return { kept };\n"
                "}"
            ),
        },
        "w22_app/glob.cjs",
        "  return ok;",
        "  return neg ? !ok : ok;",
        "  return false;",
        "Apply negation (`neg ? !ok : ok`) in `matchSimple` when pattern starts with `!`.",
        "direct_exec",
    )

    # B06 (JS, bugfix)
    add(
        "b06", "real_git_bug_commit", "sindresorhus/p-throttle", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Schedules 5 calls under rate limit `limit=2, interval=100ms` via `w22_app/window.cjs` -> `w22_app/sched.cjs`.",
        {
            "w22_app/window.cjs": (
                "function computeDelay(idx, limit, interval) {\n"
                "  // Off-by-one window calculation\n"
                "  const bucket = Math.floor((idx + 1) / limit);\n"
                "  return bucket * interval;\n"
                "}\n"
                "module.exports = { computeDelay };\n"
            ),
            "w22_app/sched.cjs": (
                "const { computeDelay } = require('./window.cjs');\n"
                "function scheduleAll(n, limit, interval) {\n"
                "  const out = [];\n"
                "  for (let i = 0; i < n; i++) out.push(computeDelay(i, limit, interval));\n"
                "  return out;\n"
                "}\n"
                "module.exports = { scheduleAll };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { scheduleAll } = require('./w22_app/sched.cjs');\n"
                "function runEntry() {\n"
                "  const delays = scheduleAll(5, 2, 100);\n"
                "  if (delays[1] !== 0) throw new Error('second_call_delayed');\n"
                "  return { delays };\n"
                "}"
            ),
        },
        "w22_app/window.cjs",
        "  const bucket = Math.floor((idx + 1) / limit);",
        "  const bucket = Math.floor(idx / limit);",
        "  const bucket = Math.floor(idx / (limit + 1));",
        "Use `Math.floor(idx / limit)` instead of `(idx + 1)` in `computeDelay` so the first `limit` calls run at delay 0.",
        "bugfix",
    )

    # B07 (Ruby, bugfix)
    add(
        "b07", "real_git_bug_commit", "ruby/time", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Parses signed UTC offset strings (`+02:30`, `-05:30`) into total seconds via `w22_app/offset.rb` -> `w22_app/tz.rb`.",
        {
            "w22_app/offset.rb": (
                "module TzOffset\n"
                "  def self.to_seconds(str)\n"
                "    sign = str.start_with?('-') ? -1 : 1\n"
                "    hh, mm = str[1..].split(':').map(&:to_i)\n"
                "    sign * hh * 3600 + mm * 60\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/tz.rb": (
                "require_relative 'offset'\n"
                "module TzBatch\n"
                "  def self.convert(list)\n"
                "    list.map { |s| TzOffset.to_seconds(s) }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/tz'\n"
                "def run_entry\n"
                "  secs = TzBatch.convert(['+02:30', '-05:30', '+00:00'])\n"
                "  raise 'bad_negative_offset' unless secs[1] == -19800\n"
                "  { seconds: secs }\n"
                "end"
            ),
        },
        "w22_app/offset.rb",
        "    sign * hh * 3600 + mm * 60",
        "    sign * (hh * 3600 + mm * 60)",
        "    sign * (hh * 3600 - mm * 60)",
        "Apply `sign` to both hours and minutes: `sign * (hh * 3600 + mm * 60)`.",
        "bugfix",
    )

    # B08 (Ruby, direct_exec)
    add(
        "b08", "real_git_bug_commit", "ruby/timeout", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Computes remaining deadline budget for 3 tasks where `timeout <= 0` means unlimited via `w22_app/budget.rb` -> `w22_app/runner.rb`.",
        {
            "w22_app/budget.rb": (
                "module Budget\n"
                "  def self.expired?(elapsed, limit)\n"
                "    elapsed > limit\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/runner.rb": (
                "require_relative 'budget'\n"
                "module Runner\n"
                "  def self.check(tasks)\n"
                "    tasks.map { |t| { name: t[:name], expired: Budget.expired?(t[:elapsed], t[:limit]) } }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/runner'\n"
                "def run_entry\n"
                "  res = Runner.check([{ name: 'a', elapsed: 5, limit: 10 }, { name: 'b', elapsed: 50, limit: 0 }, { name: 'c', elapsed: 12, limit: 10 }])\n"
                "  raise 'zero_limit_expired' if res[1][:expired]\n"
                "  { tasks: res }\n"
                "end"
            ),
        },
        "w22_app/budget.rb",
        "    elapsed > limit",
        "    return false if limit.nil? || limit <= 0\n    elapsed > limit",
        "    return true if limit.nil? || limit <= 0\n    elapsed > limit",
        "Treat `limit <= 0` or `nil` as unlimited (`return false`) in `Budget.expired?`.",
        "direct_exec",
    )

    # B09 (Go, bugfix)
    add(
        "b09", "real_git_bug_commit", "mattn/go-runewidth", "go",
        "w22_entry.go", "go run w22_entry.go w22_trunc.go",
        "Truncates display strings to max width with tail `'...'` via `w22_trunc.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_trunc.go": (
                "package main\n\n"
                "func truncate(s string, width int, tail string) string {\n"
                "\tif len(s) <= width {\n"
                "\t\treturn s\n"
                "\t}\n"
                "\treturn s[:width] + tail\n"
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func runEntry() interface{} {\n"
                '\ta := truncate("abcdefghij", 7, "...")\n'
                '\tb := truncate("short", 7, "...")\n'
                '\tif len(a) != 7 { panic("width_exceeded") }\n'
                '\treturn map[string]interface{}{"a": a, "b": b}\n'
                "}"
            ),
        },
        "w22_trunc.go",
        "\treturn s[:width] + tail",
        "\tkeep := width - len(tail)\n\tif keep < 0 {\n\t\tkeep = 0\n\t}\n\treturn s[:keep] + tail",
        "\treturn s[:width-1] + tail",
        "Subtract `len(tail)` from `width` when slicing `s` in `truncate` so total width equals `width`.",
        "bugfix",
    )

    # B10 (C++, direct_exec)
    add(
        "b10", "real_git_bug_commit", "martinmoene/string-view-lite", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_b10 && /tmp/w22_b10",
        "Removes prefix from string_view only when prefix actually matches via `w22_sv.hpp` -> `w22_entry.cpp`.",
        {
            "w22_sv.hpp": (
                "#pragma once\n"
                "#include <string>\n"
                "#include <string_view>\n"
                "inline std::string strip_prefix(std::string_view s, std::string_view pre) {\n"
                "    if (s.size() >= pre.size()) {\n"
                "        s.remove_prefix(pre.size());\n"
                "    }\n"
                "    return std::string(s);\n"
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_sv.hpp"\n#include <stdexcept>',
                "std::string run_entry() {\n"
                '    auto a = strip_prefix("http://host", "http://");\n'
                '    auto b = strip_prefix("ftp://host", "http://");\n'
                '    if (b != "ftp://host") throw std::runtime_error("stripped_nonmatching_prefix");\n'
                '    return "{\\"a\\":\\"" + a + "\\",\\"b\\":\\"" + b + "\\"}";\n'
                "}"
            ),
        },
        "w22_sv.hpp",
        "    if (s.size() >= pre.size()) {",
        "    if (s.size() >= pre.size() && s.substr(0, pre.size()) == pre) {",
        "    if (s.size() > pre.size()) {",
        "Verify `s.substr(0, pre.size()) == pre` before calling `remove_prefix` in `strip_prefix`.",
        "direct_exec",
    )

    # B11 (C++, direct_exec)
    add(
        "b11", "real_git_bug_commit", "serge-sans-paille/frozen", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_b11 && /tmp/w22_b11",
        "Binary-searches sorted frozen table for boundary element `40` via `w22_search.hpp` -> `w22_entry.cpp`.",
        {
            "w22_search.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "inline int find_idx(const std::vector<int>& a, int key) {\n"
                "    int lo = 0, hi = (int)a.size() - 1;\n"
                "    while (lo < hi) {\n"
                "        int mid = lo + (hi - lo) / 2;\n"
                "        if (a[mid] == key) return mid;\n"
                "        if (a[mid] < key) lo = mid + 1;\n"
                "        else hi = mid - 1;\n"
                "    }\n"
                "    return -1;\n"
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_search.hpp"\n#include <stdexcept>',
                "std::string run_entry() {\n"
                "    std::vector<int> v{10, 20, 30, 40};\n"
                "    int i1 = find_idx(v, 40);\n"
                "    int i2 = find_idx(v, 25);\n"
                '    if (i1 != 3) throw std::runtime_error("missed_last_element");\n'
                '    return "{\\"i1\\":" + std::to_string(i1) + ",\\"i2\\":" + std::to_string(i2) + "}";\n'
                "}"
            ),
        },
        "w22_search.hpp",
        "    while (lo < hi) {",
        "    while (lo <= hi) {",
        "    while (lo < hi - 1) {",
        "Use `while (lo <= hi)` in `find_idx` so single-element interval `lo == hi` is checked.",
        "direct_exec",
    )

    # =========================================================================
    # FAMILY C: multifile_draft_incomplete (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================

    # C01 (Py, bugfix)
    add(
        "c01", "multifile_draft_incomplete", "micheles/decorator", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Computes signature-preserving memoized call counts over `[2, 3, 2, 3, 4]` via `w22_app/memo.py` -> `w22_app/eval.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/memo.py": (
                "def memoize(fn):\n"
                "    cache = {}\n"
                "    def wrapped(x):\n"
                "        raise NotImplementedError('memoize draft')\n"
                "    return wrapped\n"
            ),
            "w22_app/eval.py": (
                "from w22_app.memo import memoize\n"
                "def run_memo(inputs):\n"
                "    calls = [0]\n"
                "    @memoize\n"
                "    def sq(n):\n"
                "        calls[0] += 1\n"
                "        return n * n\n"
                "    vals = [sq(x) for x in inputs]\n"
                "    return {'vals': vals, 'unique_calls': calls[0]}\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.eval import run_memo\n"
                "def run_entry():\n"
                "    return run_memo([2, 3, 2, 3, 4])"
            ),
        },
        "w22_app/memo.py",
        "        raise NotImplementedError('memoize draft')",
        "        if x not in cache:\n            cache[x] = fn(x)\n        return cache[x]",
        "        return fn(x)",
        "Implement `cache` lookup and population in `memoize.wrapped` instead of raising NotImplementedError.",
        "bugfix",
    )

    # C02 (Py, direct_exec)
    add(
        "c02", "multifile_draft_incomplete", "facelessuser/wcmatch", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Filters paths matching extension allow-list `{'.py', '.md'}` via `w22_app/ext.py` -> `w22_app/walk.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/ext.py": (
                "def has_allowed_ext(path, exts):\n"
                "    raise NotImplementedError('ext filter draft')\n"
            ),
            "w22_app/walk.py": (
                "from w22_app.ext import has_allowed_ext\n"
                "def filter_paths(paths, exts):\n"
                "    return [p for p in paths if has_allowed_ext(p, exts)]\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.walk import filter_paths\n"
                "def run_entry():\n"
                "    return {'matched': filter_paths(['a.py','b.txt','c.md','d.PY'], {'.py', '.md'})}"
            ),
        },
        "w22_app/ext.py",
        "    raise NotImplementedError('ext filter draft')",
        "    low = path.lower()\n    return any(low.endswith(e.lower()) for e in exts)",
        "    return False",
        "Implement case-insensitive suffix matching against `exts` in `has_allowed_ext`.",
        "direct_exec",
    )

    # C03 (Py, bugfix)
    add(
        "c03", "multifile_draft_incomplete", "marshmallow-code/webargs", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Validates & coerces HTTP query args `{'page': '3', 'limit': '25'}` against int schema via `w22_app/coerce.py` -> `w22_app/parser.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/coerce.py": (
                "def parse_fields(raw, defaults):\n"
                "    raise NotImplementedError('coerce draft')\n"
            ),
            "w22_app/parser.py": (
                "from w22_app.coerce import parse_fields\n"
                "def parse_query(raw):\n"
                "    return parse_fields(raw, {'page': 1, 'limit': 10})\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.parser import parse_query\n"
                "def run_entry():\n"
                "    return parse_query({'page': '3', 'limit': '25'})"
            ),
        },
        "w22_app/coerce.py",
        "    raise NotImplementedError('coerce draft')",
        "    out = dict(defaults)\n    for k in defaults:\n        if k in raw:\n            out[k] = int(raw[k])\n    return out",
        "    return dict(defaults)",
        "Implement `parse_fields` to coerce present keys in `defaults` via `int(raw[k])`.",
        "bugfix",
    )

    # C04 (JS, bugfix)
    add(
        "c04", "multifile_draft_incomplete", "sindresorhus/meow", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Parses CLI flags `['--port=8080', '--verbose', 'serve']` via `w22_app/flags.cjs` -> `w22_app/cli.cjs`.",
        {
            "w22_app/flags.cjs": (
                "function parseArgv(argv) {\n"
                "  throw new Error('TODO_PARSE_ARGV');\n"
                "}\n"
                "module.exports = { parseArgv };\n"
            ),
            "w22_app/cli.cjs": (
                "const { parseArgv } = require('./flags.cjs');\n"
                "function buildCli(argv) {\n"
                "  return parseArgv(argv);\n"
                "}\n"
                "module.exports = { buildCli };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { buildCli } = require('./w22_app/cli.cjs');\n"
                "function runEntry() {\n"
                "  return buildCli(['--port=8080', '--verbose', 'serve']);\n"
                "}"
            ),
        },
        "w22_app/flags.cjs",
        "  throw new Error('TODO_PARSE_ARGV');",
        "  const flags = {};\n  const input = [];\n  for (const a of argv) {\n    if (a.startsWith('--')) {\n      const eq = a.indexOf('=');\n      if (eq !== -1) flags[a.slice(2, eq)] = a.slice(eq + 1);\n      else flags[a.slice(2)] = true;\n    } else input.push(a);\n  }\n  return { flags, input };",
        "  return { flags: {}, input: [] };",
        "Implement `parseArgv` handling `--k=v`, boolean `--flag`, and positional `input` args.",
        "bugfix",
    )

    # C05 (JS, direct_exec)
    add(
        "c05", "multifile_draft_incomplete", "unjs/knitwork", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Generates ESM `import { a, b } from 'mod'` statements via `w22_app/gen.cjs` -> `w22_app/emit.cjs`.",
        {
            "w22_app/gen.cjs": (
                "function genImport(spec, names) {\n"
                "  throw new Error('TODO_GEN_IMPORT');\n"
                "}\n"
                "module.exports = { genImport };\n"
            ),
            "w22_app/emit.cjs": (
                "const { genImport } = require('./gen.cjs');\n"
                "function emitAll(list) {\n"
                "  return list.map((x) => genImport(x.spec, x.names));\n"
                "}\n"
                "module.exports = { emitAll };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { emitAll } = require('./w22_app/emit.cjs');\n"
                "function runEntry() {\n"
                "  return { lines: emitAll([{ spec: 'fs', names: ['readFile', 'writeFile'] }, { spec: 'path', names: ['join'] }]) };\n"
                "}"
            ),
        },
        "w22_app/gen.cjs",
        "  throw new Error('TODO_GEN_IMPORT');",
        "  return 'import { ' + names.join(', ') + \" } from '\" + spec + \"';\";",
        "  return '';",
        "Implement `genImport` returning `import { ... } from '<spec>';`.",
        "direct_exec",
    )

    # C06 (Ruby, bugfix)
    add(
        "c06", "multifile_draft_incomplete", "ruby/prettyprint", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Joins tokens with single spaces wrapping at width 12 via `w22_app/wrap.rb` -> `w22_app/pp.rb`.",
        {
            "w22_app/wrap.rb": (
                "module LineWrap\n"
                "  def self.pack(words, width)\n"
                "    raise NotImplementedError, 'pack draft'\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/pp.rb": (
                "require_relative 'wrap'\n"
                "module MiniPP\n"
                "  def self.format(words, width)\n"
                "    LineWrap.pack(words, width)\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/pp'\n"
                "def run_entry\n"
                "  { lines: MiniPP.format(%w[one two three four five], 9) }\n"
                "end"
            ),
        },
        "w22_app/wrap.rb",
        "    raise NotImplementedError, 'pack draft'",
        "    lines = []\n    cur = ''\n    words.each do |w|\n      if cur.empty?\n        cur = w\n      elsif cur.length + 1 + w.length <= width\n        cur = cur + ' ' + w\n      else\n        lines << cur\n        cur = w\n      end\n    end\n    lines << cur unless cur.empty?\n    lines",
        "    [words.join(' ')]",
        "Implement greedy line packing up to `width` in `LineWrap.pack`.",
        "bugfix",
    )

    # C07 (Ruby, direct_exec)
    add(
        "c07", "multifile_draft_incomplete", "ruby/pp", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Serializes sorted key=value pairs from nested hashes via `w22_app/inspect.rb` -> `w22_app/render.rb`.",
        {
            "w22_app/inspect.rb": (
                "module KVInspect\n"
                "  def self.format_hash(h)\n"
                "    raise NotImplementedError, 'format_hash draft'\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/render.rb": (
                "require_relative 'inspect'\n"
                "module Render\n"
                "  def self.render_list(items)\n"
                "    items.map { |x| KVInspect.format_hash(x) }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/render'\n"
                "def run_entry\n"
                "  { formatted: Render.render_list([{ b: 2, a: 1 }, { z: 9 }]) }\n"
                "end"
            ),
        },
        "w22_app/inspect.rb",
        "    raise NotImplementedError, 'format_hash draft'",
        "    '{' + h.keys.map(&:to_s).sort.map { |k| \"#{k}=#{h[k.to_sym]}\" }.join(', ') + '}'",
        "    '{}'",
        "Implement sorted `k=v` hash formatting in `KVInspect.format_hash`.",
        "direct_exec",
    )

    # C08 (Ruby, bugfix)
    add(
        "c08", "multifile_draft_incomplete", "dry-rb/dry-core", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Deep-freezes and deduplicates tag lists preserving order via `w22_app/dedup.rb` -> `w22_app/tags.rb`.",
        {
            "w22_app/dedup.rb": (
                "module Dedup\n"
                "  def self.unique_ordered(arr)\n"
                "    raise NotImplementedError, 'dedup draft'\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/tags.rb": (
                "require_relative 'dedup'\n"
                "module Tags\n"
                "  def self.clean(tags)\n"
                "    Dedup.unique_ordered(tags.map { |t| t.strip.downcase }.reject(&:empty?))\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/tags'\n"
                "def run_entry\n"
                "  { tags: Tags.clean([' Go ', 'ruby', 'GO', '', 'Rust', 'ruby']) }\n"
                "end"
            ),
        },
        "w22_app/dedup.rb",
        "    raise NotImplementedError, 'dedup draft'",
        "    seen = {}\n    out = []\n    arr.each do |x|\n      next if seen[x]\n      seen[x] = true\n      out << x\n    end\n    out",
        "    arr",
        "Implement order-preserving deduplication in `Dedup.unique_ordered`.",
        "bugfix",
    )

    # C09 (Go, direct_exec)
    add(
        "c09", "multifile_draft_incomplete", "tidwall/geojson", "go",
        "w22_entry.go", "go run w22_entry.go w22_bbox.go",
        "Computes 2D bounding box `[minX, minY, maxX, maxY]` over 3 GeoJSON points via `w22_bbox.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_bbox.go": (
                "package main\n\n"
                "func computeBBox(pts [][2]int) []int {\n"
                '\tpanic("TODO: computeBBox")\n'
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func runEntry() interface{} {\n"
                "\tpts := [][2]int{{3, 8}, {-2, 4}, {5, -1}}\n"
                '\treturn map[string]interface{}{"bbox": computeBBox(pts)}\n'
                "}"
            ),
        },
        "w22_bbox.go",
        '\tpanic("TODO: computeBBox")',
        "\tminX, minY, maxX, maxY := pts[0][0], pts[0][1], pts[0][0], pts[0][1]\n\tfor _, p := range pts[1:] {\n\t\tif p[0] < minX { minX = p[0] }\n\t\tif p[1] < minY { minY = p[1] }\n\t\tif p[0] > maxX { maxX = p[0] }\n\t\tif p[1] > maxY { maxY = p[1] }\n\t}\n\treturn []int{minX, minY, maxX, maxY}",
        "\treturn []int{0, 0, 0, 0}",
        "Implement min/max bounding box computation in `computeBBox`.",
        "direct_exec",
    )

    # C10 (C++, bugfix)
    add(
        "c10", "multifile_draft_incomplete", "mpark/patterns", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_c10 && /tmp/w22_c10",
        "Classifies integer HTTP status codes `(200, 301, 404, 503)` into class labels via `w22_match.hpp` -> `w22_entry.cpp`.",
        {
            "w22_match.hpp": (
                "#pragma once\n"
                "#include <stdexcept>\n"
                "#include <string>\n"
                "inline std::string status_class(int code) {\n"
                '    throw std::runtime_error("TODO_STATUS_CLASS");\n'
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_match.hpp"',
                "std::string run_entry() {\n"
                '    return "{\\"c200\\":\\"" + status_class(200) + "\\",\\"c404\\":\\"" + status_class(404) + "\\",\\"c503\\":\\"" + status_class(503) + "\\"}";\n'
                "}"
            ),
        },
        "w22_match.hpp",
        '    throw std::runtime_error("TODO_STATUS_CLASS");',
        '    if (code >= 200 && code < 300) return "2xx";\n    if (code >= 300 && code < 400) return "3xx";\n    if (code >= 400 && code < 500) return "4xx";\n    if (code >= 500 && code < 600) return "5xx";\n    return "other";',
        '    return "other";',
        "Implement HTTP status class bucketing (`2xx`/`3xx`/`4xx`/`5xx`/`other`) in `status_class`.",
        "bugfix",
    )

    # C11 (C++, direct_exec)
    add(
        "c11", "multifile_draft_incomplete", "p-ranav/indicators", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_c11 && /tmp/w22_c11",
        "Renders 10-char ASCII progress bar for `(30/100)` and `(100/100)` via `w22_bar.hpp` -> `w22_entry.cpp`.",
        {
            "w22_bar.hpp": (
                "#pragma once\n"
                "#include <stdexcept>\n"
                "#include <string>\n"
                "inline std::string render_bar(int cur, int total, int width) {\n"
                '    throw std::runtime_error("TODO_RENDER_BAR");\n'
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_bar.hpp"',
                "std::string run_entry() {\n"
                '    return "{\\"p30\\":\\"" + render_bar(30, 100, 10) + "\\",\\"p100\\":\\"" + render_bar(100, 100, 10) + "\\"}";\n'
                "}"
            ),
        },
        "w22_bar.hpp",
        '    throw std::runtime_error("TODO_RENDER_BAR");',
        "    int filled = total > 0 ? (cur * width) / total : 0;\n    if (filled < 0) filled = 0;\n    if (filled > width) filled = width;\n    return \"[\" + std::string(filled, '#') + std::string(width - filled, '-') + \"]\";",
        '    return "[]";',
        "Implement ASCII `[###-------]` progress bar rendering in `render_bar`.",
        "direct_exec",
    )

    # =========================================================================
    # FAMILY D: stateful_host_fault_world (11 tasks: 6 bugfix, 5 direct_exec)
    # =========================================================================

    # D01 (Py, bugfix)
    add(
        "d01", "stateful_host_fault_world", "jaraco/jaraco.path", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Reads config JSON from missing optional override path `data/override.json` with fallback `data/default.json` via `w22_app/cfg.py` -> `w22_app/loader.py`.",
        {
            "data/default.json": '{"mode": "safe", "retries": 3}\n',
            "w22_app/__init__.py": "",
            "w22_app/cfg.py": (
                "import json\n"
                "def load_with_fallback(primary, fallback):\n"
                "    with open(primary, 'r', encoding='utf-8') as fh:\n"
                "        return json.load(fh)\n"
            ),
            "w22_app/loader.py": (
                "from w22_app.cfg import load_with_fallback\n"
                "def load_runtime_cfg():\n"
                "    return load_with_fallback('data/override.json', 'data/default.json')\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.loader import load_runtime_cfg\n"
                "def run_entry():\n"
                "    return load_runtime_cfg()"
            ),
        },
        "w22_app/cfg.py",
        "    with open(primary, 'r', encoding='utf-8') as fh:\n        return json.load(fh)",
        "    try:\n        with open(primary, 'r', encoding='utf-8') as fh:\n            return json.load(fh)\n    except FileNotFoundError:\n        with open(fallback, 'r', encoding='utf-8') as fh:\n            return json.load(fh)",
        "    return {}",
        "Catch `FileNotFoundError` on `primary` in `load_with_fallback` and load `fallback`.",
        "bugfix",
    )

    # D02 (Py, direct_exec)
    add(
        "d02", "stateful_host_fault_world", "pallets/quart", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Reads `QUART_PORT` from environment (missing in host) defaulting to `5000` via `w22_app/env.py` -> `w22_app/server.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/env.py": (
                "import os\n"
                "def read_port():\n"
                "    return int(os.environ['QUART_PORT'])\n"
            ),
            "w22_app/server.py": (
                "from w22_app.env import read_port\n"
                "def server_info():\n"
                "    return {'host': '127.0.0.1', 'port': read_port()}\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.server import server_info\n"
                "def run_entry():\n"
                "    return server_info()"
            ),
        },
        "w22_app/env.py",
        "    return int(os.environ['QUART_PORT'])",
        "    return int(os.environ.get('QUART_PORT', '5000'))",
        "    return 0",
        "Default missing `QUART_PORT` environment variable to `'5000'` via `os.environ.get`.",
        "direct_exec",
    )

    # D03 (Py, bugfix)
    add(
        "d03", "stateful_host_fault_world", "certifi/python-certifi", "python",
        "w22_entry.py", "python3 w22_entry.py",
        "Writes CA bundle index into nested path `out/certs/index.txt` where parent dir does not exist via `w22_app/store.py` -> `w22_app/export.py`.",
        {
            "w22_app/__init__.py": "",
            "w22_app/store.py": (
                "from pathlib import Path\n"
                "def save_index(path_str, names):\n"
                "    p = Path(path_str)\n"
                "    p.write_text('\\n'.join(names) + '\\n', encoding='utf-8')\n"
                "    return len(names)\n"
            ),
            "w22_app/export.py": (
                "from w22_app.store import save_index\n"
                "def export_bundle():\n"
                "    n = save_index('out/certs/index.txt', ['root-a', 'root-b'])\n"
                "    return {'written': n, 'path': 'out/certs/index.txt'}\n"
            ),
            "w22_entry.py": _py_entry(
                "from w22_app.export import export_bundle\n"
                "def run_entry():\n"
                "    return export_bundle()"
            ),
        },
        "w22_app/store.py",
        "    p = Path(path_str)\n    p.write_text('\\n'.join(names) + '\\n', encoding='utf-8')",
        "    p = Path(path_str)\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text('\\n'.join(names) + '\\n', encoding='utf-8')",
        "    return 0",
        "Create parent directories with `p.parent.mkdir(parents=True, exist_ok=True)` before writing.",
        "bugfix",
    )

    # D04 (JS, bugfix)
    add(
        "d04", "stateful_host_fault_world", "unjs/std-env", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Reads `APP_REGION` and `APP_WORKERS` env vars (unset in host) with safe defaults via `w22_app/env.cjs` -> `w22_app/info.cjs`.",
        {
            "w22_app/env.cjs": (
                "function getRuntimeEnv(env) {\n"
                "  const region = env.APP_REGION.toLowerCase();\n"
                "  const workers = parseInt(env.APP_WORKERS, 10);\n"
                "  return { region, workers };\n"
                "}\n"
                "module.exports = { getRuntimeEnv };\n"
            ),
            "w22_app/info.cjs": (
                "const { getRuntimeEnv } = require('./env.cjs');\n"
                "function inspectHost() {\n"
                "  return getRuntimeEnv(process.env);\n"
                "}\n"
                "module.exports = { inspectHost };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { inspectHost } = require('./w22_app/info.cjs');\n"
                "function runEntry() {\n"
                "  return inspectHost();\n"
                "}"
            ),
        },
        "w22_app/env.cjs",
        "  const region = env.APP_REGION.toLowerCase();\n  const workers = parseInt(env.APP_WORKERS, 10);",
        "  const region = (env.APP_REGION || 'us-east').toLowerCase();\n  const workers = parseInt(env.APP_WORKERS || '4', 10);",
        "  const region = 'err';\n  const workers = 0;",
        "Default unset `APP_REGION` to `'us-east'` and `APP_WORKERS` to `'4'` in `getRuntimeEnv`.",
        "bugfix",
    )

    # D05 (JS, direct_exec)
    add(
        "d05", "stateful_host_fault_world", "unjs/h3", "javascript",
        "w22_entry.cjs", "node w22_entry.cjs",
        "Reads state file `state/routes.json` (absent on disk) falling back to `state/seed.json` via `w22_app/fs.cjs` -> `w22_app/routes.cjs`.",
        {
            "state/seed.json": '{"routes":["/health","/v1"]}\n',
            "w22_app/fs.cjs": (
                "const fs = require('fs');\n"
                "function readJsonWithFallback(primary, backup) {\n"
                "  return JSON.parse(fs.readFileSync(primary, 'utf8'));\n"
                "}\n"
                "module.exports = { readJsonWithFallback };\n"
            ),
            "w22_app/routes.cjs": (
                "const { readJsonWithFallback } = require('./fs.cjs');\n"
                "function loadRoutes() {\n"
                "  return readJsonWithFallback('state/routes.json', 'state/seed.json');\n"
                "}\n"
                "module.exports = { loadRoutes };\n"
            ),
            "w22_entry.cjs": _js_entry(
                "const { loadRoutes } = require('./w22_app/routes.cjs');\n"
                "function runEntry() {\n"
                "  return loadRoutes();\n"
                "}"
            ),
        },
        "w22_app/fs.cjs",
        "  return JSON.parse(fs.readFileSync(primary, 'utf8'));",
        "  const target = fs.existsSync(primary) ? primary : backup;\n  return JSON.parse(fs.readFileSync(target, 'utf8'));",
        "  return { routes: [] };",
        "Check `fs.existsSync(primary)` and fall back to `backup` in `readJsonWithFallback`.",
        "direct_exec",
    )

    # D06 (Ruby, bugfix)
    add(
        "d06", "stateful_host_fault_world", "ruby/tmpdir", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Writes temp manifest into missing nested directory `tmp_out/run/manifest.txt` via `w22_app/fs.rb` -> `w22_app/writer.rb`.",
        {
            "w22_app/fs.rb": (
                "require 'fileutils'\n"
                "module TmpWriter\n"
                "  def self.write_file(path, content)\n"
                "    File.write(path, content)\n"
                "    File.read(path).strip\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/writer.rb": (
                "require_relative 'fs'\n"
                "module RunWriter\n"
                "  def self.emit\n"
                "    val = TmpWriter.write_file('tmp_out/run/manifest.txt', \"ok-v22\\n\")\n"
                "    { manifest: val }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/writer'\n"
                "def run_entry\n"
                "  RunWriter.emit\n"
                "end"
            ),
        },
        "w22_app/fs.rb",
        "    File.write(path, content)",
        "    FileUtils.mkdir_p(File.dirname(path))\n    File.write(path, content)",
        "    return 'err'",
        "Ensure parent directory exists with `FileUtils.mkdir_p(File.dirname(path))` before `File.write`.",
        "bugfix",
    )

    # D07 (Ruby, direct_exec)
    add(
        "d07", "stateful_host_fault_world", "ruby/find", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Scans root directories `['missing_dir', 'assets']` skipping nonexistent dirs via `w22_app/scan.rb` -> `w22_app/index.rb`.",
        {
            "assets/a.txt": "alpha\n",
            "assets/b.txt": "beta\n",
            "w22_app/scan.rb": (
                "module DirScan\n"
                "  def self.list_files(roots)\n"
                "    out = []\n"
                "    roots.each do |r|\n"
                "      Dir.children(r).sort.each { |f| out << File.join(r, f) }\n"
                "    end\n"
                "    out\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/index.rb": (
                "require_relative 'scan'\n"
                "module Indexer\n"
                "  def self.build\n"
                "    { files: DirScan.list_files(['missing_dir', 'assets']) }\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/index'\n"
                "def run_entry\n"
                "  Indexer.build\n"
                "end"
            ),
        },
        "w22_app/scan.rb",
        "      Dir.children(r).sort.each { |f| out << File.join(r, f) }",
        "      next unless Dir.exist?(r)\n      Dir.children(r).sort.each { |f| out << File.join(r, f) }",
        "      next",
        "Skip nonexistent roots with `next unless Dir.exist?(r)` before `Dir.children(r)`.",
        "direct_exec",
    )

    # D08 (Ruby, bugfix)
    add(
        "d08", "stateful_host_fault_world", "dry-rb/dry-configurable", "ruby",
        "w22_entry.rb", "ruby w22_entry.rb",
        "Reads `DRY_ENV` and `DRY_TIMEOUT` from `ENV` with defaults (`development`, `30`) via `w22_app/settings.rb` -> `w22_app/app.rb`.",
        {
            "w22_app/settings.rb": (
                "module Settings\n"
                "  def self.load\n"
                "    { env: ENV.fetch('DRY_ENV'), timeout: Integer(ENV.fetch('DRY_TIMEOUT')) }\n"
                "  end\n"
                "end\n"
            ),
            "w22_app/app.rb": (
                "require_relative 'settings'\n"
                "module AppCfg\n"
                "  def self.summary\n"
                "    Settings.load\n"
                "  end\n"
                "end\n"
            ),
            "w22_entry.rb": _rb_entry(
                "require_relative 'w22_app/app'\n"
                "def run_entry\n"
                "  AppCfg.summary\n"
                "end"
            ),
        },
        "w22_app/settings.rb",
        "    { env: ENV.fetch('DRY_ENV'), timeout: Integer(ENV.fetch('DRY_TIMEOUT')) }",
        "    { env: ENV.fetch('DRY_ENV', 'development'), timeout: Integer(ENV.fetch('DRY_TIMEOUT', '30')) }",
        "    { env: 'none', timeout: 0 }",
        "Supply default values `'development'` and `'30'` to `ENV.fetch` in `Settings.load`.",
        "bugfix",
    )

    # D09 (Go, bugfix)
    add(
        "d09", "stateful_host_fault_world", "mattn/go-colorable", "go",
        "w22_entry.go", "go run w22_entry.go w22_term.go",
        "Reads `COLOR_PROFILE` from optional file `cfg/term.txt` (missing) falling back to `ansi256` via `w22_term.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_term.go": (
                "package main\n\n"
                'import ("os"; "strings")\n\n'
                "func readProfile(path string) string {\n"
                "\tb, err := os.ReadFile(path)\n"
                "\tif err != nil {\n"
                "\t\tpanic(err)\n"
                "\t}\n"
                "\treturn strings.TrimSpace(string(b))\n"
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func runEntry() interface{} {\n"
                '\tp := readProfile("cfg/term.txt")\n'
                '\treturn map[string]interface{}{"profile": p}\n'
                "}"
            ),
        },
        "w22_term.go",
        "\tif err != nil {\n\t\tpanic(err)\n\t}",
        '\tif err != nil {\n\t\treturn "ansi256"\n\t}',
        '\tif err != nil {\n\t\treturn "none"\n\t}',
        'Return default `"ansi256"` instead of panicking when `cfg/term.txt` is missing.',
        "bugfix",
    )

    # D10 (Go, direct_exec)
    add(
        "d10", "stateful_host_fault_world", "mattn/go-isatty", "go",
        "w22_entry.go", "go run w22_entry.go w22_tty.go",
        "Reads `TTY_COLS` env var (unset) falling back to `80` via `w22_tty.go` -> `w22_entry.go`.",
        {
            "go.mod": "module w22app\n\ngo 1.21\n",
            "w22_tty.go": (
                "package main\n\n"
                'import ("os"; "strconv")\n\n'
                "func terminalCols() int {\n"
                '\tv, err := strconv.Atoi(os.Getenv("TTY_COLS"))\n'
                "\tif err != nil {\n"
                "\t\tpanic(err)\n"
                "\t}\n"
                "\treturn v\n"
                "}\n"
            ),
            "w22_entry.go": _go_entry(
                "func runEntry() interface{} {\n"
                '\treturn map[string]interface{}{"cols": terminalCols(), "tty": false}\n'
                "}"
            ),
        },
        "w22_tty.go",
        "\tif err != nil {\n\t\tpanic(err)\n\t}",
        "\tif err != nil {\n\t\treturn 80\n\t}",
        "\tif err != nil {\n\t\treturn -1\n\t}",
        "Return default width `80` instead of panicking when `TTY_COLS` is unset or non-numeric.",
        "direct_exec",
    )

    # D11 (C++, direct_exec)
    add(
        "d11", "stateful_host_fault_world", "p-ranav/structopt", "cpp",
        "w22_entry.cpp", "g++ -std=c++17 -O2 w22_entry.cpp -o /tmp/w22_d11 && /tmp/w22_d11",
        "Reads optional `config/threads.txt` (missing on disk) defaulting to `4` via `w22_io.hpp` -> `w22_entry.cpp`.",
        {
            "w22_io.hpp": (
                "#pragma once\n"
                "#include <fstream>\n"
                "#include <stdexcept>\n"
                "#include <string>\n"
                "inline int read_threads(const std::string& path) {\n"
                "    std::ifstream in(path);\n"
                '    if (!in.is_open()) throw std::runtime_error("missing_threads_file");\n'
                "    int val = 0;\n"
                "    in >> val;\n"
                "    return val;\n"
                "}\n"
            ),
            "w22_entry.cpp": _cpp_entry(
                '#include "w22_io.hpp"',
                "std::string run_entry() {\n"
                '    int t = read_threads("config/threads.txt");\n'
                '    return "{\\"threads\\":" + std::to_string(t) + "}";\n'
                "}"
            ),
        },
        "w22_io.hpp",
        '    if (!in.is_open()) throw std::runtime_error("missing_threads_file");',
        "    if (!in.is_open()) return 4;",
        "    if (!in.is_open()) return 0;",
        "Return default `4` threads when `config/threads.txt` is missing instead of throwing.",
        "direct_exec",
    )

    return specs


def _run_cmd(cmd: str, cwd: Path, timeout_s: float = 25.0) -> tuple[int, str, str]:
    p = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        stdin=subprocess.DEVNULL,
    )
    return p.returncode, p.stdout, p.stderr


def _build_one_task(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    repo_slug = spec["repo_slug"]
    lang = spec["language"]
    fam = spec["family"]
    mode = spec["mode"]
    is_direct = (mode == "direct_exec")
    safe_slug = repo_slug.lower().replace("/", "-").replace(".", "-")
    tid = f"w22b-{spec['code']}-{lang[:3]}-{safe_slug}"
    oss_url = f"https://github.com/{repo_slug}"

    with sparse_clone_repo(repo_slug, timeout_s=45) as (repo_dir, sha, lic):
        try:
            upstream_files = select_upstream_files(
                repo_dir,
                min_files=6,
                max_files=18,
                max_file_bytes=24_000,
                max_total_bytes=160_000,
            )
        except RuntimeError:
            upstream_files = {}
            for p in sorted(repo_dir.rglob("*")):
                if p.is_file() and ".git" not in p.parts and p.stat().st_size <= 24_000:
                    rel = p.relative_to(repo_dir).as_posix()
                    try:
                        upstream_files[rel] = p.read_bytes()
                    except Exception:
                        continue
                    if len(upstream_files) >= 12:
                        break

    ws_files: dict[str, bytes | str] = dict(upstream_files)
    for rel, content in spec["app_files"].items():
        ws_files[rel] = content

    # 1. Verify buggy workspace FAILS natively; patched workspace PASSES and yields expected output
    with tempfile.TemporaryDirectory(prefix=f"w22b_ver_{spec['code']}_") as td:
        ws_bug = Path(td) / "bug"
        ws_fix = Path(td) / "fix"
        for root in (ws_bug, ws_fix):
            for rel, content in ws_files.items():
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    fp.write_bytes(content)
                else:
                    fp.write_text(content, encoding="utf-8")

        rc_bug, _out_bug, err_bug = _run_cmd(spec["entry_cmd"], ws_bug)
        if rc_bug == 0:
            raise RuntimeError(f"{tid}: buggy workspace unexpectedly exited 0!")

        for ed in spec["gold_edits"]:
            tf = ws_fix / ed["file"]
            txt = tf.read_text(encoding="utf-8")
            assert ed["old"] in txt, f"{tid}: gold old snippet not found in {ed['file']}"
            tf.write_text(txt.replace(ed["old"], ed["new"], 1), encoding="utf-8")

        rc_fix, out_fix, err_fix = _run_cmd(spec["entry_cmd"], ws_fix)
        if rc_fix != 0:
            raise RuntimeError(f"{tid}: patched workspace failed (rc={rc_fix}): {err_fix[:300]}")
        expected_out = json.loads(out_fix.strip().splitlines()[-1])
        assert expected_out.get("status") == "ok" and expected_out.get("exit_code") == 0

    neg_out = {"status": "error", "exit_code": 1, "error_type": "WrongOutput", "payload": None}

    # 2. Write compact workspace tarball
    tar_rel = f"runs/stage20-wave22-psb-and-bold-inline/workspaces/{tid}.tar.gz"
    tar_abs = REPO_ROOT / tar_rel
    tar_abs.parent.mkdir(parents=True, exist_ok=True)
    tar_sha, file_count, total_bytes = write_workspace_tar_gz(tar_abs, ws_files)

    # 3. Build neutral prompts (ZERO `repo.edit`!)
    upstream_count = len(upstream_files)
    if is_direct:
        sys_prompt = NEUTRAL_DIRECT_EXEC_SYSTEM
        user_prompt = build_neutral_user_prompt(
            repo_name=repo_slug,
            language=lang,
            file_count=file_count,
            entry_command=spec["entry_cmd"],
            input_summary=spec["input_summary"],
            mode="direct_exec",
        )
        user_msg_content = user_prompt
    else:
        sys_prompt = NEUTRAL_EXEC_AND_PATCH_SYSTEM
        user_prompt = build_neutral_user_prompt(
            repo_name=repo_slug,
            language=lang,
            file_count=file_count,
            entry_command=spec["entry_cmd"],
            input_summary=spec["input_summary"],
            mode="exec_and_patch",
        )
        # Include the read-only/inline-patch tool contract (ZERO repo.edit!)
        user_msg_content = f"{user_prompt}\n\n{INLINE_PATCH_TOOL_CONTRACT}"

    assert not check_prompt_neutrality(user_prompt), f"{tid}: prompt neutrality leak"
    assert "repo.edit" not in user_msg_content, f"{tid}: repo.edit must NEVER appear in Wave 22B!"

    hidden_script = make_hidden_verifier_script(
        entry_cmd=spec["entry_cmd"],
        expected_output=expected_out,
        is_family_e=False,
    )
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

    row: dict[str, Any] = {
        "id": tid,
        "task_id": tid,
        "split": "train",
        "schema": "lm-exe-large-repo/v1",
        "track": "wave22b_bold_inline_direct_exec" if is_direct else "wave22b_bold_inline_patch",
        "subtrack": fam,
        "operator": "bold_direct_exec" if is_direct else "bold_inline_patch",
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
        "file_paths": sorted(ws_files.keys()),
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
            {"role": "user", "content": user_msg_content},
        ],
        "metadata": {
            "pillar": "wave22b_bold_inline_heal",
            "mode": mode,
            "patch_format": "direct_exec" if is_direct else "inline_json_edits",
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

    # 4. Live verify: Classical FAIL + direct_exec GOLD/NEG + exec_and_patch GOLD/NEG/EMPTY
    cls_res = run_native_hidden_verifier(row, edits=None)
    assert not cls_res["passed"], f"{tid}: classical native unexpectedly passed"

    gold_json = json.dumps(expected_out, separators=(",", ":"), sort_keys=True)
    neg_json = json.dumps(neg_out, separators=(",", ":"), sort_keys=True)
    dg = grade_direct_exec(row, f"```json\n{gold_json}\n```")
    dn = grade_direct_exec(row, f"```json\n{neg_json}\n```")
    assert dg["passed"] and not dn["passed"], f"{tid}: direct_exec check failed: dg={dg} dn={dn}"

    inline_patch_json = json.dumps({"edits": spec["gold_edits"], "output": expected_out}, sort_keys=True)
    eg = grade_exec_and_patch(row, f"```json\n{inline_patch_json}\n```")
    en = grade_exec_and_patch(row, json.dumps({"edits": spec["neg_edits"], "output": neg_out}))
    ee = grade_exec_and_patch(row, json.dumps({"edits": [], "output": expected_out}))
    assert eg["passed"] and eg["joint_pass"], f"{tid}: exec_and_patch GOLD failed: {eg}"
    assert not en["passed"], f"{tid}: exec_and_patch NEG unexpectedly passed: {en}"
    assert not ee["passed"], f"{tid}: empty edits on buggy repo unexpectedly passed: {ee}"

    # 5. Capture genuine live LargeRepoExecLoopEnv inline-patch / direct-exec teacher trajectory (ZERO repo.edit!)
    with LargeRepoExecLoopEnv(row, max_turns=6) as env:
        env.reset()
        init_msgs = list(env.messages)
        assert "repo.edit" not in str(init_msgs[-1]["content"]), f"{tid}: env injected repo.edit!"

        read_reqs = [{"path": spec["entry_file"], "start_line": 1, "end_line": 120}]
        for app_f in sorted(spec["app_files"].keys()):
            if app_f != spec["entry_file"] and not app_f.endswith("__init__.py") and len(read_reqs) < 4:
                read_reqs.append({"path": app_f, "start_line": 1, "end_line": 120})

        t1_think = f"Batch-read `{spec['entry_file']}` and cross-file modules to trace `{spec['entry_cmd']}` on the concrete inputs and isolate the exact defect."
        t1_call = "<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"requests": read_reqs}}, separators=(",", ":")) + "</tool_call>"
        r1 = env.step(t1_call, thinking=t1_think)
        assert not r1.done and r1.tool_result.get("ok"), f"{tid}: Turn 1 repo.read failed: {r1.tool_result}"

        if is_direct:
            t2_think = (
                f"Root cause in `{spec['target_file']}`: {spec['diag_summary']} "
                "Semantically heal this defect on the concrete inputs and submit the verified output envelope."
            )
            t2_vis = f"```json\n{gold_json}\n```"
        else:
            t2_think = (
                f"Root cause in `{spec['target_file']}`: {spec['diag_summary']} "
                "Submit the exact minimal inline `edits` patch together with the verified healed `output` envelope."
            )
            t2_vis = f"```json\n{inline_patch_json}\n```"

        r2 = env.step(t2_vis, thinking=t2_think)
        assert r2.done and r2.passed, f"{tid}: live LargeRepoExecLoopEnv inline GOLD failed: {r2}"

        # Also verify empty-edits fails inside LargeRepoExecLoopEnv for bugfix rows!
        if not is_direct:
            env.reset()
            r_empty = env.step(f"```json\n{json.dumps({'edits': [], 'output': expected_out})}\n```")
            assert r_empty.done and not r_empty.passed, f"{tid}: empty inline edits unexpectedly passed LargeRepoExecLoopEnv!"

        traj_msgs: list[dict[str, Any]] = [
            *init_msgs,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
            r1.observation_message,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_vis}]},
        ]

    # Verify ZERO repo.edit and ZERO line repetition across trajectory
    for m in traj_msgs:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    txt = part.get("thinking") or part.get("text") or ""
                    assert "repo.edit" not in txt, f"{tid}: repo.edit leaked into assistant trajectory"
                    assert check_text_max_repeated_line(txt) <= 1, f"{tid}: repeated line in teacher_ll"

    teacher_row = {
        "id": f"w22b_ll_{tid}",
        "task_id": tid,
        "split": "train",
        "track": f"wave22b_bold_inline_{mode}_ll",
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
        "turns": 2,
        "passed": True,
        "score": 1.0,
        "messages": traj_msgs,
    }
    return row, teacher_row


def build_wave22b() -> dict[str, Any]:
    specs = _build_specs()
    assert len(specs) == 44, f"Expected 44 specs, got {len(specs)}"

    heldout = union_ledger(load_wave22_heldout_ledger())["repos"]
    prior = load_all_prior_waves_ledger()["repos"]

    # Also ensure zero overlap with Wave 22A if already written
    w22a_repos: set[str] = set()
    w22a_p = OUT_DIR / "wave22a_psb_pseudo_rl.jsonl"
    if w22a_p.is_file():
        for ln in w22a_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("repo_url"):
                    w22a_repos.add(norm_repo(r["repo_url"]))

    seen: set[str] = set()
    for s in specs:
        assert s["family"] != "unhinted_adversarial_no_overheal", "Family E forbidden in Wave 22B!"
        nr = norm_repo(s["repo_slug"])
        assert nr not in seen, f"Duplicate Wave 22B repo: {s['repo_slug']}"
        assert nr not in heldout, f"Held-out repo overlap: {s['repo_slug']}"
        assert nr not in prior, f"Prior wave repo overlap: {s['repo_slug']}"
        assert nr not in w22a_repos, f"Wave 22A repo overlap: {s['repo_slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()

    for i, sp in enumerate(specs, start=1):
        print(f"[Wave22B {i:02d}/44] Cloning & verifying {sp['repo_slug']} ({sp['family']}, {sp['mode']}, {sp['language']})...", flush=True)
        row, trow = _build_one_task(sp)
        vloop_rows.append(row)
        teacher_rows.append(trow)
        fam_counts[sp["family"]] += 1
        mode_counts[sp["mode"]] += 1
        lang_counts[sp["language"]] += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave22b_bold_inline_heal_rl.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave22b_bold_inline_heal_ll.jsonl", teacher_rows)

    summary = {
        "pillar": "wave22b_bold_inline_heal",
        "total_tasks": len(vloop_rows),
        "unique_oss_repos": len(seen),
        "family_e_count": 0,
        "repo_edit_calls": 0,
        "by_family": dict(sorted(fam_counts.items())),
        "by_mode": dict(sorted(mode_counts.items())),
        "by_language": dict(sorted(lang_counts.items())),
        "teacher_ll_rows": len(teacher_rows),
    }
    print("[Wave22B] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave22b()
