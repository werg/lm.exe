#!/usr/bin/env python3
"""Wave 22A — PromptableSoftwareBench Frontier Stretch (`wave22a_psb_pseudo_rl`).

Targets ALL Stage 19n (`c0e96fff`) PromptableSoftwareBench weaknesses (`11/36 = 30.6%`):
  - `psb_17A` (`1/12`): `ended_on_tool_call`, `too_few_procedures:0<1`, `missing_contract_terms`,
    `low_behavioral_density`, `neural_execution_mismatch`.
  - `psb_17D` (`4/12`): `free_pseudo_audit_failed:missing_contract_terms` (5/8 misses),
    `low_behavioral_density` (1/8).
  - `psb_17C_bridge` (`0/4`): `invalid-action-or-causal-order` (3/4), `outcome-mismatch` (1/4).

Builds across 22 fresh, zero-leakage, permissive pinned-SHA real-OSS libraries
(Python 6, JS/TS 6, Go 4, Ruby 6) strictly disjoint from ALL held-out benchmarks
and ALL prior Waves 1–21:
  - `wave22a_psb_pseudo_rl.jsonl`  (44 `FreePseudoSpecEnv` RL tasks: 22 17A + 22 17D)
  - `wave22a_psb_single_rl.jsonl`  (22 `17C_single` RL tasks verified by `dispatch_unified_verifier`)
  - `wave22a_psb_bridge_rl.jsonl`  (12 `17C_bridge` RL tasks verified by `ReactiveSession`)
  - `wave22a_psb_teacher_ll.jsonl` (56 verified multi-turn teacher trajectories, strict `top1 <= 1`)

Crucial quality invariants (fixing every defect of broken `wave21c_psb`):
  1. ZERO license/dotfile/CI/doc `source_entry` — every 17A row includes ONLY real core
     implementation source modules + `LICENSE`.
  2. Every `spec.pseudo` defines `MODULE`, `CONTRACT`, `>= 2` `PROCEDURE` blocks (ALWAYS
     including `PROCEDURE run_case(payload)` matching `neural_apply_cases`), `EDGE_CASES`,
     `>= 6` behavioral clauses, `100%` of `required_contract_terms`, and compression `<= 0.75`.
  3. Every 17D `src://SPEC.md` naturally contains `100%` of `required_contract_terms` with
     ZERO source-code leakage (`audit_description_to_pseudo_row` PASS).
  4. 100% live build-time GOLD PASS & NEG REJECT on every single row!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage17_wave17_common import (  # noqa: E402
    build_and_verify_all_four_views,
    sanitize_readme_overview,
    verify_17a_row,
    verify_17c_single_row,
    verify_17d_row,
)
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_description_to_pseudo_row,
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave22_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_wave22_heldout_ledger,
    norm_repo,
    read_license_text,
    select_core_source_files,
    sparse_clone_repo,
    union_ledger,
    write_jsonl,
)

MAX_COMPRESSION = 0.75
MIN_PROCEDURES = 2


def _exec_roundtrip_outputs(roundtrip_py: str, payloads: list[dict[str, Any]]) -> list[Any]:
    ns: dict[str, Any] = {}
    exec(compile(roundtrip_py, "<roundtrip>", "exec"), ns)
    fn = ns["run_case"]
    return [fn(p) for p in payloads]


def _build_pkg_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # =========================================================================
    # PYTHON (6 real-OSS libraries)
    # =========================================================================

    # 1. python-trio/outcome
    specs.append({
        "slug": "python-trio/outcome",
        "pkg_name": "outcome",
        "domain": "result-monad-capture",
        "source_language": "python",
        "required_contract_terms": ["capture", "unwrap", "Value", "Error", "unwrapped"],
        "behavioral_spec": (
            "Models `outcome` result-monad objects (`Value` and `Error`) with `capture` and `unwrap` semantics.\n"
            "- Given a sequence of operations (`div`, `parse_int`, `lookup`), `capture` runs each op and wraps\n"
            "  a normal return as `Value(value)` or a failure as `Error(error_type)` with `unwrapped=false`.\n"
            "- Calling `unwrap` marks the outcome `unwrapped=true`, returning the inner value or re-raising/recording\n"
            "  the captured error type. Returns `{outcomes: [...], values: [...], errors: [...]}`."
        ),
        "spec_pseudo": (
            "MODULE: trio_outcome_monad\n"
            "CONTRACT:\n"
            "- Input payload: {ops: list[{op: string, args: list}]}.\n"
            "- Output: {outcomes: list[{kind: 'Value'|'Error', data: any, unwrapped: bool}], values: list, errors: list[string]}.\n"
            "- Invariant: capture never crashes; unwrap marks unwrapped=true and separates Value from Error.\n\n"
            "PROCEDURE capture(op_spec):\n"
            "  SET op = op_spec.op; SET args = op_spec.args\n"
            "  IF op == 'div':\n"
            "    IF args[1] == 0: RETURN {kind: 'Error', data: 'ZeroDivisionError', unwrapped: false}\n"
            "    RETURN {kind: 'Value', data: args[0] // args[1], unwrapped: false}\n"
            "  IF op == 'parse_int':\n"
            "    VALIDATE args[0] is integer text ELSE RETURN {kind: 'Error', data: 'ValueError', unwrapped: false}\n"
            "    RETURN {kind: 'Value', data: int(args[0]), unwrapped: false}\n"
            "  IF op == 'lookup':\n"
            "    IF args[1] not in args[0]: RETURN {kind: 'Error', data: 'KeyError', unwrapped: false}\n"
            "    RETURN {kind: 'Value', data: args[0][args[1]], unwrapped: false}\n"
            "  RETURN {kind: 'Error', data: 'UnknownOp', unwrapped: false}\n\n"
            "PROCEDURE unwrap(outcome_rec):\n"
            "  SET outcome_rec.unwrapped = true\n"
            "  RETURN outcome_rec\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET outcomes = []; SET values = []; SET errors = []\n"
            "  FOR each item in payload.ops:\n"
            "    SET rec = unwrap(capture(item))\n"
            "    APPEND rec to outcomes\n"
            "    IF rec.kind == 'Value': APPEND rec.data to values ELSE APPEND rec.data to errors\n"
            "  RETURN {outcomes: outcomes, values: values, errors: errors}\n\n"
            "EDGE_CASES:\n"
            "- Empty ops list returns empty outcomes, values, and errors lists.\n"
            "- Division by zero produces Error('ZeroDivisionError') rather than aborting subsequent ops.\n"
        ),
        "roundtrip_py": (
            "def _capture(spec):\n"
            "    op, args = spec['op'], spec['args']\n"
            "    if op == 'div':\n"
            "        if args[1] == 0:\n"
            "            return {'kind': 'Error', 'data': 'ZeroDivisionError', 'unwrapped': False}\n"
            "        return {'kind': 'Value', 'data': args[0] // args[1], 'unwrapped': False}\n"
            "    if op == 'parse_int':\n"
            "        try:\n"
            "            return {'kind': 'Value', 'data': int(args[0]), 'unwrapped': False}\n"
            "        except ValueError:\n"
            "            return {'kind': 'Error', 'data': 'ValueError', 'unwrapped': False}\n"
            "    if op == 'lookup':\n"
            "        if args[1] not in args[0]:\n"
            "            return {'kind': 'Error', 'data': 'KeyError', 'unwrapped': False}\n"
            "        return {'kind': 'Value', 'data': args[0][args[1]], 'unwrapped': False}\n"
            "    return {'kind': 'Error', 'data': 'UnknownOp', 'unwrapped': False}\n"
            "def run_case(payload):\n"
            "    outcomes, values, errors = [], [], []\n"
            "    for item in payload['ops']:\n"
            "        rec = _capture(item)\n"
            "        rec['unwrapped'] = True\n"
            "        outcomes.append(rec)\n"
            "        if rec['kind'] == 'Value':\n"
            "            values.append(rec['data'])\n"
            "        else:\n"
            "            errors.append(rec['data'])\n"
            "    return {'outcomes': outcomes, 'values': values, 'errors': errors}\n"
        ),
        "public_payloads": [
            {"ops": [{"op": "div", "args": [20, 4]}, {"op": "div", "args": [5, 0]}, {"op": "parse_int", "args": ["42"]}]},
            {"ops": [{"op": "lookup", "args": [{"a": 1}, "b"]}, {"op": "parse_int", "args": ["x"]}]},
        ],
        "private_payloads": [
            {"ops": []},
            {"ops": [{"op": "lookup", "args": [{"k": 9}, "k"]}, {"op": "div", "args": [9, 2]}]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `ops.json`, evaluate `run_case` per `trio_outcome_monad`, write the JSON result to `out.json`, and return `{ok_count, err_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"ops.json": '{"ops": [{"op": "div", "args": [12, 3]}, {"op": "div", "args": [1, 0]}]}'}},
            "visible_world": {"files": ["ops.json"]},
            "calls": [
                ("fs.readText", {"path": "ops.json"}),
                ("fs.writeText", {"path": "out.json", "content": '{"errors":["ZeroDivisionError"],"outcomes":[{"data":4,"kind":"Value","unwrapped":true},{"data":"ZeroDivisionError","kind":"Error","unwrapped":true}],"values":[4]}'}),
            ],
            "expected_return": {"ok_count": 1, "err_count": 1},
        },
    })

    # 2. sdispater/pastel
    specs.append({
        "slug": "sdispater/pastel",
        "pkg_name": "pastel",
        "domain": "ansi-tag-colorizer",
        "source_language": "python",
        "required_contract_terms": ["colorize", "style", "tag", "ANSI", "strip"],
        "behavioral_spec": (
            "Parses nested Pastel markup tags (`<info>`, `<comment>`, `<error>`, `<question>`) into ANSI escape\n"
            "sequences via `colorize`, maintaining a tag style stack, and also supports plain text `strip`.\n"
            "- Foreground ANSI codes: info=32, comment=33, error=31, question=36; reset is `\\x1b[0m`.\n"
            "- Closing `</tag>` pops the active style stack and re-emits the parent style if any.\n"
            "- Returns `{colored: string, plain: string, tag_count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: pastel_ansi_colorizer\n"
            "CONTRACT:\n"
            "- Input payload: {text: string, colorize: bool}.\n"
            "- Output: {colored: string, plain: string, tag_count: int}.\n"
            "- Invariant: ANSI codes follow style map (info=32, comment=33, error=31, question=36); strip removes all known tags.\n\n"
            "PROCEDURE style_code(tag):\n"
            "  MAP info->'32', comment->'33', error->'31', question->'36'\n"
            "  RETURN code IF tag known ELSE null\n\n"
            "PROCEDURE render_markup(text, enable_color):\n"
            "  SET stack = []; SET colored = ''; SET plain = ''; SET tag_count = 0\n"
            "  FOR each token (open tag, close tag, or literal) in text:\n"
            "    IF open tag and style_code(tag) != null:\n"
            "      INCREMENT tag_count; PUSH tag onto stack\n"
            "      IF enable_color: APPEND '\\x1b[' + style_code(tag) + 'm' to colored\n"
            "    ELIF close tag and stack non-empty and top(stack) == tag:\n"
            "      POP stack\n"
            "      IF enable_color:\n"
            "        APPEND '\\x1b[0m' to colored\n"
            "        IF stack non-empty: APPEND '\\x1b[' + style_code(top(stack)) + 'm' to colored\n"
            "    ELSE:\n"
            "      APPEND literal to plain and colored\n"
            "  RETURN {colored: colored, plain: plain, tag_count: tag_count}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  RETURN render_markup(payload.text, payload.colorize)\n\n"
            "EDGE_CASES:\n"
            "- Unknown tags like `<raw>` are left verbatim as literal text in both colored and plain.\n"
            "- When colorize is false, colored equals strip(text) (plain) with zero ANSI escape sequences.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "_CODES = {'info': '32', 'comment': '33', 'error': '31', 'question': '36'}\n"
            "_TOK = re.compile(r'(</?[a-z]+>)')\n"
            "def run_case(payload):\n"
            "    text = payload['text']\n"
            "    en = bool(payload['colorize'])\n"
            "    stack, col, plain, cnt = [], [], [], 0\n"
            "    for tok in _TOK.split(text):\n"
            "        if not tok:\n"
            "            continue\n"
            "        if tok.startswith('</') and tok.endswith('>'):\n"
            "            name = tok[2:-1]\n"
            "            if stack and stack[-1] == name:\n"
            "                stack.pop()\n"
            "                if en:\n"
            "                    col.append('\\x1b[0m')\n"
            "                    if stack:\n"
            "                        col.append(f'\\x1b[{_CODES[stack[-1]]}m')\n"
            "                continue\n"
            "        elif tok.startswith('<') and tok.endswith('>'):\n"
            "            name = tok[1:-1]\n"
            "            if name in _CODES:\n"
            "                cnt += 1\n"
            "                stack.append(name)\n"
            "                if en:\n"
            "                    col.append(f'\\x1b[{_CODES[name]}m')\n"
            "                continue\n"
            "        plain.append(tok)\n"
            "        col.append(tok)\n"
            "    return {'colored': ''.join(col), 'plain': ''.join(plain), 'tag_count': cnt}\n"
        ),
        "public_payloads": [
            {"text": "<info>ok <error>bad</error> done</info>", "colorize": True},
            {"text": "<comment>note</comment> <raw>", "colorize": False},
        ],
        "private_payloads": [
            {"text": "plain only", "colorize": True},
            {"text": "<question>ask?</question>", "colorize": True},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `msg.txt`, apply `pastel_ansi_colorizer` with `colorize=false` to strip tags, write the plain text to `plain.txt`, and return `{plain, tag_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"msg.txt": "<info>ready</info> <error>fail</error>"}},
            "visible_world": {"files": ["msg.txt"]},
            "calls": [
                ("fs.readText", {"path": "msg.txt"}),
                ("fs.writeText", {"path": "plain.txt", "content": "ready fail"}),
            ],
            "expected_return": {"plain": "ready fail", "tag_count": 2},
        },
    })

    # 3. python-hyper/rfc3986
    specs.append({
        "slug": "python-hyper/rfc3986",
        "pkg_name": "rfc3986",
        "domain": "uri-reference-normalizer",
        "source_language": "python",
        "required_contract_terms": ["scheme", "authority", "path", "normalize", "dot_segments"],
        "behavioral_spec": (
            "Parses and normalizes URI references per RFC 3986 (`scheme`, `authority`, `path`, `query`, `fragment`).\n"
            "- Lowercases `scheme` and host in `authority`, strips default ports (`http:80`, `https:443`).\n"
            "- Removes `dot_segments` (`.` and `..`) from `path` via RFC 3986 section 5.2.4.\n"
            "- Returns `{scheme, authority, path, query, fragment, normalized}`."
        ),
        "spec_pseudo": (
            "MODULE: rfc3986_uri_normalizer\n"
            "CONTRACT:\n"
            "- Input payload: {uri: string}.\n"
            "- Output: {scheme: string|null, authority: string|null, path: string, query: string|null, fragment: string|null, normalized: string}.\n"
            "- Invariant: normalize lowercases scheme/host, removes default ports 80/443, and resolves dot_segments.\n\n"
            "PROCEDURE remove_dot_segments(path):\n"
            "  SET segs = []; SET leading = path starts with '/'\n"
            "  FOR each part in split(path, '/'):\n"
            "    IF part == '' or part == '.': CONTINUE\n"
            "    IF part == '..': POP segs IF segs non-empty\n"
            "    ELSE: APPEND part to segs\n"
            "  RETURN ('/' IF leading ELSE '') + join(segs, '/')\n\n"
            "PROCEDURE normalize(uri):\n"
            "  PARSE scheme, authority, path, query, fragment from uri\n"
            "  IF scheme != null: SET scheme = lower(scheme)\n"
            "  IF authority != null:\n"
            "    LOWERCASE authority host; STRIP ':80' IF scheme=='http', ':443' IF scheme=='https'\n"
            "  SET path = remove_dot_segments(path)\n"
            "  REASSEMBLE normalized string from non-null components\n"
            "  RETURN {scheme, authority, path, query, fragment, normalized}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  RETURN normalize(payload.uri)\n\n"
            "EDGE_CASES:\n"
            "- Relative URI without scheme keeps scheme=null and authority=null.\n"
            "- Root path '/' after removing dot_segments remains '/'.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "_URI_RE = re.compile(r'^(?:(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*):)?(?://(?P<authority>[^/?#]*))?(?P<path>[^?#]*)(?:\\?(?P<query>[^#]*))?(?:#(?P<fragment>.*))?$')\n"
            "def _rm_dots(path):\n"
            "    if not path:\n"
            "        return ''\n"
            "    leading = path.startswith('/')\n"
            "    out = []\n"
            "    for p in path.split('/'):\n"
            "        if p in ('', '.'):\n"
            "            continue\n"
            "        if p == '..':\n"
            "            if out:\n"
            "                out.pop()\n"
            "        else:\n"
            "            out.append(p)\n"
            "    return ('/' if leading else '') + '/'.join(out)\n"
            "def run_case(payload):\n"
            "    m = _URI_RE.match(payload['uri'])\n"
            "    scheme = m.group('scheme').lower() if m.group('scheme') else None\n"
            "    auth = m.group('authority')\n"
            "    if auth is not None:\n"
            "        auth = auth.lower()\n"
            "        if scheme == 'http' and auth.endswith(':80'):\n"
            "            auth = auth[:-3]\n"
            "        elif scheme == 'https' and auth.endswith(':443'):\n"
            "            auth = auth[:-4]\n"
            "    path = _rm_dots(m.group('path') or '')\n"
            "    query = m.group('query')\n"
            "    frag = m.group('fragment')\n"
            "    parts = []\n"
            "    if scheme is not None:\n"
            "        parts.append(scheme + ':')\n"
            "    if auth is not None:\n"
            "        parts.append('//' + auth)\n"
            "    parts.append(path)\n"
            "    if query is not None:\n"
            "        parts.append('?' + query)\n"
            "    if frag is not None:\n"
            "        parts.append('#' + frag)\n"
            "    return {'scheme': scheme, 'authority': auth, 'path': path, 'query': query, 'fragment': frag, 'normalized': ''.join(parts)}\n"
        ),
        "public_payloads": [
            {"uri": "HTTP://Example.COM:80/a/b/../c/./d?x=1#top"},
            {"uri": "https://API.Host:443/v1/../v2"},
        ],
        "private_payloads": [
            {"uri": "/x/y/../z"},
            {"uri": "https://example.org:8443/"},
        ],
        "bridge_spec": None,
    })

    # 4. jaraco/jaraco.collections
    specs.append({
        "slug": "jaraco/jaraco.collections",
        "pkg_name": "jaraco.collections",
        "domain": "folded-range-collections",
        "source_language": "python",
        "required_contract_terms": ["FoldedCaseKeyedDict", "RangeMap", "Projection", "casefold", "lookup"],
        "behavioral_spec": (
            "Implements three `jaraco.collections` containers: `FoldedCaseKeyedDict` (case-insensitive via `casefold`),\n"
            "`RangeMap` (ordered threshold `lookup` returning the value for the smallest threshold >= key), and\n"
            "`Projection` (filtering a mapping to an allowed key set).\n"
            "- Returns `{folded_value, range_bucket, projected}`."
        ),
        "spec_pseudo": (
            "MODULE: jaraco_collections_core\n"
            "CONTRACT:\n"
            "- Input payload: {mapping: dict, query_key: string, ranges: list[[int, string]], score: int, allow_keys: list[string]}.\n"
            "- Output: {folded_value: any, range_bucket: string|null, projected: dict}.\n"
            "- Invariant: FoldedCaseKeyedDict matches via casefold; RangeMap lookup finds smallest bound >= score; Projection keeps only allow_keys.\n\n"
            "PROCEDURE folded_lookup(mapping, query_key):\n"
            "  SET target = casefold(query_key)\n"
            "  FOR each k, v in mapping:\n"
            "    IF casefold(k) == target: RETURN v\n"
            "  RETURN null\n\n"
            "PROCEDURE range_lookup(ranges, score):\n"
            "  SORT ranges ascending by bound\n"
            "  FOR each [bound, label] in ranges:\n"
            "    IF score <= bound: RETURN label\n"
            "  RETURN null\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET fv = folded_lookup(payload.mapping, payload.query_key)\n"
            "  SET rb = range_lookup(payload.ranges, payload.score)\n"
            "  SET proj = {k: payload.mapping[k] for k in payload.mapping if k in payload.allow_keys}\n"
            "  RETURN {folded_value: fv, range_bucket: rb, projected: proj}\n\n"
            "EDGE_CASES:\n"
            "- Score above all RangeMap bounds returns range_bucket=null.\n"
            "- Missing query_key returns folded_value=null without error.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    mp = payload['mapping']\n"
            "    qk = payload['query_key'].casefold()\n"
            "    fv = None\n"
            "    for k, v in mp.items():\n"
            "        if k.casefold() == qk:\n"
            "            fv = v\n"
            "            break\n"
            "    rb = None\n"
            "    for bound, label in sorted(payload['ranges'], key=lambda x: x[0]):\n"
            "        if payload['score'] <= bound:\n"
            "            rb = label\n"
            "            break\n"
            "    allow = set(payload['allow_keys'])\n"
            "    proj = {k: v for k, v in mp.items() if k in allow}\n"
            "    return {'folded_value': fv, 'range_bucket': rb, 'projected': proj}\n"
        ),
        "public_payloads": [
            {"mapping": {"Content-Type": "json", "Host": "a", "X-Id": "7"}, "query_key": "content-type", "ranges": [[50, "low"], [90, "mid"], [100, "high"]], "score": 75, "allow_keys": ["Host", "X-Id"]},
            {"mapping": {"A": 1}, "query_key": "z", "ranges": [[10, "s"]], "score": 25, "allow_keys": ["A"]},
        ],
        "private_payloads": [
            {"mapping": {"Mode": "FAST", "Port": 80}, "query_key": "MODE", "ranges": [[100, "ok"]], "score": 100, "allow_keys": ["Missing"]},
            {"mapping": {}, "query_key": "x", "ranges": [], "score": 0, "allow_keys": []},
        ],
        "bridge_spec": None,
    })

    # 5. asottile/add-trailing-comma
    specs.append({
        "slug": "asottile/add-trailing-comma",
        "pkg_name": "add-trailing-comma",
        "domain": "trailing-comma-formatter",
        "source_language": "python",
        "required_contract_terms": ["multiline", "trailing_comma", "single_line", "bracket", "items"],
        "behavioral_spec": (
            "Formats Python container literals (`tuple`, `list`, `call`) following `add-trailing-comma` rules.\n"
            "- For `multiline` containers with `items`, ensures a `trailing_comma` after the last element.\n"
            "- For `single_line` non-1-tuple containers, strips any redundant trailing comma.\n"
            "- Preserves the closing `bracket` style (`()`, `[]`, `{}`). Returns `{formatted, changed}`."
        ),
        "spec_pseudo": (
            "MODULE: add_trailing_comma_rules\n"
            "CONTRACT:\n"
            "- Input payload: {kind: 'list'|'tuple'|'call', items: list[string], multiline: bool, had_trailing: bool}.\n"
            "- Output: {formatted: string, changed: bool}.\n"
            "- Invariant: multiline non-empty adds trailing_comma; single_line removes it except 1-element tuple.\n\n"
            "PROCEDURE bracket_pair(kind):\n"
            "  IF kind == 'list': RETURN ['[', ']']\n"
            "  RETURN ['(', ')']\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET [open_b, close_b] = bracket_pair(payload.kind)\n"
            "  SET items = payload.items\n"
            "  IF length(items) == 0: RETURN {formatted: open_b + close_b, changed: payload.had_trailing}\n"
            "  IF payload.multiline:\n"
            "    SET want_comma = true\n"
            "    SET body = join('  ' + x + ',' for x in items, '\\n')\n"
            "    SET formatted = open_b + '\\n' + body + '\\n' + close_b\n"
            "  ELSE:\n"
            "    SET want_comma = (payload.kind == 'tuple' and length(items) == 1)\n"
            "    SET formatted = open_b + join(items, ', ') + (',' IF want_comma ELSE '') + close_b\n"
            "  RETURN {formatted: formatted, changed: want_comma != payload.had_trailing}\n\n"
            "EDGE_CASES:\n"
            "- Single-element single_line tuple `(x,)` must retain its trailing_comma.\n"
            "- Empty containers never carry a trailing comma.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    kind = payload['kind']\n"
            "    items = payload['items']\n"
            "    ml = bool(payload['multiline'])\n"
            "    had = bool(payload['had_trailing'])\n"
            "    ob, cb = ('[', ']') if kind == 'list' else ('(', ')')\n"
            "    if not items:\n"
            "        return {'formatted': ob + cb, 'changed': had}\n"
            "    if ml:\n"
            "        want = True\n"
            "        body = '\\n'.join(f'  {x},' for x in items)\n"
            "        fmt = f'{ob}\\n{body}\\n{cb}'\n"
            "    else:\n"
            "        want = (kind == 'tuple' and len(items) == 1)\n"
            "        fmt = ob + ', '.join(items) + (',' if want else '') + cb\n"
            "    return {'formatted': fmt, 'changed': want != had}\n"
        ),
        "public_payloads": [
            {"kind": "list", "items": ["1", "2"], "multiline": True, "had_trailing": False},
            {"kind": "tuple", "items": ["x"], "multiline": False, "had_trailing": True},
        ],
        "private_payloads": [
            {"kind": "call", "items": ["a", "b"], "multiline": False, "had_trailing": True},
            {"kind": "list", "items": [], "multiline": False, "had_trailing": False},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `expr.json`, apply `add_trailing_comma_rules`, write the formatted snippet to `formatted.py`, and return `{changed}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"expr.json": '{"kind": "list", "items": ["a", "b"], "multiline": true, "had_trailing": false}'}},
            "visible_world": {"files": ["expr.json"]},
            "calls": [
                ("fs.readText", {"path": "expr.json"}),
                ("fs.writeText", {"path": "formatted.py", "content": "[\n  a,\n  b,\n]"}),
            ],
            "expected_return": {"changed": True},
        },
    })

    # 6. kurtmckee/feedparser
    specs.append({
        "slug": "kurtmckee/feedparser",
        "pkg_name": "feedparser",
        "domain": "rss-atom-sanitizer",
        "source_language": "python",
        "required_contract_terms": ["entries", "sanitize", "bozo", "title", "link"],
        "behavioral_spec": (
            "Normalizes RSS/Atom feed records and runs HTML `sanitize` filtering on entry summaries.\n"
            "- Strips unsafe `<script>...</script>` blocks while preserving safe text, extracts `title` and `link`,\n"
            "  and sets `bozo=true` if any entry is missing a non-empty `title` or has malformed tags.\n"
            "- Returns `{entries: list[{title, link, summary}], bozo: bool}`."
        ),
        "spec_pseudo": (
            "MODULE: feedparser_entry_sanitizer\n"
            "CONTRACT:\n"
            "- Input payload: {items: list[{title?: string, link?: string, summary?: string}]}.\n"
            "- Output: {entries: list[{title: string, link: string, summary: string}], bozo: bool}.\n"
            "- Invariant: sanitize removes <script> blocks; bozo flags missing title or stripped script hazard.\n\n"
            "PROCEDURE sanitize(html_text):\n"
            "  SET cleaned = remove case-insensitive `<script ...>...</script>` spans from html_text\n"
            "  SET stripped = (cleaned != html_text)\n"
            "  SET cleaned = collapse whitespace and trim\n"
            "  RETURN {text: cleaned, had_script: stripped}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET entries = []; SET bozo = false\n"
            "  FOR each raw in payload.items:\n"
            "    SET title = trim(raw.title or '')\n"
            "    SET link = trim(raw.link or '')\n"
            "    IF title == '': SET bozo = true\n"
            "    SET s = sanitize(raw.summary or '')\n"
            "    IF s.had_script: SET bozo = true\n"
            "    APPEND {title: title, link: link, summary: s.text} to entries\n"
            "  RETURN {entries: entries, bozo: bozo}\n\n"
            "EDGE_CASES:\n"
            "- Empty items list yields entries=[] and bozo=false.\n"
            "- Entry missing link still succeeds with link='' without setting bozo unless title is empty.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "_SCR = re.compile(r'<script[^>]*>.*?</script>', re.I | re.S)\n"
            "def run_case(payload):\n"
            "    entries, bozo = [], False\n"
            "    for raw in payload['items']:\n"
            "        title = str(raw.get('title') or '').strip()\n"
            "        link = str(raw.get('link') or '').strip()\n"
            "        if not title:\n"
            "            bozo = True\n"
            "        summ = str(raw.get('summary') or '')\n"
            "        cleaned = _SCR.sub('', summ)\n"
            "        if cleaned != summ:\n"
            "            bozo = True\n"
            "        cleaned = ' '.join(cleaned.split())\n"
            "        entries.append({'title': title, 'link': link, 'summary': cleaned})\n"
            "    return {'entries': entries, 'bozo': bozo}\n"
        ),
        "public_payloads": [
            {"items": [{"title": "Release 1", "link": "https://a.test/1", "summary": "Hello <script>alert(1)</script> world"}]},
            {"items": [{"title": "Clean", "link": "https://a.test/2", "summary": "All good"}]},
        ],
        "private_payloads": [
            {"items": [{"title": "", "link": "https://a.test/3", "summary": "No title"}]},
            {"items": []},
        ],
        "bridge_spec": None,
    })

    # =========================================================================
    # JAVASCRIPT / TYPESCRIPT (6 real-OSS libraries)
    # =========================================================================

    # 7. isaacs/brace-expansion
    specs.append({
        "slug": "isaacs/brace-expansion",
        "pkg_name": "brace-expansion",
        "domain": "bash-brace-expander",
        "source_language": "javascript",
        "required_contract_terms": ["expand", "comma", "sequence", "step", "brace"],
        "behavioral_spec": (
            "Performs Bash-style `brace` expansion (`expand`) supporting `comma`-separated alternatives `{a,b,c}`\n"
            "and inclusive integer `sequence` ranges `{start..end}` or `{start..end..step}` (ascending or descending).\n"
            "- Expands leftmost balanced brace group recursively, preserving prefix and suffix text.\n"
            "- Returns `{expanded: list[string], count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: isaacs_brace_expansion\n"
            "CONTRACT:\n"
            "- Input payload: {pattern: string}.\n"
            "- Output: {expanded: list[string], count: int}.\n"
            "- Invariant: expand handles comma lists and integer sequence ranges with optional step.\n\n"
            "PROCEDURE expand_body(body):\n"
            "  IF '..' in body and ',' not in body:\n"
            "    SPLIT body on '..' into start, end, and optional step (default 1)\n"
            "    SET step = abs(int(step)) OR 1\n"
            "    GENERATE inclusive integer sequence from int(start) to int(end) stepping toward end\n"
            "    RETURN list of decimal strings\n"
            "  IF ',' in body:\n"
            "    SPLIT body on top-level commas and RETURN alternatives\n"
            "  RETURN ['{' + body + '}']\n\n"
            "PROCEDURE expand(pattern):\n"
            "  FIND first balanced '{...}' brace pair\n"
            "  IF none found: RETURN [pattern]\n"
            "  SET results = []\n"
            "  FOR each alt in expand_body(inner):\n"
            "    FOR each tail in expand(suffix):\n"
            "      APPEND prefix + alt + tail to results\n"
            "  RETURN results\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET out = expand(payload.pattern)\n"
            "  RETURN {expanded: out, count: length(out)}\n\n"
            "EDGE_CASES:\n"
            "- Single item without comma or '..' like `{x}` stays literal `['{x}']`.\n"
            "- Descending sequence `{5..1..2}` produces `['5', '3', '1']`.\n"
        ),
        "roundtrip_py": (
            "def _find_brace(s):\n"
            "    start = s.find('{')\n"
            "    if start == -1:\n"
            "        return None\n"
            "    depth = 0\n"
            "    for i in range(start, len(s)):\n"
            "        if s[i] == '{': depth += 1\n"
            "        elif s[i] == '}':\n"
            "            depth -= 1\n"
            "            if depth == 0:\n"
            "                return start, i\n"
            "    return None\n"
            "def _split_top(body):\n"
            "    parts, buf, depth = [], [], 0\n"
            "    for ch in body:\n"
            "        if ch == '{': depth += 1\n"
            "        elif ch == '}': depth -= 1\n"
            "        if ch == ',' and depth == 0:\n"
            "            parts.append(''.join(buf)); buf = []\n"
            "        else:\n"
            "            buf.append(ch)\n"
            "    parts.append(''.join(buf))\n"
            "    return parts\n"
            "def _expand(pat):\n"
            "    pos = _find_brace(pat)\n"
            "    if pos is None:\n"
            "        return [pat]\n"
            "    i, j = pos\n"
            "    pre, body, post = pat[:i], pat[i+1:j], pat[j+1:]\n"
            "    if '..' in body and ',' not in body and '{' not in body:\n"
            "        seg = body.split('..')\n"
            "        a, b = int(seg[0]), int(seg[1])\n"
            "        st = abs(int(seg[2])) if len(seg) > 2 else 1\n"
            "        if st == 0: st = 1\n"
            "        alts = [str(v) for v in (range(a, b + 1, st) if a <= b else range(a, b - 1, -st))]\n"
            "    else:\n"
            "        alts = _split_top(body)\n"
            "        if len(alts) == 1:\n"
            "            return [pre + '{' + body + '}' + t for t in _expand(post)]\n"
            "    out = []\n"
            "    for alt in alts:\n"
            "        for a2 in _expand(alt):\n"
            "            for t in _expand(post):\n"
            "                out.append(pre + a2 + t)\n"
            "    return out\n"
            "def run_case(payload):\n"
            "    res = _expand(payload['pattern'])\n"
            "    return {'expanded': res, 'count': len(res)}\n"
        ),
        "public_payloads": [
            {"pattern": "file-{a,b}-{1..3..2}.txt"},
            {"pattern": "v{5..1..2}"},
        ],
        "private_payloads": [
            {"pattern": "plain{solo}"},
            {"pattern": "{x,y}"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `glob.txt`, expand the brace pattern via `isaacs_brace_expansion`, write newline-joined results to `expanded.txt`, and return `{count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"glob.txt": "img-{1..3}.png"}},
            "visible_world": {"files": ["glob.txt"]},
            "calls": [
                ("fs.readText", {"path": "glob.txt"}),
                ("fs.writeText", {"path": "expanded.txt", "content": "img-1.png\nimg-2.png\nimg-3.png"}),
            ],
            "expected_return": {"count": 3},
        },
    })

    # 8. fb55/entities
    specs.append({
        "slug": "fb55/entities",
        "pkg_name": "entities",
        "domain": "html-entity-codec",
        "source_language": "javascript",
        "required_contract_terms": ["encodeHTML", "decodeHTML", "named", "numeric", "hex"],
        "behavioral_spec": (
            "Encodes and decodes HTML character references (`encodeHTML` / `decodeHTML`) covering `named` entities\n"
            "(`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`), decimal `numeric` (`&#65;`), and `hex` (`&#x41;`) forms.\n"
            "- Returns `{result: string, decoded_count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: fb55_html_entities\n"
            "CONTRACT:\n"
            "- Input payload: {mode: 'encode'|'decode', text: string}.\n"
            "- Output: {result: string, decoded_count: int}.\n"
            "- Invariant: encodeHTML escapes &<>\"'; decodeHTML resolves named, decimal numeric, and hex entities.\n\n"
            "PROCEDURE encodeHTML(text):\n"
            "  REPLACE '&'->'&amp;', '<'->'&lt;', '>'->'&gt;', '\"'->'&quot;', \"'\"->'&apos;'\n"
            "  RETURN {result: escaped, decoded_count: 0}\n\n"
            "PROCEDURE decodeHTML(text):\n"
            "  SET count = 0\n"
            "  FOR each entity match `&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);`:\n"
            "    IF hex `#x...`: CONVERT base-16 codepoint to char; INCREMENT count\n"
            "    ELIF numeric `#...`: CONVERT base-10 codepoint to char; INCREMENT count\n"
            "    ELIF named in {amp, lt, gt, quot, apos, nbsp}: SUBSTITUTE char; INCREMENT count\n"
            "  RETURN {result: decoded, decoded_count: count}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  IF payload.mode == 'encode': RETURN encodeHTML(payload.text)\n"
            "  RETURN decodeHTML(payload.text)\n\n"
            "EDGE_CASES:\n"
            "- Unknown named entity like `&nope;` is preserved verbatim without incrementing decoded_count.\n"
            "- Empty string returns empty result with decoded_count=0.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "_NAMED = {'amp': '&', 'lt': '<', 'gt': '>', 'quot': '\"', 'apos': \"'\", 'nbsp': '\\u00a0'}\n"
            "_ENT = re.compile(r'&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);')\n"
            "def run_case(payload):\n"
            "    txt = payload['text']\n"
            "    if payload['mode'] == 'encode':\n"
            "        out = txt.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('\"','&quot;').replace(\"'\",'&apos;')\n"
            "        return {'result': out, 'decoded_count': 0}\n"
            "    cnt = 0\n"
            "    def _rep(m):\n"
            "        nonlocal cnt\n"
            "        body = m.group(1)\n"
            "        if body.startswith('#x') or body.startswith('#X'):\n"
            "            cnt += 1; return chr(int(body[2:], 16))\n"
            "        if body.startswith('#'):\n"
            "            cnt += 1; return chr(int(body[1:], 10))\n"
            "        if body in _NAMED:\n"
            "            cnt += 1; return _NAMED[body]\n"
            "        return m.group(0)\n"
            "    return {'result': _ENT.sub(_rep, txt), 'decoded_count': cnt}\n"
        ),
        "public_payloads": [
            {"mode": "decode", "text": "&lt;a&gt; &#65; &#x42; &unknown;"},
            {"mode": "encode", "text": "a < b & 'c'"},
        ],
        "private_payloads": [
            {"mode": "decode", "text": ""},
            {"mode": "decode", "text": "&quot;ok&quot;&amp;&#49;"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `raw.html`, decode entities via `fb55_html_entities` (`mode=decode`), write decoded text to `clean.txt`, and return `{decoded_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"raw.html": "5 &lt; 9 &amp; &#x41;"}},
            "visible_world": {"files": ["raw.html"]},
            "calls": [
                ("fs.readText", {"path": "raw.html"}),
                ("fs.writeText", {"path": "clean.txt", "content": "5 < 9 & A"}),
            ],
            "expected_return": {"decoded_count": 3},
        },
    })

    # 9. fb55/domhandler
    specs.append({
        "slug": "fb55/domhandler",
        "pkg_name": "domhandler",
        "domain": "dom-tree-builder",
        "source_language": "javascript",
        "required_contract_terms": ["onopentag", "ontext", "onclosetag", "children", "tag_stack"],
        "behavioral_spec": (
            "Builds a nested DOM node tree from SAX-style events (`onopentag`, `ontext`, `onclosetag`) using a\n"
            "`tag_stack` so each element records its `name`, `attribs`, and ordered `children` list.\n"
            "- Consecutive `ontext` events inside the same parent merge their text data.\n"
            "- Returns `{dom: list[node], node_count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: fb55_domhandler_builder\n"
            "CONTRACT:\n"
            "- Input payload: {events: list[{type: 'open'|'text'|'close', name?: string, attribs?: dict, data?: string}]}.\n"
            "- Output: {dom: list[node], node_count: int}.\n"
            "- Invariant: onopentag pushes onto tag_stack, ontext appends/merges text child, onclosetag pops tag_stack.\n\n"
            "PROCEDURE apply_event(root_children, tag_stack, ev):\n"
            "  SET target = top(tag_stack).children IF tag_stack non-empty ELSE root_children\n"
            "  IF ev.type == 'open' (onopentag):\n"
            "    CREATE node = {type: 'tag', name: ev.name, attribs: ev.attribs or {}, children: []}\n"
            "    APPEND node to target; PUSH node onto tag_stack; RETURN 1\n"
            "  IF ev.type == 'text' (ontext):\n"
            "    IF target non-empty and last(target).type == 'text':\n"
            "      CONCATENATE ev.data onto last(target).data; RETURN 0\n"
            "    APPEND {type: 'text', data: ev.data} to target; RETURN 1\n"
            "  IF ev.type == 'close' (onclosetag):\n"
            "    IF tag_stack non-empty: POP tag_stack\n"
            "    RETURN 0\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET dom = []; SET stack = []; SET count = 0\n"
            "  FOR each ev in payload.events:\n"
            "    SET count = count + apply_event(dom, stack, ev)\n"
            "  RETURN {dom: dom, node_count: count}\n\n"
            "EDGE_CASES:\n"
            "- Unmatched close event on empty tag_stack is safely ignored.\n"
            "- Two adjacent ontext events produce one merged text node and increment node_count only once.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    dom, stack, cnt = [], [], 0\n"
            "    for ev in payload['events']:\n"
            "        target = stack[-1]['children'] if stack else dom\n"
            "        t = ev['type']\n"
            "        if t == 'open':\n"
            "            node = {'type': 'tag', 'name': ev['name'], 'attribs': dict(ev.get('attribs') or {}), 'children': []}\n"
            "            target.append(node); stack.append(node); cnt += 1\n"
            "        elif t == 'text':\n"
            "            if target and target[-1]['type'] == 'text':\n"
            "                target[-1]['data'] += ev['data']\n"
            "            else:\n"
            "                target.append({'type': 'text', 'data': ev['data']}); cnt += 1\n"
            "        elif t == 'close':\n"
            "            if stack:\n"
            "                stack.pop()\n"
            "    return {'dom': dom, 'node_count': cnt}\n"
        ),
        "public_payloads": [
            {"events": [{"type": "open", "name": "div", "attribs": {"id": "m"}}, {"type": "text", "data": "hi "}, {"type": "text", "data": "there"}, {"type": "close"}]},
            {"events": [{"type": "close"}, {"type": "open", "name": "br"}, {"type": "close"}]},
        ],
        "private_payloads": [
            {"events": []},
            {"events": [{"type": "open", "name": "ul"}, {"type": "open", "name": "li"}, {"type": "text", "data": "1"}, {"type": "close"}, {"type": "close"}]},
        ],
        "bridge_spec": None,
    })

    # 10. pillarjs/path-to-regexp
    specs.append({
        "slug": "pillarjs/path-to-regexp",
        "pkg_name": "path-to-regexp",
        "domain": "route-pattern-matcher",
        "source_language": "javascript",
        "required_contract_terms": ["match", "compile", "params", "wildcard", "segment"],
        "behavioral_spec": (
            "Matches and compiles Express-style URL path templates with `:param` captures and `*wildcard` tails.\n"
            "- `match` compares path segments against a template, returning `{matched: bool, params: dict}`.\n"
            "- `compile` substitutes `params` into each `:param` or `*wildcard` `segment`.\n"
            "- Returns `{matched, params, compiled}`."
        ),
        "spec_pseudo": (
            "MODULE: path_to_regexp_router\n"
            "CONTRACT:\n"
            "- Input payload: {template: string, pathname: string, compile_params: dict}.\n"
            "- Output: {matched: bool, params: dict, compiled: string}.\n"
            "- Invariant: match extracts :param segments and trailing *wildcard; compile substitutes compile_params.\n\n"
            "PROCEDURE match(template, pathname):\n"
            "  SPLIT template and pathname on '/' (ignoring leading empty segment)\n"
            "  SET params = {}\n"
            "  FOR index i, tseg in template_segs:\n"
            "    IF tseg starts with '*':\n"
            "      SET params[tseg[1:]] = join(path_segs[i:], '/'); RETURN {matched: true, params: params}\n"
            "    IF i >= length(path_segs): RETURN {matched: false, params: {}}\n"
            "    IF tseg starts with ':': SET params[tseg[1:]] = path_segs[i]\n"
            "    ELIF tseg != path_segs[i]: RETURN {matched: false, params: {}}\n"
            "  IF length(path_segs) != length(template_segs): RETURN {matched: false, params: {}}\n"
            "  RETURN {matched: true, params: params}\n\n"
            "PROCEDURE compile(template, values):\n"
            "  FOR each segment in split(template, '/'):\n"
            "    IF segment starts with ':' or '*': SUBSTITUTE str(values[segment[1:]])\n"
            "  RETURN joined path string\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET m = match(payload.template, payload.pathname)\n"
            "  RETURN {matched: m.matched, params: m.params, compiled: compile(payload.template, payload.compile_params)}\n\n"
            "EDGE_CASES:\n"
            "- Wildcard `*rest` captures zero or more remaining segments joined by '/'.\n"
            "- Extra trailing path segments fail match when template has no wildcard.\n"
        ),
        "roundtrip_py": (
            "def _segs(p):\n"
            "    return [s for s in p.strip('/').split('/') if s]\n"
            "def _match(tpl, path):\n"
            "    ts, ps = _segs(tpl), _segs(path)\n"
            "    params = {}\n"
            "    for i, t in enumerate(ts):\n"
            "        if t.startswith('*'):\n"
            "            params[t[1:]] = '/'.join(ps[i:])\n"
            "            return True, params\n"
            "        if i >= len(ps):\n"
            "            return False, {}\n"
            "        if t.startswith(':'):\n"
            "            params[t[1:]] = ps[i]\n"
            "        elif t != ps[i]:\n"
            "            return False, {}\n"
            "    if len(ps) != len(ts):\n"
            "        return False, {}\n"
            "    return True, params\n"
            "def _compile(tpl, vals):\n"
            "    out = []\n"
            "    for t in _segs(tpl):\n"
            "        if t.startswith((':', '*')):\n"
            "            out.append(str(vals[t[1:]]))\n"
            "        else:\n"
            "            out.append(t)\n"
            "    return '/' + '/'.join(out)\n"
            "def run_case(payload):\n"
            "    ok, params = _match(payload['template'], payload['pathname'])\n"
            "    return {'matched': ok, 'params': params, 'compiled': _compile(payload['template'], payload['compile_params'])}\n"
        ),
        "public_payloads": [
            {"template": "/users/:id/posts/:slug", "pathname": "/users/42/posts/hello", "compile_params": {"id": 7, "slug": "intro"}},
            {"template": "/files/*rest", "pathname": "/files/a/b/c.txt", "compile_params": {"rest": "docs/readme.md"}},
        ],
        "private_payloads": [
            {"template": "/api/:ver/ping", "pathname": "/api/v1/pong", "compile_params": {"ver": "v2"}},
            {"template": "/items/:id", "pathname": "/items/1/extra", "compile_params": {"id": 9}},
        ],
        "bridge_spec": None,
    })

    # 11. unjs/hookable
    specs.append({
        "slug": "unjs/hookable",
        "pkg_name": "hookable",
        "domain": "lifecycle-hook-bus",
        "source_language": "javascript",
        "required_contract_terms": ["hook", "callHook", "removeHook", "beforeEach", "order"],
        "behavioral_spec": (
            "Simulates `unjs/hookable` lifecycle event bus supporting `hook` registration, `removeHook`,\n"
            "`beforeEach` interceptors, and sequential `callHook` execution in registration `order`.\n"
            "- Each registered listener appends its label to the execution log when its event fires.\n"
            "- Returns `{log: list[string], active_hooks: dict[string, int]}`."
        ),
        "spec_pseudo": (
            "MODULE: unjs_hookable_bus\n"
            "CONTRACT:\n"
            "- Input payload: {actions: list[{op: 'hook'|'removeHook'|'beforeEach'|'callHook', name?: string, id?: string}]}.\n"
            "- Output: {log: list[string], active_hooks: dict[string, int]}.\n"
            "- Invariant: beforeEach runs before each callHook; listeners run strictly in registration order.\n\n"
            "PROCEDURE dispatch_call(hooks, before_list, name, log):\n"
            "  FOR each b in before_list:\n"
            "    APPEND 'before:' + b + ':' + name to log\n"
            "  FOR each lid in hooks.get(name, []):\n"
            "    APPEND name + ':' + lid to log\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET hooks = {}; SET before_list = []; SET log = []\n"
            "  FOR each act in payload.actions:\n"
            "    IF act.op == 'hook': APPEND act.id to hooks[act.name]\n"
            "    ELIF act.op == 'removeHook': REMOVE first matching act.id from hooks[act.name] if present\n"
            "    ELIF act.op == 'beforeEach': APPEND act.id to before_list\n"
            "    ELIF act.op == 'callHook': CALL dispatch_call(hooks, before_list, act.name, log)\n"
            "  RETURN {log: log, active_hooks: {k: length(v) for k, v in hooks if length(v) > 0}}\n\n"
            "EDGE_CASES:\n"
            "- callHook on unregistered name still runs beforeEach hooks and adds no listener entries.\n"
            "- removeHook on non-existent listener is a safe no-op.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    hooks, before_l, log = {}, [], []\n"
            "    for act in payload['actions']:\n"
            "        op = act['op']\n"
            "        if op == 'hook':\n"
            "            hooks.setdefault(act['name'], []).append(act['id'])\n"
            "        elif op == 'removeHook':\n"
            "            lst = hooks.get(act['name'], [])\n"
            "            if act['id'] in lst:\n"
            "                lst.remove(act['id'])\n"
            "        elif op == 'beforeEach':\n"
            "            before_l.append(act['id'])\n"
            "        elif op == 'callHook':\n"
            "            nm = act['name']\n"
            "            for b in before_l:\n"
            "                log.append(f'before:{b}:{nm}')\n"
            "            for lid in hooks.get(nm, []):\n"
            "                log.append(f'{nm}:{lid}')\n"
            "    active = {k: len(v) for k, v in hooks.items() if v}\n"
            "    return {'log': log, 'active_hooks': active}\n"
        ),
        "public_payloads": [
            {"actions": [{"op": "beforeEach", "id": "trace"}, {"op": "hook", "name": "build", "id": "h1"}, {"op": "hook", "name": "build", "id": "h2"}, {"op": "callHook", "name": "build"}, {"op": "removeHook", "name": "build", "id": "h1"}, {"op": "callHook", "name": "build"}]},
            {"actions": [{"op": "callHook", "name": "init"}, {"op": "removeHook", "name": "init", "id": "missing"}]},
        ],
        "private_payloads": [
            {"actions": [{"op": "hook", "name": "ready", "id": "a"}, {"op": "removeHook", "name": "ready", "id": "a"}, {"op": "callHook", "name": "ready"}]},
            {"actions": []},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `events.json`, execute `unjs_hookable_bus`, write the newline-joined execution log to `bus.log`, and return `{log_len}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"events.json": '{"actions": [{"op": "hook", "name": "start", "id": "a"}, {"op": "hook", "name": "start", "id": "b"}, {"op": "callHook", "name": "start"}]}'}},
            "visible_world": {"files": ["events.json"]},
            "calls": [
                ("fs.readText", {"path": "events.json"}),
                ("fs.writeText", {"path": "bus.log", "content": "start:a\nstart:b"}),
            ],
            "expected_return": {"log_len": 2},
        },
    })

    # 12. unjs/mlly
    specs.append({
        "slug": "unjs/mlly",
        "pkg_name": "mlly",
        "domain": "esm-import-analyzer",
        "source_language": "javascript",
        "required_contract_terms": ["findStaticImports", "findExports", "specifier", "named", "default"],
        "behavioral_spec": (
            "Analyzes ESM JavaScript source lines (`findStaticImports` and `findExports`) extracting each\n"
            "imported module `specifier`, `named` exported identifiers, and whether a `default` export is present.\n"
            "- Returns `{imports: list[string], named_exports: list[string], has_default: bool}`."
        ),
        "spec_pseudo": (
            "MODULE: unjs_mlly_esm_analyzer\n"
            "CONTRACT:\n"
            "- Input payload: {code: string}.\n"
            "- Output: {imports: list[string], named_exports: list[string], has_default: bool}.\n"
            "- Invariant: findStaticImports collects quoted module specifiers; findExports collects named and default exports.\n\n"
            "PROCEDURE findStaticImports(code):\n"
            "  SET imports = []\n"
            "  FOR each line matching `import ... from '<specifier>'` or `import '<specifier>'`:\n"
            "    APPEND specifier string to imports\n"
            "  RETURN imports\n\n"
            "PROCEDURE findExports(code):\n"
            "  SET named = []; SET has_default = false\n"
            "  FOR each line in code:\n"
            "    IF line matches `export default` : SET has_default = true\n"
            "    ELIF line matches `export (const|let|var|function|class) <id>`: APPEND id to named\n"
            "    ELIF line matches `export { a, b }`: APPEND each trimmed identifier to named\n"
            "  RETURN {named_exports: named, has_default: has_default}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET imps = findStaticImports(payload.code)\n"
            "  SET exps = findExports(payload.code)\n"
            "  RETURN {imports: imps, named_exports: exps.named_exports, has_default: exps.has_default}\n\n"
            "EDGE_CASES:\n"
            "- Side-effect import `import './polyfill.js'` records `'./polyfill.js'` as specifier.\n"
            "- Empty source code returns empty lists and has_default=false.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "_IMP_FROM = re.compile(r\"^\\s*import\\s+.+?\\s+from\\s+['\\\"]([^'\\\"]+)['\\\"]\")\n"
            "_IMP_SIDE = re.compile(r\"^\\s*import\\s+['\\\"]([^'\\\"]+)['\\\"]\")\n"
            "_EXP_DECL = re.compile(r'^\\s*export\\s+(?:async\\s+)?(?:const|let|var|function|class)\\s+([A-Za-z_$][A-Za-z0-9_$]*)')\n"
            "_EXP_LIST = re.compile(r'^\\s*export\\s*\\{([^}]+)\\}')\n"
            "def run_case(payload):\n"
            "    imps, named, has_def = [], [], False\n"
            "    for ln in payload['code'].splitlines():\n"
            "        m = _IMP_FROM.match(ln) or _IMP_SIDE.match(ln)\n"
            "        if m:\n"
            "            imps.append(m.group(1)); continue\n"
            "        if re.match(r'^\\s*export\\s+default\\b', ln):\n"
            "            has_def = True; continue\n"
            "        md = _EXP_DECL.match(ln)\n"
            "        if md:\n"
            "            named.append(md.group(1)); continue\n"
            "        ml = _EXP_LIST.match(ln)\n"
            "        if ml:\n"
            "            for tok in ml.group(1).split(','):\n"
            "                t = tok.strip().split(' as ')[-1].strip()\n"
            "                if t:\n"
            "                    named.append(t)\n"
            "    return {'imports': imps, 'named_exports': named, 'has_default': has_def}\n"
        ),
        "public_payloads": [
            {"code": "import { x } from 'pkg-a'\nimport './side.js'\nexport const alpha = 1\nexport default function main() {}"},
            {"code": "export { foo, bar as baz }\n"},
        ],
        "private_payloads": [
            {"code": ""},
            {"code": "import def from 'mod'\nexport function run() {}\nexport class Engine {}"},
        ],
        "bridge_spec": None,
    })

    # =========================================================================
    # GO (4 real-OSS libraries)
    # =========================================================================

    # 13. mitchellh/go-wordwrap
    specs.append({
        "slug": "mitchellh/go-wordwrap",
        "pkg_name": "go-wordwrap",
        "domain": "greedy-text-wordwrap",
        "source_language": "go",
        "required_contract_terms": ["WrapString", "limit", "newline", "word", "lines"],
        "behavioral_spec": (
            "Wraps text (`WrapString`) greedily to column `limit` while preserving explicit `newline` breaks.\n"
            "- Never splits a single `word` longer than `limit`; places it on its own line.\n"
            "- Returns `{wrapped: string, lines: int}`."
        ),
        "spec_pseudo": (
            "MODULE: go_wordwrap\n"
            "CONTRACT:\n"
            "- Input: {text: string, limit: int}. Output: {wrapped: string, lines: int}.\n"
            "- Invariant: WrapString wraps each paragraph at limit preserving newline breaks.\n\n"
            "PROCEDURE wrap_para(para, limit):\n"
            "  IF para == '': RETURN ['']\n"
            "  SET out = []; SET cur = ''\n"
            "  FOR each word in split_spaces(para):\n"
            "    IF cur == '': SET cur = word\n"
            "    ELIF length(cur) + 1 + length(word) <= limit: SET cur = cur + ' ' + word\n"
            "    ELSE: APPEND cur to out; SET cur = word\n"
            "  APPEND cur to out; RETURN out\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET all_lines = []\n"
            "  FOR each p in split(payload.text, '\\n'):\n"
            "    EXTEND all_lines with wrap_para(p, payload.limit)\n"
            "  RETURN {wrapped: join(all_lines, '\\n'), lines: length(all_lines)}\n\n"
            "EDGE_CASES:\n"
            "- Word longer than limit stays intact on its own line.\n"
            "- Explicit blank line between paragraphs is preserved.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    lim = int(payload['limit'])\n"
            "    all_l = []\n"
            "    for para in payload['text'].split('\\n'):\n"
            "        words = para.split()\n"
            "        if not words:\n"
            "            all_l.append('')\n"
            "            continue\n"
            "        cur = ''\n"
            "        for w in words:\n"
            "            if not cur:\n"
            "                cur = w\n"
            "            elif len(cur) + 1 + len(w) <= lim:\n"
            "                cur = cur + ' ' + w\n"
            "            else:\n"
            "                all_l.append(cur); cur = w\n"
            "        all_l.append(cur)\n"
            "    return {'wrapped': '\\n'.join(all_l), 'lines': len(all_l)}\n"
        ),
        "public_payloads": [
            {"text": "alpha beta gamma delta", "limit": 10},
            {"text": "hi\n\nsuperlongword ok", "limit": 6},
        ],
        "private_payloads": [
            {"text": "one two three", "limit": 50},
            {"text": "", "limit": 8},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `doc.txt`, run `go_wordwrap` with `limit=10`, write wrapped text to `wrapped.txt`, and return `{lines}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"doc.txt": "alpha beta gamma delta"}},
            "visible_world": {"files": ["doc.txt"]},
            "calls": [
                ("fs.readText", {"path": "doc.txt"}),
                ("fs.writeText", {"path": "wrapped.txt", "content": "alpha beta\ngamma\ndelta"}),
            ],
            "expected_return": {"lines": 3},
        },
    })

    # 14. valyala/bytebufferpool
    specs.append({
        "slug": "valyala/bytebufferpool",
        "pkg_name": "bytebufferpool",
        "domain": "bucketed-buffer-pool",
        "source_language": "go",
        "required_contract_terms": ["bucket", "calibrate", "defaultSize", "maxSize", "discard"],
        "behavioral_spec": (
            "Models `bytebufferpool`'s power-of-two `bucket` size-class tracker and `calibrate` threshold selector.\n"
            "- Assigns each allocation size `n` to bucket index `ceil(log2(max(n, 64)/64))` capped at bucket 19.\n"
            "- `calibrate` sets `defaultSize` to the most-frequent bucket size and `maxSize` to the 95th-percentile\n"
            "  bucket size; allocations exceeding `maxSize` are marked `discard` on return.\n"
            "- Returns `{defaultSize, maxSize, discarded_count}`."
        ),
        "spec_pseudo": (
            "MODULE: bytebufferpool_calibrator\n"
            "CONTRACT:\n"
            "- Input payload: {sizes: list[int], probe_returns: list[int]}.\n"
            "- Output: {defaultSize: int, maxSize: int, discarded_count: int}.\n"
            "- Invariant: calibrate computes bucket histogram from sizes, picks mode defaultSize and p95 maxSize, and counts discard probes.\n\n"
            "PROCEDURE bucket_index(n):\n"
            "  SET idx = 0; SET cap = 64\n"
            "  WHILE cap < n and idx < 19:\n"
            "    SET cap = cap * 2; INCREMENT idx\n"
            "  RETURN idx\n\n"
            "PROCEDURE calibrate(sizes):\n"
            "  IF sizes empty: RETURN {defaultSize: 64, maxSize: 64}\n"
            "  COUNT hits per bucket_index(s) for s in sizes\n"
            "  SET defaultSize = 64 << (bucket with highest count; tie-break smaller index)\n"
            "  SORT buckets ascending by index; FIND smallest index reaching >= 95% of total hits\n"
            "  SET maxSize = 64 << p95_idx\n"
            "  RETURN {defaultSize: defaultSize, maxSize: maxSize}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET cal = calibrate(payload.sizes)\n"
            "  SET discarded = count of x in payload.probe_returns where x > cal.maxSize\n"
            "  RETURN {defaultSize: cal.defaultSize, maxSize: cal.maxSize, discarded_count: discarded}\n\n"
            "EDGE_CASES:\n"
            "- Empty sizes defaults to defaultSize=64 and maxSize=64.\n"
            "- Sizes <= 64 all map to bucket 0 (size 64).\n"
        ),
        "roundtrip_py": (
            "def _bidx(n):\n"
            "    idx, cap = 0, 64\n"
            "    while cap < n and idx < 19:\n"
            "        cap *= 2; idx += 1\n"
            "    return idx\n"
            "def run_case(payload):\n"
            "    sizes = payload['sizes']\n"
            "    if not sizes:\n"
            "        ds, ms = 64, 64\n"
            "    else:\n"
            "        counts = {}\n"
            "        for s in sizes:\n"
            "            bi = _bidx(s)\n"
            "            counts[bi] = counts.get(bi, 0) + 1\n"
            "        best_i = min(counts.keys(), key=lambda i: (-counts[i], i))\n"
            "        ds = 64 << best_i\n"
            "        tot = len(sizes)\n"
            "        acc = 0\n"
            "        p95 = best_i\n"
            "        for i in sorted(counts.keys()):\n"
            "            acc += counts[i]\n"
            "            if acc * 100 >= tot * 95:\n"
            "                p95 = i; break\n"
            "        ms = 64 << p95\n"
            "    disc = sum(1 for x in payload['probe_returns'] if x > ms)\n"
            "    return {'defaultSize': ds, 'maxSize': ms, 'discarded_count': disc}\n"
        ),
        "public_payloads": [
            {"sizes": [50, 60, 100, 120, 125, 110, 500], "probe_returns": [128, 512, 1024]},
            {"sizes": [30, 40, 50], "probe_returns": [64, 65]},
        ],
        "private_payloads": [
            {"sizes": [], "probe_returns": [32, 128]},
            {"sizes": [200, 220, 240, 250], "probe_returns": [256]},
        ],
        "bridge_spec": None,
    })

    # 15. pmezard/go-difflib
    specs.append({
        "slug": "pmezard/go-difflib",
        "pkg_name": "go-difflib",
        "domain": "line-sequence-diff",
        "source_language": "go",
        "required_contract_terms": ["SequenceMatcher", "opcodes", "ratio", "equal", "replace"],
        "behavioral_spec": (
            "Compares two line lists using longest-common-subsequence alignment (`SequenceMatcher`), emitting compact\n"
            "`opcodes` (`equal`, `replace`, `delete`, `insert`) and computing similarity `ratio = 2*matches / (len(a)+len(b))`.\n"
            "- Returns `{opcodes: list[[tag, i1, i2, j1, j2]], ratio: float}` rounded to 4 decimals."
        ),
        "spec_pseudo": (
            "MODULE: go_difflib_matcher\n"
            "CONTRACT:\n"
            "- Input payload: {a: list[string], b: list[string]}.\n"
            "- Output: {opcodes: list[[tag, i1, i2, j1, j2]], ratio: float}.\n"
            "- Invariant: SequenceMatcher produces contiguous opcodes (equal/replace/delete/insert) and exact ratio.\n\n"
            "PROCEDURE compute_lcs_blocks(a, b):\n"
            "  BUILD DP table of longest common subsequence between a and b\n"
            "  RECONSTRUCT matched index pairs (i, j) in ascending order and group contiguous runs into blocks\n"
            "  RETURN list of matching blocks (i, j, size)\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET a = payload.a; SET b = payload.b\n"
            "  SET blocks = compute_lcs_blocks(a, b)\n"
            "  SET opcodes = []; SET i = 0; SET j = 0; SET matches = 0\n"
            "  FOR each (ai, bj, sz) in blocks + [(len(a), len(b), 0)]:\n"
            "    IF i < ai and j < bj: APPEND ['replace', i, ai, j, bj] to opcodes\n"
            "    ELIF i < ai: APPEND ['delete', i, ai, j, bj] to opcodes\n"
            "    ELIF j < bj: APPEND ['insert', i, ai, j, bj] to opcodes\n"
            "    IF sz > 0: APPEND ['equal', ai, ai+sz, bj, bj+sz] to opcodes; SET matches = matches + sz\n"
            "    SET i = ai + sz; SET j = bj + sz\n"
            "  SET denom = length(a) + length(b)\n"
            "  SET ratio = 1.0 IF denom == 0 ELSE round(2.0 * matches / denom, 4)\n"
            "  RETURN {opcodes: opcodes, ratio: ratio}\n\n"
            "EDGE_CASES:\n"
            "- Two empty lists produce opcodes=[] and ratio=1.0.\n"
            "- Identical non-empty lists produce one equal opcode and ratio=1.0.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    a, b = payload['a'], payload['b']\n"
            "    m, n = len(a), len(b)\n"
            "    dp = [[0]*(n+1) for _ in range(m+1)]\n"
            "    for i in range(m-1, -1, -1):\n"
            "        for j in range(n-1, -1, -1):\n"
            "            dp[i][j] = 1 + dp[i+1][j+1] if a[i] == b[j] else max(dp[i+1][j], dp[i][j+1])\n"
            "    pairs = []\n"
            "    i = j = 0\n"
            "    while i < m and j < n:\n"
            "        if a[i] == b[j]:\n"
            "            pairs.append((i, j)); i += 1; j += 1\n"
            "        elif dp[i+1][j] >= dp[i][j+1]:\n"
            "            i += 1\n"
            "        else:\n"
            "            j += 1\n"
            "    blocks = []\n"
            "    for pi, pj in pairs:\n"
            "        if blocks and blocks[-1][0] + blocks[-1][2] == pi and blocks[-1][1] + blocks[-1][2] == pj:\n"
            "            blocks[-1] = (blocks[-1][0], blocks[-1][1], blocks[-1][2] + 1)\n"
            "        else:\n"
            "            blocks.append((pi, pj, 1))\n"
            "    opcodes, ci, cj, matches = [], 0, 0, 0\n"
            "    for ai, bj, sz in blocks + [(m, n, 0)]:\n"
            "        if ci < ai and cj < bj:\n"
            "            opcodes.append(['replace', ci, ai, cj, bj])\n"
            "        elif ci < ai:\n"
            "            opcodes.append(['delete', ci, ai, cj, bj])\n"
            "        elif cj < bj:\n"
            "            opcodes.append(['insert', ci, ai, cj, bj])\n"
            "        if sz > 0:\n"
            "            opcodes.append(['equal', ai, ai+sz, bj, bj+sz]); matches += sz\n"
            "        ci, cj = ai + sz, bj + sz\n"
            "    ratio = 1.0 if (m + n) == 0 else round(2.0 * matches / (m + n), 4)\n"
            "    return {'opcodes': opcodes, 'ratio': ratio}\n"
        ),
        "public_payloads": [
            {"a": ["x", "y", "z"], "b": ["x", "w", "z"]},
            {"a": ["a", "b"], "b": ["a", "b", "c"]},
        ],
        "private_payloads": [
            {"a": [], "b": []},
            {"a": ["p", "q"], "b": ["q"]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `pair.json`, run `go_difflib_matcher`, write the JSON diff result to `diff.json`, and return `{ratio}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"pair.json": '{"a": ["a", "b"], "b": ["a", "c"]}'}},
            "visible_world": {"files": ["pair.json"]},
            "calls": [
                ("fs.readText", {"path": "pair.json"}),
                ("fs.writeText", {"path": "diff.json", "content": '{"opcodes":[["equal",0,1,0,1],["replace",1,2,1,2]],"ratio":0.5}'}),
            ],
            "expected_return": {"ratio": 0.5},
        },
    })

    # 16. hashicorp/go-immutable-radix
    specs.append({
        "slug": "hashicorp/go-immutable-radix",
        "pkg_name": "go-immutable-radix",
        "domain": "immutable-radix-tree",
        "source_language": "go",
        "required_contract_terms": ["Insert", "Delete", "LongestPrefix", "WalkPrefix", "immutable"],
        "behavioral_spec": (
            "Simulates `go-immutable-radix` prefix tree supporting `immutable` snapshots across `Insert`, `Delete`,\n"
            "`LongestPrefix` lookup, and lexicographically ordered `WalkPrefix` scans.\n"
            "- Returns `{longest_prefix: [key, val]|null, walk_keys: list[string], size: int}`."
        ),
        "spec_pseudo": (
            "MODULE: hashicorp_iradix_tree\n"
            "CONTRACT:\n"
            "- Input payload: {ops: list[{op: 'insert'|'delete', key: string, val?: any}], longest_query: string, walk_prefix: string}.\n"
            "- Output: {longest_prefix: [string, any]|null, walk_keys: list[string], size: int}.\n"
            "- Invariant: Insert/Delete produce immutable state; LongestPrefix finds longest key prefix of query; WalkPrefix sorts keys.\n\n"
            "PROCEDURE LongestPrefix(tree, query):\n"
            "  SET best = null\n"
            "  FOR each k in sorted keys of tree:\n"
            "    IF query starts with k:\n"
            "      IF best is null or length(k) > length(best[0]): SET best = [k, tree[k]]\n"
            "  RETURN best\n\n"
            "PROCEDURE WalkPrefix(tree, prefix):\n"
            "  RETURN sorted [k for k in tree if k starts with prefix]\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET tree = {}\n"
            "  FOR each act in payload.ops:\n"
            "    IF act.op == 'insert': SET tree = copy(tree) with tree[act.key] = act.val\n"
            "    ELIF act.op == 'delete': SET tree = copy(tree) without act.key\n"
            "  RETURN {longest_prefix: LongestPrefix(tree, payload.longest_query), walk_keys: WalkPrefix(tree, payload.walk_prefix), size: length(tree)}\n\n"
            "EDGE_CASES:\n"
            "- Deleting a missing key leaves the immutable tree unchanged.\n"
            "- Empty query matches only empty key '' if present, otherwise returns null.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    tree = {}\n"
            "    for act in payload['ops']:\n"
            "        tree = dict(tree)\n"
            "        if act['op'] == 'insert':\n"
            "            tree[act['key']] = act['val']\n"
            "        elif act['op'] == 'delete':\n"
            "            tree.pop(act['key'], None)\n"
            "    q = payload['longest_query']\n"
            "    best = None\n"
            "    for k in sorted(tree.keys()):\n"
            "        if q.startswith(k) and (best is None or len(k) > len(best[0])):\n"
            "            best = [k, tree[k]]\n"
            "    wk = sorted(k for k in tree.keys() if k.startswith(payload['walk_prefix']))\n"
            "    return {'longest_prefix': best, 'walk_keys': wk, 'size': len(tree)}\n"
        ),
        "public_payloads": [
            {"ops": [{"op": "insert", "key": "/api", "val": 1}, {"op": "insert", "key": "/api/v1", "val": 2}, {"op": "insert", "key": "/health", "val": 3}], "longest_query": "/api/v1/users", "walk_prefix": "/api"},
            {"ops": [{"op": "insert", "key": "a", "val": 1}, {"op": "delete", "key": "a"}], "longest_query": "abc", "walk_prefix": ""},
        ],
        "private_payloads": [
            {"ops": [{"op": "insert", "key": "foo", "val": 9}, {"op": "insert", "key": "foobar", "val": 10}, {"op": "delete", "key": "missing"}], "longest_query": "foobaz", "walk_prefix": "foo"},
            {"ops": [], "longest_query": "x", "walk_prefix": ""},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `tree.json`, execute `hashicorp_iradix_tree`, write the JSON lookup summary to `lookup.json`, and return `{size, match_key}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"tree.json": '{"ops": [{"op": "insert", "key": "db/", "val": 1}, {"op": "insert", "key": "db/prod", "val": 2}], "longest_query": "db/prod/1", "walk_prefix": "db/"}'}},
            "visible_world": {"files": ["tree.json"]},
            "calls": [
                ("fs.readText", {"path": "tree.json"}),
                ("fs.writeText", {"path": "lookup.json", "content": '{"longest_prefix":["db/prod",2],"size":2,"walk_keys":["db/","db/prod"]}'})
            ],
            "expected_return": {"size": 2, "match_key": "db/prod"},
        },
    })

    # =========================================================================
    # RUBY (6 real-OSS libraries)
    # =========================================================================

    # 17. ruby/forwardable
    specs.append({
        "slug": "ruby/forwardable",
        "pkg_name": "forwardable",
        "domain": "method-delegation-table",
        "source_language": "ruby",
        "required_contract_terms": ["def_delegator", "def_delegators", "accessor", "alias", "dispatch"],
        "behavioral_spec": (
            "Models Ruby's `Forwardable` method delegation table (`def_delegator` with optional `alias`,\n"
            "`def_delegators` for bulk methods) and resolves `dispatch` calls against target `accessor` slots.\n"
            "- Returns `{results: list[{method, target, resolved_method, ok}]}`."
        ),
        "spec_pseudo": (
            "MODULE: ruby_forwardable_delegation\n"
            "CONTRACT:\n"
            "- Input payload: {delegators: list[{kind: 'single'|'bulk', accessor: string, method?: string, alias?: string, methods?: list[string]}], calls: list[string]}.\n"
            "- Output: {results: list[{method: string, target: string|null, resolved_method: string|null, ok: bool}]}.\n"
            "- Invariant: def_delegator maps alias (or method) to (accessor, method); def_delegators maps each method to itself; dispatch resolves calls.\n\n"
            "PROCEDURE build_table(delegators):\n"
            "  SET table = {}\n"
            "  FOR each d in delegators:\n"
            "    IF d.kind == 'single' (def_delegator):\n"
            "      SET exposed = d.alias or d.method\n"
            "      SET table[exposed] = [d.accessor, d.method]\n"
            "    ELIF d.kind == 'bulk' (def_delegators):\n"
            "      FOR each m in d.methods: SET table[m] = [d.accessor, m]\n"
            "  RETURN table\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET table = build_table(payload.delegators); SET out = []\n"
            "  FOR each cname in payload.calls:\n"
            "    IF cname in table:\n"
            "      APPEND {method: cname, target: table[cname][0], resolved_method: table[cname][1], ok: true} to out\n"
            "    ELSE:\n"
            "      APPEND {method: cname, target: null, resolved_method: null, ok: false} to out\n"
            "  RETURN {results: out}\n\n"
            "EDGE_CASES:\n"
            "- Later def_delegator for the same exposed name overwrites the earlier mapping.\n"
            "- Unknown dispatched method returns ok=false with null target and null resolved_method.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    tbl = {}\n"
            "    for d in payload['delegators']:\n"
            "        if d['kind'] == 'single':\n"
            "            exp = d.get('alias') or d['method']\n"
            "            tbl[exp] = (d['accessor'], d['method'])\n"
            "        elif d['kind'] == 'bulk':\n"
            "            for m in d['methods']:\n"
            "                tbl[m] = (d['accessor'], m)\n"
            "    res = []\n"
            "    for c in payload['calls']:\n"
            "        if c in tbl:\n"
            "            res.append({'method': c, 'target': tbl[c][0], 'resolved_method': tbl[c][1], 'ok': True})\n"
            "        else:\n"
            "            res.append({'method': c, 'target': None, 'resolved_method': None, 'ok': False})\n"
            "    return {'results': res}\n"
        ),
        "public_payloads": [
            {"delegators": [{"kind": "single", "accessor": "@queue", "method": "push", "alias": "enq"}, {"kind": "bulk", "accessor": "@queue", "methods": ["size", "empty?"]}], "calls": ["enq", "size", "missing"]},
            {"delegators": [{"kind": "single", "accessor": "@a", "method": "get"}, {"kind": "single", "accessor": "@b", "method": "fetch", "alias": "get"}], "calls": ["get"]},
        ],
        "private_payloads": [
            {"delegators": [], "calls": ["foo"]},
            {"delegators": [{"kind": "bulk", "accessor": "@buf", "methods": ["read", "write"]}], "calls": ["write", "read"]},
        ],
        "bridge_spec": None,
    })

    # 18. ruby/singleton
    specs.append({
        "slug": "ruby/singleton",
        "pkg_name": "singleton",
        "domain": "lazy-singleton-registry",
        "source_language": "ruby",
        "required_contract_terms": ["instance", "new", "clone", "singleton", "init_count"],
        "behavioral_spec": (
            "Models Ruby's `Singleton` lifecycle: direct `new` and `clone` are rejected (`TypeError`), while\n"
            "`instance` lazily allocates a single `singleton` object per class name (incrementing `init_count` once)\n"
            "and returns the same stable ID on repeated calls.\n"
            "- Returns `{events: list[{op, cls, ok, id_or_error}], init_count: dict[string, int]}`."
        ),
        "spec_pseudo": (
            "MODULE: ruby_singleton_lifecycle\n"
            "CONTRACT:\n"
            "- Input payload: {ops: list[{op: 'instance'|'new'|'clone'|'reset', cls: string}]}.\n"
            "- Output: {events: list[{op: string, cls: string, ok: bool, result: string}], init_count: dict[string, int]}.\n"
            "- Invariant: new and clone fail with TypeError; instance lazily initializes once per class and tracks init_count.\n\n"
            "PROCEDURE handle_op(registry, init_count, next_id, act):\n"
            "  IF act.op == 'new' or act.op == 'clone':\n"
            "    RETURN {ok: false, result: 'TypeError:private_singleton', next_id: next_id}\n"
            "  IF act.op == 'reset':\n"
            "    REMOVE act.cls from registry IF present\n"
            "    RETURN {ok: true, result: 'reset', next_id: next_id}\n"
            "  IF act.cls not in registry:\n"
            "    SET registry[act.cls] = act.cls + '#' + str(next_id)\n"
            "    INCREMENT init_count[act.cls]; INCREMENT next_id\n"
            "  RETURN {ok: true, result: registry[act.cls], next_id: next_id}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET reg = {}; SET init_count = {}; SET events = []; SET nid = 1\n"
            "  FOR each act in payload.ops:\n"
            "    SET r = handle_op(reg, init_count, nid, act); SET nid = r.next_id\n"
            "    APPEND {op: act.op, cls: act.cls, ok: r.ok, result: r.result} to events\n"
            "  RETURN {events: events, init_count: init_count}\n\n"
            "EDGE_CASES:\n"
            "- Calling reset allows the next instance call to allocate a new singleton ID and increment init_count.\n"
            "- Direct new or clone never modifies registry or init_count.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    reg, ic, evs, nid = {}, {}, [], 1\n"
            "    for act in payload['ops']:\n"
            "        op, cls = act['op'], act['cls']\n"
            "        if op in ('new', 'clone'):\n"
            "            evs.append({'op': op, 'cls': cls, 'ok': False, 'result': 'TypeError:private_singleton'})\n"
            "        elif op == 'reset':\n"
            "            reg.pop(cls, None)\n"
            "            evs.append({'op': op, 'cls': cls, 'ok': True, 'result': 'reset'})\n"
            "        elif op == 'instance':\n"
            "            if cls not in reg:\n"
            "                reg[cls] = f'{cls}#{nid}'; nid += 1\n"
            "                ic[cls] = ic.get(cls, 0) + 1\n"
            "            evs.append({'op': op, 'cls': cls, 'ok': True, 'result': reg[cls]})\n"
            "    return {'events': evs, 'init_count': ic}\n"
        ),
        "public_payloads": [
            {"ops": [{"op": "new", "cls": "Cfg"}, {"op": "instance", "cls": "Cfg"}, {"op": "instance", "cls": "Cfg"}, {"op": "clone", "cls": "Cfg"}]},
            {"ops": [{"op": "instance", "cls": "DB"}, {"op": "reset", "cls": "DB"}, {"op": "instance", "cls": "DB"}]},
        ],
        "private_payloads": [
            {"ops": [{"op": "instance", "cls": "A"}, {"op": "instance", "cls": "B"}, {"op": "instance", "cls": "A"}]},
            {"ops": []},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `ops.json`, run `ruby_singleton_lifecycle`, write JSON output to `singleton.json`, and return `{total_inits}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"ops.json": '{"ops": [{"op": "instance", "cls": "App"}, {"op": "instance", "cls": "App"}, {"op": "new", "cls": "App"}]}'}},
            "visible_world": {"files": ["ops.json"]},
            "calls": [
                ("fs.readText", {"path": "ops.json"}),
                ("fs.writeText", {"path": "singleton.json", "content": '{"events":[{"cls":"App","ok":true,"op":"instance","result":"App#1"},{"cls":"App","ok":true,"op":"instance","result":"App#1"},{"cls":"App","ok":false,"op":"new","result":"TypeError:private_singleton"}],"init_count":{"App":1}}'}),
            ],
            "expected_return": {"total_inits": 1},
        },
    })

    # 19. ruby/observer
    specs.append({
        "slug": "ruby/observer",
        "pkg_name": "observer",
        "domain": "observable-notify-hub",
        "source_language": "ruby",
        "required_contract_terms": ["add_observer", "delete_observer", "changed", "notify_observers", "state"],
        "behavioral_spec": (
            "Models Ruby's `Observable` protocol (`add_observer`, `delete_observer`, `changed`, `notify_observers`).\n"
            "- `notify_observers(val)` delivers updates to all registered observers ONLY when `changed` state is true,\n"
            "  and resets `changed` state back to false afterward.\n"
            "- Returns `{deliveries: list[{observer, func, arg}], changed: bool, observer_count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: ruby_observable_hub\n"
            "CONTRACT:\n"
            "- Input payload: {ops: list[{op: 'add_observer'|'delete_observer'|'changed'|'notify_observers', observer?: string, func?: string, flag?: bool, arg?: any}]}.\n"
            "- Output: {deliveries: list[{observer: string, func: string, arg: any}], changed: bool, observer_count: int}.\n"
            "- Invariant: notify_observers only dispatches when changed state is true, then clears changed to false.\n\n"
            "PROCEDURE dispatch_notify(observers, changed_flag, arg, deliveries):\n"
            "  IF not changed_flag: RETURN false\n"
            "  FOR each [obs, func] in observers:\n"
            "    APPEND {observer: obs, func: func, arg: arg} to deliveries\n"
            "  RETURN false\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET observers = ordered_dict(); SET changed = false; SET deliveries = []\n"
            "  FOR each act in payload.ops:\n"
            "    IF act.op == 'add_observer': SET observers[act.observer] = act.func or 'update'\n"
            "    ELIF act.op == 'delete_observer': REMOVE act.observer from observers if present\n"
            "    ELIF act.op == 'changed': SET changed = true IF act.flag is null ELSE bool(act.flag)\n"
            "    ELIF act.op == 'notify_observers': SET changed = dispatch_notify(observers, changed, act.arg, deliveries)\n"
            "  RETURN {deliveries: deliveries, changed: changed, observer_count: length(observers)}\n\n"
            "EDGE_CASES:\n"
            "- Two consecutive notify_observers without calling changed again skips the second notification.\n"
            "- Default observer callback func is 'update'.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    obs, chg, deliv = {}, False, []\n"
            "    for act in payload['ops']:\n"
            "        op = act['op']\n"
            "        if op == 'add_observer':\n"
            "            obs[act['observer']] = act.get('func') or 'update'\n"
            "        elif op == 'delete_observer':\n"
            "            obs.pop(act['observer'], None)\n"
            "        elif op == 'changed':\n"
            "            chg = True if act.get('flag') is None else bool(act['flag'])\n"
            "        elif op == 'notify_observers':\n"
            "            if chg:\n"
            "                for k, fn in obs.items():\n"
            "                    deliv.append({'observer': k, 'func': fn, 'arg': act.get('arg')})\n"
            "                chg = False\n"
            "    return {'deliveries': deliv, 'changed': chg, 'observer_count': len(obs)}\n"
        ),
        "public_payloads": [
            {"ops": [{"op": "add_observer", "observer": "o1"}, {"op": "add_observer", "observer": "o2", "func": "on_tick"}, {"op": "notify_observers", "arg": 1}, {"op": "changed"}, {"op": "notify_observers", "arg": 2}]},
            {"ops": [{"op": "add_observer", "observer": "a"}, {"op": "delete_observer", "observer": "a"}, {"op": "changed"}, {"op": "notify_observers", "arg": 9}]},
        ],
        "private_payloads": [
            {"ops": [{"op": "add_observer", "observer": "x"}, {"op": "changed", "flag": True}, {"op": "changed", "flag": False}, {"op": "notify_observers", "arg": 0}]},
            {"ops": []},
        ],
        "bridge_spec": None,
    })

    # 20. dry-rb/dry-equalizer
    specs.append({
        "slug": "dry-rb/dry-equalizer",
        "pkg_name": "dry-equalizer",
        "domain": "value-object-equalizer",
        "source_language": "ruby",
        "required_contract_terms": ["keys", "eql", "hash", "inspect", "equal"],
        "behavioral_spec": (
            "Generates deterministic value-object equality (`equal` / `eql`), structural `hash` signature, and\n"
            "`inspect` formatting for two objects based strictly on the declared equalizer `keys`.\n"
            "- `equal` compares only declared `keys` ignoring extra fields; `eql` also requires matching class names.\n"
            "- Returns `{equal: bool, eql: bool, inspect_a: string, same_hash: bool}`."
        ),
        "spec_pseudo": (
            "MODULE: dry_equalizer_value_obj\n"
            "CONTRACT:\n"
            "- Input payload: {keys: list[string], a: {cls: string, attrs: dict}, b: {cls: string, attrs: dict}}.\n"
            "- Output: {equal: bool, eql: bool, inspect_a: string, same_hash: bool}.\n"
            "- Invariant: equal compares declared keys; eql checks class plus keys; hash combines class and key values; inspect formats '#<Cls k=v ...>'.\n\n"
            "PROCEDURE extract_tuple(obj, keys):\n"
            "  RETURN [obj.attrs.get(k, null) for k in keys]\n\n"
            "PROCEDURE format_inspect(obj, keys):\n"
            "  SET parts = [k + '=' + json_repr(obj.attrs.get(k, null)) for k in keys]\n"
            "  RETURN '#<' + obj.cls + (' ' + join(parts, ' ') IF parts non-empty ELSE '') + '>'\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET ta = extract_tuple(payload.a, payload.keys)\n"
            "  SET tb = extract_tuple(payload.b, payload.keys)\n"
            "  SET is_equal = (ta == tb)\n"
            "  SET is_eql = is_equal and (payload.a.cls == payload.b.cls)\n"
            "  RETURN {equal: is_equal, eql: is_eql, inspect_a: format_inspect(payload.a, payload.keys), same_hash: is_eql}\n\n"
            "EDGE_CASES:\n"
            "- Extra undeclared attributes do not affect equal, eql, or same_hash.\n"
            "- Empty keys list renders inspect_a as '#<Cls>'.\n"
        ),
        "roundtrip_py": (
            "import json\n"
            "def run_case(payload):\n"
            "    keys = payload['keys']\n"
            "    a, b = payload['a'], payload['b']\n"
            "    ta = [a['attrs'].get(k) for k in keys]\n"
            "    tb = [b['attrs'].get(k) for k in keys]\n"
            "    eq = (ta == tb)\n"
            "    eql = eq and (a['cls'] == b['cls'])\n"
            "    parts = [f'{k}={json.dumps(a[\"attrs\"].get(k))}' for k in keys]\n"
            "    insp = f'#<{a[\"cls\"]}' + ((' ' + ' '.join(parts)) if parts else '') + '>'\n"
            "    return {'equal': eq, 'eql': eql, 'inspect_a': insp, 'same_hash': eql}\n"
        ),
        "public_payloads": [
            {"keys": ["x", "y"], "a": {"cls": "Point", "attrs": {"x": 1, "y": 2, "tag": "a"}}, "b": {"cls": "Point", "attrs": {"x": 1, "y": 2, "tag": "b"}}},
            {"keys": ["x"], "a": {"cls": "A", "attrs": {"x": 5}}, "b": {"cls": "B", "attrs": {"x": 5}}},
        ],
        "private_payloads": [
            {"keys": [], "a": {"cls": "Unit", "attrs": {}}, "b": {"cls": "Unit", "attrs": {"extra": 1}}},
            {"keys": ["id"], "a": {"cls": "User", "attrs": {"id": 1}}, "b": {"cls": "User", "attrs": {"id": 2}}},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `objs.json`, evaluate `dry_equalizer_value_obj`, write `inspect_a` to `inspect.txt`, and return `{equal, eql}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"objs.json": '{"keys": ["id"], "a": {"cls": "Item", "attrs": {"id": 7}}, "b": {"cls": "Item", "attrs": {"id": 7}}}'}},
            "visible_world": {"files": ["objs.json"]},
            "calls": [
                ("fs.readText", {"path": "objs.json"}),
                ("fs.writeText", {"path": "inspect.txt", "content": "#<Item id=7>"}),
            ],
            "expected_return": {"equal": True, "eql": True},
        },
    })

    # 21. dry-rb/dry-container
    specs.append({
        "slug": "dry-rb/dry-container",
        "pkg_name": "dry-container",
        "domain": "di-namespace-container",
        "source_language": "ruby",
        "required_contract_terms": ["register", "resolve", "namespace", "key", "missing"],
        "behavioral_spec": (
            "Models `dry-container` dependency injection registry supporting `register` inside a dot-separated\n"
            "`namespace`, `resolve` by full `key`, and explicit `missing` key reporting.\n"
            "- Returns `{resolved: list[{key, found, value}], keys: list[string]}`."
        ),
        "spec_pseudo": (
            "MODULE: dry_container_registry\n"
            "CONTRACT:\n"
            "- Input payload: {registrations: list[{namespace?: string, key: string, value: any}], queries: list[string]}.\n"
            "- Output: {resolved: list[{key: string, found: bool, value: any}], keys: list[string]}.\n"
            "- Invariant: register prefixes key with namespace using '.'; resolve returns value or missing flag.\n\n"
            "PROCEDURE register(store, ns, key, value):\n"
            "  SET full_key = (ns + '.' + key) IF ns non-empty ELSE key\n"
            "  SET store[full_key] = value\n\n"
            "PROCEDURE resolve(store, key):\n"
            "  IF key in store: RETURN {key: key, found: true, value: store[key]}\n"
            "  RETURN {key: key, found: false, value: 'missing'}\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET store = {}\n"
            "  FOR each r in payload.registrations:\n"
            "    CALL register(store, r.namespace or '', r.key, r.value)\n"
            "  SET res = [resolve(store, q) for q in payload.queries]\n"
            "  RETURN {resolved: res, keys: sorted(store.keys())}\n\n"
            "EDGE_CASES:\n"
            "- Re-registering the same namespaced key overwrites the stored value.\n"
            "- Empty namespace stores key directly at top level without a leading dot.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    store = {}\n"
            "    for r in payload['registrations']:\n"
            "        ns = (r.get('namespace') or '').strip('.')\n"
            "        fk = f'{ns}.{r[\"key\"]}' if ns else r['key']\n"
            "        store[fk] = r['value']\n"
            "    res = [\n"
            "        {'key': q, 'found': True, 'value': store[q]} if q in store else {'key': q, 'found': False, 'value': 'missing'}\n"
            "        for q in payload['queries']\n"
            "    ]\n"
            "    return {'resolved': res, 'keys': sorted(store.keys())}\n"
        ),
        "public_payloads": [
            {"registrations": [{"namespace": "db", "key": "pool", "value": 8}, {"key": "env", "value": "prod"}], "queries": ["db.pool", "env", "db.none"]},
            {"registrations": [{"namespace": "a.b", "key": "c", "value": 1}, {"namespace": "a.b", "key": "c", "value": 2}], "queries": ["a.b.c"]},
        ],
        "private_payloads": [
            {"registrations": [], "queries": ["x"]},
            {"registrations": [{"key": "k", "value": True}], "queries": ["k"]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `di.json`, run `dry_container_registry`, write sorted registered keys (one per line) to `keys.txt`, and return `{found_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"di.json": '{"registrations": [{"namespace": "net", "key": "http", "value": 80}, {"key": "log", "value": "info"}], "queries": ["net.http", "missing"]}'}},
            "visible_world": {"files": ["di.json"]},
            "calls": [
                ("fs.readText", {"path": "di.json"}),
                ("fs.writeText", {"path": "keys.txt", "content": "log\nnet.http"}),
            ],
            "expected_return": {"found_count": 1},
        },
    })

    # 22. dry-rb/dry-monads
    specs.append({
        "slug": "dry-rb/dry-monads",
        "pkg_name": "dry-monads",
        "domain": "result-bind-pipeline",
        "source_language": "ruby",
        "required_contract_terms": ["Success", "Failure", "bind", "fmap", "value_or"],
        "behavioral_spec": (
            "Executes a `dry-monads` Result pipeline starting from `Success(init)` or `Failure(err)` through\n"
            "sequential `bind` and `fmap` stages, short-circuiting immediately on `Failure`, and extracts a\n"
            "final value via `value_or(default)`.\n"
            "- Returns `{tag: 'Success'|'Failure', inner: any, final_value: any}`."
        ),
        "spec_pseudo": (
            "MODULE: dry_monads_result_pipeline\n"
            "CONTRACT:\n"
            "- Input payload: {start: {tag: 'Success'|'Failure', val: any}, steps: list[{op: 'fmap_add'|'fmap_mul'|'bind_pos'|'bind_div', arg?: int}], fallback: any}.\n"
            "- Output: {tag: 'Success'|'Failure', inner: any, final_value: any}.\n"
            "- Invariant: bind and fmap short-circuit on Failure; value_or returns inner on Success else fallback.\n\n"
            "PROCEDURE apply_step(state, step):\n"
            "  IF state.tag == 'Failure': RETURN state\n"
            "  IF step.op == 'fmap_add': RETURN {tag: 'Success', val: state.val + step.arg}\n"
            "  IF step.op == 'fmap_mul': RETURN {tag: 'Success', val: state.val * step.arg}\n"
            "  IF step.op == 'bind_pos':\n"
            "    IF state.val > 0: RETURN state ELSE RETURN {tag: 'Failure', val: 'non_positive'}\n"
            "  IF step.op == 'bind_div':\n"
            "    IF step.arg == 0: RETURN {tag: 'Failure', val: 'div_zero'}\n"
            "    RETURN {tag: 'Success', val: state.val // step.arg}\n\n"
            "PROCEDURE value_or(state, fallback):\n"
            "  RETURN state.val IF state.tag == 'Success' ELSE fallback\n\n"
            "PROCEDURE run_case(payload):\n"
            "  SET cur = payload.start\n"
            "  FOR each st in payload.steps:\n"
            "    SET cur = apply_step(cur, st)\n"
            "  RETURN {tag: cur.tag, inner: cur.val, final_value: value_or(cur, payload.fallback)}\n\n"
            "EDGE_CASES:\n"
            "- Starting with Failure ignores all steps and returns fallback via value_or.\n"
            "- Empty steps list returns the initial state directly.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    cur = dict(payload['start'])\n"
            "    for st in payload['steps']:\n"
            "        if cur['tag'] == 'Failure':\n"
            "            break\n"
            "        op = st['op']\n"
            "        if op == 'fmap_add': cur = {'tag': 'Success', 'val': cur['val'] + st['arg']}\n"
            "        elif op == 'fmap_mul': cur = {'tag': 'Success', 'val': cur['val'] * st['arg']}\n"
            "        elif op == 'bind_pos':\n"
            "            if cur['val'] <= 0: cur = {'tag': 'Failure', 'val': 'non_positive'}\n"
            "        elif op == 'bind_div':\n"
            "            if st['arg'] == 0: cur = {'tag': 'Failure', 'val': 'div_zero'}\n"
            "            else: cur = {'tag': 'Success', 'val': cur['val'] // st['arg']}\n"
            "    fv = cur['val'] if cur['tag'] == 'Success' else payload['fallback']\n"
            "    return {'tag': cur['tag'], 'inner': cur['val'], 'final_value': fv}\n"
        ),
        "public_payloads": [
            {"start": {"tag": "Success", "val": 5}, "steps": [{"op": "fmap_add", "arg": 3}, {"op": "bind_pos"}, {"op": "fmap_mul", "arg": 2}], "fallback": -1},
            {"start": {"tag": "Success", "val": -2}, "steps": [{"op": "bind_pos"}, {"op": "fmap_add", "arg": 100}], "fallback": 0},
        ],
        "private_payloads": [
            {"start": {"tag": "Failure", "val": "bad"}, "steps": [{"op": "fmap_add", "arg": 1}], "fallback": 99},
            {"start": {"tag": "Success", "val": 10}, "steps": [{"op": "bind_div", "arg": 0}], "fallback": -9},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `pipe.json`, run `dry_monads_result_pipeline`, write JSON result to `res.json`, and return `{tag, final_value}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"pipe.json": '{"start": {"tag": "Success", "val": 4}, "steps": [{"op": "fmap_mul", "arg": 3}, {"op": "bind_div", "arg": 2}], "fallback": -1}'}},
            "visible_world": {"files": ["pipe.json"]},
            "calls": [
                ("fs.readText", {"path": "pipe.json"}),
                ("fs.writeText", {"path": "res.json", "content": '{"final_value":6,"inner":6,"tag":"Success"}'}),
            ],
            "expected_return": {"tag": "Success", "final_value": 6},
        },
    })

    # Add 2 more bridge specs so we have exactly 12 17C_bridge tasks across Py(3)/JS(3)/Go(3)/Rb(3)!
    # Attach bridge_spec to #3 (rfc3986), #9 (domhandler), #14 (bytebufferpool)
    specs[2]["bridge_spec"] = {
        "prompt": "Load `src://spec.pseudo`, read `uri.txt`, normalize the URI via `rfc3986_uri_normalizer`, write the normalized URI to `norm.txt`, and return `{scheme, path}`.",
        "declared_tools": ["fs.readText", "fs.writeText"],
        "initial_world": {"fs": {"uri.txt": "HTTPS://Api.Test:443/v1/../v2/items"}},
        "visible_world": {"files": ["uri.txt"]},
        "calls": [
            ("fs.readText", {"path": "uri.txt"}),
            ("fs.writeText", {"path": "norm.txt", "content": "https://api.test/v2/items"}),
        ],
        "expected_return": {"scheme": "https", "path": "/v2/items"},
    }
    specs[8]["bridge_spec"] = {
        "prompt": "Load `src://spec.pseudo`, read `sax.json`, build DOM via `fb55_domhandler_builder`, write JSON output to `dom.json`, and return `{node_count}`.",
        "declared_tools": ["fs.readText", "fs.writeText"],
        "initial_world": {"fs": {"sax.json": '{"events": [{"type": "open", "name": "p"}, {"type": "text", "data": "ok"}, {"type": "close"}]}'}},
        "visible_world": {"files": ["sax.json"]},
        "calls": [
            ("fs.readText", {"path": "sax.json"}),
            ("fs.writeText", {"path": "dom.json", "content": '{"dom":[{"attribs":{},"children":[{"data":"ok","type":"text"}],"name":"p","type":"tag"}],"node_count":2}'}),
        ],
        "expected_return": {"node_count": 2},
    }
    specs[13]["bridge_spec"] = {
        "prompt": "Load `src://spec.pseudo`, read `allocs.json`, calibrate via `bytebufferpool_calibrator`, write JSON output to `cal.json`, and return `{defaultSize, discarded_count}`.",
        "declared_tools": ["fs.readText", "fs.writeText"],
        "initial_world": {"fs": {"allocs.json": '{"sizes": [40, 50, 60], "probe_returns": [64, 256]}'}},
        "visible_world": {"files": ["allocs.json"]},
        "calls": [
            ("fs.readText", {"path": "allocs.json"}),
            ("fs.writeText", {"path": "cal.json", "content": '{"defaultSize":64,"discarded_count":1,"maxSize":64}'}),
        ],
        "expected_return": {"defaultSize": 64, "discarded_count": 1},
    }

    return specs


def build_wave22a() -> dict[str, Any]:
    specs = _build_pkg_specs()
    assert len(specs) == 22, f"Expected 22 specs, got {len(specs)}"

    heldout = union_ledger(load_wave22_heldout_ledger())["repos"]
    prior = load_all_prior_waves_ledger()["repos"]
    seen: set[str] = set()
    for s in specs:
        nr = norm_repo(s["slug"])
        assert nr not in seen, f"Duplicate Wave 22A repo: {s['slug']}"
        assert nr not in heldout, f"Held-out repo overlap: {s['slug']}"
        assert nr not in prior, f"Prior wave repo overlap: {s['slug']}"
        seen.add(nr)
        # Ensure 100% of required_contract_terms appear in behavioral_spec (for 17D SPEC.md)
        low_spec = s["behavioral_spec"].lower()
        missing_in_desc = [t for t in s["required_contract_terms"] if t.lower() not in low_spec]
        assert not missing_in_desc, f"{s['slug']}: required terms missing from behavioral_spec: {missing_in_desc}"
        assert "PROCEDURE run_case(" in s["spec_pseudo"], f"{s['slug']}: spec_pseudo must define PROCEDURE run_case(...)"

    vloop_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    comp_ratios: list[float] = []
    proc_counts: list[int] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        lang = sp["source_language"]
        print(f"[Wave22A {idx:02d}/22] Cloning & verifying {slug} ({lang})...", flush=True)
        with sparse_clone_repo(slug, timeout_s=45) as (repo_dir, sha, lic):
            src_files = select_core_source_files(repo_dir, lang, max_files=4, max_total_bytes=32000)
            lic_text = read_license_text(repo_dir, lic)
            readme_raw = ""
            for rname in ("README.md", "README.rst", "README.txt", "README"):
                rp = repo_dir / rname
                if rp.is_file():
                    readme_raw = rp.read_text(encoding="utf-8", errors="ignore")
                    break
            readme_overview = sanitize_readme_overview(readme_raw)

        # Verify source_entry is a REAL code file (never LICENSE/dotfile)
        primary_entry = next(iter(src_files.keys()))
        assert not any(
            bad in primary_entry.lower()
            for bad in ("license", "copying", ".github", ".editorconfig", ".travis", "readme")
        ), f"{slug}: invalid source_entry={primary_entry}"

        prov = {
            "repo": f"https://github.com/{slug}",
            "repo_url": f"https://github.com/{slug}",
            "revision": sha,
            "commit_sha": sha,
            "license": lic,
            "packed_files": list(src_files.keys()),
            "upstream_source_files": list(src_files.keys()),
            "temp_clone_mib": 1.0,
        }

        fp_info = compute_source_fingerprints(src_files)
        strict_audit = audit_free_pseudo_artifact(
            sp["spec_pseudo"],
            fp_info,
            max_compression_ratio=MAX_COMPRESSION,
            max_line_copy_ratio=0.25,
            max_shingle_copy_ratio=0.30,
            min_bytes=180,
            min_procedures=MIN_PROCEDURES,
            min_behavior_clauses=6,
            require_edge_cases=True,
            required_contract_terms=sp["required_contract_terms"],
            min_contract_term_coverage=1.0,
        )
        if not strict_audit["passed"]:
            raise RuntimeError(f"{slug}: failed strict free_pseudo audit (src_bytes={fp_info['source_bytes']}): {strict_audit}")
        comp_ratios.append(float(strict_audit["compression_ratio"]))
        proc_counts.append(int(strict_audit["procedures_found"]))

        pub_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["public_payloads"])
        priv_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["private_payloads"])

        has_bridge = sp.get("bridge_spec") is not None
        views = build_and_verify_all_four_views(
            pkg_idx=idx,
            split="train",
            slug=slug,
            pkg_name=sp["pkg_name"],
            domain=sp["domain"],
            source_language=lang,
            exec_mode="bridge" if has_bridge else "single",
            src_files=src_files,
            lic_text=lic_text,
            readme_overview=readme_overview,
            prov=prov,
            behavioral_spec=sp["behavioral_spec"],
            spec_pseudo=sp["spec_pseudo"],
            roundtrip_py=sp["roundtrip_py"],
            required_contract_terms=sp["required_contract_terms"],
            public_payloads=sp["public_payloads"],
            private_payloads=sp["private_payloads"],
            public_outputs=pub_out,
            private_outputs=priv_out,
            bridge_spec=sp.get("bridge_spec"),
            max_compression_ratio=MAX_COMPRESSION,
        )

        # ---- 1. View 17A (codebase_to_free_pseudo) RL row + fast 3-turn teacher trajectory ----
        r17a = views["row_17a"]
        r17a["id"] = r17a["id"].replace("s17-w17a-", "w22a-17a-")
        r17a["task_id"] = r17a["id"]
        r17a["track"] = "wave22a_psb_17a_vloop"
        r17a["lineage"] = LINEAGE
        r17a["source_entry"] = primary_entry
        r17a["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
        r17a["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
        r17a["verifier"]["free_pseudo_contract"]["min_behavior_clauses"] = 6
        r17a["prompt"] = (
            r17a["prompt"].replace("<= 75%", "<= 75% and >= 2 PROCEDURE blocks (including PROCEDURE run_case)")
            + f"\n4. Batch-read the core source files via `repo.read`, preserve all key contract terms "
            f"({', '.join(sp['required_contract_terms'])}), include explicit control-flow clauses (IF/FOR/SET/RETURN), "
            "write `dst://spec.pseudo`, `dst://roundtrip.py`, and `dst://LICENSE`, and finish with a plain final "
            "response (never end on a tool call)."
        )
        assert classify_interactive_env(r17a) == "large_repo_loop"
        verify_17a_row(r17a, sp["spec_pseudo"], sp["roundtrip_py"], src_files)
        vloop_rows.append(r17a)

        with tempfile.TemporaryDirectory(prefix="w22a_tr17a_") as td:
            with FreePseudoSpecEnv(dict(r17a), repo_store=Path(td) / "store", max_turns=8) as env:
                env.reset()
                init_msgs = list(env.messages)
                read_targets = [f"src://{k}" for k in list(src_files.keys())[:3]]

                t1_think = (
                    f"Batch-read the core implementation modules ({', '.join(read_targets)}) to extract "
                    f"behavioral invariants and contract terms ({', '.join(sp['required_contract_terms'])})."
                )
                t1_call = format_tool_call(
                    "repo.read",
                    {"requests": [{"path": p, "start_line": 1, "end_line": 140} for p in read_targets]},
                )
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok"), f"{slug}: 17A repo.read failed: {s1.tool_result}"

                t2_think = (
                    f"Write compact `dst://spec.pseudo` (compression={strict_audit['compression_ratio']:.2f}<=0.75, "
                    f"{strict_audit['procedures_found']} PROCEDURE blocks including `run_case`, "
                    f"{strict_audit['behavior_clauses']} behavioral clauses, 100% contract terms), "
                    "`dst://roundtrip.py`, and `dst://LICENSE` in one atomic `repo.edit`."
                )
                t2_call = format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"},
                            {"file": "dst://roundtrip.py", "content": sp["roundtrip_py"]},
                            {"file": "dst://LICENSE", "content": lic_text},
                        ]
                    },
                )
                s2 = env.step(t2_call, thinking=t2_think)
                assert not s2.done and (s2.tool_result or {}).get("ok"), f"{slug}: 17A repo.edit failed: {s2.tool_result}"

                t3_think = "All required artifacts (`dst://spec.pseudo`, `dst://roundtrip.py`, `dst://LICENSE`) are written and verified cleanly. Submit plain final response now."
                t3_vis = (
                    f"Distilled `{sp['pkg_name']}` into compact `dst://spec.pseudo` "
                    f"(compression={strict_audit['compression_ratio']:.2f}, procedures={strict_audit['procedures_found']}, "
                    f"clauses={strict_audit['behavior_clauses']}) with verified `dst://roundtrip.py` and `dst://LICENSE`."
                )
                s3 = env.step(t3_vis, thinking=t3_think)
                assert s3.done and s3.passed, f"{slug}: 17A 3-turn teacher failed: {s3.metrics}"

                ll_rows.append({
                    "id": f"w22a_ll_17a_{idx:02d}_{r17a['package_id']}",
                    "task_id": r17a["id"],
                    "split": "train",
                    "track": "wave22a_psb_teacher_ll",
                    "subtrack": "psb_17a_3turn_distill",
                    "operator": "free_pseudo_distill",
                    "lineage": LINEAGE,
                    "language": "lm.pseudo/free",
                    "package_id": r17a["package_id"],
                    "oss_repo": prov["repo"],
                    "repo_url": prov["repo_url"],
                    "oss_commit": sha,
                    "commit_sha": sha,
                    "oss_license": lic,
                    "turns": 3,
                    "passed": True,
                    "score": 1.0,
                    "messages": [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        s1.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                        s2.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_vis}]},
                    ],
                })

        # ---- 2. View 17D (description_to_pseudo_to_exec) RL row + fast 3-turn teacher trajectory ----
        r17d = views["row_17d"]
        r17d["id"] = r17d["id"].replace("s17-w17d-", "w22a-17d-")
        r17d["task_id"] = r17d["id"]
        r17d["track"] = "wave22a_psb_17d_vloop"
        r17d["lineage"] = LINEAGE
        r17d["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
        r17d["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
        r17d["verifier"]["free_pseudo_contract"]["min_behavior_clauses"] = 6
        r17d["prompt"] = (
            r17d["prompt"]
            + f"\nEnsure `dst://spec.pseudo` is <= 75% of source bytes, contains >= 2 PROCEDURE blocks "
            f"(including `PROCEDURE run_case(payload)`), >= 6 behavioral control-flow clauses, preserves all key "
            f"contract terms ({', '.join(sp['required_contract_terms'])}), copies `src://LICENSE` to `dst://LICENSE`, "
            "and finishes with a plain final response (never end on a tool call)."
        )
        assert classify_interactive_env(r17d) == "large_repo_loop"
        leak = audit_description_to_pseudo_row(r17d)
        assert leak["passed"], f"{slug}: 17D source leak: {leak}"
        verify_17d_row(r17d, sp["spec_pseudo"], src_files)
        vloop_rows.append(r17d)

        with tempfile.TemporaryDirectory(prefix="w22a_tr17d_") as td:
            with FreePseudoSpecEnv(dict(r17d), repo_store=Path(td) / "store", max_turns=8) as env:
                env.reset()
                init_msgs = list(env.messages)
                t1_think = "Read `src://SPEC.md` completely in one call to capture all behavioral rules, edge cases, and contract terms."
                t1_call = format_tool_call("repo.read", {"path": "src://SPEC.md", "start_line": 1, "end_line": 180})
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok")

                t2_think = (
                    f"Compile `src://SPEC.md` into concise `dst://spec.pseudo` preserving every contract term "
                    f"({', '.join(sp['required_contract_terms'])}) across {strict_audit['procedures_found']} PROCEDURE "
                    f"blocks (including `run_case`) with {strict_audit['behavior_clauses']} behavioral clauses, and copy `dst://LICENSE`."
                )
                t2_call = format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"},
                            {"file": "dst://LICENSE", "content": lic_text},
                        ]
                    },
                )
                s2 = env.step(t2_call, thinking=t2_think)
                assert not s2.done and (s2.tool_result or {}).get("ok")

                t3_think = "Written `dst://spec.pseudo` with full contract coverage and behavioral density plus `dst://LICENSE`. Submit plain final response."
                t3_vis = f"Compiled `src://SPEC.md` into verified `dst://spec.pseudo` and `dst://LICENSE` for `{sp['pkg_name']}`."
                s3 = env.step(t3_vis, thinking=t3_think)
                assert s3.done and s3.passed, f"{slug}: 17D 3-turn teacher failed: {s3.metrics}"

                ll_rows.append({
                    "id": f"w22a_ll_17d_{idx:02d}_{r17d['package_id']}",
                    "task_id": r17d["id"],
                    "split": "train",
                    "track": "wave22a_psb_teacher_ll",
                    "subtrack": "psb_17d_3turn_desc",
                    "operator": "description_to_pseudo_to_exec",
                    "lineage": LINEAGE,
                    "language": "lm.pseudo/free",
                    "package_id": r17d["package_id"],
                    "oss_repo": prov["repo"],
                    "repo_url": prov["repo_url"],
                    "oss_commit": sha,
                    "commit_sha": sha,
                    "oss_license": lic,
                    "turns": 3,
                    "passed": True,
                    "score": 1.0,
                    "messages": [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        s1.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                        s2.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_vis}]},
                    ],
                })

        # ---- 3. View 17C_bridge (12 packages) + View 17C_single (all 22 packages) ----
        if has_bridge:
            r17c_b = views["row_17c"]
            assert r17c_b is not None and r17c_b.get("view") == "17C_bridge"
            r17c_b["id"] = r17c_b["id"].replace("s17-w17c-bridge-", "w22a-17c-bridge-")
            r17c_b["task_id"] = r17c_b["id"]
            r17c_b["task"]["id"] = r17c_b["id"]
            r17c_b["track"] = "wave22a_psb_17c_bridge"
            r17c_b["lineage"] = LINEAGE
            sess = ReactiveSession(r17c_b["task"])
            try:
                assert sess.messages
            finally:
                sess.close()
            bridge_rows.append(r17c_b)

            asst_turns = sum(1 for m in r17c_b["messages"] if m.get("role") == "assistant")
            ll_rows.append({
                "id": f"w22a_ll_17c_bridge_{idx:02d}_{r17c_b['package_id']}",
                "task_id": r17c_b["id"],
                "split": "train",
                "track": "wave22a_psb_teacher_ll",
                "subtrack": f"psb_17c_bridge_{asst_turns}turn",
                "operator": "pseudo_codebase_exec_bridge",
                "lineage": LINEAGE,
                "language": "lm.pseudo/free",
                "package_id": r17c_b["package_id"],
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": sha,
                "commit_sha": sha,
                "oss_license": lic,
                "turns": asst_turns,
                "passed": True,
                "score": 1.0,
                "messages": r17c_b["messages"],
            })

            # Also build single-turn Apply view for this package
            v_single = build_and_verify_all_four_views(
                pkg_idx=idx,
                split="train",
                slug=slug,
                pkg_name=sp["pkg_name"],
                domain=sp["domain"],
                source_language=lang,
                exec_mode="single",
                src_files=src_files,
                lic_text=lic_text,
                readme_overview=readme_overview,
                prov=prov,
                behavioral_spec=sp["behavioral_spec"],
                spec_pseudo=sp["spec_pseudo"],
                roundtrip_py=sp["roundtrip_py"],
                required_contract_terms=sp["required_contract_terms"],
                public_payloads=sp["public_payloads"],
                private_payloads=sp["private_payloads"],
                public_outputs=pub_out,
                private_outputs=priv_out,
                bridge_spec=None,
                max_compression_ratio=MAX_COMPRESSION,
            )
            r17c_s = v_single["row_17c"]
        else:
            r17c_s = views["row_17c"]

        assert r17c_s is not None and r17c_s.get("view") == "17C_single"
        r17c_s["id"] = r17c_s["id"].replace("s17-w17c-single-", "w22a-17c-single-")
        r17c_s["task_id"] = r17c_s["id"]
        r17c_s["track"] = "wave22a_psb_17c_single"
        r17c_s["lineage"] = LINEAGE
        verify_17c_single_row(r17c_s, {"results": [{"__corrupt__": True}]})
        single_rows.append(r17c_s)

    # Verify zero line repetition across all Wave 22A teacher LL rows
    for r in ll_rows:
        for m in r["messages"]:
            if m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        txt = part.get("thinking") or part.get("text") or ""
                        assert check_text_max_repeated_line(txt) <= 1, f"{r['id']}: repeated line"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave22a_psb_pseudo_rl.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave22a_psb_single_rl.jsonl", single_rows)
    write_jsonl(OUT_DIR / "wave22a_psb_bridge_rl.jsonl", bridge_rows)
    write_jsonl(OUT_DIR / "wave22a_psb_teacher_ll.jsonl", ll_rows)

    summary = {
        "pillar": "wave22a_psb_pseudo",
        "unique_oss_packages": len(specs),
        "wave22a_psb_pseudo_rl_rows": len(vloop_rows),
        "wave22a_17a_rows": sum(1 for r in vloop_rows if r.get("view") == "17A"),
        "wave22a_17d_rows": sum(1 for r in vloop_rows if r.get("view") == "17D"),
        "wave22a_psb_single_rl_rows": len(single_rows),
        "wave22a_psb_bridge_rl_rows": len(bridge_rows),
        "wave22a_psb_teacher_ll_rows": len(ll_rows),
        "max_compression_ratio_observed": round(max(comp_ratios), 4),
        "min_procedures_observed": min(proc_counts),
    }
    print("[Wave22A] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave22a()
