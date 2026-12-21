#!/usr/bin/env python3
"""Wave 20C — Executable Pseudocode & Futamura `free_pseudo` / `Apply` Stretch (`wave20c_futamura_ops`).

Builds 36 fresh, zero-contamination, train-only RL tasks (+ 12 OPSD teacher LL rows)
across 12 fresh pinned-SHA real-OSS packages (Python, JS, Go, Ruby), strictly disjoint
from PromptableSoftwareBench, Wave 17 train, Wave 20B, Canary Gate v2, and all held-out suites:

  - 12 `codebase_to_free_pseudo`     (`wave20c_futamura_vloop.jsonl`)  compression <= 0.75, >= 2 PROCEDUREs
  -  8 `description_to_pseudo_to_exec` (`wave20c_futamura_vloop.jsonl`)  compression <= 0.75, >= 2 PROCEDUREs, 0 source leak
  -  8 `pseudo_codebase_exec_bridge` (`wave20c_futamura_bridge.jsonl`) stateful FS/SQLite ReactiveSession Apply
  -  8 `pseudo_codebase_exec_single` (`wave20c_futamura_single.jsonl`) direct multi-case Apply (`wave31_exec_json`)
  - 12 `opsd_desc_to_pseudo`         (`wave20c_futamura_opsd_ll.jsonl`) OPSD description -> spec.pseudo (`free_pseudo_opsd_audit`)

Outputs under `runs/stage17-wave20-frontier-stretch/`:
  - `wave20c_futamura_vloop.jsonl`   (20 FreePseudoSpecEnv rows)
  - `wave20c_futamura_bridge.jsonl`  ( 8 ReactiveSession bridge rows)
  - `wave20c_futamura_single.jsonl`  ( 8 single-turn Apply rows)
  - `wave20c_futamura_opsd_ll.jsonl` (12 OPSD teacher LL rows)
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

from brb2_common import select_upstream_files  # noqa: E402
from stage17_wave17_common import (  # noqa: E402
    build_and_verify_17c_bridge_row,
    build_and_verify_all_four_views,
    sanitize_readme_overview,
    verify_17a_row,
    verify_17b_row,
    verify_17c_single_row,
    verify_17d_row,
)
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_description_to_pseudo_row,
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from wave20_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_heldout_ledger,
    load_prior_train_ledger,
    norm_repo,
    read_license_text,
    sparse_clone_repo,
    union_ledger,
    write_jsonl,
)

MAX_COMPRESSION = 0.75
MIN_PROCEDURES = 2


def _build_pkg_specs() -> list[dict[str, Any]]:
    """12 distinct real-OSS packages across Python (4), JS (4), Go (2), Ruby (2).
    Indices 0..7 get 17A + 17B + 17D + 17C_bridge (bridge) OR 17C_single (single):
      - All 12 get 17A (codebase_to_free_pseudo) + 17B (opsd_desc_to_pseudo)
      - 8 get 17D (description_to_pseudo_to_exec)
      - 8 get 17C_bridge (stateful ReactiveSession Apply)
      - 8 get 17C_single (direct single-turn Apply)
    Total RL tasks = 12 + 8 + 8 + 8 = 36 RL tasks (+ 12 OPSD LL)!
    """
    specs: list[dict[str, Any]] = []

    # 1. hukkin/tomli-w (Python — TOML serializer) [17A, 17B, 17D, 17C_bridge, 17C_single]
    specs.append({
        "slug": "hukkin/tomli-w",
        "pkg_name": "tomli-w",
        "domain": "toml-serializer",
        "source_language": "python",
        "include_17d": True,
        "include_bridge": True,
        "include_single": True,
        "required_contract_terms": ["toml", "scalar", "table", "escape", "array"],
        "behavioral_spec": (
            "Serializes a nested JSON dictionary into deterministic TOML text.\n"
            "- Scalars: bool -> lowercase `true`/`false`; int -> decimal digits; string -> double-quoted with `\\` and `\"` escaped; list -> `[v1, v2]`.\n"
            "- Top-level non-dict keys are emitted first in sorted key order as `key = value`.\n"
            "- Top-level dict values are emitted next in sorted key order as `[section]` headers followed by sorted `k = v` lines.\n"
            "- Returns `{toml: string, sections: list[string]}`."
        ),
        "spec_pseudo": (
            "MODULE: tomli_w_serializer\n"
            "CONTRACT:\n"
            "- Input payload: {data: mapping[string, scalar | list | mapping]}.\n"
            "- Output: {toml: serialized_toml_text, sections: sorted_section_names}.\n"
            "- Invariant: scalar keys appear before [table] blocks; keys within every table are emitted in ascending order.\n\n"
            "PROCEDURE format_scalar(val):\n"
            "  IF val is bool: RETURN \"true\" IF val ELSE \"false\"\n"
            "  IF val is int: RETURN decimal string of val\n"
            "  IF val is string: ESCAPE backslash and double-quote, WRAP in double quotes\n"
            "  IF val is list: FORMAT array as \"[\" + join(format_scalar(x) for x in val, \", \") + \"]\"\n"
            "  RAISE TypeError on unsupported value\n\n"
            "PROCEDURE dump_toml(data):\n"
            "  SPLIT sorted keys of data into scalar_keys (non-dict) and table_keys (dict)\n"
            "  EMIT `k = format_scalar(data[k])` for each k in scalar_keys\n"
            "  FOR each sec in table_keys:\n"
            "    APPEND blank separator line if output non-empty\n"
            "    EMIT `[sec]` followed by `k = format_scalar(v)` for sorted items of data[sec]\n"
            "  RETURN {toml: join_lines(output), sections: table_keys}\n\n"
            "EDGE_CASES:\n"
            "- Empty input dict returns {toml: \"\", sections: []}.\n"
            "- Strings containing quotes or backslashes must escape `\\` before `\"`.\n"
        ),
        "roundtrip_py": (
            "def _fmt(v):\n"
            "    if isinstance(v, bool): return 'true' if v else 'false'\n"
            "    if isinstance(v, int): return str(v)\n"
            "    if isinstance(v, str):\n"
            "        esc = v.replace('\\\\', '\\\\\\\\').replace('\"', '\\\\\"')\n"
            "        return f'\"{esc}\"'\n"
            "    if isinstance(v, list): return '[' + ', '.join(_fmt(x) for x in v) + ']'\n"
            "    raise TypeError(type(v))\n\n"
            "def run_case(payload):\n"
            "    data = payload['data']\n"
            "    scalars = sorted(k for k, v in data.items() if not isinstance(v, dict))\n"
            "    tables = sorted(k for k, v in data.items() if isinstance(v, dict))\n"
            "    lines = [f'{k} = {_fmt(data[k])}' for k in scalars]\n"
            "    for sec in tables:\n"
            "        if lines: lines.append('')\n"
            "        lines.append(f'[{sec}]')\n"
            "        for k in sorted(data[sec]):\n"
            "            lines.append(f'{k} = {_fmt(data[sec][k])}')\n"
            "    return {'toml': '\\n'.join(lines), 'sections': tables}\n"
        ),
        "public_payloads": [
            {"data": {"name": "demo", "port": 8080, "tls": True}},
            {"data": {"title": "app", "db": {"host": "db1", "ports": [5432, 5433]}}},
        ],
        "private_payloads": [
            {"data": {}},
            {"data": {"quote": 'a"b', "cache": {"enabled": False, "ttl": 30}}},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `cfg.json`, serialize it using `tomli_w_serializer` into `out.toml`, and return `{sections, line_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"cfg.json": json.dumps({"app": "svc", "db": {"host": "local", "port": 5432}})},
            },
            "visible_world": {"files": ["cfg.json"]},
            "calls": [
                ("fs.readText", {"path": "cfg.json"}),
                ("fs.writeText", {"path": "out.toml", "content": 'app = "svc"\n\n[db]\nhost = "local"\nport = 5432'}),
            ],
            "expected_return": {"sections": ["db"], "line_count": 5},
        },
    })

    # 2. tartley/colorama (Python — ANSI SGR builder & stripper) [17A, 17B, 17D, 17C_bridge]
    specs.append({
        "slug": "tartley/colorama",
        "pkg_name": "colorama",
        "domain": "ansi-terminal-styler",
        "source_language": "python",
        "include_17d": True,
        "include_bridge": True,
        "include_single": False,
        "required_contract_terms": ["ansi", "sgr", "strip", "reset", "color"],
        "behavioral_spec": (
            "Wraps text segments with ANSI SGR color/style codes and strips ANSI CSI sequences back to plain text.\n"
            "- Supported foreground colors: red=31, green=32, yellow=33, blue=34; styles: bold=1, dim=2; reset code is 0.\n"
            "- `style`: emits `\\x1b[<codes>m<text>\\x1b[0m` when at least one code is given, else returns raw text.\n"
            "- `strip`: removes all `\\x1b\\[[0-9;]*m` SGR sequences and returns `{plain: string, stripped_codes: int}`."
        ),
        "spec_pseudo": (
            "MODULE: colorama_ansi_styler\n"
            "CONTRACT:\n"
            "- Input payload: {op: \"style\" | \"strip\", text: string, fg?: color_name, bold?: bool}.\n"
            "- Color table: red->31, green->32, yellow->33, blue->34; bold->1; reset->0.\n"
            "- Output for style: {styled: string, plain: string}; for strip: {plain: string, stripped_codes: int}.\n\n"
            "PROCEDURE encode_style(text, fg, bold):\n"
            "  COLLECT numeric SGR codes: append 1 if bold is true, append color_table[fg] if fg is present\n"
            "  IF codes is empty: RETURN {styled: text, plain: text}\n"
            "  SET prefix = ESC + \"[\" + join(codes, \";\") + \"m\"\n"
            "  SET suffix = ESC + \"[0m\"\n"
            "  RETURN {styled: prefix + text + suffix, plain: text}\n\n"
            "PROCEDURE strip_ansi(text):\n"
            "  FIND all matches of pattern `ESC [ [0-9;]* m` in text\n"
            "  REPLACE all matches with empty string to form plain\n"
            "  RETURN {plain: plain, stripped_codes: count(matches)}\n\n"
            "EDGE_CASES:\n"
            "- Unknown fg color name is ignored rather than throwing.\n"
            "- Empty text with bold=true still wraps empty string if a code is present.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "COLORS = {'red': '31', 'green': '32', 'yellow': '33', 'blue': '34'}\n"
            "ANSI_RE = re.compile(r'\\x1b\\[[0-9;]*m')\n\n"
            "def run_case(payload):\n"
            "    op = payload['op']\n"
            "    text = payload['text']\n"
            "    if op == 'style':\n"
            "        codes = []\n"
            "        if payload.get('bold'): codes.append('1')\n"
            "        if payload.get('fg') in COLORS: codes.append(COLORS[payload['fg']])\n"
            "        if not codes: return {'styled': text, 'plain': text}\n"
            "        return {'styled': f\"\\x1b[{';'.join(codes)}m{text}\\x1b[0m\", 'plain': text}\n"
            "    matches = ANSI_RE.findall(text)\n"
            "    return {'plain': ANSI_RE.sub('', text), 'stripped_codes': len(matches)}\n"
        ),
        "public_payloads": [
            {"op": "style", "text": "OK", "fg": "green", "bold": True},
            {"op": "strip", "text": "\x1b[1;31mFAIL\x1b[0m: retry"},
        ],
        "private_payloads": [
            {"op": "style", "text": "plain", "fg": "none", "bold": False},
            {"op": "strip", "text": "no codes here"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read ANSI log `raw.log`, strip all SGR codes per `colorama_ansi_styler`, write clean output to `clean.log`, and return `{stripped_codes, plain}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"raw.log": "\x1b[32mREADY\x1b[0m \x1b[1;34mv2\x1b[0m"}},
            "visible_world": {"files": ["raw.log"]},
            "calls": [
                ("fs.readText", {"path": "raw.log"}),
                ("fs.writeText", {"path": "clean.log", "content": "READY v2"}),
            ],
            "expected_return": {"stripped_codes": 4, "plain": "READY v2"},
        },
    })

    # 3. python-humanize/humanize (Python — byte size & ordinal formatter) [17A, 17B, 17D, 17C_single]
    specs.append({
        "slug": "python-humanize/humanize",
        "pkg_name": "humanize",
        "domain": "human-readable-formatting",
        "source_language": "python",
        "include_17d": True,
        "include_bridge": False,
        "include_single": True,
        "required_contract_terms": ["ordinal", "bytes", "decimal", "suffix", "comma"],
        "behavioral_spec": (
            "Formats numbers into human-readable English forms: byte sizes, ordinals, and comma-grouped integers.\n"
            "- `naturalsize`: decimal units `['Bytes', 'kB', 'MB', 'GB']` with base 1000; values `< 1000` format as `<n> Bytes`, larger values format to 1 decimal place.\n"
            "- `ordinal`: appends `th` for `11..13 mod 100`, otherwise `st`/`nd`/`rd`/`th` by last digit.\n"
            "- `intcomma`: inserts `,` every 3 digits from the right, preserving optional leading `-`."
        ),
        "spec_pseudo": (
            "MODULE: humanize_number_formatter\n"
            "CONTRACT:\n"
            "- Input payload: {op: \"naturalsize\" | \"ordinal\" | \"intcomma\", value: int}.\n"
            "- Output: {formatted: string}.\n"
            "- Invariant: teen numbers ending in 11, 12, 13 always receive suffix \"th\".\n\n"
            "PROCEDURE format_naturalsize(n):\n"
            "  IF n < 1000: RETURN str(n) + \" Bytes\"\n"
            "  DIVIDE float value by 1000 across units [\"kB\", \"MB\", \"GB\"] until < 1000 or last unit\n"
            "  FORMAT with 1 decimal place + space + unit\n\n"
            "PROCEDURE format_ordinal(n):\n"
            "  SET mod100 = abs(n) % 100\n"
            "  IF mod100 in {11, 12, 13}: suffix = \"th\"\n"
            "  ELSE map abs(n) % 10 -> {1:\"st\", 2:\"nd\", 3:\"rd\", default:\"th\"}\n"
            "  RETURN str(n) + suffix\n\n"
            "PROCEDURE format_intcomma(n):\n"
            "  PRESERVE leading minus sign if n < 0, INSERT commas every 3 digits from right\n\n"
            "EDGE_CASES:\n"
            "- 0 Bytes formats as \"0 Bytes\"; 1000 formats as \"1.0 kB\".\n"
            "- 111 -> \"111th\", 21 -> \"21st\", -1234567 -> \"-1,234,567\".\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    op, n = payload['op'], int(payload['value'])\n"
            "    if op == 'naturalsize':\n"
            "        if n < 1000: return {'formatted': f'{n} Bytes'}\n"
            "        val = float(n)\n"
            "        for unit in ('kB', 'MB', 'GB'):\n"
            "            val /= 1000.0\n"
            "            if val < 1000.0 or unit == 'GB':\n"
            "                return {'formatted': f'{val:.1f} {unit}'}\n"
            "    if op == 'ordinal':\n"
            "        m100 = abs(n) % 100\n"
            "        suf = 'th' if m100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(abs(n) % 10, 'th')\n"
            "        return {'formatted': f'{n}{suf}'}\n"
            "    return {'formatted': f'{n:,}'}\n"
        ),
        "public_payloads": [
            {"op": "naturalsize", "value": 2500000},
            {"op": "ordinal", "value": 112},
        ],
        "private_payloads": [
            {"op": "ordinal", "value": 23},
            {"op": "intcomma", "value": -9876543},
        ],
    })

    # 4. pypa/wheel (Python — PEP-427 wheel filename & tag expander) [17A, 17B, 17D, 17C_bridge]
    specs.append({
        "slug": "pypa/wheel",
        "pkg_name": "wheel",
        "domain": "python-wheel-tag-parser",
        "source_language": "python",
        "include_17d": True,
        "include_bridge": True,
        "include_single": False,
        "required_contract_terms": ["wheel", "distribution", "version", "tags", "cartesian"],
        "behavioral_spec": (
            "Parses PEP-427 `.whl` filenames into distribution, version, optional build tag, and expanded compatibility tag triples.\n"
            "- Format: `{dist}-{ver}(-{build})?-{py}-{abi}-{plat}.whl` (5 or 6 hyphen-separated stems).\n"
            "- Dot-separated compressed tag sets (`py2.py3`, `none`, `any`) expand via Cartesian product into `py-abi-plat` strings."
        ),
        "spec_pseudo": (
            "MODULE: wheel_pep427_parser\n"
            "CONTRACT:\n"
            "- Input payload: {filename: string}.\n"
            "- Output: {valid: true, distribution, version, build, tags: list[string]} OR {valid: false, error: string}.\n"
            "- Invariant: dot-separated py/abi/plat components expand in lexicographic Cartesian order.\n\n"
            "PROCEDURE parse_wheel_stem(filename):\n"
            "  IF not filename ends with \".whl\": RETURN {valid: false, error: \"not_a_wheel\"}\n"
            "  SPLIT stem (without \".whl\") by \"-\"\n"
            "  IF count == 5: unpack (dist, ver, py, abi, plat), set build = null\n"
            "  ELIF count == 6: unpack (dist, ver, build, py, abi, plat)\n"
            "  ELSE: RETURN {valid: false, error: \"invalid_parts\"}\n\n"
            "PROCEDURE expand_tag_triples(py, abi, plat):\n"
            "  FOR p in split(py, \".\"), a in split(abi, \".\"), pl in split(plat, \".\"):\n"
            "    APPEND `p-a-pl` to tags\n"
            "  RETURN tags\n\n"
            "EDGE_CASES:\n"
            "- Missing `.whl` suffix or fewer than 5 / more than 6 hyphen parts returns valid=false.\n"
            "- Build tag is null when omitted.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    fn = payload['filename']\n"
            "    if not fn.endswith('.whl'):\n"
            "        return {'valid': False, 'error': 'not_a_wheel'}\n"
            "    parts = fn[:-4].split('-')\n"
            "    if len(parts) == 5:\n"
            "        dist, ver, py, abi, plat = parts\n"
            "        build = None\n"
            "    elif len(parts) == 6:\n"
            "        dist, ver, build, py, abi, plat = parts\n"
            "    else:\n"
            "        return {'valid': False, 'error': 'invalid_parts'}\n"
            "    tags = [f'{p}-{a}-{pl}' for p in py.split('.') for a in abi.split('.') for pl in plat.split('.')]\n"
            "    return {'valid': True, 'distribution': dist, 'version': ver, 'build': build, 'tags': tags}\n"
        ),
        "public_payloads": [
            {"filename": "demo_pkg-1.2.3-py2.py3-none-any.whl"},
            {"filename": "fast_ext-2.0.0-1-cp312-cp312-manylinux_x86_64.whl"},
        ],
        "private_payloads": [
            {"filename": "broken-1.0.tar.gz"},
            {"filename": "short-1.0-py3.whl"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read wheel list `wheels.json`, parse each entry via `wheel_pep427_parser`, write expanded manifest to `manifest.json`, and return `{valid_count, total_tags}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"wheels.json": json.dumps(["alpha-1.0.0-py2.py3-none-any.whl", "bad.zip"])},
            },
            "visible_world": {"files": ["wheels.json"]},
            "calls": [
                ("fs.readText", {"path": "wheels.json"}),
                ("fs.writeText", {"path": "manifest.json", "content": json.dumps([
                    {"valid": True, "distribution": "alpha", "version": "1.0.0", "build": None, "tags": ["py2-none-any", "py3-none-any"]},
                    {"valid": False, "error": "not_a_wheel"},
                ])}),
            ],
            "expected_return": {"valid_count": 1, "total_tags": 2},
        },
    })

    # 5. unjs/ufo (JS — URL join, query stringify/parse, trailing slash) [17A, 17B, 17D, 17C_bridge, 17C_single]
    specs.append({
        "slug": "unjs/ufo",
        "pkg_name": "ufo",
        "domain": "url-query-utilities",
        "source_language": "javascript",
        "include_17d": True,
        "include_bridge": True,
        "include_single": True,
        "required_contract_terms": ["url", "query", "trailing", "segments", "scheme"],
        "behavioral_spec": (
            "Normalizes URL paths and query strings.\n"
            "- `join_url`: trims boundary slashes on segments while preserving `scheme://`, ignoring empty segments.\n"
            "- `with_query`: parses existing `?k=v` pairs, merges new query map (skipping null/undefined values), and re-emits sorted `k=v` query parameters."
        ),
        "spec_pseudo": (
            "MODULE: ufo_url_utils\n"
            "CONTRACT:\n"
            "- Input payload: {base: string, segments?: list[string], query?: map[string, scalar | null]}.\n"
            "- Output: {url: normalized_url_string, params: merged_query_map}.\n"
            "- Invariant: scheme `://` is never collapsed; null query entries delete or omit the parameter.\n\n"
            "PROCEDURE join_segments(base, segments):\n"
            "  SPLIT base at `?` into base_path and existing_qs\n"
            "  STRIP trailing `/` from base_path\n"
            "  FOR each non-empty seg in segments:\n"
            "    STRIP leading and trailing `/` from seg and APPEND to path\n"
            "  RETURN (joined_path, existing_qs)\n\n"
            "PROCEDURE merge_query(existing_qs, query_updates):\n"
            "  PARSE existing_qs pairs `k=v` into params map\n"
            "  FOR each (k, v) in query_updates:\n"
            "    IF v is null: REMOVE k from params ELSE SET params[k] = str(v)\n"
            "  SERIALIZE sorted keys of params as `k=v` joined by `&`\n"
            "  RETURN full URL with `?qs` only if params non-empty\n\n"
            "EDGE_CASES:\n"
            "- Setting an existing query key to null removes it cleanly.\n"
            "- Empty segments list leaves base path intact without adding trailing slash.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    base = payload['base']\n"
            "    path_part, _, qs = base.partition('?')\n"
            "    parts = [path_part.rstrip('/')]\n"
            "    for seg in payload.get('segments') or []:\n"
            "        s = seg.strip('/')\n"
            "        if s: parts.append(s)\n"
            "    url = '/'.join(parts)\n"
            "    params = {}\n"
            "    for pair in qs.split('&'):\n"
            "        if not pair: continue\n"
            "        k, _, v = pair.partition('=')\n"
            "        params[k] = v\n"
            "    for k, v in (payload.get('query') or {}).items():\n"
            "        if v is None: params.pop(k, None)\n"
            "        else: params[k] = str(v)\n"
            "    if params:\n"
            "        url = url + '?' + '&'.join(f'{k}={params[k]}' for k in sorted(params))\n"
            "    return {'url': url, 'params': params}\n"
        ),
        "public_payloads": [
            {"base": "https://api.dev/?a=1&b=2", "segments": ["/v2/", "items/"], "query": {"b": None, "c": 9}},
            {"base": "https://x.io", "segments": ["a", "", "b"], "query": {}},
        ],
        "private_payloads": [
            {"base": "http://localhost:3000/?debug=1", "segments": [], "query": {"debug": None}},
            {"base": "https://cdn.net/", "segments": ["/img/", "/logo.png"], "query": {"v": 3}},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read endpoint request `req.json`, construct normalized URL per `ufo_url_utils`, write it to `target_url.txt`, and return `{url, param_count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"req.json": json.dumps({"base": "https://svc.io/?old=1&keep=yes", "segments": ["/v1/", "/search"], "query": {"old": None, "q": "rust"}})},
            },
            "visible_world": {"files": ["req.json"]},
            "calls": [
                ("fs.readText", {"path": "req.json"}),
                ("fs.writeText", {"path": "target_url.txt", "content": "https://svc.io/v1/search?keep=yes&q=rust"}),
            ],
            "expected_return": {"url": "https://svc.io/v1/search?keep=yes&q=rust", "param_count": 2},
        },
    })

    # 6. lukeed/dlv (JS — safe dotted path lookup & update) [17A, 17B, 17D, 17C_single]
    specs.append({
        "slug": "lukeed/dlv",
        "pkg_name": "dlv",
        "domain": "deep-property-accessor",
        "source_language": "javascript",
        "include_17d": True,
        "include_bridge": False,
        "include_single": True,
        "required_contract_terms": ["path", "default", "dotted", "traverse", "missing"],
        "behavioral_spec": (
            "Safely traverses nested mappings and lists by dot-separated key path (or list of key segments), returning a fallback default whenever any segment is missing or encounters null.\n"
            "- Supports both string paths (`\"a.b.0.c\"`) and explicit array paths (`[\"a\", \"b\", \"0\"]`).\n"
            "- Returns `{found: bool, value: any}`."
        ),
        "spec_pseudo": (
            "MODULE: dlv_deep_accessor\n"
            "CONTRACT:\n"
            "- Input payload: {obj: object, path: dotted_string | list[string], default?: any}.\n"
            "- Output: {found: bool, value: resolved_or_default}.\n"
            "- Invariant: never crashes on null/primitive/missing intermediate nodes; returns default with found=false.\n\n"
            "PROCEDURE normalize_path(path):\n"
            "  IF path is string: RETURN split(path, \".\") if non-empty else []\n"
            "  RETURN list of string segments\n\n"
            "PROCEDURE traverse(obj, segments, default_val):\n"
            "  SET cur = obj\n"
            "  FOR each seg in segments:\n"
            "    IF cur is mapping AND seg in cur: cur = cur[seg]\n"
            "    ELIF cur is list AND seg is valid non-negative index < len(cur): cur = cur[int(seg)]\n"
            "    ELSE: RETURN {found: false, value: default_val}\n"
            "  RETURN {found: true, value: cur}\n\n"
            "EDGE_CASES:\n"
            "- A key whose stored value is null or false still counts as found=true.\n"
            "- Out-of-bounds list index returns {found: false, value: default}.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    cur = payload['obj']\n"
            "    path = payload['path']\n"
            "    default = payload.get('default')\n"
            "    segs = path.split('.') if isinstance(path, str) and path else (list(path) if isinstance(path, list) else [])\n"
            "    for seg in segs:\n"
            "        if isinstance(cur, dict) and seg in cur:\n"
            "            cur = cur[seg]\n"
            "        elif isinstance(cur, list) and str(seg).isdigit() and 0 <= int(seg) < len(cur):\n"
            "            cur = cur[int(seg)]\n"
            "        else:\n"
            "            return {'found': False, 'value': default}\n"
            "    return {'found': True, 'value': cur}\n"
        ),
        "public_payloads": [
            {"obj": {"a": {"b": [{"x": 7}, {"x": 9}]}}, "path": "a.b.1.x", "default": -1},
            {"obj": {"a": None}, "path": "a.b.c", "default": "fallback"},
        ],
        "private_payloads": [
            {"obj": {"flag": False}, "path": "flag", "default": True},
            {"obj": {"arr": [10]}, "path": ["arr", "5"], "default": 0},
        ],
    })

    # 7. lukeed/kleur (JS — nested ANSI color wrapper) [17A, 17B, 17D, 17C_bridge]
    specs.append({
        "slug": "lukeed/kleur",
        "pkg_name": "kleur",
        "domain": "nested-ansi-color-composer",
        "source_language": "javascript",
        "include_17d": True,
        "include_bridge": True,
        "include_single": False,
        "required_contract_terms": ["open", "close", "nested", "enabled", "restore"],
        "behavioral_spec": (
            "Wraps strings with open/close ANSI codes and restores outer open codes when nested close codes appear inside the inner text.\n"
            "- Style map: red=(31,39), green=(32,39), cyan=(36,39), bold=(1,22), underline=(4,24).\n"
            "- When `enabled` is false, returns the raw text unchanged.\n"
            "- When the text already contains the style's close sequence `\\x1b[<close>m`, replaces occurrences with `\\x1b[<close>m\\x1b[<open>m` so the outer color resumes."
        ),
        "spec_pseudo": (
            "MODULE: kleur_nested_ansi\n"
            "CONTRACT:\n"
            "- Input payload: {style: string, text: string, enabled?: bool}.\n"
            "- Style pairs: red->(31,39), green->(32,39), cyan->(36,39), bold->(1,22), underline->(4,24).\n"
            "- Output: {result: string, restored_nested: int}.\n\n"
            "PROCEDURE lookup_pair(style):\n"
            "  SET (open_code, close_code) from style table\n"
            "  SET open_seq = ESC + \"[\" + open_code + \"m\", close_seq = ESC + \"[\" + close_code + \"m\"\n"
            "  RETURN (open_seq, close_seq)\n\n"
            "PROCEDURE apply_style(text, style, enabled):\n"
            "  IF not enabled OR style unknown: RETURN {result: text, restored_nested: 0}\n"
            "  CALL lookup_pair(style) to obtain (open_seq, close_seq)\n"
            "  SET count = occurrences of close_seq in text\n"
            "  UPDATE text by replacing each close_seq with close_seq + open_seq to restore outer style\n"
            "  RETURN {result: open_seq + text + close_seq, restored_nested: count}\n\n"
            "EDGE_CASES:\n"
            "- Disabled mode always returns raw text with restored_nested = 0.\n"
            "- Nested bold inside red uses distinct close codes (22 vs 39) so restored_nested = 0.\n"
        ),
        "roundtrip_py": (
            "STYLES = {'red': (31, 39), 'green': (32, 39), 'cyan': (36, 39), 'bold': (1, 22), 'underline': (4, 24)}\n\n"
            "def run_case(payload):\n"
            "    text = payload['text']\n"
            "    style = payload['style']\n"
            "    enabled = payload.get('enabled', True)\n"
            "    if not enabled or style not in STYLES:\n"
            "        return {'result': text, 'restored_nested': 0}\n"
            "    o, c = STYLES[style]\n"
            "    open_s, close_s = f'\\x1b[{o}m', f'\\x1b[{c}m'\n"
            "    cnt = text.count(close_s)\n"
            "    body = text.replace(close_s, close_s + open_s) if cnt else text\n"
            "    return {'result': open_s + body + close_s, 'restored_nested': cnt}\n"
        ),
        "public_payloads": [
            {"style": "red", "text": "a \x1b[32mhi\x1b[39m b", "enabled": True},
            {"style": "bold", "text": "muted", "enabled": False},
        ],
        "private_payloads": [
            {"style": "cyan", "text": "ok", "enabled": True},
            {"style": "bold", "text": "\x1b[1mx\x1b[22m y", "enabled": True},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `banner.json`, apply `kleur_nested_ansi`, write the styled string to `banner.ansi`, and return `{restored_nested, length}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"banner.json": json.dumps({"style": "red", "text": "pre \x1b[36mmid\x1b[39m post", "enabled": True})},
            },
            "visible_world": {"files": ["banner.json"]},
            "calls": [
                ("fs.readText", {"path": "banner.json"}),
                ("fs.writeText", {"path": "banner.ansi", "content": "\x1b[31mpre \x1b[36mmid\x1b[39m\x1b[31m post\x1b[39m"}),
            ],
            "expected_return": {"restored_nested": 1, "length": 37},
        },
    })

    # 8. unjs/ohash (JS — canonical deterministic object serializer & FNV-1a hash) [17A, 17B, 17D, 17C_single]
    specs.append({
        "slug": "unjs/ohash",
        "pkg_name": "ohash",
        "domain": "deterministic-object-hashing",
        "source_language": "javascript",
        "include_17d": True,
        "include_bridge": False,
        "include_single": True,
        "required_contract_terms": ["canonical", "sorted", "fnv1a", "serialize", "hex"],
        "behavioral_spec": (
            "Produces order-independent canonical strings for JSON objects and computes a deterministic 32-bit FNV-1a hex digest.\n"
            "- Dictionaries serialize as `{k1:v1,k2:v2}` with keys sorted lexicographically.\n"
            "- Lists preserve element order as `[e1,e2]`; strings are JSON-quoted; booleans/null/ints use JSON literals.\n"
            "- FNV-1a 32-bit starts at `0x811c9dc5`, XORs each UTF-8 byte, multiplies by `0x01000193` mod `2^32`, and formats as 8 lowercase hex digits."
        ),
        "spec_pseudo": (
            "MODULE: ohash_canonical_hasher\n"
            "CONTRACT:\n"
            "- Input payload: {value: any_json_value}.\n"
            "- Output: {canonical: string, fnv1a32: 8_char_lower_hex}.\n"
            "- Invariant: objects with identical key-value pairs in different key orders serialize to identical canonical strings and digests.\n\n"
            "PROCEDURE canonicalize(val):\n"
            "  IF val is null: RETURN \"null\"\n"
            "  IF val is bool: RETURN \"true\" if val else \"false\"\n"
            "  IF val is int or float: RETURN JSON string representation\n"
            "  IF val is string: RETURN JSON-quoted string\n"
            "  IF val is list: RETURN \"[\" + join(canonicalize(e) for e in val, \",\") + \"]\"\n"
            "  IF val is mapping: RETURN \"{\" + join(JSON_quote(k) + \":\" + canonicalize(val[k]) for k in sorted(val), \",\") + \"}\"\n\n"
            "PROCEDURE fnv1a_32(text):\n"
            "  SET h = 0x811c9dc5\n"
            "  FOR each byte b in utf8(text):\n"
            "    h = ((h XOR b) * 0x01000193) AND 0xffffffff\n"
            "  RETURN lowercase 8-digit zero-padded hex of h\n\n"
            "EDGE_CASES:\n"
            "- Empty dict -> \"{}\" and empty list -> \"[]\".\n"
            "- Nested dicts inside lists also have their keys sorted recursively.\n"
        ),
        "roundtrip_py": (
            "import json\n\n"
            "def _canon(v):\n"
            "    if v is None: return 'null'\n"
            "    if isinstance(v, bool): return 'true' if v else 'false'\n"
            "    if isinstance(v, (int, float)): return json.dumps(v)\n"
            "    if isinstance(v, str): return json.dumps(v)\n"
            "    if isinstance(v, list): return '[' + ','.join(_canon(x) for x in v) + ']'\n"
            "    if isinstance(v, dict):\n"
            "        return '{' + ','.join(f'{json.dumps(k)}:{_canon(v[k])}' for k in sorted(v)) + '}'\n"
            "    raise TypeError(type(v))\n\n"
            "def _fnv1a32(s):\n"
            "    h = 0x811c9dc5\n"
            "    for b in s.encode('utf-8'):\n"
            "        h = ((h ^ b) * 0x01000193) & 0xffffffff\n"
            "    return f'{h:08x}'\n\n"
            "def run_case(payload):\n"
            "    c = _canon(payload['value'])\n"
            "    return {'canonical': c, 'fnv1a32': _fnv1a32(c)}\n"
        ),
        "public_payloads": [
            {"value": {"b": 2, "a": 1}},
            {"value": [{"z": True, "a": None}, 42]},
        ],
        "private_payloads": [
            {"value": {}},
            {"value": {"nested": {"y": "hi", "x": [3, 1]}}},
        ],
    })

    # 9. tidwall/match (Go — wildcard pattern matcher) [17A, 17B, 17C_bridge, 17C_single]
    specs.append({
        "slug": "tidwall/match",
        "pkg_name": "match",
        "domain": "wildcard-pattern-matcher",
        "source_language": "go",
        "include_17d": False,
        "include_bridge": True,
        "include_single": True,
        "required_contract_terms": ["wildcard", "star", "question", "backtrack", "case"],
        "behavioral_spec": (
            "Matches strings against glob-style wildcard patterns where `*` matches zero or more characters and `?` matches any single character.\n"
            "- Supports optional `ignore_case` boolean flag.\n"
            "- Supports filtering a list of candidate strings returning `{matches: list[string], count: int}`."
        ),
        "spec_pseudo": (
            "MODULE: tidwall_wildcard_match\n"
            "CONTRACT:\n"
            "- Input payload: {pattern: string, candidates: list[string], ignore_case?: bool}.\n"
            "- Wildcards: `*` matches any sequence (length >= 0); `?` (question mark) matches any single char.\n"
            "- Output: {matches: list[string], count: int}.\n\n"
            "PROCEDURE match_one(text, pattern, ignore_case):\n"
            "  IF ignore_case: LOWERCASE both text and pattern\n"
            "  TRACK indices (ti, pi) plus last star backtrack bookmark (star_pi, star_ti)\n"
            "  WHILE ti < len(text):\n"
            "    IF pi < len(pattern) AND (pattern[pi] == \"?\" OR pattern[pi] == text[ti]): advance ti, pi\n"
            "    ELIF pi < len(pattern) AND pattern[pi] == \"*\": bookmark star_pi = pi, star_ti = ti, advance pi\n"
            "    ELIF star_pi != -1: advance star_ti, set ti = star_ti, pi = star_pi + 1\n"
            "    ELSE: RETURN false\n"
            "  SKIP trailing `*` in pattern; RETURN pi == len(pattern)\n\n"
            "PROCEDURE filter_candidates(pattern, candidates, ignore_case):\n"
            "  KEEP every s in candidates where match_one(s, pattern, ignore_case) is true\n"
            "  RETURN {matches: kept, count: len(kept)}\n\n"
            "EDGE_CASES:\n"
            "- Pattern `*` matches empty string `\"\"`.\n"
            "- Consecutive stars `**` behave identically to a single `*`.\n"
        ),
        "roundtrip_py": (
            "def _match(s, p, ic):\n"
            "    if ic: s, p = s.lower(), p.lower()\n"
            "    ti = pi = 0\n"
            "    sp = -1\n"
            "    st = 0\n"
            "    while ti < len(s):\n"
            "        if pi < len(p) and (p[pi] == '?' or p[pi] == s[ti]):\n"
            "            ti += 1; pi += 1\n"
            "        elif pi < len(p) and p[pi] == '*':\n"
            "            sp = pi; st = ti; pi += 1\n"
            "        elif sp != -1:\n"
            "            st += 1; ti = st; pi = sp + 1\n"
            "        else:\n"
            "            return False\n"
            "    while pi < len(p) and p[pi] == '*':\n"
            "        pi += 1\n"
            "    return pi == len(p)\n\n"
            "def run_case(payload):\n"
            "    ic = bool(payload.get('ignore_case', False))\n"
            "    ms = [c for c in payload['candidates'] if _match(c, payload['pattern'], ic)]\n"
            "    return {'matches': ms, 'count': len(ms)}\n"
        ),
        "public_payloads": [
            {"pattern": "svc-*.log", "candidates": ["svc-api.log", "svc-db.txt", "svc-.log"], "ignore_case": False},
            {"pattern": "err?_*", "candidates": ["ERR1_db", "err22_api", "errX_ok"], "ignore_case": True},
        ],
        "private_payloads": [
            {"pattern": "*", "candidates": ["", "abc"], "ignore_case": False},
            {"pattern": "a**b?c", "candidates": ["abxc", "a123b9c", "abc"], "ignore_case": False},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `files.json`, filter entries matching pattern `*.go` via `tidwall_wildcard_match`, write matching list to `go_files.json`, and return `{count, matches}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"files.json": json.dumps(["main.go", "README.md", "util_test.go", "go.mod"])},
            },
            "visible_world": {"files": ["files.json"]},
            "calls": [
                ("fs.readText", {"path": "files.json"}),
                ("fs.writeText", {"path": "go_files.json", "content": json.dumps(["main.go", "util_test.go"])}),
            ],
            "expected_return": {"count": 2, "matches": ["main.go", "util_test.go"]},
        },
    })

    # 10. tidwall/pretty (Go — JSON minify & sorted pretty-printer) [17A, 17B, 17C_bridge]
    specs.append({
        "slug": "tidwall/pretty",
        "pkg_name": "pretty",
        "domain": "json-pretty-and-ugly-formatter",
        "source_language": "go",
        "include_17d": False,
        "include_bridge": True,
        "include_single": False,
        "required_contract_terms": ["ugly", "pretty", "indent", "whitespace", "strings"],
        "behavioral_spec": (
            "Minifies (`ugly`) or indents (`pretty`) JSON text while preserving all characters inside quoted strings.\n"
            "- `ugly`: strips all whitespace outside string literals.\n"
            "- `pretty`: formats parsed JSON with 2-space indentation and optional `sort_keys`."
        ),
        "spec_pseudo": (
            "MODULE: tidwall_pretty_json\n"
            "CONTRACT:\n"
            "- Input payload: {mode: \"ugly\" | \"pretty\", raw_json: string, sort_keys?: bool}.\n"
            "- Output: {formatted: string, bytes: int}.\n"
            "- Invariant: whitespace inside string literals and escaped quotes `\\\"` are preserved verbatim.\n\n"
            "PROCEDURE uglify_json(raw):\n"
            "  SCAN characters tracking in_string and escape flags\n"
            "  IF inside string: APPEND char verbatim, toggle escape on backslash\n"
            "  ELSE: DROP ASCII whitespace (` `, `\\t`, `\\n`, `\\r`) and APPEND other chars\n\n"
            "PROCEDURE prettify_json(raw, sort_keys):\n"
            "  PARSE raw JSON value and re-emit with 2-space indent, `\": \"` separator, optional sorted keys\n"
            "  RETURN {formatted: text, bytes: utf8_length(text)}\n\n"
            "EDGE_CASES:\n"
            "- Strings containing spaces like `\"a b\"` stay `\"a b\"` in ugly mode.\n"
            "- Empty object `{}` and array `[]` remain compact.\n"
        ),
        "roundtrip_py": (
            "import json\n\n"
            "def _ugly(raw):\n"
            "    out, in_str, esc = [], False, False\n"
            "    for ch in raw:\n"
            "        if in_str:\n"
            "            out.append(ch)\n"
            "            if esc: esc = False\n"
            "            elif ch == '\\\\': esc = True\n"
            "            elif ch == '\"': in_str = False\n"
            "        else:\n"
            "            if ch == '\"':\n"
            "                in_str = True; out.append(ch)\n"
            "            elif ch not in ' \\t\\n\\r':\n"
            "                out.append(ch)\n"
            "    return ''.join(out)\n\n"
            "def run_case(payload):\n"
            "    raw = payload['raw_json']\n"
            "    if payload['mode'] == 'ugly':\n"
            "        res = _ugly(raw)\n"
            "    else:\n"
            "        obj = json.loads(raw)\n"
            "        res = json.dumps(obj, indent=2, sort_keys=bool(payload.get('sort_keys', False)))\n"
            "    return {'formatted': res, 'bytes': len(res.encode('utf-8'))}\n"
        ),
        "public_payloads": [
            {"mode": "ugly", "raw_json": '{\n  "msg": "a  b",\n  "n": 1\n}'},
            {"mode": "pretty", "raw_json": '{"b":2,"a":1}', "sort_keys": True},
        ],
        "private_payloads": [
            {"mode": "ugly", "raw_json": ' [ "x\\" y" , 2 ] '},
            {"mode": "pretty", "raw_json": '{"k":[1,2]}', "sort_keys": False},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read indented `in.json`, minify it via `tidwall_pretty_json` (`ugly` mode), write to `min.json`, and return `{bytes, formatted}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"in.json": '{\n  "k": "hello world",\n  "n": 7\n}\n'},
            },
            "visible_world": {"files": ["in.json"]},
            "calls": [
                ("fs.readText", {"path": "in.json"}),
                ("fs.writeText", {"path": "min.json", "content": '{"k":"hello world","n":7}'}),
            ],
            "expected_return": {"bytes": 25, "formatted": '{"k":"hello world","n":7}'},
        },
    })

    # 11. hashicorp/go-version (Go — SemVer parser & constraint evaluator) [17A, 17B, 17C_bridge, 17C_single]
    specs.append({
        "slug": "hashicorp/go-version",
        "pkg_name": "go-version",
        "domain": "semver-constraint-evaluator",
        "source_language": "go",
        "include_17d": False,
        "include_bridge": True,
        "include_single": True,
        "required_contract_terms": ["semver", "constraint", "pessimistic", "major", "compare"],
        "behavioral_spec": (
            "Parses SemVer `v?MAJOR.MINOR.PATCH` strings and evaluates comma-separated version constraints (`>=`, `<=`, `>`, `<`, `=`, `!=`, `~>`).\n"
            "- Pessimistic operator `~> X.Y` means `>= X.Y.0` and `< (X+1).0.0`; `~> X.Y.Z` means `>= X.Y.Z` and `< X.(Y+1).0`.\n"
            "- Returns `{matched: list[string], highest: string | null}` sorted ascending."
        ),
        "spec_pseudo": (
            "MODULE: go_version_constraints\n"
            "CONTRACT:\n"
            "- Input payload: {constraint: string, versions: list[string]}.\n"
            "- Supports comma-separated clauses with operators `>=`, `<=`, `!=`, `~>`, `>`, `<`, `=`.\n"
            "- Output: {matched: ascending_list[string], highest: string | null}.\n\n"
            "PROCEDURE parse_semver(raw):\n"
            "  STRIP optional leading \"v\" and split on \".\" into integer segments\n"
            "  PAD missing minor/patch with 0 to form 3-tuple (major, minor, patch) + original_parts_count\n\n"
            "PROCEDURE check_clause(ver_tuple, clause):\n"
            "  EXTRACT operator and target version tuple\n"
            "  IF operator == \"~>\" (pessimistic constraint):\n"
            "    IF target had 2 parts (X.Y): REQUIRE (X,Y,0) <= ver < (X+1,0,0)\n"
            "    ELSE (X.Y.Z): REQUIRE (X,Y,Z) <= ver < (X,Y+1,0)\n"
            "  ELSE: compare standard tuple ordering for `>=`, `<=`, `!=`, `>`, `<`, `=`\n\n"
            "EDGE_CASES:\n"
            "- No matching versions returns {matched: [], highest: null}.\n"
            "- Leading `v` prefix like `v1.4.2` is accepted.\n"
        ),
        "roundtrip_py": (
            "import re\n\n"
            "def _parse(s):\n"
            "    raw = s.strip().lstrip('v')\n"
            "    ps = [int(x) for x in raw.split('.')]\n"
            "    n = len(ps)\n"
            "    while len(ps) < 3: ps.append(0)\n"
            "    return tuple(ps[:3]), n\n\n"
            "def _ok_clause(vt, clause):\n"
            "    m = re.match(r'^(>=|<=|!=|~>|>|<|=)?\\s*(.+)$', clause.strip())\n"
            "    op = m.group(1) or '='\n"
            "    tt, n = _parse(m.group(2))\n"
            "    if op == '~>':\n"
            "        hi = (tt[0] + 1, 0, 0) if n <= 2 else (tt[0], tt[1] + 1, 0)\n"
            "        return tt <= vt < hi\n"
            "    return {'=': vt == tt, '!=': vt != tt, '>=': vt >= tt, '<=': vt <= tt, '>': vt > tt, '<': vt < tt}[op]\n\n"
            "def run_case(payload):\n"
            "    clauses = [c for c in payload['constraint'].split(',') if c.strip()]\n"
            "    kept = []\n"
            "    for v in payload['versions']:\n"
            "        vt, _ = _parse(v)\n"
            "        if all(_ok_clause(vt, c) for c in clauses):\n"
            "            kept.append((vt, v))\n"
            "    kept.sort(key=lambda x: x[0])\n"
            "    res = [v for _, v in kept]\n"
            "    return {'matched': res, 'highest': res[-1] if res else None}\n"
        ),
        "public_payloads": [
            {"constraint": "~> 1.2.0", "versions": ["1.1.9", "1.2.0", "1.2.7", "1.3.0"]},
            {"constraint": ">= 1.0, < 2.0, != 1.5.0", "versions": ["v0.9.0", "1.5.0", "v1.4.2", "1.9.1", "2.0.0"]},
        ],
        "private_payloads": [
            {"constraint": "~> 2.1", "versions": ["2.0.9", "2.1.0", "2.9.4", "3.0.0"]},
            {"constraint": ">= 5.0.0", "versions": ["1.0.0", "2.0.0"]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `releases.json`, select versions matching constraint `~> 2.3.0` via `go_version_constraints`, write selected release to `selected.json`, and return `{highest, count}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"releases.json": json.dumps(["2.2.9", "2.3.0", "2.3.4", "2.4.0"])},
            },
            "visible_world": {"files": ["releases.json"]},
            "calls": [
                ("fs.readText", {"path": "releases.json"}),
                ("fs.writeText", {"path": "selected.json", "content": json.dumps({"matched": ["2.3.0", "2.3.4"], "highest": "2.3.4"})}),
            ],
            "expected_return": {"highest": "2.3.4", "count": 2},
        },
    })

    # 12. ruby/cgi (Ruby — HTML entity & URL percent codec) [17A, 17B, 17C_bridge, 17C_single]
    specs.append({
        "slug": "ruby/cgi",
        "pkg_name": "cgi",
        "domain": "html-and-url-codec",
        "source_language": "ruby",
        "include_17d": False,
        "include_bridge": True,
        "include_single": True,
        "required_contract_terms": ["escape_html", "unescape_html", "percent", "entity", "form"],
        "behavioral_spec": (
            "Provides CGI HTML entity escaping/unescaping and `application/x-www-form-urlencoded` encoding/decoding.\n"
            "- `escape_html`: maps `& -> &amp;`, `< -> &lt;`, `> -> &gt;`, `\" -> &quot;`, `' -> &#39;`.\n"
            "- `escape_form`: leaves `[A-Za-z0-9._-]` literal, maps space to `+`, and percent-encodes other UTF-8 bytes as uppercase `%XX`."
        ),
        "spec_pseudo": (
            "MODULE: ruby_cgi_codec\n"
            "CONTRACT:\n"
            "- Input payload: {op: \"escape_html\" | \"unescape_html\" | \"escape_form\", text: string}.\n"
            "- Output: {result: string}.\n"
            "- Invariant: `&` is replaced first in escape_html and last in unescape_html to prevent double-decoding.\n\n"
            "PROCEDURE escape_html(text):\n"
            "  REPLACE HTML entity chars `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;`, `\"` -> `&quot;`, `'` -> `&#39;`\n"
            "  RETURN escaped text\n\n"
            "PROCEDURE unescape_html(text):\n"
            "  REPLACE `&#39;` -> `'`, `&quot;` -> `\"`, `&gt;` -> `>`, `&lt;` -> `<`, then `&amp;` -> `&`\n"
            "  RETURN decoded text\n\n"
            "PROCEDURE escape_form(text):\n"
            "  FOR each UTF-8 byte b of text:\n"
            "    IF b in ASCII `[A-Za-z0-9._-]`: EMIT char\n"
            "    ELIF b == space (0x20): EMIT \"+\"\n"
            "    ELSE: percent-encode as \"%\" + uppercase 2-digit hex of b\n\n"
            "EDGE_CASES:\n"
            "- Empty string returns {result: \"\"}.\n"
            "- Already-escaped `&lt;` in escape_html becomes `&amp;lt;`.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    op, text = payload['op'], payload['text']\n"
            "    if op == 'escape_html':\n"
            "        s = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;').replace(\"'\", '&#39;')\n"
            "        return {'result': s}\n"
            "    if op == 'unescape_html':\n"
            "        s = text.replace('&#39;', \"'\").replace('&quot;', '\"').replace('&gt;', '>').replace('&lt;', '<').replace('&amp;', '&')\n"
            "        return {'result': s}\n"
            "    out = []\n"
            "    safe = set(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-')\n"
            "    for b in text.encode('utf-8'):\n"
            "        if b in safe: out.append(chr(b))\n"
            "        elif b == 0x20: out.append('+')\n"
            "        else: out.append(f'%{b:02X}')\n"
            "    return {'result': ''.join(out)}\n"
        ),
        "public_payloads": [
            {"op": "escape_html", "text": "<a href=\"x\">a & 'b'</a>"},
            {"op": "escape_form", "text": "hello world/a=b"},
        ],
        "private_payloads": [
            {"op": "unescape_html", "text": "&lt;b&gt;5 &amp; 6&lt;/b&gt;"},
            {"op": "escape_form", "text": ""},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `snippet.html`, HTML-escape it using `ruby_cgi_codec`, write escaped text to `safe.txt`, and return `{escaped, changed}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "fs": {"snippet.html": '<script>alert("x" & 1)</script>'},
            },
            "visible_world": {"files": ["snippet.html"]},
            "calls": [
                ("fs.readText", {"path": "snippet.html"}),
                ("fs.writeText", {"path": "safe.txt", "content": "&lt;script&gt;alert(&quot;x&quot; &amp; 1)&lt;/script&gt;"}),
            ],
            "expected_return": {"escaped": "&lt;script&gt;alert(&quot;x&quot; &amp; 1)&lt;/script&gt;", "changed": True},
        },
    })

    return specs


def _exec_roundtrip_outputs(roundtrip_py: str, payloads: list[Any]) -> list[Any]:
    ns: dict[str, Any] = {}
    exec(roundtrip_py, ns)
    fn = ns["run_case"]
    return [fn(p) for p in payloads]


def build_wave20c() -> dict[str, Any]:
    specs = _build_pkg_specs()
    assert len(specs) == 12, f"Expected 12 packages, got {len(specs)}"

    heldout = union_ledger(load_heldout_ledger())["repos"]
    prior = load_prior_train_ledger()["repos"]
    # Also check Wave 20B repos so Wave 20B and 20C are disjoint too
    import build_wave20b_bold_healing as w20b
    w20b_repos = {norm_repo(s["repo_slug"]) for s in w20b._build_specs()}

    seen: set[str] = set()
    for s in specs:
        nr = norm_repo(s["slug"])
        assert nr not in seen, f"Duplicate Wave 20C repo: {s['slug']}"
        assert nr not in heldout, f"Held-out contamination: {s['slug']}"
        assert nr not in prior, f"Prior train overlap: {s['slug']}"
        assert nr not in w20b_repos, f"Wave 20B overlap: {s['slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    opsd_rows: list[dict[str, Any]] = []
    fast_distill_ll_rows: list[dict[str, Any]] = []
    comp_ratios: list[float] = []
    proc_counts: list[int] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        lang = sp["source_language"]
        print(f"[Wave20C {idx:02d}/12] Cloning & building {slug} ({lang})...", flush=True)

        with sparse_clone_repo(slug) as (repo_dir, sha, lic):
            raw_files = select_upstream_files(
                repo_dir,
                min_files=2,
                max_files=10,
                max_file_bytes=32_000,
                max_total_bytes=80_000,
            )
            src_files: dict[str, str] = {}
            for k, v in raw_files.items():
                try:
                    txt = v.decode("utf-8") if isinstance(v, bytes) else str(v)
                except UnicodeDecodeError:
                    continue
                if txt.strip():
                    src_files[k] = txt
            # Ensure >= 3000 bytes of real upstream source so compression <= 0.75 is authentic
            src_fp_check = compute_source_fingerprints(src_files)
            if src_fp_check["source_bytes"] < 3000:
                for p in sorted(repo_dir.rglob("*")):
                    if p.is_file() and ".git" not in p.parts and p.stat().st_size <= 40_000:
                        rel = p.relative_to(repo_dir).as_posix()
                        if rel in src_files:
                            continue
                        try:
                            txt = p.read_text(encoding="utf-8")
                        except Exception:
                            continue
                        if txt.strip():
                            src_files[rel] = txt
                        if compute_source_fingerprints(src_files)["source_bytes"] >= 4000:
                            break
            lic_text = read_license_text(repo_dir, fallback_license=lic, repo_slug=slug)
            readme_raw = ""
            for rname in ("README.md", "README.rst", "README.txt", "README"):
                rp = repo_dir / rname
                if rp.is_file():
                    readme_raw = rp.read_text(encoding="utf-8", errors="ignore")
                    break
            readme_overview = sanitize_readme_overview(readme_raw, max_chars=700)

        prov = {
            "repo": f"https://github.com/{slug}",
            "oss_repo": f"https://github.com/{slug}",
            "repo_url": f"https://github.com/{slug}",
            "revision": sha,
            "oss_commit": sha,
            "commit_sha": sha,
            "oss_license": lic,
            "license": lic,
            "packed_files": sorted(src_files.keys()),
            "file_paths": sorted(src_files.keys()),
            "upstream_source_files": sorted(src_files.keys()),
            "temp_clone_mib": 1.0,
        }

        # Strict Wave 20C pseudocode audit: compression <= 0.75 AND >= 2 procedures!
        src_fp = compute_source_fingerprints(src_files)
        strict_audit = audit_free_pseudo_artifact(
            sp["spec_pseudo"],
            src_fp,
            max_compression_ratio=MAX_COMPRESSION,
            max_line_copy_ratio=0.25,
            max_shingle_copy_ratio=0.30,
            min_bytes=180,
            min_procedures=MIN_PROCEDURES,
            min_behavior_clauses=4,
            require_edge_cases=True,
            required_contract_terms=sp["required_contract_terms"],
        )
        if not strict_audit["passed"]:
            raise RuntimeError(
                f"{slug}: failed strict Wave 20C free_pseudo audit (<=0.75, >=2 procs): {strict_audit}"
            )
        comp_ratios.append(float(strict_audit["compression_ratio"]))
        proc_counts.append(int(strict_audit["procedures_found"]))

        pub_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["public_payloads"])
        priv_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["private_payloads"])

        exec_mode = "bridge" if sp["include_bridge"] else "single"
        views = build_and_verify_all_four_views(
            pkg_idx=idx,
            split="train",
            slug=slug,
            pkg_name=sp["pkg_name"],
            domain=sp["domain"],
            source_language=lang,
            exec_mode=exec_mode,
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
            bridge_spec=sp.get("bridge_spec") if sp["include_bridge"] else None,
            max_compression_ratio=MAX_COMPRESSION,
        )

        # Tighten contract to min_procedures=2 & re-tag IDs/tracks for Wave 20C
        r17a = views["row_17a"]
        r17a["id"] = r17a["id"].replace("s17-w17a-", "w20c-distill-")
        r17a["task_id"] = r17a["id"]
        r17a["track"] = "wave20c_futamura_free_pseudo"
        r17a["lineage"] = LINEAGE
        r17a["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
        r17a["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
        r17a["prompt"] = (
            r17a["prompt"].replace("<= 75%", "<= 75% and >= 2 PROCEDURE blocks")
            + f"\n4. Batch `repo.read` calls cleanly, preserve all core contract terms ({', '.join(sp['required_contract_terms'])}), "
            "write `dst://spec.pseudo` and `dst://roundtrip.py` promptly, and finish with a plain final submission (never end on a tool call)."
        )
        verify_17a_row(r17a, sp["spec_pseudo"], sp["roundtrip_py"], src_files)
        vloop_rows.append(r17a)

        # Capture fast 3-turn batched-read -> batched-edit -> final-submit FreePseudoSpecEnv teacher trajectory for 17A!
        with tempfile.TemporaryDirectory(prefix="w20c_tr17a_") as td:
            with FreePseudoSpecEnv(dict(r17a), repo_store=Path(td) / "store", max_turns=8) as env:
                env.reset()
                init_msgs = list(env.messages)
                read_targets = [f"src://{k}" for k in sorted(src_files.keys())[:3]]
                t1_think = (
                    f"Batch-read key source files ({', '.join(read_targets)}) in a single turn so we can emit "
                    f"compact `dst://spec.pseudo` (<= 75%, >= 2 PROCEDUREs, preserving {', '.join(sp['required_contract_terms'])}) "
                    "and `dst://roundtrip.py` well within the turn budget."
                )
                t1_call = format_tool_call(
                    "repo.read",
                    {"requests": [{"path": p, "start_line": 1, "end_line": 120} for p in read_targets]},
                )
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok"), f"{slug}: 17A batched read failed: {s1.tool_result}"

                t2_think = (
                    f"Write both `dst://spec.pseudo` (compression {strict_audit['compression_ratio']:.2f} <= 0.75, "
                    f"{strict_audit['procedures_found']} PROCEDURE blocks, all contract terms included) and faithful "
                    "`dst://roundtrip.py` in a single batched `repo.edit` call."
                )
                t2_call = format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"},
                            {"file": "dst://roundtrip.py", "content": sp["roundtrip_py"]},
                        ]
                    },
                )
                s2 = env.step(t2_call, thinking=t2_think)
                assert not s2.done and (s2.tool_result or {}).get("ok"), f"{slug}: 17A batched edit failed: {s2.tool_result}"

                t3_think = "Both `dst://spec.pseudo` and `dst://roundtrip.py` are written cleanly. Submit final response now without calling more tools."
                t3_vis = (
                    f"Completed compact `lm.pseudo/free` distillation (`dst://spec.pseudo`, compression={strict_audit['compression_ratio']:.2f}, "
                    f"procedures={strict_audit['procedures_found']}) and roundtrip implementation (`dst://roundtrip.py`) for `{sp['pkg_name']}`."
                )
                s3 = env.step(t3_vis, thinking=t3_think)
                assert s3.done and s3.passed, f"{slug}: 17A fast-distill teacher failed: {s3.metrics}"

                traj_17a = [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    s1.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                    s2.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_vis}]},
                ]
                fast_distill_ll_rows.append({
                    "id": f"w20c_ll_distill_{idx:02d}_{r17a['package_id']}",
                    "task_id": r17a["id"],
                    "split": "train",
                    "track": "wave20c_futamura_fast_distill_ll",
                    "subtrack": "codebase_to_free_pseudo_3turn",
                    "operator": "free_pseudo_distill",
                    "lineage": LINEAGE,
                    "language": "lm.pseudo/free",
                    "package_id": r17a["package_id"],
                    "oss_repo": prov["repo"],
                    "repo_url": prov["repo_url"],
                    "oss_commit": sha,
                    "commit_sha": sha,
                    "oss_license": lic,
                    "passed": True,
                    "score": 1.0,
                    "messages": traj_17a,
                })

        r17b = views["row_17b"]
        assert r17b is not None
        r17b["id"] = r17b["id"].replace("s17-w17b-", "w20c-opsd-")
        r17b["task_id"] = r17b["id"]
        r17b["track"] = "wave20c_futamura_opsd_ll"
        r17b["lineage"] = LINEAGE
        r17b["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
        r17b["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
        verify_17b_row(r17b, src_files)
        opsd_rows.append(r17b)

        if sp["include_17d"]:
            r17d = views["row_17d"]
            r17d["id"] = r17d["id"].replace("s17-w17d-", "w20c-e2e-")
            r17d["task_id"] = r17d["id"]
            r17d["track"] = "wave20c_futamura_desc_to_exec"
            r17d["lineage"] = LINEAGE
            r17d["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
            r17d["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
            r17d["prompt"] = (
                r17d["prompt"]
                + f"\nEnsure `dst://spec.pseudo` is <= 75% of source bytes, contains >= 2 PROCEDURE blocks, explicitly covers all key terms "
                f"({', '.join(sp['required_contract_terms'])}), and finishes promptly with a plain final response (never end on a tool call)."
            )
            leak = audit_description_to_pseudo_row(r17d)
            assert leak["passed"], f"{slug}: 17D source leak: {leak}"
            verify_17d_row(r17d, sp["spec_pseudo"], src_files)
            vloop_rows.append(r17d)

            # Capture fast 3-turn 17D teacher trajectory (read SPEC.md -> write dst://spec.pseudo -> final submit!)
            with tempfile.TemporaryDirectory(prefix="w20c_tr17d_") as td:
                with FreePseudoSpecEnv(dict(r17d), repo_store=Path(td) / "store", max_turns=8) as env:
                    env.reset()
                    init_msgs = list(env.messages)
                    t1_think = "Read `src://SPEC.md` in one call to extract all behavioral requirements, invariants, and required contract terms."
                    t1_call = format_tool_call("repo.read", {"path": "src://SPEC.md", "start_line": 1, "end_line": 180})
                    s1 = env.step(t1_call, thinking=t1_think)
                    assert not s1.done and (s1.tool_result or {}).get("ok"), f"{slug}: 17D read failed: {s1.tool_result}"

                    t2_think = (
                        f"Compile the specification into `dst://spec.pseudo` preserving every contract term "
                        f"({', '.join(sp['required_contract_terms'])}) across {strict_audit['procedures_found']} PROCEDURE blocks "
                        f"(compression {strict_audit['compression_ratio']:.2f} <= 0.75)."
                    )
                    t2_call = format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"}]},
                    )
                    s2 = env.step(t2_call, thinking=t2_think)
                    assert not s2.done and (s2.tool_result or {}).get("ok"), f"{slug}: 17D edit failed: {s2.tool_result}"

                    t3_think = "Specification `dst://spec.pseudo` written with complete contract coverage. Submit final response cleanly."
                    t3_vis = f"Compiled standalone description into verified `dst://spec.pseudo` for `{sp['pkg_name']}`."
                    s3 = env.step(t3_vis, thinking=t3_think)
                    assert s3.done and s3.passed, f"{slug}: 17D fast-distill teacher failed: {s3.metrics}"

                    traj_17d = [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        s1.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                        s2.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_vis}]},
                    ]
                    fast_distill_ll_rows.append({
                        "id": f"w20c_ll_e2e_{idx:02d}_{r17d['package_id']}",
                        "task_id": r17d["id"],
                        "split": "train",
                        "track": "wave20c_futamura_fast_distill_ll",
                        "subtrack": "description_to_pseudo_3turn",
                        "operator": "description_to_pseudo_to_exec",
                        "lineage": LINEAGE,
                        "language": "lm.pseudo/free",
                        "package_id": r17d["package_id"],
                        "oss_repo": prov["repo"],
                        "repo_url": prov["repo_url"],
                        "oss_commit": sha,
                        "commit_sha": sha,
                        "oss_license": lic,
                        "passed": True,
                        "score": 1.0,
                        "messages": traj_17d,
                    })

        if sp["include_bridge"]:
            r17c_b = views["row_17c"]
            assert r17c_b is not None and r17c_b.get("view") == "17C_bridge"
            r17c_b["id"] = r17c_b["id"].replace("s17-w17c-bridge-", "w20c-bridge-")
            r17c_b["task_id"] = r17c_b["id"]
            r17c_b["task"]["id"] = r17c_b["id"]
            r17c_b["track"] = "wave20c_futamura_apply_bridge"
            r17c_b["lineage"] = LINEAGE
            bridge_rows.append(r17c_b)

        if sp["include_single"]:
            # If exec_mode was "bridge", also build the single-turn Apply view cleanly
            if views["exec_mode"] == "single":
                r17c_s = views["row_17c"]
            else:
                v2 = build_and_verify_all_four_views(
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
                r17c_s = v2["row_17c"]
            assert r17c_s is not None and r17c_s.get("view") == "17C_single"
            r17c_s["id"] = r17c_s["id"].replace("s17-w17c-single-", "w20c-single-")
            r17c_s["task_id"] = r17c_s["id"]
            r17c_s["track"] = "wave20c_futamura_apply_single"
            r17c_s["lineage"] = LINEAGE
            single_rows.append(r17c_s)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave20c_futamura_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave20c_futamura_bridge.jsonl", bridge_rows)
    write_jsonl(OUT_DIR / "wave20c_futamura_single.jsonl", single_rows)
    write_jsonl(OUT_DIR / "wave20c_futamura_opsd_ll.jsonl", opsd_rows)
    write_jsonl(OUT_DIR / "wave20c_futamura_fast_distill_ll.jsonl", fast_distill_ll_rows)

    summary = {
        "pillar": "wave20c_futamura_ops",
        "unique_oss_packages": len(specs),
        "total_rl_tasks": len(vloop_rows) + len(bridge_rows) + len(single_rows),
        "vloop_rows": len(vloop_rows),
        "bridge_rows": len(bridge_rows),
        "single_rows": len(single_rows),
        "opsd_ll_rows": len(opsd_rows),
        "fast_distill_ll_rows": len(fast_distill_ll_rows),
        "max_compression_ratio_observed": round(max(comp_ratios), 4),
        "min_procedures_observed": min(proc_counts),
        "compression_cap": MAX_COMPRESSION,
        "min_procedures_req": MIN_PROCEDURES,
    }
    print("[Wave20C] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave20c()
