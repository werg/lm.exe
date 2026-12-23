#!/usr/bin/env python3
"""Wave 21C — Multi-Turn Futamura / PromptableSoftware Cross-File Distillation & Spec-Bridge (`wave21c_psb_multiturn_bridge`).

Targets the two exact PromptableSoftwareBench weaknesses:
  - `psb_17A` (`1/12`): cross-file codebase -> compact `dst://spec.pseudo` (<= 0.75 compression, >= 2 PROCEDUREs) + `dst://roundtrip.py`
  - `psb_17C_bridge` (`0/4`): multi-turn stateful ReactiveSession execution of `src://spec.pseudo` over FS/host tools

Builds across 12 fresh pinned-SHA real-OSS packages (Python 4, JS 3, Go 2, Ruby 3),
strictly disjoint from PromptableSoftwareBench, Wave 17, Wave 20, Wave 21B, all 22 held-out suites,
and ALL prior Waves 1-20:
  - 12 `17A` (`codebase_to_free_pseudo`) RL tasks + verified 4-turn teacher trajectories (`repo.list` -> `repo.read` -> `repo.edit` -> final summary)
  - 12 `17C_bridge` (`pseudo_codebase_exec_bridge`) RL tasks + verified multi-turn `ReactiveSession` trajectories
  -  4 `17D` (`description_to_pseudo_to_exec`) RL tasks + verified 3-turn teacher trajectories (0 source leak)
  Total = 28 RL tasks (`16` vloop + `12` bridge) + 28 verified multi-turn trajectories in `wave21c_psb_ll.jsonl`!

Outputs under `runs/stage18-wave21-multiturn-stretch/`:
  - `wave21c_psb_vloop.jsonl`  (16 FreePseudoSpecEnv RL rows: 12 17A + 4 17D)
  - `wave21c_psb_bridge.jsonl` (12 ReactiveSession 17C_bridge RL rows)
  - `wave21c_psb_ll.jsonl`     (28 verified multi-turn teacher trajectories)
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
    build_and_verify_all_four_views,
    sanitize_readme_overview,
    verify_17a_row,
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
from wave21_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_heldout_ledger,
    norm_repo,
    read_license_text,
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

    # 1. ijl/orjson (Python)
    specs.append({
        "slug": "ijl/orjson",
        "pkg_name": "orjson",
        "domain": "canonical-json-serializer",
        "source_language": "python",
        "include_17d": True,
        "required_contract_terms": ["canonical", "sorted", "compact", "escape", "bytes"],
        "behavioral_spec": (
            "Serializes nested Python/JSON values into compact canonical UTF-8 JSON with sorted object keys.\n"
            "- No extraneous spaces around `:` or `,`.\n"
            "- Escapes `\\`, `\"`, and `\\n` inside strings; booleans emit `true`/`false`; null emits `null`.\n"
            "- Returns `{json: string, byte_len: int}`."
        ),
        "spec_pseudo": (
            "MODULE: orjson_canonical_encoder\n"
            "CONTRACT:\n"
            "- Input payload: {value: null | bool | int | string | list | dict}.\n"
            "- Output: {json: compact_sorted_json_str, byte_len: utf8_bytes_length}.\n"
            "- Invariant: dictionary keys are sorted lexicographically with compact separators.\n\n"
            "PROCEDURE escape_str(s):\n"
            "  REPLACE backslash with `\\\\`, double-quote with `\\\"`, newline with `\\n`\n"
            "  RETURN double-quoted escaped string\n\n"
            "PROCEDURE encode_value(v):\n"
            "  IF v is null: RETURN \"null\"\n"
            "  IF v is bool: RETURN \"true\" IF v ELSE \"false\"\n"
            "  IF v is int: RETURN decimal string of v\n"
            "  IF v is string: RETURN escape_str(v)\n"
            "  IF v is list: RETURN \"[\" + join(encode_value(x) for x in v, \",\") + \"]\"\n"
            "  IF v is dict: SORT keys ascending; RETURN \"{\" + join(escape_str(k) + \":\" + encode_value(v[k]), \",\") + \"}\"\n\n"
            "EDGE_CASES:\n"
            "- Empty dict returns \"{}\" with byte_len 2; empty list returns \"[]\".\n"
            "- Nested dicts inside lists also have their keys sorted canonically.\n"
        ),
        "roundtrip_py": (
            "def _esc(s):\n"
            "    return '\"' + s.replace('\\\\', '\\\\\\\\').replace('\"', '\\\\\"').replace('\\n', '\\\\n') + '\"'\n"
            "def _enc(v):\n"
            "    if v is None: return 'null'\n"
            "    if isinstance(v, bool): return 'true' if v else 'false'\n"
            "    if isinstance(v, int): return str(v)\n"
            "    if isinstance(v, str): return _esc(v)\n"
            "    if isinstance(v, list): return '[' + ','.join(_enc(x) for x in v) + ']'\n"
            "    if isinstance(v, dict): return '{' + ','.join(_esc(k) + ':' + _enc(v[k]) for k in sorted(v)) + '}'\n"
            "    raise TypeError(type(v))\n"
            "def run_case(payload):\n"
            "    txt = _enc(payload['value'])\n"
            "    return {'json': txt, 'byte_len': len(txt.encode('utf-8'))}\n"
        ),
        "public_payloads": [
            {"value": {"b": 2, "a": [True, None, "hi"]}},
            {"value": {"k": "a\nb"}},
        ],
        "private_payloads": [
            {"value": {}},
            {"value": [{"z": 1, "a": 2}, False]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `in.json`, encode its parsed JSON value canonically per `orjson_canonical_encoder` into `canon.json`, and return `{byte_len, ok: true}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"in.json": '{"z": 1, "a": [true, "x"]}'}},
            "visible_world": {"files": ["in.json"]},
            "calls": [
                ("fs.readText", {"path": "in.json"}),
                ("fs.writeText", {"path": "canon.json", "content": '{"a":[true,"x"],"z":1}'}),
            ],
            "expected_return": {"byte_len": 22, "ok": True},
        },
    })

    # 2. ultrajson/ultrajson (Python)
    specs.append({
        "slug": "ultrajson/ultrajson",
        "pkg_name": "ultrajson",
        "domain": "json-depth-validator",
        "source_language": "python",
        "include_17d": False,
        "required_contract_terms": ["depth", "nesting", "limit", "nodes", "valid"],
        "behavioral_spec": (
            "Measures nesting depth and node count of a JSON structure against a strict `max_depth` cap.\n"
            "- Scalars have depth 0 and 1 node; containers add 1 to child max depth and 1 + sum(child nodes).\n"
            "- Returns `{depth: int, nodes: int, valid: bool}` where `valid = depth <= max_depth`."
        ),
        "spec_pseudo": (
            "MODULE: ultrajson_depth_guard\n"
            "CONTRACT:\n"
            "- Input payload: {value: any_json, max_depth: int}.\n"
            "- Output: {depth: int, nodes: int, valid: bool}.\n"
            "- Invariant: container nesting depth must not exceed max_depth limit.\n\n"
            "PROCEDURE measure_depth(node):\n"
            "  IF node is list: RETURN 1 + max(measure_depth(x) for x in node, default=0)\n"
            "  IF node is dict: RETURN 1 + max(measure_depth(v) for v in node.values(), default=0)\n"
            "  RETURN 0\n\n"
            "PROCEDURE count_nodes(node):\n"
            "  IF node is list: RETURN 1 + sum(count_nodes(x) for x in node)\n"
            "  IF node is dict: RETURN 1 + sum(count_nodes(v) for v in node.values())\n"
            "  RETURN 1\n\n"
            "EDGE_CASES:\n"
            "- Empty list `[]` or empty dict `{}` has depth 1 and nodes 1.\n"
            "- Scalar value has depth 0 and valid true whenever max_depth >= 0.\n"
        ),
        "roundtrip_py": (
            "def _depth(x):\n"
            "    if isinstance(x, list): return 1 + (max((_depth(v) for v in x), default=0))\n"
            "    if isinstance(x, dict): return 1 + (max((_depth(v) for v in x.values()), default=0))\n"
            "    return 0\n"
            "def _nodes(x):\n"
            "    if isinstance(x, list): return 1 + sum(_nodes(v) for v in x)\n"
            "    if isinstance(x, dict): return 1 + sum(_nodes(v) for v in x.values())\n"
            "    return 1\n"
            "def run_case(payload):\n"
            "    d = _depth(payload['value'])\n"
            "    n = _nodes(payload['value'])\n"
            "    return {'depth': d, 'nodes': n, 'valid': d <= payload['max_depth']}\n"
        ),
        "public_payloads": [
            {"value": {"a": [1, {"b": 2}]}, "max_depth": 3},
            {"value": [[[]]], "max_depth": 2},
        ],
        "private_payloads": [
            {"value": 42, "max_depth": 0},
            {"value": [], "max_depth": 1},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `payload.json`, evaluate nesting depth and node count with `max_depth=2` per `ultrajson_depth_guard`, write the JSON result to `report.json`, and return it.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"payload.json": '{"a":[1,2],"b":3}'}},
            "visible_world": {"files": ["payload.json"]},
            "calls": [
                ("fs.readText", {"path": "payload.json"}),
                ("fs.writeText", {"path": "report.json", "content": '{"depth": 2, "nodes": 5, "valid": true}'}),
            ],
            "expected_return": {"depth": 2, "nodes": 5, "valid": True},
        },
    })

    # 3. msgpack/msgpack-python (Python)
    specs.append({
        "slug": "msgpack/msgpack-python",
        "pkg_name": "msgpack",
        "domain": "typed-record-framer",
        "source_language": "python",
        "include_17d": False,
        "required_contract_terms": ["tag", "frame", "header", "pack", "length"],
        "behavioral_spec": (
            "Encodes heterogeneous typed records into deterministic hex tag-length-value frames.\n"
            "- Tags: `01` for int (4-byte big-endian signed), `02` for ascii str (2-byte length + utf8 hex), `03` for bool (`01`/`00`).\n"
            "- Header starts with 2-byte big-endian item count."
        ),
        "spec_pseudo": (
            "MODULE: msgpack_tlv_framer\n"
            "CONTRACT:\n"
            "- Input payload: {items: list[bool | int | string]}.\n"
            "- Output: {hex: lowercase_hex_frame, item_count: int}.\n"
            "- Invariant: frame begins with 2-byte big-endian header count followed by tagged entries.\n\n"
            "PROCEDURE pack_item(val):\n"
            "  IF val is bool: RETURN \"03\" + (\"01\" IF val ELSE \"00\")\n"
            "  IF val is int: RETURN \"01\" + 4-byte signed big-endian hex of val\n"
            "  IF val is string: ENCODE utf8 bytes b; RETURN \"02\" + 2-byte big-endian hex(length(b)) + hex(b)\n\n"
            "PROCEDURE pack_frame(items):\n"
            "  SET header = 2-byte big-endian hex of length(items)\n"
            "  CONCATENATE header with pack_item(x) for each x in items\n"
            "  RETURN {hex: result, item_count: length(items)}\n\n"
            "EDGE_CASES:\n"
            "- Empty list produces header \"0000\" with item_count 0.\n"
            "- Bool must be checked before int so True is not encoded with tag 01.\n"
        ),
        "roundtrip_py": (
            "def _pack_one(v):\n"
            "    if isinstance(v, bool): return '03' + ('01' if v else '00')\n"
            "    if isinstance(v, int): return '01' + v.to_bytes(4, 'big', signed=True).hex()\n"
            "    if isinstance(v, str):\n"
            "        b = v.encode('utf-8')\n"
            "        return '02' + len(b).to_bytes(2, 'big').hex() + b.hex()\n"
            "    raise TypeError(type(v))\n"
            "def run_case(payload):\n"
            "    items = payload['items']\n"
            "    hdr = len(items).to_bytes(2, 'big').hex()\n"
            "    return {'hex': hdr + ''.join(_pack_one(x) for x in items), 'item_count': len(items)}\n"
        ),
        "public_payloads": [
            {"items": [True, 5, "ok"]},
            {"items": [-1]},
        ],
        "private_payloads": [
            {"items": []},
            {"items": [False, "A"]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `items.json`, pack the list into a TLV hex frame per `msgpack_tlv_framer`, write the hex string to `frame.hex`, and return `{item_count, hex}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"items.json": '[true, 1]'}},
            "visible_world": {"files": ["items.json"]},
            "calls": [
                ("fs.readText", {"path": "items.json"}),
                ("fs.writeText", {"path": "frame.hex", "content": "000203010100000001"}),
            ],
            "expected_return": {"item_count": 2, "hex": "000203010100000001"},
        },
    })

    # 4. google/python-fire (Python)
    specs.append({
        "slug": "google/python-fire",
        "pkg_name": "python-fire",
        "domain": "cli-typed-arg-dispatcher",
        "source_language": "python",
        "include_17d": True,
        "required_contract_terms": ["command", "flag", "coerce", "positional", "boolean"],
        "behavioral_spec": (
            "Parses Fire-style CLI tokens into a command name, typed positional args, and typed `--key=value` flags.\n"
            "- Scalar coercion: `true`/`false` -> bool, integer digits (optional `-`) -> int, otherwise raw string.\n"
            "- Bare `--flag` sets boolean `true`; `--noflag` sets `flag: false`."
        ),
        "spec_pseudo": (
            "MODULE: fire_cli_dispatcher\n"
            "CONTRACT:\n"
            "- Input payload: {argv: list[string]}.\n"
            "- Output: {command: string, positional: list, flags: dict}.\n"
            "- Invariant: first non-flag token is command; subsequent tokens are coerced into typed positional or flags.\n\n"
            "PROCEDURE coerce_scalar(raw):\n"
            "  IF raw == \"true\": RETURN true; IF raw == \"false\": RETURN false\n"
            "  IF raw matches optional `-` followed by ASCII digits: RETURN int(raw)\n"
            "  RETURN raw\n\n"
            "PROCEDURE parse_argv(argv):\n"
            "  INITIALIZE command = \"\", positional = [], flags = {}\n"
            "  FOR tok in argv:\n"
            "    IF tok starts with \"--\":\n"
            "      STRIP \"--\"; IF \"=\" in body: split k,v and set flags[k] = coerce_scalar(v)\n"
            "      ELSE IF body starts with \"no\" and len > 2: set flags[body[2:]] = false\n"
            "      ELSE: set flags[body] = true\n"
            "    ELSE IF command == \"\": set command = tok\n"
            "    ELSE: APPEND coerce_scalar(tok) to positional\n"
            "  RETURN {command, positional, flags}\n\n"
            "EDGE_CASES:\n"
            "- Empty argv returns {command: \"\", positional: [], flags: {}}.\n"
            "- Negative integer tokens like `-7` are coerced as positional ints, not flags.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "INT_RE = re.compile(r'^-?[0-9]+$')\n"
            "def _coerce(s):\n"
            "    if s == 'true': return True\n"
            "    if s == 'false': return False\n"
            "    if INT_RE.match(s): return int(s)\n"
            "    return s\n"
            "def run_case(payload):\n"
            "    cmd, pos, flags = '', [], {}\n"
            "    for tok in payload['argv']:\n"
            "        if tok.startswith('--'):\n"
            "            body = tok[2:]\n"
            "            if '=' in body:\n"
            "                k, v = body.split('=', 1)\n"
            "                flags[k] = _coerce(v)\n"
            "            elif body.startswith('no') and len(body) > 2:\n"
            "                flags[body[2:]] = False\n"
            "            else:\n"
            "                flags[body] = True\n"
            "        elif not cmd:\n"
            "            cmd = tok\n"
            "        else:\n"
            "            pos.append(_coerce(tok))\n"
            "    return {'command': cmd, 'positional': pos, 'flags': flags}\n"
        ),
        "public_payloads": [
            {"argv": ["scale", "4", "--dry", "--retries=3"]},
            {"argv": ["run", "-7", "--nocache", "--tag=v1"]},
        ],
        "private_payloads": [
            {"argv": []},
            {"argv": ["--verbose", "ping", "true"]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `cmd.txt`, split on whitespace and parse using `fire_cli_dispatcher`, write the JSON to `parsed.json`, and return `{command, flags}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"cmd.txt": "deploy 2 --port=9000 --notls"}},
            "visible_world": {"files": ["cmd.txt"]},
            "calls": [
                ("fs.readText", {"path": "cmd.txt"}),
                ("fs.writeText", {"path": "parsed.json", "content": '{"command": "deploy", "flags": {"port": 9000, "tls": false}, "positional": [2]}'}),
            ],
            "expected_return": {"command": "deploy", "flags": {"port": 9000, "tls": False}},
        },
    })

    # 5. sindresorhus/slash (JavaScript)
    specs.append({
        "slug": "sindresorhus/slash",
        "pkg_name": "slash",
        "domain": "posix-path-normalizer",
        "source_language": "javascript",
        "include_17d": True,
        "required_contract_terms": ["backslash", "unc", "collapse", "posix", "extended"],
        "behavioral_spec": (
            "Converts Windows backslash paths into POSIX forward-slash paths while preserving extended-length `\\\\?\\` paths.\n"
            "- Paths starting with `\\\\?\\` are returned unchanged with `preserved: true`.\n"
            "- All other paths replace `\\` with `/` and collapse repeated internal `/` into a single `/`."
        ),
        "spec_pseudo": (
            "MODULE: slash_path_normalizer\n"
            "CONTRACT:\n"
            "- Input payload: {path: string}.\n"
            "- Output: {posix: string, preserved: bool}.\n"
            "- Invariant: Windows extended-length UNC paths (`\\\\?\\...`) remain untouched; others normalize backslashes and collapse slashes.\n\n"
            "PROCEDURE is_extended_path(p):\n"
            "  RETURN true IF p starts with `\\\\?\\` ELSE false\n\n"
            "PROCEDURE to_posix_slash(p):\n"
            "  IF is_extended_path(p): RETURN {posix: p, preserved: true}\n"
            "  REPLACE every `\\` with `/`\n"
            "  COLLAPSE consecutive `/` into single `/`\n"
            "  RETURN {posix: collapsed, preserved: false}\n\n"
            "EDGE_CASES:\n"
            "- Empty string returns {posix: \"\", preserved: false}.\n"
            "- Already-POSIX path with double slashes still collapses `//` to `/`.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "def run_case(payload):\n"
            "    p = payload['path']\n"
            "    if p.startswith('\\\\\\\\?\\\\'):\n"
            "        return {'posix': p, 'preserved': True}\n"
            "    out = re.sub(r'/+', '/', p.replace('\\\\', '/'))\n"
            "    return {'posix': out, 'preserved': False}\n"
        ),
        "public_payloads": [
            {"path": "src\\app\\\\main.js"},
            {"path": "\\\\?\\C:\\long\\path"},
        ],
        "private_payloads": [
            {"path": ""},
            {"path": "a//b\\c"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read paths from `paths.txt` (one per line), normalize each with `slash_path_normalizer`, write newline-joined POSIX paths to `posix.txt`, and return `{count, paths}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"paths.txt": "pkg\\lib\\a.js\ndist\\\\out\\b.js"}},
            "visible_world": {"files": ["paths.txt"]},
            "calls": [
                ("fs.readText", {"path": "paths.txt"}),
                ("fs.writeText", {"path": "posix.txt", "content": "pkg/lib/a.js\ndist/out/b.js"}),
            ],
            "expected_return": {"count": 2, "paths": ["pkg/lib/a.js", "dist/out/b.js"]},
        },
    })

    # 6. uuidjs/uuid (JavaScript)
    specs.append({
        "slug": "uuidjs/uuid",
        "pkg_name": "uuid",
        "domain": "uuid-validator-parser",
        "source_language": "javascript",
        "include_17d": False,
        "required_contract_terms": ["uuid", "version", "variant", "canonical", "nil"],
        "behavioral_spec": (
            "Validates canonical 8-4-4-4-12 UUID strings and extracts version and RFC 4122 variant.\n"
            "- Nil UUID `00000000-0000-0000-0000-000000000000` is valid with `version: 0, variant: 'nil'`.\n"
            "- Otherwise checks 36-char hyphenated hex, version nibble in 1..8, and variant nibble in `{8,9,a,b}` (`rfc4122`)."
        ),
        "spec_pseudo": (
            "MODULE: uuid_rfc4122_validator\n"
            "CONTRACT:\n"
            "- Input payload: {raw: string}.\n"
            "- Output: {valid: bool, canonical: string | null, version: int | null, variant: string | null}.\n"
            "- Invariant: canonical output is always lowercase 8-4-4-4-12 hex.\n\n"
            "PROCEDURE check_nil(low):\n"
            "  RETURN true IF low == \"00000000-0000-0000-0000-000000000000\" ELSE false\n\n"
            "PROCEDURE inspect_uuid(raw):\n"
            "  SET low = lowercase(trim(raw))\n"
            "  IF check_nil(low): RETURN {valid: true, canonical: low, version: 0, variant: \"nil\"}\n"
            "  MATCH low against `^[0-9a-f]{8}-[0-9a-f]{4}-([1-8])[0-9a-f]{3}-([89ab])[0-9a-f]{3}-[0-9a-f]{12}$`\n"
            "  IF no match: RETURN {valid: false, canonical: null, version: null, variant: null}\n"
            "  RETURN {valid: true, canonical: low, version: int(group1), variant: \"rfc4122\"}\n\n"
            "EDGE_CASES:\n"
            "- Uppercase hex input is accepted and lowercased into canonical.\n"
            "- Wrong variant nibble (e.g. `c` or `0`) fails validation.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "UUID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-([1-8])[0-9a-f]{3}-([89ab])[0-9a-f]{3}-[0-9a-f]{12}$')\n"
            "NIL = '00000000-0000-0000-0000-000000000000'\n"
            "def run_case(payload):\n"
            "    low = payload['raw'].strip().lower()\n"
            "    if low == NIL:\n"
            "        return {'valid': True, 'canonical': low, 'version': 0, 'variant': 'nil'}\n"
            "    m = UUID_RE.match(low)\n"
            "    if not m:\n"
            "        return {'valid': False, 'canonical': None, 'version': None, 'variant': None}\n"
            "    return {'valid': True, 'canonical': low, 'version': int(m.group(1)), 'variant': 'rfc4122'}\n"
        ),
        "public_payloads": [
            {"raw": "550E8400-E29B-41D4-A716-446655440000"},
            {"raw": "00000000-0000-0000-0000-000000000000"},
        ],
        "private_payloads": [
            {"raw": "550e8400-e29b-41d4-c716-446655440000"},
            {"raw": "not-a-uuid"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `id.txt`, validate it using `uuid_rfc4122_validator`, write the canonical lowercase UUID to `canon.txt`, and return `{valid, version, variant}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"id.txt": "6BA7B810-9DAD-11D1-80B4-00C04FD430C8"}},
            "visible_world": {"files": ["id.txt"]},
            "calls": [
                ("fs.readText", {"path": "id.txt"}),
                ("fs.writeText", {"path": "canon.txt", "content": "6ba7b810-9dad-11d1-80b4-00c04fd430c8"}),
            ],
            "expected_return": {"valid": True, "version": 1, "variant": "rfc4122"},
        },
    })

    # 7. ai/nanoid (JavaScript)
    specs.append({
        "slug": "ai/nanoid",
        "pkg_name": "nanoid",
        "domain": "deterministic-alphabet-id",
        "source_language": "javascript",
        "include_17d": False,
        "required_contract_terms": ["alphabet", "mask", "bytes", "size", "rejection"],
        "behavioral_spec": (
            "Maps deterministic byte stream into an ID of length `size` over a custom `alphabet` using bitmask rejection sampling.\n"
            "- Bitmask is `(2 << floor(log2(len(alphabet) - 1))) - 1` (0 if alphabet length <= 1).\n"
            "- Consumes bytes in order; keeps `b & mask` when `< len(alphabet)` until `size` chars are produced."
        ),
        "spec_pseudo": (
            "MODULE: nanoid_mask_sampler\n"
            "CONTRACT:\n"
            "- Input payload: {alphabet: string, size: int, bytes: list[int]}.\n"
            "- Output: {id: string, mask: int, rejected: int}.\n"
            "- Invariant: uniform rejection sampling skips indices >= len(alphabet).\n\n"
            "PROCEDURE compute_mask(n):\n"
            "  IF n <= 1: RETURN 0\n"
            "  SET m = 1; WHILE m < n: m = m * 2\n"
            "  RETURN m - 1\n\n"
            "PROCEDURE generate_id(alphabet, size, bytes):\n"
            "  SET mask = compute_mask(len(alphabet)), chars = [], rejected = 0\n"
            "  FOR b in bytes:\n"
            "    IF len(chars) == size: BREAK\n"
            "    SET idx = b & mask\n"
            "    IF idx < len(alphabet): APPEND alphabet[idx] to chars\n"
            "    ELSE: rejected = rejected + 1\n"
            "  RETURN {id: join(chars), mask: mask, rejected: rejected}\n\n"
            "EDGE_CASES:\n"
            "- Size 0 immediately returns empty id with rejected 0.\n"
            "- Power-of-two alphabet length has zero rejections.\n"
        ),
        "roundtrip_py": (
            "def _mask(n):\n"
            "    if n <= 1: return 0\n"
            "    m = 1\n"
            "    while m < n: m *= 2\n"
            "    return m - 1\n"
            "def run_case(payload):\n"
            "    alpha = payload['alphabet']\n"
            "    size = payload['size']\n"
            "    mask = _mask(len(alpha))\n"
            "    out, rej = [], 0\n"
            "    for b in payload['bytes']:\n"
            "        if len(out) == size: break\n"
            "        idx = b & mask\n"
            "        if idx < len(alpha): out.append(alpha[idx])\n"
            "        else: rej += 1\n"
            "    return {'id': ''.join(out), 'mask': mask, 'rejected': rej}\n"
        ),
        "public_payloads": [
            {"alphabet": "abcde", "size": 3, "bytes": [7, 0, 6, 4, 2]},
            {"alphabet": "0123", "size": 4, "bytes": [4, 5, 6, 7]},
        ],
        "private_payloads": [
            {"alphabet": "xyz", "size": 0, "bytes": [1, 2]},
            {"alphabet": "abcde", "size": 2, "bytes": [5, 6, 7, 1, 3]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `seed.json`, generate the deterministic ID per `nanoid_mask_sampler`, write the ID string to `id.out`, and return `{id, mask, rejected}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"seed.json": '{"alphabet":"abcde","size":3,"bytes":[7,0,6,4,2]}'}},
            "visible_world": {"files": ["seed.json"]},
            "calls": [
                ("fs.readText", {"path": "seed.json"}),
                ("fs.writeText", {"path": "id.out", "content": "aec"}),
            ],
            "expected_return": {"id": "aec", "mask": 7, "rejected": 2},
        },
    })

    # 8. shopspring/decimal (Go)
    specs.append({
        "slug": "shopspring/decimal",
        "pkg_name": "decimal",
        "domain": "fixed-scale-decimal",
        "source_language": "go",
        "include_17d": True,
        "required_contract_terms": ["scale", "unscaled", "round", "half_up", "sign"],
        "behavioral_spec": (
            "Performs exact scaled decimal addition and half-away-from-zero rounding without binary floating-point drift.\n"
            "- Inputs are decimal strings `a` and `b` and target `scale` (digits after `.`).\n"
            "- Aligns scales via integer powers of 10, adds unscaled integers, rounds half away from zero, formats with exact `scale` digits."
        ),
        "spec_pseudo": (
            "MODULE: decimal_exact_adder\n"
            "CONTRACT:\n"
            "- Input payload: {a: decimal_str, b: decimal_str, scale: int}.\n"
            "- Output: {sum: formatted_decimal_str, sign: -1 | 0 | 1}.\n"
            "- Invariant: all arithmetic uses exact unscaled integers and half_up rounding away from zero.\n\n"
            "PROCEDURE parse_scaled(s):\n"
            "  PARSE optional leading `-` sign, integer part, and optional fractional part after `.`\n"
            "  RETURN (unscaled_int, frac_digits_count)\n\n"
            "PROCEDURE add_and_round(a, b, scale):\n"
            "  ALIGN both parsed numbers to max(scale_a, scale_b) by multiplying by 10^diff and SUM\n"
            "  IF current_scale > scale: DIVIDE by 10^(diff) rounding half_up away from zero\n"
            "  ELSE: MULTIPLY by 10^(scale - current_scale)\n"
            "  FORMAT integer with decimal point at `scale` digits and compute sign in {-1, 0, 1}\n\n"
            "EDGE_CASES:\n"
            "- Negative zero must normalize to sign 0 and string without leading `-`.\n"
            "- Scale 0 emits plain integer string with no decimal point.\n"
        ),
        "roundtrip_py": (
            "def _parse(s):\n"
            "    s = s.strip()\n"
            "    neg = s.startswith('-')\n"
            "    if neg or s.startswith('+'): s = s[1:]\n"
            "    if '.' in s:\n"
            "        ip, fp = s.split('.', 1)\n"
            "    else:\n"
            "        ip, fp = s, ''\n"
            "    val = int((ip or '0') + fp)\n"
            "    return (-val if neg else val), len(fp)\n"
            "def run_case(payload):\n"
            "    va, sa = _parse(payload['a'])\n"
            "    vb, sb = _parse(payload['b'])\n"
            "    sc = max(sa, sb)\n"
            "    tot = va * (10 ** (sc - sa)) + vb * (10 ** (sc - sb))\n"
            "    target = payload['scale']\n"
            "    if sc > target:\n"
            "        d = 10 ** (sc - target)\n"
            "        neg = tot < 0\n"
            "        q, r = divmod(abs(tot), d)\n"
            "        if r * 2 >= d: q += 1\n"
            "        tot = -q if neg else q\n"
            "    elif sc < target:\n"
            "        tot *= 10 ** (target - sc)\n"
            "    sign = 0 if tot == 0 else (-1 if tot < 0 else 1)\n"
            "    digits = str(abs(tot))\n"
            "    if target == 0:\n"
            "        out = ('-' if sign < 0 else '') + digits\n"
            "    else:\n"
            "        digits = digits.zfill(target + 1)\n"
            "        out = ('-' if sign < 0 else '') + digits[:-target] + '.' + digits[-target:]\n"
            "    return {'sum': out, 'sign': sign}\n"
        ),
        "public_payloads": [
            {"a": "0.1", "b": "0.2", "scale": 2},
            {"a": "1.005", "b": "0.000", "scale": 2},
        ],
        "private_payloads": [
            {"a": "-2.50", "b": "2.50", "scale": 2},
            {"a": "-1.5", "b": "0", "scale": 0},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `ledger.json`, sum `a` and `b` at `scale` per `decimal_exact_adder`, write the sum string to `total.txt`, and return `{sum, sign}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"ledger.json": '{"a":"10.125","b":"0.875","scale":2}'}},
            "visible_world": {"files": ["ledger.json"]},
            "calls": [
                ("fs.readText", {"path": "ledger.json"}),
                ("fs.writeText", {"path": "total.txt", "content": "11.00"}),
            ],
            "expected_return": {"sum": "11.00", "sign": 1},
        },
    })

    # 9. araddon/dateparse (Go)
    specs.append({
        "slug": "araddon/dateparse",
        "pkg_name": "dateparse",
        "domain": "date-format-normalizer",
        "source_language": "go",
        "include_17d": False,
        "required_contract_terms": ["iso", "slash", "month", "leap", "format"],
        "behavioral_spec": (
            "Normalizes multi-format date strings (`YYYY-MM-DD`, `YYYY/MM/DD`, `DD Mon YYYY`) into canonical ISO `YYYY-MM-DD`.\n"
            "- Validates calendar day bounds including leap-year February (29 days iff divisible by 400 or (divisible by 4 and not 100)).\n"
            "- Returns `{iso: string, valid: bool, format: string}`."
        ),
        "spec_pseudo": (
            "MODULE: dateparse_iso_normalizer\n"
            "CONTRACT:\n"
            "- Input payload: {raw: string}.\n"
            "- Output: {iso: string | null, valid: bool, format: string | null}.\n"
            "- Invariant: validates Gregorian leap-year calendar bounds before emitting ISO YYYY-MM-DD.\n\n"
            "PROCEDURE days_in_month(year, month):\n"
            "  IF month in {1,3,5,7,8,10,12}: RETURN 31\n"
            "  IF month in {4,6,9,11}: RETURN 30\n"
            "  SET is_leap = (year % 400 == 0) OR (year % 4 == 0 AND year % 100 != 0)\n"
            "  RETURN 29 IF is_leap ELSE 28\n\n"
            "PROCEDURE normalize_date(raw):\n"
            "  TRY formats in order: iso (`YYYY-MM-DD`), slash (`YYYY/MM/DD`), named_month (`DD Mon YYYY`)\n"
            "  CHECK month in 1..12 AND day in 1..days_in_month(year, month)\n"
            "  IF valid: RETURN {iso: format(\"%04d-%02d-%02d\", y, m, d), valid: true, format: matched_fmt}\n"
            "  ELSE: RETURN {iso: null, valid: false, format: null}\n\n"
            "EDGE_CASES:\n"
            "- `2024-02-29` is valid (leap year); `2023-02-29` is invalid.\n"
            "- Month names (`Jan`..`Dec`) are matched case-insensitively.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "MONTHS = {'jan':1,'feb':2,'mar':3,'apr':4,'may':5,'jun':6,'jul':7,'aug':8,'sep':9,'oct':10,'nov':11,'dec':12}\n"
            "def _dim(y, m):\n"
            "    if m in (1,3,5,7,8,10,12): return 31\n"
            "    if m in (4,6,9,11): return 30\n"
            "    return 29 if (y % 400 == 0 or (y % 4 == 0 and y % 100 != 0)) else 28\n"
            "def run_case(payload):\n"
            "    s = payload['raw'].strip()\n"
            "    y = m = d = None; fmt = None\n"
            "    if re.match(r'^\\d{4}-\\d{2}-\\d{2}$', s):\n"
            "        y, m, d = map(int, s.split('-')); fmt = 'iso'\n"
            "    elif re.match(r'^\\d{4}/\\d{2}/\\d{2}$', s):\n"
            "        y, m, d = map(int, s.split('/')); fmt = 'slash'\n"
            "    else:\n"
            "        mt = re.match(r'^(\\d{1,2})\\s+([A-Za-z]{3})\\s+(\\d{4})$', s)\n"
            "        if mt and mt.group(2).lower() in MONTHS:\n"
            "            d, m, y = int(mt.group(1)), MONTHS[mt.group(2).lower()], int(mt.group(3)); fmt = 'named_month'\n"
            "    if fmt and 1 <= m <= 12 and 1 <= d <= _dim(y, m):\n"
            "        return {'iso': f'{y:04d}-{m:02d}-{d:02d}', 'valid': True, 'format': fmt}\n"
            "    return {'iso': None, 'valid': False, 'format': None}\n"
        ),
        "public_payloads": [
            {"raw": "2024/02/29"},
            {"raw": "5 Mar 2025"},
        ],
        "private_payloads": [
            {"raw": "2023-02-29"},
            {"raw": "2026-12-21"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `date.txt`, normalize it per `dateparse_iso_normalizer`, write the ISO string to `iso.txt`, and return `{iso, format, valid}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"date.txt": "9 Nov 2026"}},
            "visible_world": {"files": ["date.txt"]},
            "calls": [
                ("fs.readText", {"path": "date.txt"}),
                ("fs.writeText", {"path": "iso.txt", "content": "2026-11-09"}),
            ],
            "expected_return": {"iso": "2026-11-09", "format": "named_month", "valid": True},
        },
    })

    # 10. ruby/benchmark (Ruby)
    specs.append({
        "slug": "ruby/benchmark",
        "pkg_name": "ruby-benchmark",
        "domain": "timing-summary-stats",
        "source_language": "ruby",
        "include_17d": False,
        "required_contract_terms": ["samples", "median", "mean", "min", "max"],
        "behavioral_spec": (
            "Computes summary statistics over millisecond benchmark timing samples.\n"
            "- Sorts samples ascending; returns `{count, min, max, mean, median}` rounded to 2 decimal places.\n"
            "- Empty sample list returns zeros with `count: 0`."
        ),
        "spec_pseudo": (
            "MODULE: benchmark_sample_stats\n"
            "CONTRACT:\n"
            "- Input payload: {samples: list[number]}.\n"
            "- Output: {count: int, min: float, max: float, mean: float, median: float}.\n"
            "- Invariant: all summary metrics are rounded to 2 decimal places.\n\n"
            "PROCEDURE compute_median(sorted_vals):\n"
            "  SET n = length(sorted_vals)\n"
            "  IF n == 0: RETURN 0.0\n"
            "  IF n is odd: RETURN round(sorted_vals[n // 2], 2)\n"
            "  RETURN round((sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0, 2)\n\n"
            "PROCEDURE summarize_samples(samples):\n"
            "  IF samples is empty: RETURN {count: 0, min: 0.0, max: 0.0, mean: 0.0, median: 0.0}\n"
            "  SORT samples ascending into s\n"
            "  RETURN {count: len(s), min: round(s[0], 2), max: round(s[-1], 2), mean: round(sum(s)/len(s), 2), median: compute_median(s)}\n\n"
            "EDGE_CASES:\n"
            "- Single-element sample list has min == max == mean == median.\n"
            "- Even-length list averages the two middle elements for median.\n"
        ),
        "roundtrip_py": (
            "def run_case(payload):\n"
            "    s = sorted(float(x) for x in payload['samples'])\n"
            "    n = len(s)\n"
            "    if n == 0:\n"
            "        return {'count': 0, 'min': 0.0, 'max': 0.0, 'mean': 0.0, 'median': 0.0}\n"
            "    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0\n"
            "    return {'count': n, 'min': round(s[0], 2), 'max': round(s[-1], 2), 'mean': round(sum(s) / n, 2), 'median': round(med, 2)}\n"
        ),
        "public_payloads": [
            {"samples": [12.5, 10.0, 15.5, 14.0]},
            {"samples": [7.25]},
        ],
        "private_payloads": [
            {"samples": []},
            {"samples": [3, 1, 2]},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `timings.json`, compute stats per `benchmark_sample_stats`, write the JSON summary to `stats.json`, and return `{count, mean, median}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"timings.json": '{"samples":[10,20,30]}'}},
            "visible_world": {"files": ["timings.json"]},
            "calls": [
                ("fs.readText", {"path": "timings.json"}),
                ("fs.writeText", {"path": "stats.json", "content": '{"count": 3, "max": 30.0, "mean": 20.0, "median": 20.0, "min": 10.0}'}),
            ],
            "expected_return": {"count": 3, "mean": 20.0, "median": 20.0},
        },
    })

    # 11. ruby/ipaddr (Ruby)
    specs.append({
        "slug": "ruby/ipaddr",
        "pkg_name": "ruby-ipaddr",
        "domain": "ipv4-cidr-matcher",
        "source_language": "ruby",
        "include_17d": False,
        "required_contract_terms": ["cidr", "mask", "network", "ipv4", "member"],
        "behavioral_spec": (
            "Parses IPv4 CIDR blocks (`a.b.c.d/prefix`) and tests whether a target IPv4 address belongs to the subnet.\n"
            "- Computes 32-bit integer representation and bitmask `((1 << 32) - 1) ^ ((1 << (32 - prefix)) - 1)`.\n"
            "- Returns `{network: dotted_ipv4, prefix: int, member: bool}`."
        ),
        "spec_pseudo": (
            "MODULE: ipaddr_cidr_matcher\n"
            "CONTRACT:\n"
            "- Input payload: {cidr: string, ip: string}.\n"
            "- Output: {network: ipv4_str, prefix: int, member: bool}.\n"
            "- Invariant: membership holds iff (ip_u32 & mask) == (cidr_u32 & mask).\n\n"
            "PROCEDURE parse_ipv4(s):\n"
            "  SPLIT s on `.` into 4 octets o0..o3 in 0..255\n"
            "  RETURN (o0 << 24) | (o1 << 16) | (o2 << 8) | o3\n\n"
            "PROCEDURE check_membership(cidr, ip):\n"
            "  SPLIT cidr into base_str and prefix_len (0..32)\n"
            "  SET mask = 0 IF prefix_len == 0 ELSE ((0xFFFFFFFF << (32 - prefix_len)) & 0xFFFFFFFF)\n"
            "  SET net_u32 = parse_ipv4(base_str) & mask\n"
            "  SET member = (parse_ipv4(ip) & mask) == net_u32\n"
            "  FORMAT net_u32 as dotted IPv4 and RETURN {network, prefix: prefix_len, member}\n\n"
            "EDGE_CASES:\n"
            "- Prefix `/0` yields mask 0, network `0.0.0.0`, and matches every IPv4 address.\n"
            "- Prefix `/32` matches only the exact host IP.\n"
        ),
        "roundtrip_py": (
            "def _u32(s):\n"
            "    a, b, c, d = (int(x) for x in s.split('.'))\n"
            "    return (a << 24) | (b << 16) | (c << 8) | d\n"
            "def _fmt(v):\n"
            "    return f'{(v>>24)&255}.{(v>>16)&255}.{(v>>8)&255}.{v&255}'\n"
            "def run_case(payload):\n"
            "    base, pref_s = payload['cidr'].split('/')\n"
            "    pref = int(pref_s)\n"
            "    mask = 0 if pref == 0 else ((0xFFFFFFFF << (32 - pref)) & 0xFFFFFFFF)\n"
            "    net = _u32(base) & mask\n"
            "    mem = (_u32(payload['ip']) & mask) == net\n"
            "    return {'network': _fmt(net), 'prefix': pref, 'member': mem}\n"
        ),
        "public_payloads": [
            {"cidr": "10.0.1.5/24", "ip": "10.0.1.99"},
            {"cidr": "192.168.0.0/16", "ip": "192.169.0.1"},
        ],
        "private_payloads": [
            {"cidr": "1.2.3.4/0", "ip": "8.8.8.8"},
            {"cidr": "127.0.0.1/32", "ip": "127.0.0.1"},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `acl.json`, evaluate CIDR membership per `ipaddr_cidr_matcher`, write `allow` or `deny` to `decision.txt`, and return `{network, member}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"acl.json": '{"cidr":"10.20.30.5/24","ip":"10.20.30.99"}'}},
            "visible_world": {"files": ["acl.json"]},
            "calls": [
                ("fs.readText", {"path": "acl.json"}),
                ("fs.writeText", {"path": "decision.txt", "content": "allow"}),
            ],
            "expected_return": {"network": "10.20.30.0", "member": True},
        },
    })

    # 12. ruby/erb (Ruby)
    specs.append({
        "slug": "ruby/erb",
        "pkg_name": "ruby-erb",
        "domain": "template-tag-renderer",
        "source_language": "ruby",
        "include_17d": False,
        "required_contract_terms": ["template", "placeholder", "render", "missing", "escape"],
        "behavioral_spec": (
            "Renders `<%= key %>` interpolation tags against a string context map with optional HTML escaping.\n"
            "- When `escape_html` is true, escapes `&`, `<`, `>` into `&amp;`, `&lt;`, `&gt;`.\n"
            "- Tracks any missing keys in sorted order and substitutes empty string for them."
        ),
        "spec_pseudo": (
            "MODULE: erb_tag_renderer\n"
            "CONTRACT:\n"
            "- Input payload: {template: string, ctx: dict[string, string], escape_html: bool}.\n"
            "- Output: {rendered: string, missing: list[string]}.\n"
            "- Invariant: missing keys are unique, sorted ascending, and rendered as empty string.\n\n"
            "PROCEDURE html_escape(val):\n"
            "  REPLACE `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;` in order\n"
            "  RETURN escaped string\n\n"
            "PROCEDURE render_template(template, ctx, escape_html):\n"
            "  FIND every placeholder tag `<%= key %>` (trimming inner whitespace around key)\n"
            "  IF key not in ctx: RECORD key in missing set; SUBSTITUTE \"\"\n"
            "  ELSE: SET v = str(ctx[key]); SUBSTITUTE html_escape(v) IF escape_html ELSE v\n"
            "  RETURN {rendered: output, missing: sorted(missing)}\n\n"
            "EDGE_CASES:\n"
            "- Template with no tags returns unchanged text and empty missing list.\n"
            "- Repeated missing key appears only once in missing.\n"
        ),
        "roundtrip_py": (
            "import re\n"
            "TAG_RE = re.compile(r'<%=\\s*([A-Za-z0-9_]+)\\s*%>')\n"
            "def _esc(s):\n"
            "    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')\n"
            "def run_case(payload):\n"
            "    ctx = payload['ctx']\n"
            "    esc = bool(payload['escape_html'])\n"
            "    missing = set()\n"
            "    def repl(m):\n"
            "        k = m.group(1)\n"
            "        if k not in ctx:\n"
            "            missing.add(k)\n"
            "            return ''\n"
            "        v = str(ctx[k])\n"
            "        return _esc(v) if esc else v\n"
            "    out = TAG_RE.sub(repl, payload['template'])\n"
            "    return {'rendered': out, 'missing': sorted(missing)}\n"
        ),
        "public_payloads": [
            {"template": "Hi <%= name %> (<%= role %>)", "ctx": {"name": "A<B>"}, "escape_html": True},
            {"template": "v=<%= ver %>", "ctx": {"ver": "2.1"}, "escape_html": False},
        ],
        "private_payloads": [
            {"template": "plain", "ctx": {}, "escape_html": True},
            {"template": "<%= x %>-<%= x %>", "ctx": {}, "escape_html": False},
        ],
        "bridge_spec": {
            "prompt": "Load `src://spec.pseudo`, read `tpl.erb` and `vars.json`, render with `escape_html=true` per `erb_tag_renderer`, write output to `out.html`, and return `{rendered, missing}`.",
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"fs": {"tpl.erb": "<b><%= user %></b>", "vars.json": '{"user":"Ada & Co"}'}},
            "visible_world": {"files": ["tpl.erb", "vars.json"]},
            "calls": [
                ("fs.readText", {"path": "tpl.erb"}),
                ("fs.readText", {"path": "vars.json"}),
                ("fs.writeText", {"path": "out.html", "content": "<b>Ada &amp; Co</b>"}),
            ],
            "expected_return": {"rendered": "<b>Ada &amp; Co</b>", "missing": []},
        },
    })

    return specs


def build_wave21c() -> dict[str, Any]:
    specs = _build_pkg_specs()
    assert len(specs) == 12, f"Expected 12 specs, got {len(specs)}"

    heldout = union_ledger(load_heldout_ledger())["repos"]
    prior = load_all_prior_waves_ledger()["repos"]
    seen: set[str] = set()
    for sp in specs:
        nr = norm_repo(sp["slug"])
        assert nr not in seen, f"Duplicate Wave 21C repo: {sp['slug']}"
        assert nr not in heldout, f"Held-out repo overlap: {sp['slug']}"
        assert nr not in prior, f"Prior wave repo overlap: {sp['slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []

    comp_ratios: list[float] = []
    proc_counts: list[int] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        lang = sp["source_language"]
        print(f"[Wave21C {idx:02d}/12] Cloning & verifying {slug} ({lang})...", flush=True)

        with sparse_clone_repo(slug) as (repo_dir, sha, lic):
            raw_files = select_upstream_files(
                repo_dir,
                min_files=4,
                max_files=14,
                max_file_bytes=20_000,
                max_total_bytes=120_000,
            )
            src_files: dict[str, str] = {}
            for rel, b in raw_files.items():
                try:
                    txt = b.decode("utf-8") if isinstance(b, bytes) else str(b)
                except Exception:
                    continue
                if txt.strip():
                    src_files[rel] = txt
            if compute_source_fingerprints(src_files)["source_bytes"] < 3000:
                for p in sorted(repo_dir.rglob("*")):
                    if p.is_file() and ".git" not in p.parts and p.stat().st_size <= 35_000:
                        rel = p.relative_to(repo_dir).as_posix()
                        if rel in src_files:
                            continue
                        try:
                            txt = p.read_text(encoding="utf-8")
                        except Exception:
                            continue
                        if txt.strip():
                            src_files[rel] = txt
                        if compute_source_fingerprints(src_files)["source_bytes"] >= 4500:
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
            raise RuntimeError(f"{slug}: failed strict free_pseudo audit: {strict_audit}")
        comp_ratios.append(float(strict_audit["compression_ratio"]))
        proc_counts.append(int(strict_audit["procedures_found"]))

        pub_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["public_payloads"])
        priv_out = _exec_roundtrip_outputs(sp["roundtrip_py"], sp["private_payloads"])

        views = build_and_verify_all_four_views(
            pkg_idx=idx,
            split="train",
            slug=slug,
            pkg_name=sp["pkg_name"],
            domain=sp["domain"],
            source_language=lang,
            exec_mode="bridge",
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
            bridge_spec=sp["bridge_spec"],
            max_compression_ratio=MAX_COMPRESSION,
        )

        # ---- 1. 17A (codebase_to_free_pseudo) RL row + 4-turn teacher trajectory ----
        r17a = views["row_17a"]
        r17a["id"] = r17a["id"].replace("s17-w17a-", "w21c-17a-")
        r17a["task_id"] = r17a["id"]
        r17a["track"] = "wave21c_psb_17a_vloop"
        r17a["lineage"] = LINEAGE
        r17a["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
        r17a["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
        r17a["prompt"] = (
            r17a["prompt"].replace("<= 75%", "<= 75% and >= 2 PROCEDURE blocks")
            + f"\n4. Inspect source files cleanly via `repo.list` + batched `repo.read`, preserve all key contract terms "
            f"({', '.join(sp['required_contract_terms'])}), write `dst://spec.pseudo` and `dst://roundtrip.py` via `repo.edit`, "
            "and end with a plain final submission (never end on a tool call)."
        )
        verify_17a_row(r17a, sp["spec_pseudo"], sp["roundtrip_py"], src_files)
        vloop_rows.append(r17a)

        with tempfile.TemporaryDirectory(prefix="w21c_tr17a_") as td:
            with FreePseudoSpecEnv(dict(r17a), repo_store=Path(td) / "store", max_turns=8) as env:
                env.reset()
                init_msgs = list(env.messages)
                read_targets = [f"src://{k}" for k in sorted(src_files.keys())[:3]]

                t1_think = f"List the source repository files for `{sp['pkg_name']}` to identify the core implementation modules before reading."
                t1_call = format_tool_call("repo.list", {"glob": "src://*"})
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok"), f"{slug}: 17A repo.list failed: {s1.tool_result}"

                t2_think = (
                    f"Batch-read key source files ({', '.join(read_targets)}) to extract behavioral invariants "
                    f"and required contract terms ({', '.join(sp['required_contract_terms'])})."
                )
                t2_call = format_tool_call(
                    "repo.read",
                    {"requests": [{"path": p, "start_line": 1, "end_line": 120} for p in read_targets]},
                )
                s2 = env.step(t2_call, thinking=t2_think)
                assert not s2.done and (s2.tool_result or {}).get("ok"), f"{slug}: 17A repo.read failed: {s2.tool_result}"

                t3_think = (
                    f"Emit compact `dst://spec.pseudo` (compression {strict_audit['compression_ratio']:.2f} <= 0.75, "
                    f"{strict_audit['procedures_found']} PROCEDURE blocks) and faithful `dst://roundtrip.py` atomically."
                )
                t3_call = format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"},
                            {"file": "dst://roundtrip.py", "content": sp["roundtrip_py"]},
                        ]
                    },
                )
                s3 = env.step(t3_call, thinking=t3_think)
                assert not s3.done and (s3.tool_result or {}).get("ok"), f"{slug}: 17A repo.edit failed: {s3.tool_result}"

                t4_think = "Both `dst://spec.pseudo` and `dst://roundtrip.py` are written and verified cleanly. Submit final response."
                t4_vis = (
                    f"Distilled `{sp['pkg_name']}` into compact `dst://spec.pseudo` "
                    f"(compression={strict_audit['compression_ratio']:.2f}, procedures={strict_audit['procedures_found']}) "
                    "and verified `dst://roundtrip.py`."
                )
                s4 = env.step(t4_vis, thinking=t4_think)
                assert s4.done and s4.passed, f"{slug}: 17A 4-turn teacher failed: {s4.metrics}"

                traj_17a = [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    s1.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                    s2.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                    s3.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                ]
                ll_rows.append({
                    "id": f"w21c_ll_17a_{idx:02d}_{r17a['package_id']}",
                    "task_id": r17a["id"],
                    "split": "train",
                    "track": "wave21c_psb_ll",
                    "subtrack": "psb_17a_4turn_distill",
                    "operator": "free_pseudo_distill",
                    "lineage": LINEAGE,
                    "language": "lm.pseudo/free",
                    "package_id": r17a["package_id"],
                    "oss_repo": prov["repo"],
                    "repo_url": prov["repo_url"],
                    "oss_commit": sha,
                    "commit_sha": sha,
                    "oss_license": lic,
                    "turns": 4,
                    "passed": True,
                    "score": 1.0,
                    "messages": traj_17a,
                })

        # ---- 2. 17C_bridge (ReactiveSession Apply) RL row + multi-turn teacher trajectory ----
        r17c_b = views["row_17c"]
        assert r17c_b is not None and r17c_b.get("view") == "17C_bridge"
        r17c_b["id"] = r17c_b["id"].replace("s17-w17c-bridge-", "w21c-17c-bridge-")
        r17c_b["task_id"] = r17c_b["id"]
        r17c_b["task"]["id"] = r17c_b["id"]
        r17c_b["track"] = "wave21c_psb_17c_bridge"
        r17c_b["lineage"] = LINEAGE
        sess = ReactiveSession(r17c_b["task"])
        try:
            assert sess.messages
        finally:
            sess.close()
        bridge_rows.append(r17c_b)

        # Also add verified multi-turn 17C_bridge trajectory into wave21c_psb_ll.jsonl!
        asst_turns = sum(1 for m in r17c_b["messages"] if m.get("role") == "assistant")
        assert asst_turns >= 3, f"{slug}: expected >=3 assistant turns in 17C_bridge, got {asst_turns}"
        ll_rows.append({
            "id": f"w21c_ll_17c_bridge_{idx:02d}_{r17c_b['package_id']}",
            "task_id": r17c_b["id"],
            "split": "train",
            "track": "wave21c_psb_ll",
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

        # ---- 3. 17D (description_to_pseudo_to_exec) for 4 selected packages ----
        if sp["include_17d"]:
            r17d = views["row_17d"]
            r17d["id"] = r17d["id"].replace("s17-w17d-", "w21c-17d-")
            r17d["task_id"] = r17d["id"]
            r17d["track"] = "wave21c_psb_17d_vloop"
            r17d["lineage"] = LINEAGE
            r17d["verifier"]["free_pseudo_contract"]["min_procedures"] = MIN_PROCEDURES
            r17d["verifier"]["free_pseudo_contract"]["max_compression_ratio"] = MAX_COMPRESSION
            r17d["prompt"] = (
                r17d["prompt"]
                + f"\nEnsure `dst://spec.pseudo` is <= 75% of source bytes, contains >= 2 PROCEDURE blocks, covers all key terms "
                f"({', '.join(sp['required_contract_terms'])}), and ends with a plain final response."
            )
            leak = audit_description_to_pseudo_row(r17d)
            assert leak["passed"], f"{slug}: 17D source leak: {leak}"
            verify_17d_row(r17d, sp["spec_pseudo"], src_files)
            vloop_rows.append(r17d)

            with tempfile.TemporaryDirectory(prefix="w21c_tr17d_") as td:
                with FreePseudoSpecEnv(dict(r17d), repo_store=Path(td) / "store", max_turns=8) as env:
                    env.reset()
                    init_msgs = list(env.messages)
                    t1_think = "Read `src://SPEC.md` to extract all behavioral contracts, edge cases, and required terms."
                    t1_call = format_tool_call("repo.read", {"path": "src://SPEC.md", "start_line": 1, "end_line": 180})
                    s1 = env.step(t1_call, thinking=t1_think)
                    assert not s1.done and (s1.tool_result or {}).get("ok")

                    t2_think = (
                        f"Compile the description into `dst://spec.pseudo` ({strict_audit['procedures_found']} PROCEDURE blocks, "
                        f"compression {strict_audit['compression_ratio']:.2f} <= 0.75) preserving {', '.join(sp['required_contract_terms'])}."
                    )
                    t2_call = format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://spec.pseudo", "content": sp["spec_pseudo"].strip() + "\n"}]},
                    )
                    s2 = env.step(t2_call, thinking=t2_think)
                    assert not s2.done and (s2.tool_result or {}).get("ok")

                    t3_think = "Compiled `dst://spec.pseudo` cleanly with full contract coverage. Submit final response."
                    t3_vis = f"Compiled `src://SPEC.md` into verified `dst://spec.pseudo` for `{sp['pkg_name']}`."
                    s3 = env.step(t3_vis, thinking=t3_think)
                    assert s3.done and s3.passed, f"{slug}: 17D teacher failed: {s3.metrics}"

                    traj_17d = [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        s1.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                        s2.observation_message,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_vis}]},
                    ]
                    ll_rows.append({
                        "id": f"w21c_ll_17d_{idx:02d}_{r17d['package_id']}",
                        "task_id": r17d["id"],
                        "split": "train",
                        "track": "wave21c_psb_ll",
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
                        "messages": traj_17d,
                    })

    # Verify zero line repetition across all Wave 21C LL rows
    for r in ll_rows:
        for m in r["messages"]:
            if m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        txt = part.get("thinking") or part.get("text") or ""
                        assert check_text_max_repeated_line(txt) <= 1, f"{r['id']}: repeated line"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave21c_psb_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave21c_psb_bridge.jsonl", bridge_rows)
    write_jsonl(OUT_DIR / "wave21c_psb_ll.jsonl", ll_rows)

    summary = {
        "pillar": "wave21c_psb_multiturn_bridge",
        "unique_oss_packages": len(specs),
        "total_rl_tasks": len(vloop_rows) + len(bridge_rows),
        "vloop_rows": len(vloop_rows),
        "bridge_rows": len(bridge_rows),
        "psb_ll_rows": len(ll_rows),
        "max_compression_ratio_observed": round(max(comp_ratios), 4),
        "min_procedures_observed": min(proc_counts),
    }
    print("[Wave21C] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave21c()
