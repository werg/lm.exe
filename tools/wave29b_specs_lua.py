#!/usr/bin/env python3
"""Wave 29B Lua 5.4 Real-OSS Function-Boundary Task Catalog (30 Train / 9 Eval).

Strictly repo-disjoint:
  Train (10 repos x 3 = 30):
    1. philanc/plc                   (plc/checksum.lua, plc/base58.lua, plc/base64.lua, plc/rc4.lua)
    2. rxi/json.lua                  (json.lua)
    3. rxi/lume                      (lume.lua)
    4. kikito/semver.lua             (semver.lua)
    5. kikito/inspect.lua            (inspect.lua)
    6. bakpakin/binser               (binser.lua)
    7. leafo/etlua                   (etlua.lua)
    8. kyleconroy/lua-state-machine  (statemachine.lua)
    9. Tieske/date                   (src/date.lua)
   10. Yonaba/Jumper                 (jumper/core/bheap.lua)

  Eval (4 repos: 3 + 2 + 2 + 2 = 9):
    1. LuaDist/dkjson                (dkjson.lua)
    2. mpeterv/argparse              (src/argparse.lua)
    3. kikito/router.lua             (router.lua)
    4. lunarmodules/Penlight         (lua/pl/stringx.lua, lua/pl/tablex.lua)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

OSS_ROOT = Path("/tmp/wave29b_oss_repos")


@dataclass
class LuaTaskSpec:
    task_id: str
    split: str
    oss_repo: str
    family: str
    description: str
    repo_files: list[str]
    fn_patterns: dict[str, str]    # canonical_name -> regex matching `function` line
    setup_code: str
    run_code: str
    prompt_files: list[str] | None = None


def repo_dir_for(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def load_lua_files(spec: LuaTaskSpec) -> dict[str, str]:
    rdir = repo_dir_for(spec.oss_repo)
    files: dict[str, str] = {}
    for rel in spec.repo_files:
        p = rdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Lua OSS file {p}")
        files[rel] = p.read_text(encoding="utf-8", errors="replace")
    return files


def get_lua_specs() -> list[LuaTaskSpec]:
    specs: list[LuaTaskSpec] = []

    # ------------------------------------------------------------------
    # TRAIN REPO 1: philanc/plc (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-plc-checksum",
        split="train",
        oss_repo="philanc/plc",
        family="lua-plc-crypto",
        description="philanc/plc adler32 and crc32 checksum boundaries across inputs",
        repo_files=["plc/checksum.lua"],
        fn_patterns={
            "adler32": r"local function adler32\(",
            "crc32_nt": r"local function crc32_nt\(",
            "crc32": r"local function crc32\(",
        },
        setup_code='local cs = require("plc.checksum")',
        run_code=(
            'local a1 = cs.adler32("abc")\n'
            'local a2 = cs.adler32("12345")\n'
            'local c1 = cs.crc32_nt("abc")\n'
            'local c2 = cs.crc32("12345")\n'
            'return {a1, a2, c1, c2}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-plc-base58-b64",
        split="train",
        oss_repo="philanc/plc",
        family="lua-plc-encoding",
        description="philanc/plc Base58 and Base64 encode/decode roundtrip boundaries",
        repo_files=["plc/base58.lua", "plc/base64.lua"],
        fn_patterns={
            "b58_encode": r"base58.lua::local function encode\(",
            "b58_decode": r"base58.lua::local function decode\(",
            "b64_encode": r"base64.lua::local function encode\(",
            "b64_decode": r"base64.lua::local function decode\(",
        },
        setup_code='local b58 = require("plc.base58")\nlocal b64 = require("plc.base64")',
        run_code=(
            'local e58 = b58.encode("Lua54")\n'
            'local d58 = b58.decode(e58)\n'
            'local e64 = b64.encode(d58 .. "!")\n'
            'local d64 = b64.decode(e64)\n'
            'return {e58, e64, d64}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-plc-rc4",
        split="train",
        oss_repo="philanc/plc",
        family="lua-plc-rc4",
        description="philanc/plc RC4 keysched, step, and rc4raw boundaries on 3-byte plaintext",
        repo_files=["plc/rc4.lua"],
        fn_patterns={
            "keysched": r"local function keysched\(",
            "step": r"local function step\(",
            "rc4raw": r"local function rc4raw\(",
            "rc4": r"local function rc4\(",
        },
        setup_code='local rc4 = require("plc.rc4")',
        run_code=(
            'local key = "0123456789abcdef"\n'
            'local ct = rc4.rc4(key, "Hi!", 0)\n'
            'local pt = rc4.rc4(key, ct, 0)\n'
            'return {string.byte(ct, 1), string.byte(ct, 2), string.byte(ct, 3), pt}'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 2: rxi/json.lua (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-rxijson-decode-obj",
        split="train",
        oss_repo="rxi/json.lua",
        family="lua-rxi-json",
        description="rxi/json.lua recursive decode of JSON object with nested array and bool",
        repo_files=["json.lua"],
        fn_patterns={
            "parse_string": r"local function parse_string\(",
            "parse_number": r"local function parse_number\(",
            "parse_literal": r"local function parse_literal\(",
            "parse_array": r"local function parse_array\(",
            "parse_object": r"local function parse_object\(",
            "decode": r"function json\.decode\(",
        },
        setup_code='local json = require("json")',
        run_code='return json.decode(\'{"ok":true,"xs":[10,20]}\')',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-rxijson-decode-esc",
        split="train",
        oss_repo="rxi/json.lua",
        family="lua-rxi-json",
        description="rxi/json.lua decode of array with unicode escape, bool, and negative number",
        repo_files=["json.lua"],
        fn_patterns={
            "codepoint_to_utf8": r"local function codepoint_to_utf8\(",
            "parse_unicode_escape": r"local function parse_unicode_escape\(",
            "parse_string": r"local function parse_string\(",
            "parse_number": r"local function parse_number\(",
            "parse_literal": r"local function parse_literal\(",
            "parse_array": r"local function parse_array\(",
            "decode": r"function json\.decode\(",
        },
        setup_code='local json = require("json")',
        run_code='return json.decode([==[["\\u0041\\u00e9",-7,false]]==])',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-rxijson-encode-arr",
        split="train",
        oss_repo="rxi/json.lua",
        family="lua-rxi-json",
        description="rxi/json.lua recursive encode of deterministic nested array and single-key objects",
        repo_files=["json.lua"],
        fn_patterns={
            "encode_string": r"local function encode_string\(",
            "encode_number": r"local function encode_number\(",
            "encode_table": r"local function encode_table\(",
            "encode": r"function json\.encode\(",
        },
        setup_code='local json = require("json")',
        run_code='return json.encode({{k = "hi"}, {1, 2}, "end"})',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 3: rxi/lume (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-lume-math",
        split="train",
        oss_repo="rxi/lume",
        family="lua-rxi-lume",
        description="rxi/lume clamp, lerp, smooth, round, and sign numeric helper pipeline",
        repo_files=["lume.lua"],
        fn_patterns={
            "clamp": r"function lume\.clamp\(",
            "round": r"function lume\.round\(",
            "sign": r"function lume\.sign\(",
            "lerp": r"function lume\.lerp\(",
            "smooth": r"function lume\.smooth\(",
            "pingpong": r"function lume\.pingpong\(",
        },
        setup_code='local lume = require("lume")',
        run_code=(
            'local a = lume.clamp(15, 0, 10)\n'
            'local b = lume.lerp(a, 30, 0.25)\n'
            'local c = lume.smooth(0, 100, 0.5)\n'
            'local d = lume.round(b + c, 1)\n'
            'local e = lume.pingpong(1.25)\n'
            'local f = lume.sign(-42)\n'
            'return {a, b, c, d, e, f}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-lume-strings",
        split="train",
        oss_repo="rxi/lume",
        family="lua-rxi-lume",
        description="rxi/lume split, trim, wordwrap, and format string pipeline",
        repo_files=["lume.lua"],
        fn_patterns={
            "trim": r"function lume\.trim\(",
            "split": r"function lume\.split\(",
            "format": r"function lume\.format\(",
            "count": r"function lume\.count\(",
        },
        setup_code='local lume = require("lume")',
        run_code=(
            'local s = lume.trim("  alpha, beta, gamma  ")\n'
            'local parts = lume.split(s, ",")\n'
            'local p1 = lume.trim(parts[2])\n'
            'local n = lume.count(parts)\n'
            'local out = lume.format("{1}:{2}", {p1, n})\n'
            'return out'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-lume-array",
        split="train",
        oss_repo="rxi/lume",
        family="lua-rxi-lume",
        description="rxi/lume sort, slice, concat, and reduce array operations",
        repo_files=["lume.lua"],
        fn_patterns={
            "sort": r"function lume\.sort\(",
            "slice": r"function lume\.slice\(",
            "concat": r"function lume\.concat\(",
            "unique": r"function lume\.unique\(",
        },
        setup_code='local lume = require("lume")',
        run_code=(
            'local a = lume.sort({9, 2, 7, 2, 5})\n'
            'local u = lume.unique(a)\n'
            'local sl = lume.slice(u, 2, 4)\n'
            'local joined = lume.concat(sl, {10, 11})\n'
            'return joined'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 4: kikito/semver.lua (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-semver-parse",
        split="train",
        oss_repo="kikito/semver.lua",
        family="lua-kikito-semver",
        description="kikito/semver.lua parsing prerelease and build metadata boundaries",
        repo_files=["semver.lua"],
        fn_patterns={
            "splitByDot": r"local function splitByDot\(",
            "parsePrerelease": r"local function parsePrerelease\(",
            "parseBuild": r"local function parseBuild\(",
            "parsePrereleaseAndBuild": r"local function parsePrereleaseAndBuild\(",
            "parseVersion": r"local function parseVersion\(",
        },
        setup_code='local semver = require("semver")',
        run_code=(
            'local v = semver("2.4.1-beta.3+exp.9")\n'
            'return {v.major, v.minor, v.patch, v.prerelease, v.build}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-semver-compare",
        split="train",
        oss_repo="kikito/semver.lua",
        family="lua-kikito-semver",
        description="kikito/semver.lua prerelease ordering and comparison helper boundaries",
        repo_files=["semver.lua"],
        fn_patterns={
            "splitByDot": r"local function splitByDot\(",
            "compare": r"local function compare\(",
            "compareIds": r"local function compareIds\(",
            "smallerPrerelease": r"local function smallerPrerelease\(",
        },
        setup_code='local semver = require("semver")',
        run_code=(
            'local v1 = semver("1.0.0-alpha.2")\n'
            'local v2 = semver("1.0.0-alpha.10")\n'
            'local v3 = semver("1.0.0-beta.1")\n'
            'return {v1 < v2, v2 < v3, v3 < v1}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-semver-bump",
        split="train",
        oss_repo="kikito/semver.lua",
        family="lua-kikito-semver",
        description="kikito/semver.lua nextPatch, nextMinor, nextMajor, and compatibility (^)",
        repo_files=["semver.lua"],
        fn_patterns={
            "nextPatch": r"function methods:nextPatch\(",
            "nextMinor": r"function methods:nextMinor\(",
            "nextMajor": r"function methods:nextMajor\(",
            "__pow": r"function mt:__pow\(",
        },
        setup_code='local semver = require("semver")',
        run_code=(
            'local v = semver("1.2.3")\n'
            'local p = v:nextPatch()\n'
            'local m = p:nextMinor()\n'
            'local M = m:nextMajor()\n'
            'return {tostring(p), tostring(m), tostring(M), m ^ v, M ^ v}'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 5: kikito/inspect.lua (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-inspect-basic",
        split="train",
        oss_repo="kikito/inspect.lua",
        family="lua-kikito-inspect",
        description="kikito/inspect.lua quoting, escaping, identifier check, and key sorting",
        repo_files=["inspect.lua"],
        fn_patterns={
            "smartQuote": r"local function smartQuote\(",
            "escape": r"local function escape\(",
            "isIdentifier": r"local function isIdentifier\(",
            "getKeys": r"local function getKeys\(",
        },
        setup_code='local inspect = require("inspect")',
        run_code='return inspect({b = "hi", a = 42})',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-inspect-nested",
        split="train",
        oss_repo="kikito/inspect.lua",
        family="lua-kikito-inspect",
        description="kikito/inspect.lua nested array and reserved-keyword key formatting",
        repo_files=["inspect.lua"],
        fn_patterns={
            "smartQuote": r"local function smartQuote\(",
            "isIdentifier": r"local function isIdentifier\(",
            "isSequenceKey": r"local function isSequenceKey\(",
            "getKeys": r"local function getKeys\(",
        },
        setup_code='local inspect = require("inspect")',
        run_code='return inspect({10, 20, ["end"] = "ok"})',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-inspect-cycle",
        split="train",
        oss_repo="kikito/inspect.lua",
        family="lua-kikito-inspect",
        description="kikito/inspect.lua cycle detection and path formatting boundaries",
        repo_files=["inspect.lua"],
        fn_patterns={
            "countCycles": r"local function countCycles\(",
            "getKeys": r"local function getKeys\(",
            "isIdentifier": r"local function isIdentifier\(",
            "smartQuote": r"local function smartQuote\(",
        },
        setup_code='local inspect = require("inspect")',
        run_code=(
            'local t = {x = 1}\n'
            't.self = t\n'
            'return inspect(t)'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 6: bakpakin/binser (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-binser-nums",
        split="train",
        oss_repo="bakpakin/binser",
        family="lua-bakpakin-binser",
        description="bakpakin/binser integer/float binary encoding and decoding roundtrip",
        repo_files=["binser.lua"],
        fn_patterns={
            "number_to_str": r"local function number_to_str\(",
            "number_from_str": r"local function number_from_str\(",
            "serialize": r"local function serialize\(",
            "deserialize": r"local function deserialize\(",
        },
        setup_code='local binser = require("binser")',
        run_code=(
            'local raw = binser.serialize(0, 42, -7, 1024)\n'
            'local r, n = binser.deserialize(raw)\n'
            'return {n, r[1], r[2], r[3], r[4]}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-binser-array",
        split="train",
        oss_repo="bakpakin/binser",
        family="lua-bakpakin-binser",
        description="bakpakin/binser array with strings, booleans, and ints roundtrip",
        repo_files=["binser.lua"],
        fn_patterns={
            "type_number": r"function types\.number\(",
            "type_boolean": r"function types\.boolean\(",
            "type_string": r"function types\.string\(",
            "serialize": r"local function serialize\(",
            "deserialize": r"local function deserialize\(",
        },
        setup_code='local binser = require("binser")',
        run_code=(
            'local raw = binser.serialize({true, "abc", 99, false})\n'
            'local r = binser.deserialize(raw)\n'
            'return r[1]'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-binser-nested",
        split="train",
        oss_repo="bakpakin/binser",
        family="lua-bakpakin-binser",
        description="bakpakin/binser nested table serialization and deserialization",
        repo_files=["binser.lua"],
        fn_patterns={
            "type_number": r"function types\.number\(",
            "type_string": r"function types\.string\(",
            "serialize": r"local function serialize\(",
            "deserialize": r"local function deserialize\(",
        },
        setup_code='local binser = require("binser")',
        run_code=(
            'local raw = binser.serialize({{1, "x"}, {2, "y"}})\n'
            'local r = binser.deserialize(raw)\n'
            'return {r[1][1][2], r[1][2][1], #raw}'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 7: leafo/etlua (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-etlua-escape",
        split="train",
        oss_repo="leafo/etlua",
        family="lua-leafo-etlua",
        description="leafo/etlua template rendering with HTML escaping and compiler boundaries",
        repo_files=["etlua.lua"],
        fn_patterns={
            "html_escape": r"html_escape = function\(",
            "compile_chunks": r"compile_chunks = function\(",
            "chunks_to_lua": r"chunks_to_lua = function\(",
            "compile_to_lua": r"compile_to_lua = function\(",
            "render": r"^\s*render = function\(str,",
        },
        setup_code='local etlua = require("etlua")',
        run_code=(
            'local out = etlua.render("<b><%= a %> & <%= b %></b>", {a = "<x>", b = "y"})\n'
            'return out'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-etlua-loop",
        split="train",
        oss_repo="leafo/etlua",
        family="lua-leafo-etlua",
        description="leafo/etlua template loop rendering tracing html_escape and compiler steps",
        repo_files=["etlua.lua"],
        fn_patterns={
            "html_escape": r"html_escape = function\(",
            "compile_chunks": r"compile_chunks = function\(",
            "compile_to_lua": r"compile_to_lua = function\(",
            "render": r"^\s*render = function\(str,",
        },
        setup_code='local etlua = require("etlua")',
        run_code=(
            'local tpl = "<% for i=1,3 do %>[<%= i %>]<% end %>"\n'
            'return etlua.render(tpl, {})'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-etlua-lines",
        split="train",
        oss_repo="leafo/etlua",
        family="lua-leafo-etlua",
        description="leafo/etlua multi-line conditional template with raw and escaped tags",
        repo_files=["etlua.lua"],
        fn_patterns={
            "html_escape": r"html_escape = function\(",
            "compile_chunks": r"compile_chunks = function\(",
            "chunks_to_lua": r"chunks_to_lua = function\(",
            "increment": r"increment = function\(",
        },
        setup_code='local etlua = require("etlua")',
        run_code=(
            'local tpl = "<%- head %>:<%= body %>"\n'
            'return etlua.render(tpl, {head = "<i>ok</i>", body = "1<2"})'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 8: kyleconroy/lua-state-machine (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-fsm-traffic",
        split="train",
        oss_repo="kyleconroy/lua-state-machine",
        family="lua-kyleconroy-fsm",
        description="lua-state-machine traffic light transitions tracing can/is/transition boundaries",
        repo_files=["statemachine.lua"],
        fn_patterns={
            "is": r"function machine:is\(",
            "can": r"function machine:can\(",
            "cannot": r"function machine:cannot\(",
            "transition": r"local function transition\(",
        },
        setup_code=(
            'local machine = require("statemachine")\n'
            'fsm = machine.create({\n'
            '  initial = "green",\n'
            '  events = {\n'
            '    { name = "warn",  from = "green",  to = "yellow" },\n'
            '    { name = "panic", from = "yellow", to = "red" },\n'
            '    { name = "clear", from = "red",    to = "green" },\n'
            '  }\n'
            '})'
        ),
        run_code=(
            'local c1 = fsm:can("warn")\n'
            'fsm:warn()\n'
            'local c2 = fsm:cannot("clear")\n'
            'fsm:panic()\n'
            'local is_r = fsm:is("red")\n'
            'fsm:clear()\n'
            'return {c1, c2, is_r, fsm.current}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-fsm-guarded",
        split="train",
        oss_repo="kyleconroy/lua-state-machine",
        family="lua-kyleconroy-fsm",
        description="lua-state-machine guarded transition with cancellation callback",
        repo_files=["statemachine.lua"],
        fn_patterns={
            "transition": r"local function transition\(",
            "is": r"function machine:is\(",
            "can": r"function machine:can\(",
        },
        setup_code=(
            'local machine = require("statemachine")\n'
            'fsm = machine.create({\n'
            '  initial = "idle",\n'
            '  events = {\n'
            '    { name = "start", from = "idle", to = "running" },\n'
            '    { name = "stop",  from = "running", to = "idle" },\n'
            '  },\n'
            '  callbacks = {\n'
            '    onbeforestart = function(self, ev, from, to, allow) return allow end\n'
            '  }\n'
            '})'
        ),
        run_code=(
            'local r1 = fsm:start(false)\n'
            'local s1 = fsm:is("idle")\n'
            'local r2 = fsm:start(true)\n'
            'local r3 = fsm:stop()\n'
            'return {r1, s1, r2, r3, fsm.current}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-fsm-multi-from",
        split="train",
        oss_repo="kyleconroy/lua-state-machine",
        family="lua-kyleconroy-fsm",
        description="lua-state-machine multi-source event and reset transitions",
        repo_files=["statemachine.lua"],
        fn_patterns={
            "is": r"function machine:is\(",
            "can": r"function machine:can\(",
            "cannot": r"function machine:cannot\(",
            "transition": r"local function transition\(",
        },
        setup_code=(
            'local machine = require("statemachine")\n'
            'fsm = machine.create({\n'
            '  initial = "draft",\n'
            '  events = {\n'
            '    { name = "review",  from = "draft", to = "pending" },\n'
            '    { name = "approve", from = "pending", to = "live" },\n'
            '    { name = "reset",   from = {"pending", "live"}, to = "draft" },\n'
            '  }\n'
            '})'
        ),
        run_code=(
            'local a = fsm:cannot("approve")\n'
            'fsm:review()\n'
            'local b = fsm:can("reset")\n'
            'fsm:approve()\n'
            'local c = fsm:is("live")\n'
            'fsm:reset()\n'
            'return {a, b, c, fsm.current}'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 9: Tieske/date (3 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-date-leap-diff",
        split="train",
        oss_repo="Tieske/date",
        family="lua-tieske-date",
        description="Tieske/date leap-year calendar day numbering and date span computation",
        repo_files=["src/date.lua"],
        fn_patterns={
            "isleapyear": r"local function isleapyear\(",
            "dayfromyear": r"local function dayfromyear\(",
            "makedaynum": r"local function makedaynum\(",
            "breakdaynum": r"local function breakdaynum\(",
        },
        setup_code='local date = require("date")',
        run_code=(
            'local d1 = date(2024, 2, 28)\n'
            'local d2 = d1:copy():adddays(2)\n'
            'local span = date.diff(d2, d1):spandays()\n'
            'return {d2:getyear(), d2:getmonth(), d2:getday(), span}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-date-iso-parse",
        split="train",
        oss_repo="Tieske/date",
        family="lua-tieske-date",
        description="Tieske/date ISO-8601 date parsing and addmonths boundary trace",
        repo_files=["src/date.lua"],
        fn_patterns={
            "dayfromyear": r"local function dayfromyear\(",
            "makedaynum": r"local function makedaynum\(",
            "breakdaynum": r"local function breakdaynum\(",
            "isleapyear": r"local function isleapyear\(",
        },
        setup_code='local date = require("date")',
        run_code=(
            'local d = date("2025-11-15")\n'
            'd:addmonths(3)\n'
            'return {d:getyear(), d:getmonth(), d:getday(), d:getyearday()}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-date-weekday",
        split="train",
        oss_repo="Tieske/date",
        family="lua-tieske-date",
        description="Tieske/date century leap-year rules (2000 vs 1900) and weekday arithmetic",
        repo_files=["src/date.lua"],
        fn_patterns={
            "isleapyear": r"local function isleapyear\(",
            "dayfromyear": r"local function dayfromyear\(",
            "makedaynum": r"local function makedaynum\(",
            "breakdaynum": r"local function breakdaynum\(",
        },
        setup_code='local date = require("date")',
        run_code=(
            'local a = date(2000, 3, 1):adddays(-1)\n'
            'local b = date(1900, 3, 1):adddays(-1)\n'
            'return {a:getmonth(), a:getday(), b:getmonth(), b:getday()}'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 10: Yonaba/Jumper (3 tasks)
    # ------------------------------------------------------------------
    _bheap_files = [
        "jumper/core/heuristics.lua",
        "jumper/core/node.lua",
        "jumper/core/path.lua",
        "jumper/core/utils.lua",
        "jumper/core/bheap.lua",
    ]
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-bheap-min",
        split="train",
        oss_repo="Yonaba/Jumper",
        family="lua-yonaba-bheap",
        description="Yonaba/Jumper binary min-heap push, percolate_up, pop, and percolate_down",
        repo_files=_bheap_files,
        prompt_files=["jumper/core/bheap.lua"],
        fn_patterns={
            "percolate_up": r"bheap.lua::local function percolate_up\(",
            "percolate_down": r"bheap.lua::local function percolate_down\(",
            "push": r"bheap.lua::function heap:push\(",
            "pop": r"bheap.lua::function heap:pop\(",
        },
        setup_code='local bheap = require("jumper.core.bheap")',
        run_code=(
            'local h = bheap()\n'
            'h:push(12); h:push(4); h:push(9); h:push(2)\n'
            'return {h:pop(), h:pop()}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-bheap-max",
        split="train",
        oss_repo="Yonaba/Jumper",
        family="lua-yonaba-bheap",
        description="Yonaba/Jumper custom max-heap ordering with push/pop/empty boundaries",
        repo_files=_bheap_files,
        prompt_files=["jumper/core/bheap.lua"],
        fn_patterns={
            "percolate_up": r"bheap.lua::local function percolate_up\(",
            "percolate_down": r"bheap.lua::local function percolate_down\(",
            "push": r"bheap.lua::function heap:push\(",
            "pop": r"bheap.lua::function heap:pop\(",
            "empty": r"bheap.lua::function heap:empty\(",
        },
        setup_code='local bheap = require("jumper.core.bheap")',
        run_code=(
            'local h = bheap(function(a, b) return a > b end)\n'
            'h:push(5); h:push(20); h:push(15)\n'
            'local a = h:pop()\n'
            'local b = h:pop()\n'
            'return {a, b, h:empty()}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-tr-bheap-interleave",
        split="train",
        oss_repo="Yonaba/Jumper",
        family="lua-yonaba-bheap",
        description="Yonaba/Jumper interleaved push and pop operations on min-heap",
        repo_files=_bheap_files,
        prompt_files=["jumper/core/bheap.lua"],
        fn_patterns={
            "percolate_up": r"bheap.lua::local function percolate_up\(",
            "percolate_down": r"bheap.lua::local function percolate_down\(",
            "push": r"bheap.lua::function heap:push\(",
            "pop": r"bheap.lua::function heap:pop\(",
        },
        setup_code='local bheap = require("jumper.core.bheap")',
        run_code=(
            'local h = bheap()\n'
            'h:push(8); h:push(3)\n'
            'local x1 = h:pop()\n'
            'h:push(1); h:push(6)\n'
            'local x2 = h:pop()\n'
            'return {x1, x2, h:pop()}'
        ),
    ))

    # ==================================================================
    # EVAL REPO 1: LuaDist/dkjson (3 tasks)
    # ==================================================================
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-dkjson-decode-obj",
        split="eval",
        oss_repo="LuaDist/dkjson",
        family="lua-eval-dkjson",
        description="LuaDist/dkjson decode JSON object with nested array and string",
        repo_files=["dkjson.lua"],
        fn_patterns={
            "scanstring": r"local function scanstring",
            "scantable": r"local function scantable",
            "scanvalue": r"scanvalue = function",
            "decode": r"function json\.decode",
        },
        setup_code='local dkjson = require("dkjson")',
        run_code='local v, pos = dkjson.decode(\'{"n":7,"xs":[1,2]}\'); return {v.n, v.xs[1], v.xs[2], pos}',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-dkjson-encode",
        split="eval",
        oss_repo="LuaDist/dkjson",
        family="lua-eval-dkjson",
        description="LuaDist/dkjson deterministic array encoding with quotestring and num2str",
        repo_files=["dkjson.lua"],
        fn_patterns={
            "isarray": r"local function isarray",
            "quotestring": r"local function quotestring",
            "num2str": r"local function num2str",
            "encode": r"function json\.encode",
        },
        setup_code='local dkjson = require("dkjson")',
        run_code='return dkjson.encode({10, "hi\\n", {20, 30}})',
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-dkjson-decode-esc",
        split="eval",
        oss_repo="LuaDist/dkjson",
        family="lua-eval-dkjson",
        description="LuaDist/dkjson decode JSON array with escapes, booleans, and numbers",
        repo_files=["dkjson.lua"],
        fn_patterns={
            "scanstring": r"local function scanstring",
            "scantable": r"local function scantable",
            "scanvalue": r"scanvalue = function",
            "decode": r"function json\.decode",
        },
        setup_code='local dkjson = require("dkjson")',
        run_code='local v = dkjson.decode(\'["a\\tb",true,-3,false]\'); return {v[1], v[2], v[3], v[4]}',
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 2: mpeterv/argparse (2 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-argparse-flags",
        split="eval",
        oss_repo="mpeterv/argparse",
        family="lua-eval-argparse",
        description="mpeterv/argparse CLI option and positional argument parsing boundaries",
        repo_files=["src/argparse.lua"],
        fn_patterns={
            "get_option": r"function ParseState:get_option\(",
            "invoke": r"function ParseState:invoke\(",
            "pass": r"function ParseState:pass\(",
            "close": r"function ParseState:close\(",
            "finalize": r"function ParseState:finalize\(",
            "parse": r"function Parser:parse\(",
        },
        setup_code=(
            'local argparse = require("argparse")\n'
            'parser = argparse("app", "demo")\n'
            'parser:argument("input")\n'
            'parser:option("-o --output", "out file", "a.out")\n'
            'parser:flag("-v --verbose", "verbose"):count("0-3")'
        ),
        run_code=(
            'local r = parser:parse({"main.c", "-vv", "-o", "bin.x"})\n'
            'return {r.input, r.output, r.verbose}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-argparse-subcmd",
        split="eval",
        oss_repo="mpeterv/argparse",
        family="lua-eval-argparse",
        description="mpeterv/argparse subcommand parsing with defaults and integer converter",
        repo_files=["src/argparse.lua"],
        fn_patterns={
            "get_option": r"function ParseState:get_option\(",
            "get_command": r"function ParseState:get_command\(",
            "invoke": r"function ParseState:invoke\(",
            "pass": r"function ParseState:pass\(",
            "finalize": r"function ParseState:finalize\(",
            "parse": r"function Parser:parse\(",
        },
        setup_code=(
            'local argparse = require("argparse")\n'
            'parser = argparse("ctl", "ctl")\n'
            'local run = parser:command("run", "run job")\n'
            'run:option("-n --num", "count", "1"):convert(tonumber)\n'
            'run:argument("target")'
        ),
        run_code=(
            'local r = parser:parse({"run", "--num=5", "worker"})\n'
            'return {r.run, r.num, r.target}'
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 3: kikito/router.lua (2 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-router-params",
        split="eval",
        oss_repo="kikito/router.lua",
        family="lua-eval-router",
        description="kikito/router.lua route matching and parameter extraction boundaries",
        repo_files=["router.lua"],
        fn_patterns={
            "resolve": r"local function resolve\(",
            "Router_resolve": r"function Router:resolve\(",
            "Router_execute": r"function Router:execute\(",
        },
        setup_code=(
            'local router = require("router")\n'
            'r = router.new()\n'
            'r:get("/users/:id/posts/:pid", function(p) return p.id .. ":" .. p.pid end)\n'
            'r:post("/items/:name", function(p) return "P:" .. p.name end)'
        ),
        run_code=(
            'local ok1, v1 = r:execute("get", "/users/42/posts/7")\n'
            'local ok2, v2 = r:execute("post", "/items/bolt")\n'
            'return {ok1, v1, ok2, v2}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-router-wild",
        split="eval",
        oss_repo="kikito/router.lua",
        family="lua-eval-router",
        description="kikito/router.lua splat wildcard matching and 404 miss boundary trace",
        repo_files=["router.lua"],
        fn_patterns={
            "resolve": r"local function resolve\(",
            "Router_resolve": r"function Router:resolve\(",
            "Router_execute": r"function Router:execute\(",
        },
        setup_code=(
            'local router = require("router")\n'
            'r = router.new()\n'
            'r:get("/files/:dir/:file", function(p) return p.dir .. "/" .. p.file end)\n'
            'r:get("/health", function() return "ok" end)\n'
            'r:delete("/other", function() return "gone" end)'
        ),
        run_code=(
            'local ok1, v1 = r:execute("get", "/files/docs/readme")\n'
            'local ok2, v2 = r:execute("get", "/health")\n'
            'local ok3 = r:execute("delete", "/health")\n'
            'return {ok1, v1, ok2, v2, ok3 == true}'
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 4: lunarmodules/Penlight (2 tasks)
    # ------------------------------------------------------------------
    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-penlight-stringx",
        split="eval",
        oss_repo="lunarmodules/Penlight",
        family="lua-eval-penlight",
        description="Penlight pl.stringx predicate, affix, and partition helper boundaries",
        repo_files=["lua/pl/utils.lua", "lua/pl/compat.lua", "lua/pl/types.lua", "lua/pl/stringx.lua"],
        prompt_files=["lua/pl/stringx.lua"],
        fn_patterns={
            "raw_startswith": r"stringx.lua::local function raw_startswith\(",
            "raw_endswith": r"stringx.lua::local function raw_endswith\(",
            "test_affixes": r"stringx.lua::local function test_affixes\(",
            "startswith": r"stringx.lua::function stringx\.startswith\(",
            "endswith": r"stringx.lua::function stringx\.endswith\(",
            "partition": r"stringx.lua::function stringx\.partition\(",
        },
        setup_code='local sx = require("pl.stringx")',
        run_code=(
            'local a = sx.startswith("hello_world", {"foo", "hello"})\n'
            'local b = sx.endswith("hello_world", "world")\n'
            'local p1, sep, p2 = sx.partition("key=val=2", "=")\n'
            'return {a, b, p1, sep, p2}'
        ),
    ))

    specs.append(LuaTaskSpec(
        task_id="w29b-lua-ev-penlight-tablex",
        split="eval",
        oss_repo="lunarmodules/Penlight",
        family="lua-eval-penlight",
        description="Penlight pl.tablex deepcompare and deepcopy recursive helper boundaries",
        repo_files=["lua/pl/utils.lua", "lua/pl/compat.lua", "lua/pl/types.lua", "lua/pl/tablex.lua"],
        prompt_files=["lua/pl/tablex.lua"],
        fn_patterns={
            "deepcopy": r"tablex.lua::function tablex\.deepcopy\(",
            "cycle_aware_compare": r"tablex.lua::local function cycle_aware_compare\(",
            "deepcompare": r"tablex.lua::function tablex\.deepcompare\(",
        },
        setup_code='local tx = require("pl.tablex")',
        run_code=(
            'local a = {1, {2, 3}}\n'
            'local b = tx.deepcopy(a)\n'
            'local eq1 = tx.deepcompare(a, b)\n'
            'b[2][2] = 9\n'
            'local eq2 = tx.deepcompare(a, b)\n'
            'return {eq1, eq2, a[2][2], b[2][2]}'
        ),
    ))

    return specs
