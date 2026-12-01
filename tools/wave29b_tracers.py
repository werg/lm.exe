#!/usr/bin/env python3
"""Wave 29B: Native Non-Invasive Function-Boundary Tracers (Zero Source Instrumentation).

Implements 100% native runtime boundary tracing WITHOUT editing OSS source files:
  - C:          `gcc -g -O0 -fno-inline` + `gdb -batch` Python `FinishBreakpoint`
  - Lua 5.4:    `lua` + `debug.sethook(hook, "cr")` + Lua 5.4 `ftransfer`/`ntransfer`
  - Python 3:   `python3` + `sys.setprofile`
  - JavaScript: `node` + non-invasive runtime call-boundary wrapper (`vm` / `prototype` / `exports`)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


# ---------------------------------------------------------------------------
# Canonical JSON Normalization
# ---------------------------------------------------------------------------

def canonicalize_value(v: Any, *, max_depth: int = 5) -> Any:
    if max_depth <= 0:
        return "<...>"
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        # Keep clean float representation; avoid -0.0
        val = 0.0 if v == 0.0 else round(v, 8)
        if val == int(val) and abs(val) < 1e15 and isinstance(v, float):
            return val
        return val
    if isinstance(v, str):
        return v
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    if isinstance(v, list):
        return [canonicalize_value(x, max_depth=max_depth - 1) for x in v]
    if isinstance(v, dict):
        return {
            str(k): canonicalize_value(val, max_depth=max_depth - 1)
            for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))
        }
    return str(v)


def canonicalize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events:
        kind = str(ev.get("kind") or "RETURN")
        if kind == "RETURN":
            out.append({
                "kind": "RETURN",
                "fn": str(ev["fn"]),
                "args": [canonicalize_value(a) for a in (ev.get("args") or [])],
                "value": canonicalize_value(ev.get("value")),
            })
        elif kind == "STDOUT":
            out.append({
                "kind": "STDOUT",
                "text": str(ev.get("text") or ""),
            })
        elif kind == "MUTATE":
            out.append({
                "kind": "MUTATE",
                "target": str(ev.get("target") or ""),
                "value": canonicalize_value(ev.get("value")),
            })
        else:
            out.append(canonicalize_value(ev))
    return out


# ---------------------------------------------------------------------------
# 1. C Tracer: gcc -g -O0 + gdb -batch Python FinishBreakpoint
# ---------------------------------------------------------------------------

_GDB_TRACER_TEMPLATE = r'''
import gdb
import json

CONFIG = __CONFIG_JSON__
OBSERVED = CONFIG["observed_functions"]
FINAL_FN = CONFIG["final_fn"]
CSTR_PARAMS = set(CONFIG.get("cstr_params") or [])
RAW_PTR_PARAMS = set(CONFIG.get("raw_ptr_params") or [])
OUT_PATH = CONFIG["out_path"]
MAX_EVENTS = int(CONFIG.get("max_events", 200))

events = []
final_box = {"set": False, "value": None}

def _ser_gdb_val(v, fn_name="", param_name="", is_return=False):
    if v is None:
        return None
    try:
        t = v.type.strip_typedefs()
    except Exception:
        return None
    code = t.code
    if code == gdb.TYPE_CODE_VOID:
        return None
    if code == gdb.TYPE_CODE_BOOL:
        return bool(v)
    if code in (gdb.TYPE_CODE_INT, gdb.TYPE_CODE_ENUM):
        return int(v)
    if code == gdb.TYPE_CODE_FLT:
        val = float(v)
        return 0.0 if val == 0.0 else round(val, 8)
    if code == gdb.TYPE_CODE_PTR:
        addr = int(v)
        if addr == 0:
            return None
        key = f"{fn_name}.{param_name}" if param_name else f"{fn_name}.__ret__"
        if key in RAW_PTR_PARAMS or param_name in RAW_PTR_PARAMS:
            return "<ptr>"
        try:
            tt = t.target().strip_typedefs()
            # Treat char* / const char* as C string unless explicitly marked raw_ptr
            if tt.code == gdb.TYPE_CODE_INT and tt.sizeof == 1:
                tname = str(tt)
                if key in CSTR_PARAMS or param_name in CSTR_PARAMS or tname in ("char", "const char"):
                    return v.string(encoding="utf-8", errors="replace")
        except Exception:
            pass
        return "<ptr>"
    if code == gdb.TYPE_CODE_ARRAY:
        return "<arr>"
    if code in (gdb.TYPE_CODE_STRUCT, gdb.TYPE_CODE_UNION):
        return "<struct>"
    return str(v)


class RetBP(gdb.FinishBreakpoint):
    def __init__(self, frame, fn_name, args, record_event, record_final):
        super().__init__(frame, internal=True)
        self.fn_name = fn_name
        self.args = args
        self.record_event = record_event
        self.record_final = record_final

    def stop(self):
        rv = _ser_gdb_val(self.return_value, fn_name=self.fn_name, is_return=True)
        if self.record_event and len(events) < MAX_EVENTS:
            events.append({
                "kind": "RETURN",
                "fn": self.fn_name,
                "args": self.args,
                "value": rv,
            })
        if self.record_final:
            final_box["set"] = True
            final_box["value"] = rv
        return False


class EntryBP(gdb.Breakpoint):
    def __init__(self, fn_name, record_event, record_final):
        super().__init__(fn_name, internal=True)
        self.fn_name = fn_name
        self.record_event = record_event
        self.record_final = record_final

    def stop(self):
        frame = gdb.newest_frame()
        args = []
        if self.record_event:
            try:
                blk = frame.block()
                for sym in blk:
                    if sym.is_argument:
                        args.append(_ser_gdb_val(sym.value(frame), fn_name=self.fn_name, param_name=sym.name))
            except Exception:
                pass
        RetBP(frame, self.fn_name, args, self.record_event, self.record_final)
        return False


gdb.execute("set pagination off")
gdb.execute("set print elements 256")
seen_bps = set()
for fn in OBSERVED:
    EntryBP(fn, True, fn == FINAL_FN)
    seen_bps.add(fn)
if FINAL_FN and FINAL_FN not in seen_bps:
    EntryBP(FINAL_FN, False, True)

gdb.execute("run")

with open(OUT_PATH, "w", encoding="utf-8") as fh:
    json.dump({"events": events, "final": final_box["value"], "final_set": final_box["set"]}, fh)
gdb.execute("quit")
'''


def trace_c_gdb(
    files: dict[str, str],
    compile_sources: list[str],
    driver_c: str,
    observed_functions: list[str],
    *,
    final_fn: str = "wave29b_entry",
    extra_cflags: list[str] | None = None,
    cstr_params: list[str] | None = None,
    raw_ptr_params: list[str] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Compile unmodified OSS C files + driver with `gcc -g -O0` and trace via `gdb -batch`."""
    with tempfile.TemporaryDirectory(prefix="w29b_c_") as td_str:
        td = Path(td_str)
        for rel, content in files.items():
            p = td / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        driver_path = td / "__wave29b_driver.c"
        driver_path.write_text(driver_c, encoding="utf-8")

        bin_path = td / "prog"
        inc_flags = ["-I", str(td)]
        if (td / "include").is_dir():
            inc_flags.extend(["-I", str(td / "include")])
        if (td / "src").is_dir():
            inc_flags.extend(["-I", str(td / "src")])
        cmd = [
            "gcc",
            "-g",
            "-O0",
            "-fno-inline",
            "-fno-omit-frame-pointer",
            *inc_flags,
            *(extra_cflags or []),
            *[str(td / s) for s in compile_sources],
            str(driver_path),
            "-lm",
            "-o",
            str(bin_path),
        ]
        cp_cc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if cp_cc.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{cp_cc.stderr}\nCMD: {' '.join(cmd)}")

        out_json = td / "trace.json"
        cfg = {
            "observed_functions": observed_functions,
            "final_fn": final_fn,
            "cstr_params": cstr_params or [],
            "raw_ptr_params": raw_ptr_params or [],
            "out_path": str(out_json),
            "max_events": 200,
        }
        gdb_py = td / "gdb_trace.py"
        gdb_py.write_text(
            _GDB_TRACER_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(cfg)),
            encoding="utf-8",
        )
        cp_gdb = subprocess.run(
            ["gdb", "-batch", "-nx", "-x", str(gdb_py), str(bin_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if cp_gdb.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"gdb failed (rc={cp_gdb.returncode}):\nSTDOUT:\n{cp_gdb.stdout}\nSTDERR:\n{cp_gdb.stderr}")

        data = json.loads(out_json.read_text(encoding="utf-8"))
        if not data.get("final_set"):
            raise RuntimeError(f"gdb did not capture final return from `{final_fn}`. stdout={cp_gdb.stdout[:400]}")
        return {
            "events": canonicalize_events(data["events"]),
            "final": canonicalize_value(data["final"]),
        }


# ---------------------------------------------------------------------------
# 2. Lua 5.4 Tracer: debug.sethook("cr") + Lua 5.4 ftransfer/ntransfer
# ---------------------------------------------------------------------------

_LUA_HARNESS_TEMPLATE = r'''
package.path = "./?.lua;./src/?.lua;./lib/?.lua;./lua/?.lua;" .. package.path

local TARGET_BY_LINE = __LINE_MAP_LUA__
local TARGET_FILES = __FILE_SET_LUA__
local MAX_EVENTS = 200

local function json_escape(s)
  return s:gsub('[%z\1-\31\\"]', function(c)
    if c == '"' then return '\\"'
    elseif c == '\\' then return '\\\\'
    elseif c == '\n' then return '\\n'
    elseif c == '\r' then return '\\r'
    elseif c == '\t' then return '\\t'
    else return string.format('\\u%04x', string.byte(c))
    end
  end)
end

local function is_array(t)
  local n = 0
  for k, _ in pairs(t) do
    if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
      return false
    end
    if k > n then n = k end
  end
  for i = 1, n do
    if t[i] == nil then return false end
  end
  return true, n
end

local function has_fn_or_ref_keys(t)
  for k, v in pairs(t) do
    local tk = type(k)
    if tk ~= "number" and tk ~= "string" then
      return true
    end
    if type(v) == "function" or type(v) == "userdata" then
      return true
    end
  end
  return false
end

local function encode_string_safe(s)
  if utf8 and utf8.len and utf8.len(s) == nil then
    local hex = (s:gsub(".", function(c) return string.format("%02x", string.byte(c)) end))
    return '"hex:' .. hex .. '"'
  end
  return '"' .. json_escape(s) .. '"'
end

local function encode_json(v, depth, seen)
  depth = depth or 0
  seen = seen or {}
  if depth > 4 then return '"<...>"' end
  local tv = type(v)
  if tv == "nil" then return "null" end
  if tv == "boolean" then return v and "true" or "false" end
  if tv == "number" then
    if v ~= v or v == math.huge or v == -math.huge then
      return '"' .. tostring(v) .. '"'
    end
    if math.type and math.type(v) == "integer" then
      return string.format("%d", v)
    end
    if v == 0 then return "0" end
    return string.format("%.8g", v)
  end
  if tv == "string" then
    return encode_string_safe(v)
  end
  if tv == "function" then return '"<fn>"' end
  if tv == "userdata" or tv == "thread" then return '"<obj>"' end
  if tv == "table" then
    if seen[v] then return '"<cycle>"' end
    if getmetatable(v) ~= nil or has_fn_or_ref_keys(v) then
      return '"<obj>"'
    end
    seen[v] = true
    local arr, n = is_array(v)
    if arr then
      local parts = {}
      for i = 1, n do
        parts[i] = encode_json(v[i], depth + 1, seen)
      end
      seen[v] = nil
      return "[" .. table.concat(parts, ",") .. "]"
    else
      local keys = {}
      for k in pairs(v) do keys[#keys + 1] = k end
      table.sort(keys, function(a, b) return tostring(a) < tostring(b) end)
      local parts = {}
      for i = 1, #keys do
        local k = keys[i]
        parts[i] = '"' .. json_escape(tostring(k)) .. '":' .. encode_json(v[k], depth + 1, seen)
      end
      seen[v] = nil
      return "{" .. table.concat(parts, ",") .. "}"
    end
  end
  return '"' .. json_escape(tostring(v)) .. '"'
end

local function basename(path)
  return (path:gsub("^.*[/\\]", ""))
end

local function current_depth()
  local d = 0
  while debug.getinfo(d + 2, "") do
    d = d + 1
  end
  return d
end

-- Setup phase (load modules BEFORE enabling hook so module init calls are not traced)
__SETUP_CODE__

local stack = {}
local events_json = {}

local function hook(ev)
  local info = debug.getinfo(2, "nSur")
  if not info then return end
  if ev == "call" or ev == "tail call" then
    local b = basename(info.short_src or "")
    if not TARGET_FILES[b] then return end
    local key = b .. ":" .. tostring(info.linedefined)
    local fn_name = TARGET_BY_LINE[key]
    if not fn_name then return end
    local depth = current_depth()
    local arg_parts = {}
    local nparams = info.nparams or 0
    for i = 1, nparams do
      local lname, lval = debug.getlocal(2, i)
      if not (i == 1 and lname == "self") then
        arg_parts[#arg_parts + 1] = encode_json(lval, 0, {})
      end
    end
    stack[#stack + 1] = {
      depth = depth,
      fn = fn_name,
      args_json = "[" .. table.concat(arg_parts, ",") .. "]",
    }
  elseif ev == "return" then
    if #stack == 0 then return end
    local depth = current_depth()
    -- Pop all tracked entries at this exact stack depth (handles tail calls cleanly!)
    if stack[#stack].depth ~= depth then return end
    local rv = nil
    if info.ntransfer and info.ntransfer > 0 then
      local _, v = debug.getlocal(2, info.ftransfer)
      rv = v
    end
    local rv_json = encode_json(rv, 0, {})
    while #stack > 0 and stack[#stack].depth == depth do
      local top = table.remove(stack)
      if #events_json < MAX_EVENTS then
        events_json[#events_json + 1] = '{"kind":"RETURN","fn":"' .. json_escape(top.fn) .. '","args":' .. top.args_json .. ',"value":' .. rv_json .. '}'
      end
    end
  end
end

debug.sethook(hook, "cr")
local __final_val = (function()
__RUN_CODE__
end)()
debug.sethook()

local f = assert(io.open(__OUT_PATH_LUA__, "w"))
f:write('{"events":[' .. table.concat(events_json, ",") .. '],"final":' .. encode_json(__final_val, 0, {}) .. ',"unclosed":' .. tostring(#stack) .. '}')
f:close()
'''


def locate_lua_function_lines(files: dict[str, str], fn_patterns: dict[str, str]) -> dict[str, str]:
    """Find exact `basename:line` -> `canonical_fn_name` in unmodified Lua files.

    `fn_patterns` maps `canonical_fn_name` -> regex pattern matching the `function` definition line
    (or `"file.lua::regex"` when disambiguating across multiple files).
    """
    line_map: dict[str, str] = {}
    for canon_name, pat in fn_patterns.items():
        if "::" in pat:
            want_file, rx_str = pat.split("::", 1)
        else:
            want_file, rx_str = None, pat
        rx = re.compile(rx_str)
        found = False
        for rel, content in files.items():
            b = Path(rel).name
            if want_file and b != want_file:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if rx.search(line):
                    line_map[f"{b}:{idx}"] = canon_name
                    found = True
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"Could not locate Lua function `{canon_name}` matching `{pat}`")
    return line_map


def trace_lua_sethook(
    files: dict[str, str],
    fn_patterns: dict[str, str],
    setup_code: str,
    run_code: str,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Run unmodified OSS Lua files with Lua 5.4 `debug.sethook`."""
    line_map = locate_lua_function_lines(files, fn_patterns)
    file_set = sorted({k.split(":", 1)[0] for k in line_map})

    with tempfile.TemporaryDirectory(prefix="w29b_lua_") as td_str:
        td = Path(td_str)
        for rel, content in files.items():
            p = td / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        out_path = td / "trace.json"
        lm_lua = "{" + ", ".join(f'[{json.dumps(k)}] = {json.dumps(v)}' for k, v in line_map.items()) + "}"
        fs_lua = "{" + ", ".join(f'[{json.dumps(b)}] = true' for b in file_set) + "}"

        harness = (
            _LUA_HARNESS_TEMPLATE
            .replace("__LINE_MAP_LUA__", lm_lua)
            .replace("__FILE_SET_LUA__", fs_lua)
            .replace("__SETUP_CODE__", setup_code)
            .replace("__RUN_CODE__", run_code)
            .replace("__OUT_PATH_LUA__", json.dumps(str(out_path)))
        )
        harness_path = td / "__wave29b_harness.lua"
        harness_path.write_text(harness, encoding="utf-8")

        cp = subprocess.run(
            ["lua", str(harness_path)],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if cp.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"lua failed (rc={cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        if data.get("unclosed", 0) != 0:
            raise RuntimeError(f"lua trace had {data['unclosed']} unclosed stack frames!")
        return {
            "events": canonicalize_events(data["events"]),
            "final": canonicalize_value(data["final"]),
        }


# ---------------------------------------------------------------------------
# 3. Python 3 Tracer: sys.setprofile
# ---------------------------------------------------------------------------

_PY_HARNESS_TEMPLATE = r'''
import inspect
import json
import math
import os
import sys

sys.path.insert(0, os.getcwd())
for _extra in __SYS_PATHS__:
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

TARGET_FILES = set(__TARGET_FILES__)
OBSERVED_FUNCS = set(__OBSERVED_FUNCS__)
OUT_PATH = __OUT_PATH__
MAX_EVENTS = 200

def _ser(v, depth=0):
    if depth > 4:
        return "<...>"
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return 0.0 if v == 0.0 else round(v, 8)
    if isinstance(v, str):
        return v
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    if isinstance(v, (list, tuple)):
        return [_ser(x, depth + 1) for x in v]
    if isinstance(v, (set, frozenset)):
        items = [_ser(x, depth + 1) for x in v]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(v, dict):
        return {
            str(k): _ser(val, depth + 1)
            for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))
        }
    return f"<{type(v).__name__}>"

# Setup imports/objects before enabling profiler
__SETUP_CODE__

_stack = {}
_events = []

def _profiler(frame, event, arg):
    if event == "call":
        co = frame.f_code
        fn = co.co_name
        if fn not in OBSERVED_FUNCS:
            return
        b = os.path.basename(co.co_filename)
        if b not in TARGET_FILES:
            return
        arg_vals = []
        nargs = co.co_argcount + co.co_kwonlyargcount
        varnames = co.co_varnames
        f_locals = frame.f_locals
        for i in range(nargs):
            aname = varnames[i]
            if i == 0 and aname in ("self", "cls"):
                continue
            if aname in f_locals:
                arg_vals.append(_ser(f_locals[aname]))
        # Include *args if present and non-empty
        if co.co_flags & 0x04:
            va_name = varnames[nargs]
            va = f_locals.get(va_name)
            if va:
                for x in va:
                    arg_vals.append(_ser(x))
        _stack[id(frame)] = (fn, arg_vals)
    elif event == "return":
        fid = id(frame)
        entry = _stack.pop(fid, None)
        if entry is not None and len(_events) < MAX_EVENTS:
            fn, arg_vals = entry
            _events.append({
                "kind": "RETURN",
                "fn": fn,
                "args": arg_vals,
                "value": _ser(arg),
            })

def _run():
__RUN_CODE__

sys.setprofile(_profiler)
try:
    _final = _run()
finally:
    sys.setprofile(None)

with open(OUT_PATH, "w", encoding="utf-8") as _fh:
    json.dump({"events": _events, "final": _ser(_final)}, _fh)
'''


def trace_python_setprofile(
    files: dict[str, str],
    observed_functions: list[str],
    setup_code: str,
    run_code: str,
    *,
    extra_sys_paths: list[str] | None = None,
    target_files: list[str] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Run unmodified OSS Python files with `sys.setprofile`."""
    t_files = target_files or sorted({Path(rel).name for rel in files})
    indented_run = "\n".join("    " + ln if ln.strip() else "" for ln in run_code.splitlines())

    with tempfile.TemporaryDirectory(prefix="w29b_py_") as td_str:
        td = Path(td_str)
        for rel, content in files.items():
            p = td / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        out_path = td / "trace.json"
        harness = (
            _PY_HARNESS_TEMPLATE
            .replace("__SYS_PATHS__", json.dumps(extra_sys_paths or []))
            .replace("__TARGET_FILES__", json.dumps(t_files))
            .replace("__OBSERVED_FUNCS__", json.dumps(observed_functions))
            .replace("__OUT_PATH__", json.dumps(str(out_path)))
            .replace("__SETUP_CODE__", setup_code)
            .replace("__RUN_CODE__", indented_run)
        )
        harness_path = td / "__wave29b_harness.py"
        harness_path.write_text(harness, encoding="utf-8")

        cp = subprocess.run(
            [sys.executable, str(harness_path)],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if cp.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"python3 failed (rc={cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "events": canonicalize_events(data["events"]),
            "final": canonicalize_value(data["final"]),
        }


# ---------------------------------------------------------------------------
# 4. JavaScript Tracer: Node.js non-invasive runtime call-boundary wrapper
# ---------------------------------------------------------------------------

_JS_HARNESS_TEMPLATE = r'''
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const MAX_EVENTS = 200;
const __events = [];
let __active = false;

function __ser(v, depth = 0, seen = new Set()) {
  if (depth > 4) return "<...>";
  if (v === undefined || v === null) return null;
  const t = typeof v;
  if (t === "boolean") return v;
  if (t === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (Object.is(v, -0)) return 0;
    return Number.isInteger(v) ? v : Number(v.toFixed(8));
  }
  if (t === "bigint") return Number(v);
  if (t === "string") return v;
  if (t === "function") return "<fn>";
  if (v instanceof RegExp) return String(v);
  if (ArrayBuffer.isView(v)) {
    return Array.from(v);
  }
  if (Array.isArray(v)) {
    if (seen.has(v)) return "<cycle>";
    seen.add(v);
    const out = v.map((x) => __ser(x, depth + 1, seen));
    seen.delete(v);
    return out;
  }
  if (t === "object") {
    if (seen.has(v)) return "<cycle>";
    const proto = Object.getPrototypeOf(v);
    if (proto !== null && proto !== Object.prototype) {
      return "<" + (v.constructor && v.constructor.name ? v.constructor.name : "obj") + ">";
    }
    for (const k of Object.keys(v)) {
      if (typeof v[k] === "function") return "<obj>";
    }
    seen.add(v);
    const out = {};
    for (const k of Object.keys(v).sort()) {
      out[k] = __ser(v[k], depth + 1, seen);
    }
    seen.delete(v);
    return out;
  }
  return String(v);
}

function __wrap(name, fn) {
  if (typeof fn !== "function") {
    throw new Error("Cannot wrap non-function: " + name);
  }
  return function __w29b_wrapped(...args) {
    if (!__active) {
      return fn.apply(this, args);
    }
    const snapArgs = args.map((a) => __ser(a));
    const ret = fn.apply(this, args);
    if (__events.length < MAX_EVENTS) {
      __events.push({ kind: "RETURN", fn: name, args: snapArgs, value: __ser(ret) });
    }
    return ret;
  };
}

// Helper to load a verbatim OSS JS file in a CommonJS module scope and optionally wrap
// top-level mutable function bindings + prototype/exported methods WITHOUT editing the file!
function __loadModuleWithWraps(relFile, scopeWrapNames) {
  const fullPath = path.resolve(process.cwd(), relFile);
  let src = fs.readFileSync(fullPath, "utf8");
  // Convert ESM `export default` / `export function` cleanly only when loading ESM files into vm
  // (NOTE: the prompt always shows the unmodified file; most repos are CJS or clean ESM)
  const isEsm = /\bexport\s+(default|function|const|class|\{)/.test(src);
  let tailWrap = "";
  if (scopeWrapNames && scopeWrapNames.length > 0) {
    tailWrap = "\n;" + scopeWrapNames.map((n) => `if (typeof ${n} === "function") { ${n} = __wrap(${JSON.stringify(n)}, ${n}); }`).join("\n") + "\n";
  }
  const mod = { exports: {} };
  const localRequire = (req) => {
    if (req.startsWith(".")) {
      const target = require.resolve(path.resolve(path.dirname(fullPath), req));
      return require(target);
    }
    return require(req);
  };
  let evalSrc;
  if (isEsm) {
    // Strip `export` keywords in memory for vm CommonJS execution while collecting exports
    const exportedNames = [];
    let body = src
      .replace(/^\s*export\s+default\s+function\s+([A-Za-z0-9_$]+)/gm, (_, n) => { exportedNames.push(["default", n]); return "function " + n; })
      .replace(/^\s*export\s+default\s+class\s+([A-Za-z0-9_$]+)/gm, (_, n) => { exportedNames.push(["default", n]); return "class " + n; })
      .replace(/^\s*export\s+default\s+/gm, "module.exports = ")
      .replace(/^\s*export\s+function\s+([A-Za-z0-9_$]+)/gm, (_, n) => { exportedNames.push([n, n]); return "function " + n; })
      .replace(/^\s*export\s+const\s+([A-Za-z0-9_$]+)/gm, (_, n) => { exportedNames.push([n, n]); return "let " + n; })
      .replace(/^\s*export\s+class\s+([A-Za-z0-9_$]+)/gm, (_, n) => { exportedNames.push([n, n]); return "class " + n; })
      .replace(/^\s*export\s*\{([^}]+)\}\s*;?/gm, (_, inner) => {
        for (const part of inner.split(",")) {
          const p = part.trim();
          if (!p) continue;
          const m = p.match(/^([A-Za-z0-9_$]+)(?:\s+as\s+([A-Za-z0-9_$]+))?$/);
          if (m) exportedNames.push([m[2] || m[1], m[1]]);
        }
        return "";
      });
    const expTail = exportedNames.map(([k, v]) => k === "default" ? `module.exports = ${v};` : `module.exports.${k} = ${v};`).join("\n");
    evalSrc = `(function(exports, require, module, __filename, __dirname, __wrap) {\n${body}\n${tailWrap}\n${expTail}\n})`;
  } else {
    evalSrc = `(function(exports, require, module, __filename, __dirname, __wrap) {\n${src}\n${tailWrap}\n})`;
  }
  const fn = vm.runInThisContext(evalSrc, { filename: fullPath });
  fn(mod.exports, localRequire, mod, fullPath, path.dirname(fullPath), __wrap);
  return mod.exports;
}

__SETUP_CODE__

__active = true;
const __finalVal = (function() {
__RUN_CODE__
})();
__active = false;

fs.writeFileSync(__OUT_PATH__, JSON.stringify({ events: __events, final: __ser(__finalVal) }), "utf8");
'''


def trace_js_boundary(
    files: dict[str, str],
    setup_code: str,
    run_code: str,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Run unmodified OSS JS files in Node.js with non-invasive call-boundary wrapping."""
    with tempfile.TemporaryDirectory(prefix="w29b_js_") as td_str:
        td = Path(td_str)
        for rel, content in files.items():
            p = td / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        out_path = td / "trace.json"
        harness = (
            _JS_HARNESS_TEMPLATE
            .replace("__SETUP_CODE__", setup_code)
            .replace("__RUN_CODE__", run_code)
            .replace("__OUT_PATH__", json.dumps(str(out_path)))
        )
        harness_path = td / "__wave29b_harness.js"
        harness_path.write_text(harness, encoding="utf-8")

        cp = subprocess.run(
            ["node", str(harness_path)],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if cp.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"node failed (rc={cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "events": canonicalize_events(data["events"]),
            "final": canonicalize_value(data["final"]),
        }
