#!/usr/bin/env python3
"""Wave 28E: Verilog Hardware RTL (`iverilog`/`vvp` Cycle-Accurate VCD Waveforms) + Live Multi-Turn `RtlLoopEnv`.

Harvests 100% real open-source synthesizable Verilog-2005 / SystemVerilog RTL modules from
permissive OSS hardware repositories under `/tmp/wave28e_oss_rtl` (strictly repo-disjoint between
train and eval), generates deterministic multi-phase cycle-accurate testbenches, captures real
`.vcd` waveforms via `iverilog` + `vvp`, and builds three challenging RTL tracks:

  1. `verilog-rtl-bugfix`       (60 train / 15 eval):
     Real OSS RTL modules with realistic injected hardware bugs (blocking `=` in sequential
     `always @(posedge clk)`, missing reset assignment, inverted handshake/backpressure,
     off-by-one pointer/counter wrap, bit-slice/shift corruption, FSM next-state corruption),
     paired with real `iverilog`/`vvp` VCD failure diffs.
  2. `verilog-rtl-synthesize`   (60 train / 15 eval):
     Clean self-contained real OSS modules given exact Verilog port/parameter declarations,
     cycle-accurate timing/protocol behavioral specifications, and golden VCD cycle excerpts.
  3. `rtl-loop-waveform-debug`  (60 train / 15 eval):
     Genuine 2-to-3-turn live `RtlLoopEnv` trajectories where Turn 1 triggers a real `iverilog`
     compile error or subtle sequential/reset/handshake VCD waveform diff, and Turns 2–3 inspect
     the exact cycle-by-cycle VCD diff table in structured `thinking` and converge monotonically
     to 100%-verified `PASS`.

Outputs:
  - `runs/wave28e-verilog-rtl/train.jsonl` (~180 rows)
  - `runs/wave28e-verilog-rtl/eval.jsonl`  (~45 strictly repo-disjoint rows)
  - `runs/wave28e-verilog-rtl/audit.json`
  - Unified deterministic verifier `verify_wave28e_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import concurrent.futures
from dataclasses import dataclass, field
from datetime import datetime, timezone
import difflib
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.rtl_loop import (  # noqa: E402
    RtlLoopEnv,
    check_dut_integrity,
    extract_verilog_code,
    find_iverilog,
    find_vvp,
    format_rtl_tool_contract,
    format_signal_value,
    format_tool_call,
    run_verilog_simulation,
    strip_verilog_comments,
    verify_rtl_candidate,
)
from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402


OSS_ROOT = Path("/tmp/wave28e_oss_rtl")
OUT_DIR = _REPO_ROOT / "runs" / "wave28e-verilog-rtl"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

SCHEMA_VERSION = "wave28e-verilog-rtl/v1"

# Strictly disjoint OSS Verilog repositories (0 overlap between train & eval!)
TRAIN_REPOS: list[dict[str, Any]] = [
    {"repo": "alexforencich/verilog-axis", "license": "MIT"},
    {"repo": "alexforencich/verilog-axi", "license": "MIT"},
    {"repo": "alexforencich/verilog-ethernet", "license": "MIT"},
    {"repo": "alexforencich/verilog-uart", "license": "MIT"},
    {"repo": "alexforencich/verilog-i2c", "license": "MIT"},
    {"repo": "alexforencich/verilog-wishbone", "license": "MIT"},
    {"repo": "alexforencich/verilog-lfsr", "license": "MIT"},
    {"repo": "YosysHQ/picorv32", "license": "ISC"},
    {"repo": "ZipCPU/wb2axip", "license": "Apache-2.0"},
    {"repo": "ZipCPU/dspfilters", "license": "Apache-2.0"},
    {"repo": "secworks/sha256", "license": "BSD-2-Clause"},
    {"repo": "secworks/aes", "license": "BSD-2-Clause"},
    {"repo": "secworks/chacha", "license": "BSD-2-Clause"},
    {"repo": "secworks/siphash", "license": "BSD-2-Clause"},
    {"repo": "nandland/spi-master", "license": "MIT"},
    {"repo": "BrunoLevy/learn-fpga", "license": "BSD-3-Clause"},
]

EVAL_REPOS: list[dict[str, Any]] = [
    {"repo": "olofk/serv", "license": "ISC"},
    {"repo": "olofk/fifo", "license": "ISC"},
    {"repo": "olofk/wb_intercon", "license": "ISC"},
    {"repo": "olofk/i2c", "license": "BSD-2-Clause"},
    {"repo": "rggen/rggen-verilog-rtl", "license": "MIT"},
    {"repo": "dpretet/async_fifo", "license": "MIT"},
    {"repo": "ben-marshall/uart", "license": "MIT"},
    {"repo": "secworks/blake2s", "license": "BSD-2-Clause"},
    {"repo": "secworks/poly1305", "license": "BSD-2-Clause"},
    {"repo": "secworks/hmac", "license": "BSD-2-Clause"},
    {"repo": "secworks/rc4", "license": "BSD-2-Clause"},
    {"repo": "promach/fifo", "license": "Apache-2.0"},
    {"repo": "stffrdhrn/uart", "license": "BSD-2-Clause"},
]

_SKIP_DIR_NAMES = frozenset({
    ".git", "tb", "test", "tests", "bench", "sim", "verif", "cocotb",
    "examples", "example", "doc", "docs", "syn", "fpga", "scripts",
    "formal", "lint", "board", "boards", "vivado", "quartus", "xcvr",
    "lib", "submodules",
})


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier
# ---------------------------------------------------------------------------


def _extract_final_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text", ""))
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                )
    return ""


def verify_wave28e_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier for all Wave 28E Verilog RTL rows."""
    text = pred_text if pred_text is not None else _extract_final_assistant_text(row)
    return verify_rtl_candidate(row, text)


# ---------------------------------------------------------------------------
# Verilog-2005 Header, Parameter & Port Parser
# ---------------------------------------------------------------------------


@dataclass
class PortInfo:
    name: str
    direction: str  # "input" | "output" | "inout"
    width: int
    width_expr: str = ""
    is_reg: bool = False


@dataclass
class ParsedModule:
    repo: str
    license: str
    rel_path: str
    module_name: str
    source: str
    header_decl: str
    params: dict[str, int]
    param_order: list[str]
    param_overrides: dict[str, int]
    ports: list[PortInfo]
    support_files: dict[str, str]
    iverilog_flags: list[str]
    clock_ports: list[str]
    reset_ports: list[tuple[str, bool]]  # (port_name, active_low)
    line_count: int
    source_sha: str
    category: str = "rtl"
    testbench_verilog: str = ""
    monitored_signals: list[str] = field(default_factory=list)
    golden_samples: list[dict[str, Any]] = field(default_factory=list)
    signal_widths: dict[str, int] = field(default_factory=dict)


def _eval_verilog_expr(expr: str, env: dict[str, int]) -> int | None:
    """Safely evaluate a Verilog constant parameter expression."""
    s = strip_verilog_comments(expr).strip()
    if not s:
        return None
    # Reject string literals
    if '"' in s:
        return None

    # Convert Verilog sized literals like 8'hff, 4'd12, 1'b1, 'd8, 'h10
    def _lit_sub(m: re.Match[str]) -> str:
        base_ch = m.group(1).lower()
        digits = m.group(2).replace("_", "")
        if any(c in digits.lower() for c in ("x", "z", "?")):
            return "0"
        base = {"b": 2, "o": 8, "d": 10, "h": 16}[base_ch]
        try:
            return str(int(digits, base))
        except ValueError:
            return "0"

    s = re.sub(r"(?:\d+)?\s*'s?([bodhBODH])\s*([0-9a-fA-FxXzZ_?]+)", _lit_sub, s)
    # Replace $clog2(...) with clog2(...)
    s = s.replace("$clog2", "clog2")
    # Convert C/Verilog logical operators
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", " not ", s)
    # Convert ternary a ? b : c (simple non-nested or iterative innermost)
    for _ in range(4):
        if "?" not in s:
            break
        m = re.search(r"([^?:()]+)\?\s*([^?:]+)\s*:\s*([^?:)]+)", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(2).strip()}) if ({m.group(1).strip()}) else ({m.group(3).strip()}))" + s[m.end() :]
    # Integer division in Verilog is truncating
    s = re.sub(r"(?<!/)/(?!/)", "//", s)

    def _clog2(x: int) -> int:
        x = int(x)
        if x <= 1:
            return 1
        return int(math.ceil(math.log2(x)))

    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return int(env[node.id])
            raise ValueError(f"Unknown param {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Invert):
                return ~v
            if isinstance(node.op, ast.Not):
                return int(not v)
        if isinstance(node, ast.BinOp):
            l = _eval_node(node.left)
            r = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, (ast.FloorDiv, ast.Div)):
                return l // r if r != 0 else 0
            if isinstance(node.op, ast.Mod):
                return l % r if r != 0 else 0
            if isinstance(node.op, ast.Pow):
                return int(l ** min(r, 30))
            if isinstance(node.op, ast.LShift):
                return l << min(r, 30)
            if isinstance(node.op, ast.RShift):
                return l >> min(r, 30)
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitOr):
                return l | r
            if isinstance(node.op, ast.BitXor):
                return l ^ r
        if isinstance(node, ast.BoolOp):
            vals = [_eval_node(v) for v in node.values]
            if isinstance(node.op, ast.And):
                return int(all(vals))
            if isinstance(node.op, ast.Or):
                return int(any(vals))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            l = _eval_node(node.left)
            r = _eval_node(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Gt):
                return int(l > r)
            if isinstance(op, ast.GtE):
                return int(l >= r)
            if isinstance(op, ast.Lt):
                return int(l < r)
            if isinstance(op, ast.LtE):
                return int(l <= r)
            if isinstance(op, ast.Eq):
                return int(l == r)
            if isinstance(op, ast.NotEq):
                return int(l != r)
        if isinstance(node, ast.IfExp):
            return _eval_node(node.body) if _eval_node(node.test) else _eval_node(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "clog2":
            return _clog2(_eval_node(node.args[0]))
        raise ValueError(f"Unsupported node {type(node)}")

    try:
        return int(_eval_node(tree))
    except Exception:
        return None


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _extract_balanced_parens(s: str, start_idx: int) -> tuple[str, int] | None:
    if start_idx >= len(s) or s[start_idx] != "(":
        return None
    depth = 0
    for i in range(start_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return s[start_idx + 1 : i], i + 1
    return None


def _parse_range_width(range_str: str, env: dict[str, int]) -> int | None:
    m = re.match(r"^\s*\[\s*(.+?)\s*:\s*(.+?)\s*\]\s*$", range_str)
    if not m:
        return None
    hi = _eval_verilog_expr(m.group(1), env)
    lo = _eval_verilog_expr(m.group(2), env)
    if hi is None or lo is None:
        return None
    w = abs(hi - lo) + 1
    return w if 1 <= w <= 512 else None


def _classify_clock_and_reset(ports: list[PortInfo]) -> tuple[list[str], list[tuple[str, bool]]]:
    clocks: list[str] = []
    resets: list[tuple[str, bool]] = []
    for p in ports:
        if p.direction != "input" or p.width != 1:
            continue
        low = p.name.lower()
        if re.search(r"(^|_)(clk|clock|aclk|pclk|sclk|wclk|rclk|i_clk|wb_clk|clk_i)($|_)", low) and "en" not in low and "div" not in low:
            clocks.append(p.name)
            continue
        if re.search(r"(^|_)(rst_n|reset_n|rstn|resetn|aresetn|arst_n|srst_n|nrst|nreset|rst_l|reset_l|rst_ni|i_rst_n|i_nrst|reset_b)($|_)", low):
            resets.append((p.name, True))
        elif re.search(r"(^|_)(rst|reset|srst|arst|i_rst|i_reset|wb_rst|rst_i|s_rst)($|_)", low):
            resets.append((p.name, False))
    return clocks, resets


def _categorize_module(mod_name: str, repo: str, source: str) -> str:
    low = f"{mod_name} {repo}".lower()
    if any(k in low for k in ("fifo", "skid", "buffer")):
        return "fifo_skid"
    if any(k in low for k in ("arbiter", "priority", "mux", "demux", "crossbar", "broadcast")):
        return "arbiter_mux"
    if any(k in low for k in ("uart", "spi", "i2c", "usb")):
        return "serial_io"
    if any(k in low for k in ("crc", "lfsr", "sha", "aes", "blake", "chacha", "poly1305", "siphash", "rc4", "hmac")):
        return "crypto_crc_lfsr"
    if any(k in low for k in ("axi", "axil", "axis", "wb_", "wishbone", "apb", "avalon", "rggen")):
        return "bus_protocol"
    if any(k in low for k in ("alu", "serv", "cpu", "mpy", "shift", "dec", "fir", "dsp", "iir", "boxcar")):
        return "datapath_cpu_dsp"
    if any(k in low for k in ("timer", "cnt", "count", "debounce", "sync", "ram", "mem")):
        return "counter_mem_ctrl"
    return "rtl_module"


def parse_verilog_module(
    source: str,
    *,
    repo: str,
    license_name: str,
    rel_path: str,
    support_files: dict[str, str],
    iverilog_flags: list[str],
    param_overrides: dict[str, int] | None = None,
) -> ParsedModule | None:
    """Parse a single-module Verilog-2005 file into structured parameters and ports."""
    clean = strip_verilog_comments(source)
    # Strip preprocessor directives from clean copy used for header parsing
    clean_nopp = re.sub(r"^\s*`[^\n]*$", "", clean, flags=re.M)
    m_mod = re.search(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_]*)\b", clean_nopp)
    if not m_mod:
        return None
    mod_name = m_mod.group(1)
    # Ensure single module file
    if len(re.findall(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\b", clean_nopp, re.M)) != 1:
        return None

    pos = m_mod.end()
    # Skip whitespace
    while pos < len(clean_nopp) and clean_nopp[pos].isspace():
        pos += 1

    # Extract optional #( ... ) parameter list
    param_exprs: list[tuple[str, str]] = []
    param_order: list[str] = []
    if pos < len(clean_nopp) and clean_nopp[pos] == "#":
        pos += 1
        while pos < len(clean_nopp) and clean_nopp[pos].isspace():
            pos += 1
        par = _extract_balanced_parens(clean_nopp, pos)
        if par is None:
            return None
        param_blob, pos = par
        for item in _split_top_level(param_blob, ","):
            item = item.strip()
            if not item:
                continue
            # Match [parameter] [integer|real|signed|reg|wire] [[...]] NAME = EXPR
            mp = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", item, re.S)
            if mp:
                pname = mp.group(1)
                pexpr = mp.group(2).strip()
                param_exprs.append((pname, pexpr))
                param_order.append(pname)

    while pos < len(clean_nopp) and clean_nopp[pos].isspace():
        pos += 1
    port_par = _extract_balanced_parens(clean_nopp, pos)
    if port_par is None:
        return None
    port_blob, pos_after_ports = port_par
    semi = clean_nopp.find(";", pos_after_ports)
    if semi < 0:
        return None
    body_text = clean_nopp[semi + 1 :]

    # Also extract body parameter / localparam declarations for width evaluation
    body_params: list[tuple[str, str]] = []
    for mp in re.finditer(
        r"\b(?:parameter|localparam)\s+(?:(?:integer|signed|unsigned|reg|wire|logic)\s+)*(?:\[[^\]]+\]\s*)?([^;]+);",
        body_text,
    ):
        for piece in _split_top_level(mp.group(1), ","):
            meq = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", piece.strip(), re.S)
            if meq:
                body_params.append((meq.group(1), meq.group(2).strip()))

    # Evaluate parameters in order, applying any caller overrides
    overrides = dict(param_overrides or {})
    env: dict[str, int] = {}
    for pname, pexpr in param_exprs:
        if pname in overrides:
            env[pname] = int(overrides[pname])
        else:
            val = _eval_verilog_expr(pexpr, env)
            if val is not None:
                env[pname] = val
    for pname, pexpr in body_params:
        if pname not in env:
            val = _eval_verilog_expr(pexpr, env)
            if val is not None:
                env[pname] = val

    # Extract original verbatim module header from `source` (up to first `;` after port list)
    m_orig = re.search(rf"\bmodule\s+{re.escape(mod_name)}\b", source)
    header_decl = ""
    if m_orig:
        # Walk past #(...) and (...) in original source (ignoring comments)
        idx = m_orig.end()
        # Find the `;` closing the port header in source
        depth = 0
        in_line_c = False
        in_blk_c = False
        while idx < len(source):
            ch = source[idx]
            nxt = source[idx + 1] if idx + 1 < len(source) else ""
            if in_line_c:
                if ch == "\n":
                    in_line_c = False
                idx += 1
                continue
            if in_blk_c:
                if ch == "*" and nxt == "/":
                    in_blk_c = False
                    idx += 2
                    continue
                idx += 1
                continue
            if ch == "/" and nxt == "/":
                in_line_c = True
                idx += 2
                continue
            if ch == "/" and nxt == "*":
                in_blk_c = True
                idx += 2
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                header_decl = source[m_orig.start() : idx + 1].strip()
                break
            idx += 1

    # Parse ports: detect ANSI vs Non-ANSI
    is_ansi = bool(re.search(r"\b(input|output|inout)\b", port_blob))
    ports: list[PortInfo] = []

    if is_ansi:
        cur_dir = "input"
        cur_reg = False
        cur_range = ""
        for item in _split_top_level(port_blob, ","):
            tok = item.strip()
            if not tok:
                continue
            mdir = re.search(r"\b(input|output|inout)\b", tok)
            if mdir:
                cur_dir = mdir.group(1)
                cur_reg = bool(re.search(r"\b(reg|logic)\b", tok))
                # Look for range [...] after direction
                mr = re.search(r"(\[[^\]]+\])", tok)
                cur_range = mr.group(1) if mr else ""
            else:
                mr = re.search(r"(\[[^\]]+\])", tok)
                if mr:
                    cur_range = mr.group(1)
            # Strip default assignment if any
            tok_no_eq = tok.split("=", 1)[0].strip()
            # Reject unpacked arrays on ports (e.g., `output [7:0] arr [0:3]`)
            if tok_no_eq.endswith("]"):
                return None
            mname = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", tok_no_eq)
            if not mname:
                return None
            pname = mname.group(1)
            if cur_range:
                w = _parse_range_width(cur_range, env)
                if w is None:
                    return None
            else:
                w = 1
            ports.append(PortInfo(name=pname, direction=cur_dir, width=w, width_expr=cur_range, is_reg=cur_reg))
    else:
        # Non-ANSI Verilog-1995: port names in header, directions in body
        port_names = [x.strip() for x in _split_top_level(port_blob, ",") if x.strip()]
        if not port_names or not all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", n) for n in port_names):
            return None
        decl_map: dict[str, PortInfo] = {}
        for md in re.finditer(
            r"\b(input|output|inout)\s+(?:(wire|reg|logic)\s+)?(?:signed\s+)?(\[[^\]]+\]\s*)?([^;]+);",
            body_text,
        ):
            d = md.group(1)
            is_r = md.group(2) in ("reg", "logic")
            rng = (md.group(3) or "").strip()
            names_str = md.group(4)
            w = _parse_range_width(rng, env) if rng else 1
            if w is None:
                return None
            for nm in _split_top_level(names_str, ","):
                nm_c = nm.split("=", 1)[0].strip()
                if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", nm_c):
                    continue
                decl_map[nm_c] = PortInfo(name=nm_c, direction=d, width=w, width_expr=rng, is_reg=is_r)
        for pn in port_names:
            if pn not in decl_map:
                return None
            ports.append(decl_map[pn])

    if not ports:
        return None
    # Skip modules with inout/tristate ports or zero outputs or huge wide buses (> 256 bits)
    if any(p.direction == "inout" for p in ports):
        return None
    outputs = [p for p in ports if p.direction == "output"]
    inputs = [p for p in ports if p.direction == "input"]
    if not outputs or not inputs:
        return None
    if any(p.width > 256 for p in ports):
        return None
    if len(ports) > 40:
        return None

    clocks, resets = _classify_clock_and_reset(ports)
    # Skip multi-clock CDC with >2 clocks
    if len(clocks) > 2:
        return None

    return ParsedModule(
        repo=repo,
        license=license_name,
        rel_path=rel_path,
        module_name=mod_name,
        source=source,
        header_decl=header_decl,
        params={k: env[k] for k in param_order if k in env},
        param_order=param_order,
        param_overrides=overrides,
        ports=ports,
        support_files=dict(support_files),
        iverilog_flags=list(iverilog_flags),
        clock_ports=clocks,
        reset_ports=resets,
        line_count=len(source.splitlines()),
        source_sha=sha256_text(source),
        category=_categorize_module(mod_name, repo, source),
    )


def _suggest_compact_param_overrides(mod: ParsedModule) -> dict[str, int]:
    """Propose small, high-coverage concrete parameter overrides for deep FIFOs / wide buses / slow dividers."""
    ov: dict[str, int] = {}
    for pname in mod.param_order:
        if pname not in mod.params:
            continue
        val = mod.params[pname]
        up = pname.upper()
        if any(k in up for k in ("DEPTH", "FIFO_SIZE", "ENTRIES", "WORDS", "MAX_LEN")) and val > 16:
            ov[pname] = 8
        elif any(k in up for k in ("ADDR_WIDTH", "AWIDTH", "LGFIFO", "LGDEPTH", "PTR_WIDTH")) and val > 4:
            ov[pname] = 3
        elif any(k in up for k in ("DATA_WIDTH", "DWIDTH", "BUS_WIDTH", "S_DATA_WIDTH", "M_DATA_WIDTH")) and val > 32:
            ov[pname] = 16
        elif any(k in up for k in ("CLKS_PER_BIT", "CLK_FREQ", "BAUD", "PRESCALE", "DIV", "COUNT_MAX", "TIMEOUT")) and val > 8:
            if "BAUD" not in up and "FREQ" not in up:
                ov[pname] = 4
        elif any(k in up for k in ("S_COUNT", "M_COUNT", "PORTS", "NUM_PORTS", "CHANNELS", "MASTERS", "SLAVES")) and val > 3:
            ov[pname] = 2
        elif up in ("WIDTH", "N", "W", "LEN", "SIZE") and val > 32:
            ov[pname] = 8
    return ov


# ---------------------------------------------------------------------------
# Deterministic Multi-Phase Cycle-Accurate Testbench Generator
# ---------------------------------------------------------------------------


def _hex_lit(val: int, width: int) -> str:
    mask = (1 << width) - 1
    v = val & mask
    if width == 1:
        return f"1'b{v}"
    hex_digits = max(1, math.ceil(width / 4))
    return f"{width}'h{v:0{hex_digits}x}"


def _xorshift32(state: int) -> int:
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def _rand_bits(rng: list[int], width: int) -> int:
    val = 0
    rem = width
    while rem > 0:
        rng[0] = _xorshift32(rng[0])
        take = min(32, rem)
        val = (val << take) | (rng[0] & ((1 << take) - 1))
        rem -= take
    return val


def generate_testbench(mod: ParsedModule, *, n_cycles: int = 56) -> tuple[str, list[str]]:
    """Generate a deterministic, race-free, multi-phase Verilog-2005 testbench with VCD dumping."""
    seed = int(hashlib.sha256(f"{mod.repo}:{mod.module_name}".encode()).hexdigest()[:8], 16) or 0x13579BDF
    rng = [seed]

    clk_set = set(mod.clock_ports)
    rst_map = dict(mod.reset_ports)  # port -> active_low

    lines: list[str] = [
        "`timescale 1ns/1ps",
        "`default_nettype wire",
        "module tb;",
        "    reg tb_clk = 1'b0;",
    ]
    has_dual_clk = len(mod.clock_ports) == 2
    if has_dual_clk:
        lines.append("    reg tb_clk2 = 1'b0;")

    # Declare input regs and output wires
    for p in mod.ports:
        rng_decl = f"[{p.width - 1}:0] " if p.width > 1 else ""
        if p.direction == "input":
            if p.name in clk_set:
                continue
            init_v = 0
            if p.name in rst_map:
                # Start with reset asserted
                init_v = 0 if rst_map[p.name] else 1
            lines.append(f"    reg {rng_decl}{p.name} = {_hex_lit(init_v, p.width)};")
        else:
            lines.append(f"    wire {rng_decl}{p.name};")

    # Instantiate DUT (with concrete overrides if any)
    lines.append("")
    if mod.param_overrides:
        ov_lines = [f"        .{k}({v})" for k, v in mod.param_overrides.items()]
        lines.append(f"    {mod.module_name} #(")
        lines.append(",\n".join(ov_lines))
        lines.append("    ) dut (")
    else:
        lines.append(f"    {mod.module_name} dut (")

    conn_lines: list[str] = []
    for idx, p in enumerate(mod.ports):
        if p.name in clk_set:
            if has_dual_clk and p.name == mod.clock_ports[1]:
                conn_lines.append(f"        .{p.name}(tb_clk2)")
            else:
                conn_lines.append(f"        .{p.name}(tb_clk)")
        else:
            conn_lines.append(f"        .{p.name}({p.name})")
    lines.append(",\n".join(conn_lines))
    lines.append("    );")
    lines.append("")
    lines.append("    always #5 tb_clk = ~tb_clk;")
    if has_dual_clk:
        lines.append("    always #7 tb_clk2 = ~tb_clk2;")

    # Classify non-clock, non-reset inputs for protocol-aware multi-phase stimulus
    data_inputs = [p for p in mod.ports if p.direction == "input" and p.name not in clk_set and p.name not in rst_map]

    def _input_role(p: PortInfo) -> str:
        low = p.name.lower()
        if any(k in low for k in ("prescale", "clk_div", "clks_per", "div", "baud")):
            return "prescale"
        if p.width == 1 and any(k in low for k in ("ready", "tready", "ack", "gnt", "grant", "rd_en", "rden", "rinc", "pop", "r_en")):
            return "ready_or_read"
        if p.width == 1 and any(k in low for k in ("valid", "tvalid", "req", "wr_en", "wren", "winc", "push", "w_en", "we", "start", "init", "next", "stb", "cyc", "psel", "penable", "cs", "tx_dv", "en", "ce")):
            return "valid_or_en"
        if p.width == 1 and any(k in low for k in ("tlast", "last", "eof", "flush", "clear", "clr")):
            return "pulse"
        if p.width == 1 and any(k in low for k in ("stall", "pause", "hold", "halt", "wait")):
            return "stall"
        if any(k in low for k in ("tkeep", "keep", "strb", "wstrb", "be", "sel", "mask")):
            return "mask"
        return "data"

    roles = {p.name: _input_role(p) for p in data_inputs}

    lines.append("")
    lines.append("    initial begin")
    lines.append('        $dumpfile("sim.vcd");')
    lines.append("        $dumpvars(0, tb);")

    # Helper to emit input assignments for a single cycle at negedge tb_clk
    for cyc in range(n_cycles):
        lines.append("        @(negedge tb_clk);")
        in_reset = (cyc < 3) or (44 <= cyc <= 45)
        for rname, active_low in mod.reset_ports:
            rv = (0 if active_low else 1) if in_reset else (1 if active_low else 0)
            lines.append(f"        {rname} = 1'b{rv};")

        for p in data_inputs:
            role = roles[p.name]
            if in_reset:
                if role == "prescale":
                    v = min(2, (1 << p.width) - 1)
                elif role == "mask":
                    v = (1 << p.width) - 1
                else:
                    v = 0
            elif role == "prescale":
                v = min(2, (1 << p.width) - 1)
            elif role == "mask":
                v = (1 << p.width) - 1 if (cyc % 5 != 0) else (_rand_bits(rng, p.width) | 1)
            elif role == "stall":
                # Assert stall during backpressure window (cycles 18..25)
                v = 1 if (18 <= cyc <= 25 and cyc % 2 == 0) else 0
            elif role == "valid_or_en":
                if 3 <= cyc <= 17:
                    v = 1  # active burst
                elif 18 <= cyc <= 28:
                    v = 1 if (cyc % 3 != 0) else 0  # under backpressure
                elif 29 <= cyc <= 43:
                    v = _rand_bits(rng, 1)  # sparse/random traffic
                else:
                    v = 1 if (cyc % 2 == 0) else 0  # post-reset recovery
            elif role == "ready_or_read":
                if 3 <= cyc <= 15:
                    v = 1
                elif 16 <= cyc <= 27:
                    # Backpressure: drop ready for multi-cycle windows!
                    v = 0 if (cyc in (16, 17, 18, 21, 22, 25)) else 1
                elif 28 <= cyc <= 43:
                    v = 1 if (cyc % 2 == 0) else _rand_bits(rng, 1)
                else:
                    v = 1
            elif role == "pulse":
                v = 1 if (cyc in (7, 13, 20, 31, 39, 51)) else 0
            else:
                # Data / addr / opcode / control vectors with boundary cases + PRNG
                if cyc == 3:
                    v = 0
                elif cyc == 4:
                    v = (1 << p.width) - 1
                elif cyc == 5:
                    v = int("a" * max(1, math.ceil(p.width / 4)), 16) & ((1 << p.width) - 1)
                elif cyc == 6:
                    v = int("5" * max(1, math.ceil(p.width / 4)), 16) & ((1 << p.width) - 1)
                elif cyc == 7:
                    v = 1
                else:
                    v = _rand_bits(rng, p.width)
            lines.append(f"        {p.name} = {_hex_lit(v, p.width)};")

    lines.append("        @(negedge tb_clk);")
    lines.append("        $finish;")
    lines.append("    end")
    lines.append("endmodule")
    lines.append("")

    monitored = [f"tb.{p.name}" for p in mod.ports if p.direction == "output"]
    return "\n".join(lines), monitored


def make_stub_zero_verilog(mod: ParsedModule) -> str:
    """Create a trivial stub module tying every output port to 0 (must FAIL VCD check!)."""
    assigns = []
    for p in mod.ports:
        if p.direction == "output":
            if p.is_reg:
                assigns.append(f"    initial {p.name} = {_hex_lit(0, p.width)};")
            else:
                assigns.append(f"    assign {p.name} = {_hex_lit(0, p.width)};")
    return f"{mod.header_decl}\n" + "\n".join(assigns) + "\nendmodule\n"


# ---------------------------------------------------------------------------
# Six Realistic Hardware RTL Bug Mutators
# ---------------------------------------------------------------------------


def _count_diff_lines(a: str, b: str) -> int:
    diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0))
    return sum(1 for ln in diff if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---")))


def _find_always_blocks(lines: list[str]) -> list[tuple[int, int, bool]]:
    """Return `(start_idx, end_idx, is_sequential)` for `always` blocks."""
    blocks: list[tuple[int, int, bool]] = []
    n = len(lines)
    i = 0
    while i < n:
        stripped = strip_verilog_comments(lines[i]).strip()
        if re.match(r"^always\b", stripped):
            is_seq = bool(re.search(r"@\s*\([^)]*(posedge|negedge)", stripped))
            depth = 0
            started = False
            j = i
            while j < n:
                s = strip_verilog_comments(lines[j])
                opens = len(re.findall(r"\bbegin\b", s))
                closes = len(re.findall(r"\bend\b", s))
                if opens:
                    started = True
                depth += opens - closes
                if started and depth <= 0:
                    blocks.append((i, j, is_seq))
                    break
                if not started and ";" in s and j > i:
                    blocks.append((i, j, is_seq))
                    break
                j += 1
            i = j + 1
            continue
        i += 1
    return blocks


def mutate_blocking_in_sequential(source: str) -> list[tuple[str, str, str]]:
    """Inject blocking `=` instead of non-blocking `<=` inside `always @(posedge ...)`."""
    lines = source.splitlines()
    blocks = _find_always_blocks(lines)
    candidates: list[tuple[str, str, str]] = []
    for s_idx, e_idx, is_seq in blocks:
        if not is_seq:
            continue
        # Find non-blocking assignments inside sequential block (skipping reset lines if possible)
        nba_lines = []
        in_reset_if = False
        for k in range(s_idx + 1, e_idx + 1):
            raw = lines[k]
            code_part = raw.split("//", 1)[0]
            if re.search(r"\bif\s*\([^)]*(rst|reset)", code_part, re.I):
                in_reset_if = True
            elif re.search(r"\belse\b", code_part):
                in_reset_if = False
            if "<=" in code_part and not re.search(r"\b(if|while|for|case)\b", code_part):
                nba_lines.append((k, in_reset_if))
        # Prefer non-reset assignments; take pairs or all NBA lines in the block
        non_rst = [k for k, is_r in nba_lines if not is_r]
        target = non_rst if len(non_rst) >= 2 else [k for k, _ in nba_lines]
        if len(target) >= 2:
            mut = list(lines)
            changed = 0
            for k in target[:8]:
                code_part, *rest = mut[k].split("//", 1)
                new_code = re.sub(r"<=", "=", code_part, count=1)
                if new_code != code_part:
                    mut[k] = new_code + ("//" + rest[0] if rest else "")
                    changed += 1
            if changed >= 2:
                candidates.append((
                    "\n".join(mut) + "\n",
                    "blocking_in_sequential",
                    f"Replaced {changed} non-blocking `<=` assignments with blocking `=` in sequential `always @(posedge ...)` block around line {s_idx + 1}.",
                ))
    return candidates


def mutate_missing_reset(source: str) -> list[tuple[str, str, str]]:
    """Remove or corrupt a register assignment inside a reset `if (rst)` / `if (!rst_n)` block."""
    lines = source.splitlines()
    candidates: list[tuple[str, str, str]] = []
    for i, raw in enumerate(lines):
        code_part = raw.split("//", 1)[0]
        if re.search(r"\bif\s*\(\s*!?\s*~?\s*[A-Za-z0-9_]*(rst|reset)[A-Za-z0-9_]*\s*\)", code_part, re.I):
            # Collect <= assignments in the next lines until else/end
            rst_assigns: list[int] = []
            for k in range(i + 1, min(len(lines), i + 25)):
                cp = lines[k].split("//", 1)[0]
                if re.search(r"\belse\b", cp):
                    break
                if "<=" in cp and ";" in cp and not re.search(r"\b(if|for|case)\b", cp):
                    rst_assigns.append(k)
                if re.search(r"\bend\b", cp) and rst_assigns:
                    break
            if rst_assigns:
                # Variant 1: drop 1-2 reset assignments (leaves register X/stale across reset)
                drop = rst_assigns[: min(2, len(rst_assigns))]
                mut = list(lines)
                for k in drop:
                    indent = re.match(r"^\s*", mut[k]).group(0)
                    mut[k] = f"{indent}// reset assignment omitted"
                candidates.append((
                    "\n".join(mut) + "\n",
                    "missing_reset_assign",
                    f"Removed {len(drop)} register reset assignment(s) inside reset branch at line {i + 1}.",
                ))
                # Variant 2: flip reset value `0` -> `1` on first reset assignment
                k0 = rst_assigns[0]
                cp0, *rest0 = lines[k0].split("//", 1)
                flipped = re.sub(r"(\d*'b)0+\b", lambda m: m.group(1) + "1", cp0, count=1)
                if flipped == cp0:
                    flipped = re.sub(r"(\d*'h)0+\b", lambda m: m.group(1) + "1", cp0, count=1)
                if flipped == cp0:
                    flipped = re.sub(r"<=\s*0\s*;", "<= 1;", cp0, count=1)
                if flipped != cp0:
                    mut2 = list(lines)
                    mut2[k0] = flipped + ("//" + rest0[0] if rest0 else "")
                    candidates.append((
                        "\n".join(mut2) + "\n",
                        "missing_reset_assign",
                        f"Corrupted reset value at line {k0 + 1} (initialized to 1 instead of 0).",
                    ))
    return candidates


def mutate_handshake_backpressure(source: str) -> list[tuple[str, str, str]]:
    """Corrupt handshake / backpressure / enable / full-empty gating conditions."""
    lines = source.splitlines()
    candidates: list[tuple[str, str, str]] = []
    hs_kw = re.compile(
        r"\b[A-Za-z0-9_]*(ready|valid|full|empty|ack|stall|en|enable|grant|gnt|req|busy|done|wen|ren|winc|rinc)[A-Za-z0-9_]*\b",
        re.I,
    )
    for i, raw in enumerate(lines):
        cp, *rest = raw.split("//", 1)
        if not hs_kw.search(cp):
            continue
        if re.search(r"^\s*(input|output|inout|wire|reg|parameter|localparam|module)\b", cp):
            continue
        suffix = "//" + rest[0] if rest else ""
        # 1) Swap && -> || in handshake condition
        if "&&" in cp:
            new_cp = cp.replace("&&", "||", 1)
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "handshake_backpressure_invert",
                f"Weakened handshake conjunction `&&` to `||` at line {i + 1}.",
            ))
        # 2) Invert `!sig` or `~sig` on handshake signal
        m_inv = re.search(r"([!~])\s*([A-Za-z_][A-Za-z0-9_]*(?:ready|valid|full|empty|ack|stall|en|busy)[A-Za-z0-9_]*)", cp, re.I)
        if m_inv:
            new_cp = cp[: m_inv.start()] + m_inv.group(2) + cp[m_inv.end() :]
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "handshake_backpressure_invert",
                f"Removed negation `{m_inv.group(1)}` on handshake signal `{m_inv.group(2)}` at line {i + 1}.",
            ))
        # 3) Invert `if (sig)` -> `if (!sig)` on handshake signal
        m_pos = re.search(r"\bif\s*\(\s*([A-Za-z_][A-Za-z0-9_]*(?:ready|valid|full|empty|ack|en|busy|req|grant)[A-Za-z0-9_]*)\s*\)", cp, re.I)
        if m_pos:
            new_cp = cp[: m_pos.start(1)] + "!" + m_pos.group(1) + cp[m_pos.end(1) :]
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "handshake_backpressure_invert",
                f"Inverted control condition `{m_pos.group(1)}` to `!{m_pos.group(1)}` at line {i + 1}.",
            ))
        if len(candidates) >= 12:
            break
    return candidates


def mutate_pointer_or_counter_off_by_one(source: str) -> list[tuple[str, str, str]]:
    """Inject off-by-one arithmetic or comparison bugs in pointers, counters, or limits."""
    lines = source.splitlines()
    candidates: list[tuple[str, str, str]] = []
    for i, raw in enumerate(lines):
        cp, *rest = raw.split("//", 1)
        if re.search(r"^\s*(input|output|inout|wire|reg|parameter|localparam|module|for|genvar|generate)\b", cp):
            continue
        suffix = "//" + rest[0] if rest else ""
        # + 1'b1 / + 1'd1 / + 1 -> + 2
        for pat, repl, desc in (
            (r"\+\s*1'b1\b", "+ 2'd2", "Changed `+ 1'b1` increment to `+ 2'd2`"),
            (r"\+\s*1'd1\b", "+ 2'd2", "Changed `+ 1'd1` increment to `+ 2'd2`"),
            (r"\+\s*1\b(?!['0-9])", "+ 2", "Changed `+ 1` increment to `+ 2`"),
            (r"-\s*1'b1\b", "- 2'd2", "Changed `- 1'b1` decrement to `- 2'd2`"),
            (r"-\s*1'd1\b", "- 2'd2", "Changed `- 1'd1` decrement to `- 2'd2`"),
            (r"(?<![\[A-Za-z0-9_])-\s*1\b(?!['0-9:\]])", "- 2", "Changed `- 1` decrement to `- 2`"),
            (r"==", "!=", "Changed equality comparison `==` to `!=`"),
            (r"!=", "==", "Changed inequality comparison `!=` to `==`"),
            (r"<(?!=|<)", "<=", "Changed strict `<` comparison to `<=`"),
            (r">(?!=|>)", ">=", "Changed strict `>` comparison to `>=`"),
        ):
            if re.search(pat, cp):
                new_cp = re.sub(pat, repl, cp, count=1)
                if new_cp != cp:
                    mut = list(lines)
                    mut[i] = new_cp + suffix
                    candidates.append((
                        "\n".join(mut) + "\n",
                        "pointer_or_counter_off_by_one",
                        f"{desc} at line {i + 1}.",
                    ))
                    break
        if len(candidates) >= 12:
            break
    return candidates


def mutate_bit_slice_or_shift(source: str) -> list[tuple[str, str, str]]:
    """Corrupt shift direction/amount, bitwise XOR/OR/AND logic, or concatenation order."""
    lines = source.splitlines()
    candidates: list[tuple[str, str, str]] = []
    for i, raw in enumerate(lines):
        cp, *rest = raw.split("//", 1)
        if re.search(r"^\s*(input|output|inout|wire|reg|parameter|localparam|module|for)\b", cp):
            continue
        suffix = "//" + rest[0] if rest else ""
        # Shift direction swap
        if "<<" in cp:
            new_cp = cp.replace("<<", ">>", 1)
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "bit_slice_or_shift_corruption",
                f"Reversed shift operator `<<` to `>>` at line {i + 1}.",
            ))
        elif ">>" in cp:
            new_cp = cp.replace(">>", "<<", 1)
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "bit_slice_or_shift_corruption",
                f"Reversed shift operator `>>` to `<<` at line {i + 1}.",
            ))
        # Bitwise XOR -> AND (huge in CRC/LFSR/crypto/Gray code!)
        elif re.search(r"(?<![~^])\^(?![=])", cp):
            new_cp = re.sub(r"(?<![~^])\^(?![=])", "&", cp, count=1)
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "bit_slice_or_shift_corruption",
                f"Corrupted bitwise XOR `^` to AND `&` at line {i + 1}.",
            ))
        # Swap 2-element concatenation `{a, b}` -> `{b, a}`
        m_cat = re.search(r"\{\s*([A-Za-z0-9_\[\]:'-]+)\s*,\s*([A-Za-z0-9_\[\]:'-]+)\s*\}", cp)
        if m_cat and m_cat.group(1) != m_cat.group(2) and not re.search(r"^\s*\d+\s*$", m_cat.group(1)):
            new_cp = cp[: m_cat.start()] + f"{{{m_cat.group(2)}, {m_cat.group(1)}}}" + cp[m_cat.end() :]
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "bit_slice_or_shift_corruption",
                f"Swapped bit-concatenation endianness/order `{{{m_cat.group(1)}, {m_cat.group(2)}}}` at line {i + 1}.",
            ))
        if len(candidates) >= 12:
            break
    return candidates


def mutate_fsm_or_branch(source: str) -> list[tuple[str, str, str]]:
    """Corrupt FSM next-state assignment, ternary branch polarity, or `if` branch expression."""
    lines = source.splitlines()
    candidates: list[tuple[str, str, str]] = []
    # 1) Look for state/next_state assignments
    state_vals = list(dict.fromkeys(re.findall(r"\b(STATE_[A-Z0-9_]+|ST_[A-Z0-9_]+|S_[A-Z0-9_]+|IDLE|ACTIVE|DONE|RUN|WAIT|DATA|START|STOP)\b", source)))
    if len(state_vals) >= 2:
        for i, raw in enumerate(lines):
            cp, *rest = raw.split("//", 1)
            if re.search(r"^\s*(localparam|parameter)\b", cp):
                continue
            m = re.search(r"(state[A-Za-z0-9_]*\s*(?:<=|=)\s*)([A-Z][A-Z0-9_]+)\s*;", cp)
            if m and m.group(2) in state_vals:
                alt = next((s for s in state_vals if s != m.group(2)), None)
                if alt:
                    suffix = "//" + rest[0] if rest else ""
                    new_cp = cp[: m.start(2)] + alt + cp[m.end(2) :]
                    mut = list(lines)
                    mut[i] = new_cp + suffix
                    candidates.append((
                        "\n".join(mut) + "\n",
                        "fsm_or_branch_transition",
                        f"Corrupted FSM next-state transition from `{m.group(2)}` to `{alt}` at line {i + 1}.",
                    ))
                    if len(candidates) >= 6:
                        break
    # 2) Swap ternary branches `cond ? a : b` -> `cond ? b : a`
    for i, raw in enumerate(lines):
        cp, *rest = raw.split("//", 1)
        if re.search(r"^\s*(parameter|localparam)\b", cp):
            continue
        m_t = re.search(r"\?\s*([^?:;]+?)\s*:\s*([^?:;]+?)\s*;", cp)
        if m_t and m_t.group(1).strip() != m_t.group(2).strip():
            suffix = "//" + rest[0] if rest else ""
            new_cp = cp[: m_t.start(1)] + m_t.group(2).strip() + " : " + m_t.group(1).strip() + cp[m_t.end(2) :]
            mut = list(lines)
            mut[i] = new_cp + suffix
            candidates.append((
                "\n".join(mut) + "\n",
                "fsm_or_branch_transition",
                f"Swapped conditional ternary branches at line {i + 1}.",
            ))
            if len(candidates) >= 12:
                break
    return candidates


def inject_compile_error(source: str, variant: int = 0) -> tuple[str, str]:
    """Inject a realistic `iverilog` compile error (undeclared identifier, missing semicolon, or bad lvalue)."""
    lines = source.splitlines()
    # Find a good executable assignment line inside module body
    target_idx = -1
    for i, raw in enumerate(lines):
        cp = raw.split("//", 1)[0].strip()
        if ("<=" in cp or cp.startswith("assign ")) and cp.endswith(";") and not cp.startswith(("//", "`")):
            target_idx = i
            if variant % 3 == 0:
                break
    if target_idx < 0:
        # Fallback: drop semicolon before endmodule
        for i in range(len(lines) - 1, -1, -1):
            if ";" in lines[i]:
                target_idx = i
                break
    if target_idx < 0:
        return source + "\nassign broken_wire = ;\n", "syntax_error: missing RHS expression"

    mut = list(lines)
    mode = variant % 3
    cp, *rest = mut[target_idx].split("//", 1)
    suffix = "//" + rest[0] if rest else ""
    if mode == 0:
        # Missing semicolon on assignment
        mut[target_idx] = re.sub(r";\s*$", "", cp) + suffix
        return "\n".join(mut) + "\n", f"Missing trailing semicolon at line {target_idx + 1}"
    elif mode == 1:
        # Typo in RHS signal -> unable to bind wire/reg or invalid lvalue
        m_lhs = re.match(r"^(\s*(?:assign\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*(?:<=|=)\s*)(.+)$", cp)
        if m_lhs:
            mut[target_idx] = f"{m_lhs.group(1)}{m_lhs.group(2)}_typo{m_lhs.group(3)}{m_lhs.group(4)}{suffix}"
            return "\n".join(mut) + "\n", f"Undeclared target identifier `{m_lhs.group(2)}_typo` at line {target_idx + 1}"
    # Mode 2: malformed expression
    mut[target_idx] = re.sub(r";\s*$", " + ;", cp) + suffix
    return "\n".join(mut) + "\n", f"Malformed expression before semicolon at line {target_idx + 1}"


_ALL_MUTATORS = [
    ("blocking_in_sequential", mutate_blocking_in_sequential),
    ("missing_reset_assign", mutate_missing_reset),
    ("handshake_backpressure_invert", mutate_handshake_backpressure),
    ("pointer_or_counter_off_by_one", mutate_pointer_or_counter_off_by_one),
    ("bit_slice_or_shift_corruption", mutate_bit_slice_or_shift),
    ("fsm_or_branch_transition", mutate_fsm_or_branch),
]


def find_verified_bugs(
    mod: ParsedModule,
    preferred_families: list[str] | None = None,
    max_bugs: int = 3,
) -> list[dict[str, Any]]:
    """Generate and VCD-verify realistic functional RTL bugs for `mod`."""
    row_stub = {
        "verifier": {
            "module_name": mod.module_name,
            "golden_verilog": mod.source,
            "golden_samples": mod.golden_samples,
            "signal_widths": mod.signal_widths,
            "testbench_verilog": mod.testbench_verilog,
            "support_files": mod.support_files,
            "clock_signal": "tb.tb_clk",
            "monitored_signals": mod.monitored_signals,
            "iverilog_flags": mod.iverilog_flags,
        }
    }
    ordered = list(_ALL_MUTATORS)
    if preferred_families:
        pref_set = {f: idx for idx, f in enumerate(preferred_families)}
        ordered.sort(key=lambda pair: pref_set.get(pair[0], 99))

    found: list[dict[str, Any]] = []
    seen_families: set[str] = set()
    for fam_name, fn in ordered:
        if len(found) >= max_bugs:
            break
        try:
            cands = fn(mod.source)
        except Exception:
            continue
        for buggy_code, fam, desc in cands[:6]:
            if buggy_code == mod.source:
                continue
            ver = verify_rtl_candidate(row_stub, buggy_code, max_diff_cycles=6, timeout_s=8.0)
            if ver.get("compile_ok") and ver.get("sim_ok") and not ver.get("passed") and ver.get("mismatch_cycles", 0) >= 1:
                found.append({
                    "buggy_code": buggy_code,
                    "bug_family": fam,
                    "bug_description": desc,
                    "vcd_result": ver,
                    "diff_lines": _count_diff_lines(mod.source, buggy_code),
                })
                seen_families.add(fam)
                break
    return found


def make_combined_two_bug_variant(
    mod: ParsedModule,
    bug_a: dict[str, Any],
    bug_b: dict[str, Any],
) -> dict[str, Any] | None:
    """Combine two non-overlapping single-line/local edits so fixing Bug A strictly improves VCD accuracy."""
    gold_lines = mod.source.splitlines()
    a_lines = bug_a["buggy_code"].splitlines()
    b_lines = bug_b["buggy_code"].splitlines()
    if len(gold_lines) != len(a_lines) or len(gold_lines) != len(b_lines):
        return None
    merged = list(gold_lines)
    a_changed = {i for i in range(len(gold_lines)) if a_lines[i] != gold_lines[i]}
    b_changed = {i for i in range(len(gold_lines)) if b_lines[i] != gold_lines[i]}
    if not a_changed or not b_changed or (a_changed & b_changed):
        return None
    for i in a_changed:
        merged[i] = a_lines[i]
    for i in b_changed:
        merged[i] = b_lines[i]
    combined_code = "\n".join(merged) + "\n"
    row_stub = {
        "verifier": {
            "module_name": mod.module_name,
            "golden_verilog": mod.source,
            "golden_samples": mod.golden_samples,
            "signal_widths": mod.signal_widths,
            "testbench_verilog": mod.testbench_verilog,
            "support_files": mod.support_files,
            "clock_signal": "tb.tb_clk",
            "monitored_signals": mod.monitored_signals,
            "iverilog_flags": mod.iverilog_flags,
        }
    }
    ver_comb = verify_rtl_candidate(row_stub, combined_code, max_diff_cycles=6, timeout_s=8.0)
    if not (ver_comb.get("compile_ok") and ver_comb.get("sim_ok") and not ver_comb.get("passed")):
        return None
    # Check if combined has strictly MORE mismatches than bug_b (so fixing bug_a -> bug_b improves monotonically!)
    comb_mm = int(ver_comb.get("mismatch_cycles", 0))
    b_mm = int(bug_b["vcd_result"].get("mismatch_cycles", 0))
    a_mm = int(bug_a["vcd_result"].get("mismatch_cycles", 0))
    if comb_mm > b_mm:
        return {
            "turn1_code": combined_code,
            "turn1_ver": ver_comb,
            "turn2_code": bug_b["buggy_code"],
            "turn2_ver": bug_b["vcd_result"],
            "fix1_desc": bug_a["bug_description"],
            "fix1_family": bug_a["bug_family"],
            "fix2_desc": bug_b["bug_description"],
            "fix2_family": bug_b["bug_family"],
        }
    if comb_mm > a_mm:
        return {
            "turn1_code": combined_code,
            "turn1_ver": ver_comb,
            "turn2_code": bug_a["buggy_code"],
            "turn2_ver": bug_a["vcd_result"],
            "fix1_desc": bug_b["bug_description"],
            "fix1_family": bug_b["bug_family"],
            "fix2_desc": bug_a["bug_description"],
            "fix2_family": bug_a["bug_family"],
        }
    return None


# ---------------------------------------------------------------------------
# OSS Repository Module Harvester
# ---------------------------------------------------------------------------


def _build_repo_index(repo_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Index module_name -> .v path and header_name -> .vh/.v path within a repo."""
    mod_map: dict[str, Path] = {}
    hdr_map: dict[str, Path] = {}
    for p in sorted(list(repo_dir.rglob("*.vh")) + list(repo_dir.rglob("*.v"))):
        if ".git" in p.parts:
            continue
        hdr_map.setdefault(p.name, p)
    for p in sorted(repo_dir.rglob("*.v")):
        rel_parts = [x.lower() for x in p.relative_to(repo_dir).parts[:-1]]
        if any(x in _SKIP_DIR_NAMES for x in rel_parts):
            continue
        if p.name.startswith("tb_") or p.name.endswith("_tb.v"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in re.findall(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\b", txt, re.M):
            mod_map.setdefault(m, p)
    return mod_map, hdr_map


def _collect_support_files(
    v_path: Path,
    source: str,
    mod_name: str,
    mod_map: dict[str, Path],
    hdr_map: dict[str, Path],
) -> dict[str, str]:
    """Resolve `include headers and direct same-repo sibling submodules (up to 4 files)."""
    support: dict[str, str] = {}
    queue: list[tuple[str, str]] = [(mod_name, source)]
    visited = {mod_name}

    while queue and len(support) < 4:
        cur_mod, cur_src = queue.pop(0)
        # Resolve `include "..."
        for inc in re.findall(r'^\s*`include\s+"([^"]+)"', cur_src, re.M):
            inc_name = Path(inc).name
            if inc_name not in support and inc_name in hdr_map:
                support[inc_name] = hdr_map[inc_name].read_text(encoding="utf-8", errors="ignore")
        # Resolve sibling module instantiations (heuristic: `<known_mod> [#(...)] <inst> (`)
        clean = strip_verilog_comments(cur_src)
        for cand_mod, cand_path in mod_map.items():
            if cand_mod in visited or cand_mod == cur_mod:
                continue
            if re.search(rf"\b{re.escape(cand_mod)}\s*(?:#\s*\(|\s+[A-Za-z_][A-Za-z0-9_]*\s*\()", clean):
                visited.add(cand_mod)
                sub_txt = cand_path.read_text(encoding="utf-8", errors="ignore")
                support[cand_path.name] = sub_txt
                queue.append((cand_mod, sub_txt))
                if len(support) >= 4:
                    break
    return support


def _evaluate_activity(samples: list[dict[str, Any]], monitored: list[str]) -> tuple[bool, int, float]:
    """Verify golden VCD outputs have genuine dynamic transitions and low post-reset X rate."""
    if len(samples) < 30:
        return False, 0, 1.0
    post_rst = samples[4:]
    total_transitions = 0
    active_signals = 0
    x_cells = 0
    total_cells = max(1, len(post_rst) * len(monitored))
    for sig in monitored:
        vals = [s["values"].get(sig, "x") for s in post_rst]
        x_cells += sum(1 for v in vals if "x" in v or "z" in v)
        defined = [v for v in vals if "x" not in v and "z" not in v]
        distinct = len(set(defined))
        trans = sum(1 for a, b in zip(defined, defined[1:]) if a != b)
        total_transitions += trans
        if distinct >= 2 and trans >= 2:
            active_signals += 1
    x_ratio = x_cells / total_cells
    is_active = active_signals >= 1 and total_transitions >= 3 and x_ratio <= 0.35
    return is_active, total_transitions, x_ratio


def _probe_single_file(
    repo: str,
    license_name: str,
    repo_dir: Path,
    v_path: Path,
    mod_map: dict[str, Path],
    hdr_map: dict[str, Path],
) -> ParsedModule | None:
    """Parse, compile, simulate, and activity-check one real OSS Verilog file."""
    try:
        source = v_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    n_lines = len(source.splitlines())
    if n_lines < 25 or n_lines > 460:
        return None
    # Skip Xilinx/Altera/Lattice vendor primitive wrappers
    if re.search(r"\b(SB_SPRAM|SB_PLL|BUFG|IBUF|OBUF|ODDR|IDDR|IDELAY|MMCME|PLLE|RAMB\d+|DSP48|FDRE|LUT\d)\b", source):
        return None

    rel_path = str(v_path.relative_to(repo_dir))
    m_mod = re.findall(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\b", strip_verilog_comments(source), re.M)
    if len(m_mod) != 1:
        return None
    mod_name = m_mod[0]
    ok_int, _ = check_dut_integrity(source, expected_module=mod_name)
    if not ok_int:
        return None
    support = _collect_support_files(v_path, source, mod_name, mod_map, hdr_map)

    for flags in (["-g2005"], ["-g2012"]):
        base_mod = parse_verilog_module(
            source,
            repo=repo,
            license_name=license_name,
            rel_path=rel_path,
            support_files=support,
            iverilog_flags=flags,
        )
        if base_mod is None:
            continue

        # Try compact parameter overrides if suggested, else defaults
        override_options = []
        compact_ov = _suggest_compact_param_overrides(base_mod)
        if compact_ov:
            override_options.append(compact_ov)
        override_options.append({})

        for ov in override_options:
            mod = (
                parse_verilog_module(
                    source,
                    repo=repo,
                    license_name=license_name,
                    rel_path=rel_path,
                    support_files=support,
                    iverilog_flags=flags,
                    param_overrides=ov,
                )
                if ov
                else base_mod
            )
            if mod is None:
                continue
            tb_v, monitored = generate_testbench(mod, n_cycles=56)
            sim = run_verilog_simulation(
                mod.source,
                tb_v,
                clock_signal="tb.tb_clk",
                monitored_signals=monitored,
                support_files=mod.support_files,
                iverilog_flags=flags,
                timeout_s=8.0,
            )
            if not (sim.get("compile_ok") and sim.get("sim_ok")):
                continue
            ok_act, _trans, _xrat = _evaluate_activity(sim["samples"], monitored)
            if not ok_act:
                continue

            # Ensure stub-zero fails VCD verification!
            stub_v = make_stub_zero_verilog(mod)
            stub_row = {
                "verifier": {
                    "module_name": mod.module_name,
                    "golden_verilog": mod.source,
                    "golden_samples": sim["samples"],
                    "signal_widths": sim["signal_widths"],
                    "testbench_verilog": tb_v,
                    "support_files": mod.support_files,
                    "clock_signal": "tb.tb_clk",
                    "monitored_signals": monitored,
                    "iverilog_flags": flags,
                }
            }
            stub_res = verify_rtl_candidate(stub_row, stub_v, timeout_s=8.0)
            if stub_res.get("passed"):
                continue

            mod.testbench_verilog = tb_v
            mod.monitored_signals = monitored
            mod.golden_samples = sim["samples"]
            mod.signal_widths = sim["signal_widths"]
            return mod
    return None


def harvest_oss_modules(
    roster: list[dict[str, Any]],
    *,
    max_workers: int = 8,
    disallowed_mod_names: set[str] | None = None,
) -> list[ParsedModule]:
    """Harvest verified, active, VCD-simulatable real OSS Verilog modules from `roster`."""
    jobs: list[tuple[str, str, Path, Path, dict[str, Path], dict[str, Path]]] = []
    for entry in roster:
        repo = entry["repo"]
        repo_dir = OSS_ROOT / repo.replace("/", "__")
        if not repo_dir.is_dir():
            continue
        lic = entry.get("license") or detect_license(repo_dir) or "OSS"
        mod_map, hdr_map = _build_repo_index(repo_dir)
        v_files: list[Path] = []
        for p in sorted(repo_dir.rglob("*.v")):
            rel_parts = [x.lower() for x in p.relative_to(repo_dir).parts[:-1]]
            if any(x in _SKIP_DIR_NAMES for x in rel_parts):
                continue
            if p.name.startswith("tb_") or p.name.endswith("_tb.v") or "test" in p.name.lower():
                continue
            v_files.append(p)
        # Prefer rtl/ files first, cap per repo to avoid scanning hundreds of board wrappers
        v_files.sort(key=lambda p: (0 if "rtl" in p.parts else 1, len(p.parts), str(p)))
        for p in v_files[:70]:
            jobs.append((repo, lic, repo_dir, p, mod_map, hdr_map))

    results: list[ParsedModule] = []
    seen_sha: set[str] = set()
    seen_names: set[str] = set(disallowed_mod_names or ())

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_probe_single_file, *job) for job in jobs]
        for fut in concurrent.futures.as_completed(futs):
            mod = fut.result()
            if mod is None:
                continue
            if mod.source_sha in seen_sha or mod.module_name in seen_names:
                continue
            seen_sha.add(mod.source_sha)
            seen_names.add(mod.module_name)
            results.append(mod)

    results.sort(key=lambda m: (m.repo, m.rel_path))
    return results


# ---------------------------------------------------------------------------
# Specification & Rich Hardware Thinking Trace Builders
# ---------------------------------------------------------------------------


def _extract_module_comments(source: str) -> str:
    """Extract informative header/architectural comments from the OSS Verilog file."""
    out: list[str] = []
    for ln in source.splitlines()[:60]:
        s = ln.strip()
        if s.startswith("//"):
            txt = s.lstrip("/").strip()
            if not txt or set(txt) <= set("-=*/#"):
                continue
            if any(skip in txt.lower() for skip in ("copyright", "permission is hereby", "spdx", "redistribution", "licensed under", "warranty", "author:")):
                continue
            out.append(txt)
            if len(out) >= 8:
                break
    return " ".join(out)[:600]


def _summarize_architecture_from_source(mod: ParsedModule) -> dict[str, Any]:
    """Derive faithful behavioral/timing metadata directly from the real OSS module."""
    clean = strip_verilog_comments(mod.source)
    has_seq = bool(re.search(r"always\s*@\s*\([^)]*(posedge|negedge)", clean))
    has_async_rst = bool(re.search(r"always\s*@\s*\([^)]*(posedge|negedge)[^)]*,\s*(posedge|negedge)\s+[A-Za-z0-9_]*(rst|reset)", clean, re.I))
    has_comb = bool(re.search(r"always\s*@\s*\(\s*\*\s*\)|\bassign\b", clean))
    has_mem = bool(re.search(r"\breg\s*\[[^\]]+\]\s*[A-Za-z_][A-Za-z0-9_]*\s*\[", clean))
    states = list(dict.fromkeys(re.findall(r"\b(STATE_[A-Z0-9_]+|ST_[A-Z0-9_]+|S_[A-Z0-9_]+)\b", clean)))[:8]

    # Collect reset values of output/internal regs from reset blocks
    reset_vals: list[str] = []
    lines = mod.source.splitlines()
    for i, raw in enumerate(lines):
        cp = raw.split("//", 1)[0]
        if re.search(r"\bif\s*\(\s*!?\s*~?\s*[A-Za-z0-9_]*(rst|reset)[A-Za-z0-9_]*\s*\)", cp, re.I):
            for k in range(i + 1, min(len(lines), i + 20)):
                ck = lines[k].split("//", 1)[0].strip()
                if ck.startswith("else") or ck == "end":
                    break
                if "<=" in ck and ck.endswith(";"):
                    reset_vals.append(ck.rstrip(";"))
            if reset_vals:
                break

    # Collect key continuous assignments & state transitions (high-level behavioral summary)
    comb_assigns = []
    for m in re.finditer(r"\bassign\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]{1,90});", clean):
        comb_assigns.append(f"`{m.group(1)}` = `{m.group(2).strip()}`")
        if len(comb_assigns) >= 8:
            break

    return {
        "sequential": has_seq,
        "async_reset": has_async_rst,
        "combinational": has_comb,
        "has_memory": has_mem,
        "fsm_states": states,
        "reset_vals": reset_vals[:8],
        "comb_assigns": comb_assigns,
    }


def _format_golden_vcd_excerpt(mod: ParsedModule, max_rows: int = 8) -> str:
    """Format an illustrative golden VCD cycle excerpt showing exact cycle-by-cycle output behavior."""
    if not mod.golden_samples:
        return ""
    # Pick cycles spanning reset + first active transitions
    chosen_idxs: list[int] = []
    if len(mod.golden_samples) >= 3:
        chosen_idxs.extend([0, 2, 3, 4, 5, 6, 7, 8])
    else:
        chosen_idxs = list(range(len(mod.golden_samples)))
    chosen_idxs = [i for i in chosen_idxs if i < len(mod.golden_samples)][:max_rows]

    out_lines = []
    mon = mod.monitored_signals[:8]
    for idx in chosen_idxs:
        s = mod.golden_samples[idx]
        vals = []
        for sig in mon:
            short = sig.split(".")[-1]
            w = mod.signal_widths.get(sig, 1)
            vals.append(f"{short}={format_signal_value(s['values'].get(sig, 'x'), w)}")
        out_lines.append(f"  cycle {s['cycle']:2d}: " + ", ".join(vals))
    return "\n".join(out_lines)


def _format_diff_snippet(before: str, after: str, max_lines: int = 16) -> str:
    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), fromfile="buggy.v", tofile="fixed.v", lineterm="", n=1))
    return "\n".join(diff[:max_lines])


def _make_verifier_dict(mod: ParsedModule, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "module_name": mod.module_name,
        "golden_verilog": mod.source,
        "testbench_verilog": mod.testbench_verilog,
        "support_files": mod.support_files,
        "clock_signal": "tb.tb_clk",
        "monitored_signals": mod.monitored_signals,
        "iverilog_flags": mod.iverilog_flags,
        "vcd_filename": "sim.vcd",
        "sample_edge": "posedge",
        "param_overrides": mod.param_overrides,
    }


# ---------------------------------------------------------------------------
# Row Builders for the 3 Tracks
# ---------------------------------------------------------------------------


_SYSTEM_PROMPT = (
    "You are a senior ASIC/FPGA RTL design and verification engineer specializing in synthesizable "
    "Verilog-2005 and SystemVerilog hardware modules. Reason carefully about clock-edge timing, "
    "synchronous/asynchronous reset polarity, non-blocking vs blocking assignments, handshake/backpressure "
    "invariants, bit widths, and VCD waveform transitions before outputting clean, compilable RTL."
)


def build_bugfix_row(mod: ParsedModule, bug: dict[str, Any], *, split: str, idx: int) -> dict[str, Any]:
    """Track 1: `verilog-rtl-bugfix` — repair a real OSS Verilog module from VCD failure diffs."""
    ver = bug["vcd_result"]
    first_mm = (ver.get("first_mismatches") or [{}])[0]
    first_cyc = first_mm.get("cycle", 0)
    first_diffs = first_mm.get("diffs") or []
    first_diff_str = ", ".join(f"{d['signal']} expected={d['expected']} got={d['got']}" for d in first_diffs[:4])

    param_note = ""
    if mod.param_overrides:
        ov_str = ", ".join(f"{k}={v}" for k, v in mod.param_overrides.items())
        param_note = f"\nTestbench parameter overrides: `{ov_str}`."
    sup_note = ""
    if mod.support_files:
        sup_note = f"\nLinked repository support files: `{', '.join(sorted(mod.support_files.keys()))}`."

    user_prompt = (
        f"Repair the synthesizable Verilog RTL bug in module `{mod.module_name}` "
        f"(harvested from OSS repository `{mod.repo}`, file `{mod.rel_path}`, license `{mod.license}`).{param_note}{sup_note}\n\n"
        f"### Observed `iverilog` + `vvp` VCD Simulation Failure\n"
        f"```\n{ver['diff_summary']}\n```\n\n"
        f"### Buggy Verilog Module (`{mod.module_name}`)\n"
        f"```verilog\n{bug['buggy_code'].rstrip()}\n```\n\n"
        f"Diagnose the root-cause RTL defect from the cycle-accurate VCD mismatch above and return ONLY the "
        f"repaired synthesizable Verilog module inside a single ```verilog ... ``` code block, preserving the "
        f"exact module name `{mod.module_name}` and port interface."
    )

    bug_family = bug["bug_family"]
    diff_snip = _format_diff_snippet(bug["buggy_code"], mod.source, max_lines=14)
    per_sig = ", ".join(f"`{k}` ({v} cycles)" for k, v in list((ver.get("per_signal_mismatches") or {}).items())[:5])

    thinking = (
        f"Let's trace the VCD simulation failure on `{mod.module_name}` (`{mod.repo}`).\n"
        f"1. **Waveform Failure Analysis**: The candidate compiles cleanly with `iverilog`, achieving "
        f"{ver['matched_cycles']}/{ver['total_cycles']} matching clock cycles "
        f"({ver['cycle_accuracy'] * 100:.1f}% cycle accuracy, {ver['mismatch_cycles']} diverging cycles). "
        f"The earliest divergence occurs at **cycle {first_cyc}**: {first_diff_str}. "
        f"Affected output signals: {per_sig or 'monitored outputs'}.\n"
        f"2. **RTL Root Cause ({bug_family})**: Inspecting `{mod.module_name}` around the logic driving those outputs, "
        f"{bug['bug_description']} "
        + (
            "In Verilog sequential `always @(posedge ...)` blocks, blocking `=` assignments update registers immediately "
            "within the active event region rather than scheduling NBA updates, collapsing pipeline stages or racing state reads."
            if bug_family == "blocking_in_sequential"
            else "Missing or wrong reset initialization leaves sequential state unknown (`x`) or mis-seeded during reset and recovery cycles."
            if bug_family == "missing_reset_assign"
            else "The inverted or weakened handshake/backpressure guard breaks ready/valid transfer or FIFO full/empty gating under stalls."
            if bug_family == "handshake_backpressure_invert"
            else "The off-by-one increment/decrement or boundary comparison shifts pointer wraparound and counter phase by a cycle."
            if bug_family == "pointer_or_counter_off_by_one"
            else "The corrupted bit-slice, shift direction, bitwise operator, or concatenation order scrambles datapath bits immediately."
            if bug_family == "bit_slice_or_shift_corruption"
            else "The wrong next-state transition or swapped conditional branch steers the controller into the wrong cycle behavior."
        )
        + f"\n3. **Targeted Fix**: Restoring the exact intended RTL behavior:\n{diff_snip}\n"
        f"With this fix, every monitored output aligns with the golden VCD across all {ver['total_cycles']} clock edges, "
        f"including reset assertion, burst traffic, backpressure stalls, and mid-stream reset recovery."
    )

    return {
        "id": f"wave28e-{split}-bugfix-{idx:03d}-{mod.module_name}",
        "schema": SCHEMA_VERSION,
        "split": split,
        "track": "verilog-rtl-bugfix",
        "language": "verilog",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": f"```verilog\n{mod.source.rstrip()}\n```"},
                ],
            },
        ],
        "verifier": _make_verifier_dict(mod, "verilog_rtl_bugfix"),
        "metadata": {
            "oss_repo": mod.repo,
            "oss_file": mod.rel_path,
            "oss_license": mod.license,
            "module_name": mod.module_name,
            "category": mod.category,
            "bug_family": bug_family,
            "bug_description": bug["bug_description"],
            "buggy_verilog": bug["buggy_code"],
            "buggy_cycle_accuracy": ver["cycle_accuracy"],
            "buggy_mismatch_cycles": ver["mismatch_cycles"],
            "line_count": mod.line_count,
            "source_sha": mod.source_sha,
            "diff_lines": bug["diff_lines"],
        },
    }


def build_synthesize_row(
    mod: ParsedModule,
    bug_for_neg: dict[str, Any] | None,
    *,
    split: str,
    idx: int,
) -> dict[str, Any]:
    """Track 2: `verilog-rtl-synthesize` — implement a real OSS Verilog module from port + cycle-accurate spec."""
    arch = _summarize_architecture_from_source(mod)
    doc_notes = _extract_module_comments(mod.source)
    vcd_excerpt = _format_golden_vcd_excerpt(mod, max_rows=8)

    port_table_lines = []
    for p in mod.ports:
        w_desc = f"[{p.width - 1}:0] ({p.width}-bit)" if p.width > 1 else "1-bit"
        port_table_lines.append(f"- `{p.name}` (`{p.direction}`, {w_desc})")
    port_table = "\n".join(port_table_lines)

    clk_desc = ", ".join(f"`{c}` (rising edge)" for c in mod.clock_ports) if mod.clock_ports else "Purely combinational (no clock port)"
    rst_desc = (
        ", ".join(f"`{r}` ({'active-low' if al else 'active-high'})" for r, al in mod.reset_ports)
        if mod.reset_ports
        else "None"
    )
    rst_type = "asynchronous" if arch["async_reset"] else ("synchronous" if mod.reset_ports else "none")

    spec_bullets = [
        f"- **Functional Category**: `{mod.category}` (derived from `{mod.repo}`, `{mod.rel_path}`)",
        f"- **Clocking**: {clk_desc}",
        f"- **Reset**: {rst_desc} ({rst_type})",
    ]
    if mod.param_overrides:
        ov_str = ", ".join(f"`{k}={v}`" for k, v in mod.param_overrides.items())
        spec_bullets.append(f"- **Active Testbench Parameterization**: {ov_str}")
    if doc_notes:
        spec_bullets.append(f"- **Design Notes**: {doc_notes}")
    if arch["fsm_states"]:
        spec_bullets.append(f"- **Controller / FSM States**: {', '.join(f'`{s}`' for s in arch['fsm_states'])}")
    if arch["reset_vals"]:
        spec_bullets.append("- **Reset Initialization**: " + "; ".join(f"`{rv}`" for rv in arch["reset_vals"][:6]))
    if arch["comb_assigns"]:
        spec_bullets.append("- **Key Output / Datapath Relations**: " + "; ".join(arch["comb_assigns"][:6]))
    if arch["has_memory"]:
        spec_bullets.append("- **Internal Storage**: Uses an indexed register/memory array for buffered state.")

    user_prompt = (
        f"Implement the synthesizable Verilog-2005 module `{mod.module_name}` matching the exact port "
        f"declaration and cycle-accurate specification below.\n\n"
        f"### Required Module Header\n"
        f"```verilog\n{mod.header_decl}\n```\n\n"
        f"### Port Summary\n{port_table}\n\n"
        f"### Cycle-Accurate Timing & Protocol Specification\n"
        + "\n".join(spec_bullets)
        + "\n\n"
        f"### Reference Cycle-Accurate VCD Timing Excerpt (Post-Edge Sampled)\n"
        f"```\n{vcd_excerpt}\n```\n\n"
        f"Write clean, synthesizable Verilog (`iverilog` {' '.join(mod.iverilog_flags)}) passing 100% of "
        f"clock edges across reset, burst transfers, backpressure stalls, and reset recovery. "
        f"Output ONLY the complete module inside a single ```verilog ... ``` code block."
    )

    in_names = ", ".join(f"`{p.name}`" for p in mod.ports if p.direction == "input")
    out_names = ", ".join(f"`{p.name}`" for p in mod.ports if p.direction == "output")
    thinking = (
        f"Let's design `{mod.module_name}` to satisfy the exact cycle-accurate protocol and port contract.\n"
        f"1. **Interface & Parameters**: Inputs are {in_names}; monitored outputs are {out_names}. "
        f"We must preserve the verbatim module header and parameter defaults so testbench instantiation "
        f"(including any parameter overrides) binds cleanly with `iverilog`.\n"
        f"2. **Clocking & Reset Discipline**: Clocking is {clk_desc}, with reset {rst_desc} ({rst_type}). "
        + (
            "All sequential registers must use non-blocking `<=` assignments inside `always @(posedge ...)` blocks, "
            "and reset must deterministically initialize control/output state so cycle 0 and post-reset recovery match the golden VCD without `x` propagation."
            if arch["sequential"]
            else "All logic is combinational (`assign` / `always @*`) with complete default assignments to avoid inferred latches."
        )
        + "\n"
        f"3. **Cycle-Exact Datapath & Handshake Alignment**: Cross-checking the reference VCD timing excerpt "
        f"confirms the exact reset state, output latency, and bit-level ordering for `{mod.module_name}`. "
        f"Let's write the complete synthesizable Verilog-2005 implementation."
    )

    return {
        "id": f"wave28e-{split}-synth-{idx:03d}-{mod.module_name}",
        "schema": SCHEMA_VERSION,
        "split": split,
        "track": "verilog-rtl-synthesize",
        "language": "verilog",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": f"```verilog\n{mod.source.rstrip()}\n```"},
                ],
            },
        ],
        "verifier": _make_verifier_dict(mod, "verilog_rtl_synthesize"),
        "metadata": {
            "oss_repo": mod.repo,
            "oss_file": mod.rel_path,
            "oss_license": mod.license,
            "module_name": mod.module_name,
            "category": mod.category,
            "line_count": mod.line_count,
            "source_sha": mod.source_sha,
            "negative_buggy_verilog": bug_for_neg["buggy_code"] if bug_for_neg else None,
        },
    }


def build_rtl_loop_row(
    mod: ParsedModule,
    bugs: list[dict[str, Any]],
    *,
    split: str,
    idx: int,
    trajectory_mode: str,  # "compile_then_vcd_3turn" | "two_bug_3turn" | "vcd_2turn"
) -> dict[str, Any] | None:
    """Track 3: `rtl-loop-waveform-debug` — genuine 2-to-3-turn live `RtlLoopEnv` trajectory."""
    if not bugs:
        return None
    primary_bug = bugs[0]
    param_note = ""
    if mod.param_overrides:
        ov_str = ", ".join(f"{k}={v}" for k, v in mod.param_overrides.items())
        param_note = f" (testbench overrides: `{ov_str}`)"

    # Base initial prompt for RtlLoopEnv
    # For compile_then_vcd_3turn or vcd_2turn, present the buggy baseline module and ask to debug with simulate_verilog!
    # For two_bug_3turn, present the combined two-bug module!
    two_bug_info = None
    if trajectory_mode == "two_bug_3turn" and len(bugs) >= 2:
        two_bug_info = make_combined_two_bug_variant(mod, bugs[0], bugs[1])
        if two_bug_info is None:
            trajectory_mode = "compile_then_vcd_3turn"

    if trajectory_mode == "two_bug_3turn" and two_bug_info is not None:
        starter_code = two_bug_info["turn1_code"]
        mode_used = "two_bug_3turn"
    elif trajectory_mode == "compile_then_vcd_3turn":
        starter_code, compile_err_desc = inject_compile_error(primary_bug["buggy_code"], variant=idx)
        mode_used = "compile_then_vcd_3turn"
    else:
        starter_code = primary_bug["buggy_code"]
        mode_used = "vcd_2turn"

    user_prompt = (
        f"Debug and repair the synthesizable Verilog module `{mod.module_name}`{param_note} "
        f"(OSS source: `{mod.repo}`, `{mod.rel_path}`, license `{mod.license}`).\n\n"
        f"### Current Flawed Verilog Module\n"
        f"```verilog\n{starter_code.rstrip()}\n```\n\n"
        f"Use the live `simulate_verilog` simulator tool to compile with `iverilog`, capture real `vvp` VCD "
        f"waveforms, inspect any compiler diagnostics or cycle-by-cycle signal diffs, repair all defects, "
        f"and submit the final 100%-verified module."
    )

    base_row = {
        "id": f"wave28e-{split}-rtlloop-{idx:03d}-{mod.module_name}",
        "schema": SCHEMA_VERSION,
        "split": split,
        "track": "rtl-loop-waveform-debug",
        "language": "verilog",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "verifier": _make_verifier_dict(mod, "rtl_loop_waveform_debug"),
    }

    env = RtlLoopEnv(base_row, max_turns=4, obs_role="tool", max_diff_cycles=6)
    turn_metrics: list[dict[str, Any]] = []

    if mode_used == "compile_then_vcd_3turn":
        # Turn 1: simulate starter_code -> hits real iverilog compile error!
        t1_think = (
            f"Before editing `{mod.module_name}` blindly, let's invoke `simulate_verilog` on the current RTL "
            f"to get exact `iverilog` compiler diagnostics and cycle-accurate VCD waveform feedback."
        )
        s1 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": starter_code}),
            thinking=t1_think,
        )
        if s1.tool_result.get("compile_ok", True):
            # Didn't trigger compile error -> fall back cleanly to vcd_2turn
            return build_rtl_loop_row(mod, bugs, split=split, idx=idx, trajectory_mode="vcd_2turn")
        turn_metrics.append({
            "turn": 1,
            "compile_ok": False,
            "passed": False,
            "cycle_accuracy": 0.0,
            "reason": s1.tool_result.get("reason"),
        })

        # Turn 2: fix compile error, submit primary_bug["buggy_code"] -> hits real VCD waveform diff!
        first_err = s1.tool_result.get("first_error") or (s1.tool_result.get("compiler_stderr") or "")[:160]
        err_lines = s1.tool_result.get("error_lines") or []
        t2_think = (
            f"`iverilog` rejected the module with a compile error ({first_err}; lines {err_lines}). "
            f"Specifically: {compile_err_desc}. Let's fix the syntax/binding error first and re-run "
            f"`simulate_verilog` so `vvp` can dump the VCD waveform and reveal any functional timing bugs."
        )
        s2 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": primary_bug["buggy_code"]}),
            thinking=t2_think,
        )
        if not (s2.tool_result.get("compile_ok") and s2.tool_result.get("sim_ok") and not s2.tool_result.get("passed")):
            return None
        turn_metrics.append({
            "turn": 2,
            "compile_ok": True,
            "passed": False,
            "cycle_accuracy": float(s2.tool_result.get("cycle_accuracy", 0.0)),
            "mismatch_cycles": int(s2.tool_result.get("mismatch_cycles", 0)),
            "reason": s2.tool_result.get("reason"),
        })

        # Turn 3: diagnose exact VCD cycle diff and emit final verified RTL!
        mm_list = s2.tool_result.get("first_mismatches") or []
        mm0 = mm_list[0] if mm_list else {"cycle": 0, "diffs": []}
        mm0_desc = ", ".join(f"`{d['signal']}` expected={d['expected']} got={d['got']}" for d in (mm0.get("diffs") or [])[:4])
        diff_snip = _format_diff_snippet(primary_bug["buggy_code"], mod.source, max_lines=12)
        t3_think = (
            f"The module now compiles cleanly with `iverilog`, reaching {s2.tool_result['matched_cycles']}/"
            f"{s2.tool_result['total_cycles']} matching cycles ({s2.tool_result['cycle_accuracy'] * 100:.1f}% accuracy), "
            f"but diverges starting at **cycle {mm0.get('cycle')}**: {mm0_desc}.\n"
            f"Tracing `{mod.module_name}` to the logic driving those signals reveals a `{primary_bug['bug_family']}` bug: "
            f"{primary_bug['bug_description']}\n"
            f"Applying the exact RTL repair:\n{diff_snip}\n"
            f"This restores cycle-accurate behavior across all {s2.tool_result['total_cycles']} clock edges; "
            f"submitting the final verified Verilog module."
        )
        s3 = env.step(f"```verilog\n{mod.source.rstrip()}\n```", thinking=t3_think)
        if not (s3.done and s3.passed):
            return None
        turn_metrics.append({
            "turn": 3,
            "compile_ok": True,
            "passed": True,
            "cycle_accuracy": 1.0,
            "mismatch_cycles": 0,
            "reason": "passed",
        })
        n_turns = 3

    elif mode_used == "two_bug_3turn" and two_bug_info is not None:
        # Turn 1: simulate combined two-bug RTL
        t1_think = (
            f"Let's run `simulate_verilog` on the current `{mod.module_name}` implementation to capture its "
            f"VCD waveform against the reference testbench and isolate the earliest diverging clock cycle."
        )
        s1 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": two_bug_info["turn1_code"]}),
            thinking=t1_think,
        )
        if not (s1.tool_result.get("compile_ok") and not s1.tool_result.get("passed")):
            return None
        mm1 = (s1.tool_result.get("first_mismatches") or [{"cycle": 0, "diffs": []}])[0]
        mm1_desc = ", ".join(f"`{d['signal']}` expected={d['expected']} got={d['got']}" for d in (mm1.get("diffs") or [])[:4])
        turn_metrics.append({
            "turn": 1,
            "compile_ok": True,
            "passed": False,
            "cycle_accuracy": float(s1.tool_result.get("cycle_accuracy", 0.0)),
            "mismatch_cycles": int(s1.tool_result.get("mismatch_cycles", 0)),
            "reason": s1.tool_result.get("reason"),
        })

        # Turn 2: fix Bug 1 -> strictly fewer mismatches in VCD!
        t2_think = (
            f"At **cycle {mm1.get('cycle')}**, the VCD waveform shows {mm1_desc} "
            f"({s1.tool_result['mismatch_cycles']} mismatching cycles, {s1.tool_result['cycle_accuracy'] * 100:.1f}% accuracy). "
            f"Inspecting `{mod.module_name}` pinpoints a `{two_bug_info['fix1_family']}` defect: "
            f"{two_bug_info['fix1_desc']} Let's fix this defect first and re-run `simulate_verilog` to check "
            f"whether any secondary waveform mismatches remain."
        )
        s2 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": two_bug_info["turn2_code"]}),
            thinking=t2_think,
        )
        if not (
            s2.tool_result.get("compile_ok")
            and not s2.tool_result.get("passed")
            and int(s2.tool_result.get("mismatch_cycles", 9999)) < int(s1.tool_result.get("mismatch_cycles", 0))
        ):
            return None
        mm2 = (s2.tool_result.get("first_mismatches") or [{"cycle": 0, "diffs": []}])[0]
        mm2_desc = ", ".join(f"`{d['signal']}` expected={d['expected']} got={d['got']}" for d in (mm2.get("diffs") or [])[:4])
        turn_metrics.append({
            "turn": 2,
            "compile_ok": True,
            "passed": False,
            "cycle_accuracy": float(s2.tool_result.get("cycle_accuracy", 0.0)),
            "mismatch_cycles": int(s2.tool_result.get("mismatch_cycles", 0)),
            "reason": s2.tool_result.get("reason"),
        })

        # Turn 3: diagnose remaining Bug 2 from updated VCD diff and emit verified gold RTL!
        diff_snip = _format_diff_snippet(two_bug_info["turn2_code"], mod.source, max_lines=12)
        t3_think = (
            f"Good monotonic progress: mismatching cycles dropped from {s1.tool_result['mismatch_cycles']} down to "
            f"{s2.tool_result['mismatch_cycles']} (cycle accuracy improved from "
            f"{s1.tool_result['cycle_accuracy'] * 100:.1f}% to {s2.tool_result['cycle_accuracy'] * 100:.1f}%). "
            f"The remaining divergence starts at **cycle {mm2.get('cycle')}**: {mm2_desc}.\n"
            f"That points directly to a second `{two_bug_info['fix2_family']}` bug: {two_bug_info['fix2_desc']}\n"
            f"Applying the final fix:\n{diff_snip}\n"
            f"Both defects are now resolved; submitting the final verified Verilog module."
        )
        s3 = env.step(f"```verilog\n{mod.source.rstrip()}\n```", thinking=t3_think)
        if not (s3.done and s3.passed):
            return None
        turn_metrics.append({
            "turn": 3,
            "compile_ok": True,
            "passed": True,
            "cycle_accuracy": 1.0,
            "mismatch_cycles": 0,
            "reason": "passed",
        })
        n_turns = 3

    else:
        # 2-turn trajectory: Turn 1 subtle VCD mismatch -> Turn 2 diagnose & fix -> PASS
        t1_think = (
            f"Let's simulate the current `{mod.module_name}` RTL using `simulate_verilog` to inspect the exact "
            f"clock edges and output signals where the VCD waveform diverges from the golden reference."
        )
        s1 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": starter_code}),
            thinking=t1_think,
        )
        if not (s1.tool_result.get("compile_ok") and s1.tool_result.get("sim_ok") and not s1.tool_result.get("passed")):
            return None
        mm1 = (s1.tool_result.get("first_mismatches") or [{"cycle": 0, "diffs": []}])[0]
        mm1_desc = ", ".join(f"`{d['signal']}` expected={d['expected']} got={d['got']}" for d in (mm1.get("diffs") or [])[:4])
        turn_metrics.append({
            "turn": 1,
            "compile_ok": True,
            "passed": False,
            "cycle_accuracy": float(s1.tool_result.get("cycle_accuracy", 0.0)),
            "mismatch_cycles": int(s1.tool_result.get("mismatch_cycles", 0)),
            "reason": s1.tool_result.get("reason"),
        })

        diff_snip = _format_diff_snippet(starter_code, mod.source, max_lines=12)
        t2_think = (
            f"The VCD waveform comparison shows {s1.tool_result['matched_cycles']}/{s1.tool_result['total_cycles']} "
            f"matching clock edges ({s1.tool_result['cycle_accuracy'] * 100:.1f}% cycle accuracy), with the first "
            f"mismatch at **cycle {mm1.get('cycle')}**: {mm1_desc}.\n"
            f"Tracing those signals inside `{mod.module_name}` isolates a `{primary_bug['bug_family']}` defect: "
            f"{primary_bug['bug_description']}\n"
            f"Fixing the root cause:\n{diff_snip}\n"
            f"All monitored signals now match the golden VCD across all {s1.tool_result['total_cycles']} cycles; "
            f"submitting the final verified Verilog module."
        )
        s2 = env.step(f"```verilog\n{mod.source.rstrip()}\n```", thinking=t2_think)
        if not (s2.done and s2.passed):
            return None
        turn_metrics.append({
            "turn": 2,
            "compile_ok": True,
            "passed": True,
            "cycle_accuracy": 1.0,
            "mismatch_cycles": 0,
            "reason": "passed",
        })
        n_turns = 2

    return {
        **base_row,
        "messages": env.messages,
        "metadata": {
            "oss_repo": mod.repo,
            "oss_file": mod.rel_path,
            "oss_license": mod.license,
            "module_name": mod.module_name,
            "category": mod.category,
            "trajectory_mode": mode_used,
            "num_assistant_turns": n_turns,
            "turn_metrics": turn_metrics,
            "turn1_draft_verilog": starter_code,
            "bug_family": primary_bug["bug_family"],
            "line_count": mod.line_count,
            "source_sha": mod.source_sha,
        },
    }


# ---------------------------------------------------------------------------
# Split Construction (Balanced Across Repos, Bug Families & Tracks)
# ---------------------------------------------------------------------------


def _select_balanced_modules(
    pool: list[ParsedModule],
    target: int,
    *,
    standalone_only: bool = False,
    max_lines: int = 460,
    preferred_repos_order: list[str] | None = None,
    avoid_names: set[str] | None = None,
) -> list[ParsedModule]:
    """Round-robin across repos so no single OSS repository dominates a track; prefers unused modules first."""
    filtered = [
        m for m in pool
        if m.line_count <= max_lines and (not standalone_only or not m.support_files)
    ]
    avoid = avoid_names or set()
    by_repo: dict[str, list[ParsedModule]] = {}
    for m in filtered:
        by_repo.setdefault(m.repo, []).append(m)
    # Within each repo, put modules NOT in `avoid` first so tracks maximize unique module diversity
    for r in by_repo:
        by_repo[r].sort(key=lambda m: (1 if m.module_name in avoid else 0, m.rel_path))

    repos = sorted(by_repo.keys())
    if preferred_repos_order:
        order_idx = {r: i for i, r in enumerate(preferred_repos_order)}
        repos.sort(key=lambda r: order_idx.get(r, 999))

    selected: list[ParsedModule] = []
    ptrs = {r: 0 for r in repos}
    while len(selected) < target:
        progressed = False
        for r in repos:
            if len(selected) >= target:
                break
            lst = by_repo[r]
            if ptrs[r] < len(lst):
                selected.append(lst[ptrs[r]])
                ptrs[r] += 1
                progressed = True
        if not progressed:
            break
    return selected


def build_split_rows(
    pool: list[ParsedModule],
    *,
    split: str,
    target_per_track: int,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Build all 3 tracks (`verilog-rtl-bugfix`, `verilog-rtl-synthesize`, `rtl-loop-waveform-debug`)."""
    print(f"[wave28e] [{split}] Finding VCD-verified bugs across {len(pool)} harvested OSS modules...", file=sys.stderr, flush=True)
    bug_families = [name for name, _ in _ALL_MUTATORS]

    def _bugs_for_mod(args: tuple[int, ParsedModule]) -> tuple[str, list[dict[str, Any]]]:
        i, m = args
        # Rotate preferred bug families for even distribution across all 6 families
        rotated = bug_families[i % len(bug_families) :] + bug_families[: i % len(bug_families)]
        return m.module_name, find_verified_bugs(m, preferred_families=rotated, max_bugs=3)

    bugs_by_mod: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for mod_name, blist in ex.map(_bugs_for_mod, enumerate(pool)):
            bugs_by_mod[mod_name] = blist

    buggy_pool = [m for m in pool if bugs_by_mod.get(m.module_name)]
    synth_pool = [m for m in pool if not m.support_files and m.line_count <= 320]
    if len(synth_pool) < target_per_track:
        synth_pool = list(pool)

    print(
        f"[wave28e] [{split}] Pool ready: total={len(pool)}, with_verified_bugs={len(buggy_pool)}, "
        f"standalone_synth={len(synth_pool)}",
        file=sys.stderr,
        flush=True,
    )

    # Track 1: verilog-rtl-bugfix
    bugfix_rows: list[dict[str, Any]] = []
    bf_mods = _select_balanced_modules(buggy_pool, target_per_track)
    # If pool < target_per_track, use distinct secondary bugs on existing modules
    used_bf_pairs: set[tuple[str, str]] = set()
    for m in bf_mods:
        blist = bugs_by_mod[m.module_name]
        b = blist[0]
        used_bf_pairs.add((m.module_name, b["bug_family"]))
        bugfix_rows.append(build_bugfix_row(m, b, split=split, idx=len(bugfix_rows) + 1))
    # Top-up with distinct bug families if pool had fewer unique modules than target_per_track
    if len(bugfix_rows) < target_per_track:
        for bug_slot in (1, 2):
            for m in _select_balanced_modules(buggy_pool, len(buggy_pool)):
                if len(bugfix_rows) >= target_per_track:
                    break
                blist = bugs_by_mod[m.module_name]
                if len(blist) > bug_slot:
                    b = blist[bug_slot]
                    if (m.module_name, b["bug_family"]) not in used_bf_pairs:
                        used_bf_pairs.add((m.module_name, b["bug_family"]))
                        bugfix_rows.append(build_bugfix_row(m, b, split=split, idx=len(bugfix_rows) + 1))

    # Track 2: verilog-rtl-synthesize (prefer modules not already used in Track 1)
    used_t1 = {r["metadata"]["module_name"] for r in bugfix_rows}
    synth_mods = _select_balanced_modules(
        synth_pool, target_per_track, standalone_only=True, max_lines=320, avoid_names=used_t1
    )
    if len(synth_mods) < target_per_track:
        have = {m.module_name for m in synth_mods}
        extra = [
            m for m in _select_balanced_modules(pool, target_per_track * 2, avoid_names=used_t1 | have)
            if m.module_name not in have
        ]
        synth_mods.extend(extra[: target_per_track - len(synth_mods)])
    synth_rows: list[dict[str, Any]] = []
    for m in synth_mods[:target_per_track]:
        neg_b = (bugs_by_mod.get(m.module_name) or [None])[0]
        synth_rows.append(build_synthesize_row(m, neg_b, split=split, idx=len(synth_rows) + 1))

    # Track 3: rtl-loop-waveform-debug (live RtlLoopEnv 2-to-3-turn trajectories!)
    used_t12 = used_t1 | {r["metadata"]["module_name"] for r in synth_rows}
    loop_modes = ["compile_then_vcd_3turn", "two_bug_3turn", "vcd_2turn"]
    loop_mods = _select_balanced_modules(
        buggy_pool, max(target_per_track, len(buggy_pool)), avoid_names=used_t12
    )
    loop_rows: list[dict[str, Any]] = []
    used_loop_keys: set[tuple[str, str]] = set()

    def _build_loop_job(args: tuple[int, ParsedModule, list[dict[str, Any]], str]) -> dict[str, Any] | None:
        i, m, blist, mode = args
        return build_rtl_loop_row(m, blist, split=split, idx=i, trajectory_mode=mode)

    loop_jobs: list[tuple[int, ParsedModule, list[dict[str, Any]], str]] = []
    for k, m in enumerate(loop_mods):
        mode = loop_modes[k % len(loop_modes)]
        blist = list(bugs_by_mod[m.module_name])
        # Use a different bug than Track 1 when available for extra diversity!
        if len(blist) >= 2:
            blist = blist[1:] + blist[:1]
        loop_jobs.append((k + 1, m, blist, mode))

    # Also prepare secondary jobs in case pool < target_per_track
    extra_idx = len(loop_jobs) + 1
    for k, m in enumerate(loop_mods):
        blist = list(bugs_by_mod[m.module_name])
        if len(blist) >= 2:
            alt_mode = loop_modes[(k + 1) % len(loop_modes)]
            loop_jobs.append((extra_idx, m, blist, alt_mode))
            extra_idx += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for row in ex.map(_build_loop_job, loop_jobs):
            if row is None:
                continue
            key = (row["metadata"]["module_name"], row["metadata"]["trajectory_mode"])
            if key in used_loop_keys:
                continue
            used_loop_keys.add(key)
            row["id"] = f"wave28e-{split}-rtlloop-{len(loop_rows) + 1:03d}-{row['metadata']['module_name']}"
            loop_rows.append(row)
            if len(loop_rows) >= target_per_track:
                break

    print(
        f"[wave28e] [{split}] Built tracks: bugfix={len(bugfix_rows)}, synth={len(synth_rows)}, rtlloop={len(loop_rows)}",
        file=sys.stderr,
        flush=True,
    )
    return bugfix_rows + synth_rows + loop_rows


# ---------------------------------------------------------------------------
# Comprehensive Verification, Negative Checks, Overlap & TmlV0 Audits
# ---------------------------------------------------------------------------


def _verify_one_row_and_negatives(row: dict[str, Any]) -> dict[str, Any]:
    """Verify 100% gold pass + 100% negative rejection (buggy, stub-zero, syntax-error, Turn-1 draft)."""
    gold_res = verify_wave28e_prediction(row)
    gold_ok = bool(gold_res.get("passed"))

    # Negative 1: syntax error
    syn_err = "```verilog\nmodule " + row["verifier"]["module_name"] + " (input clk; assign bad = ; endmodule\n```"
    syn_res = verify_wave28e_prediction(row, syn_err)
    syn_rejected = not bool(syn_res.get("passed"))

    # Negative 2: stub zero module (all outputs = 0)
    mod_name = row["verifier"]["module_name"]
    gold_v = row["verifier"]["golden_verilog"]
    # Extract header quickly for stub-zero
    m_hdr = re.search(rf"\bmodule\s+{re.escape(mod_name)}\b.*?;\s*", gold_v, re.S)
    stub_rejected = True
    if m_hdr:
        # Build quick empty/zero stub with same ports
        parsed = parse_verilog_module(
            gold_v,
            repo=row["metadata"]["oss_repo"],
            license_name=row["metadata"]["oss_license"],
            rel_path=row["metadata"]["oss_file"],
            support_files=row["verifier"].get("support_files") or {},
            iverilog_flags=row["verifier"].get("iverilog_flags") or ["-g2005"],
            param_overrides=row["verifier"].get("param_overrides") or {},
        )
        if parsed is not None:
            stub_v = make_stub_zero_verilog(parsed)
            stub_res = verify_wave28e_prediction(row, f"```verilog\n{stub_v}\n```")
            stub_rejected = not bool(stub_res.get("passed"))

    # Negative 3: buggy RTL / Turn-1 draft
    neg_code = (
        row["metadata"].get("buggy_verilog")
        or row["metadata"].get("turn1_draft_verilog")
        or row["metadata"].get("negative_buggy_verilog")
    )
    bug_rejected = True
    if neg_code:
        bug_res = verify_wave28e_prediction(row, f"```verilog\n{neg_code}\n```")
        bug_rejected = not bool(bug_res.get("passed"))

    # Extra check for Track 3: monotonic convergence in turn_metrics
    monotonic_ok = True
    if row["track"] == "rtl-loop-waveform-debug":
        tm = row["metadata"].get("turn_metrics") or []
        if len(tm) < 2 or not tm[-1].get("passed") or tm[0].get("passed"):
            monotonic_ok = False
        elif len(tm) == 3:
            # Turn 1 -> Turn 2 must strictly improve (compile_ok False->True OR mismatch_cycles decreased)
            t1, t2 = tm[0], tm[1]
            improved = (not t1.get("compile_ok") and t2.get("compile_ok")) or (
                int(t2.get("mismatch_cycles", 9999)) < int(t1.get("mismatch_cycles", 0))
            )
            monotonic_ok = bool(improved and not t2.get("passed"))

    return {
        "id": row["id"],
        "track": row["track"],
        "gold_ok": gold_ok,
        "gold_reason": gold_res.get("reason"),
        "cycle_accuracy": gold_res.get("cycle_accuracy", 0.0),
        "total_cycles": gold_res.get("total_cycles", 0),
        "syn_rejected": syn_rejected,
        "stub_rejected": stub_rejected,
        "bug_rejected": bug_rejected,
        "monotonic_ok": monotonic_ok,
        "all_ok": bool(gold_ok and syn_rejected and stub_rejected and bug_rejected and monotonic_ok),
    }


def run_verification_audit(rows: list[dict[str, Any]], label: str, *, max_workers: int = 8) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(_verify_one_row_and_negatives, rows))
    n = len(results)
    gold_pass = sum(1 for r in results if r["gold_ok"])
    syn_rej = sum(1 for r in results if r["syn_rejected"])
    stub_rej = sum(1 for r in results if r["stub_rejected"])
    bug_rej = sum(1 for r in results if r["bug_rejected"])
    mono_ok = sum(1 for r in results if r["monotonic_ok"])
    failures = [r for r in results if not r["all_ok"]]
    return {
        "split": label,
        "total": n,
        "goldPassed": gold_pass,
        "goldPassRate": round(gold_pass / max(1, n), 4),
        "syntaxErrorRejected": syn_rej,
        "stubZeroRejected": stub_rej,
        "buggyOrTurn1Rejected": bug_rej,
        "monotonicConvergenceOk": mono_ok,
        "allPassed": len(failures) == 0 and n > 0,
        "failures": failures[:10],
    }


def run_overlap_audit(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tr_repos = {str(r["metadata"]["oss_repo"]).lower() for r in train_rows}
    ev_repos = {str(r["metadata"]["oss_repo"]).lower() for r in eval_rows}
    tr_mods = {str(r["metadata"]["module_name"]) for r in train_rows}
    ev_mods = {str(r["metadata"]["module_name"]) for r in eval_rows}
    tr_shas = {str(r["metadata"]["source_sha"]) for r in train_rows}
    ev_shas = {str(r["metadata"]["source_sha"]) for r in eval_rows}

    # Also scan existing eval JSONLs under runs/ for repo overlap
    existing_eval_repos: set[str] = set()
    scanned = 0
    for p in sorted((_REPO_ROOT / "runs").glob("*/*eval*.jsonl")):
        if p.resolve() == EVAL_OUT_PATH.resolve():
            continue
        scanned += 1
        try:
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                repo = (obj.get("metadata") or {}).get("oss_repo") or obj.get("oss_repo")
                if repo:
                    existing_eval_repos.add(str(repo).lower())
        except Exception:
            continue

    repo_overlap = sorted(tr_repos & ev_repos)
    mod_overlap = sorted(tr_mods & ev_mods)
    sha_overlap = sorted(tr_shas & ev_shas)
    tr_vs_exist = sorted(tr_repos & existing_eval_repos)
    ev_vs_exist = sorted(ev_repos & existing_eval_repos)
    total_leaks = len(repo_overlap) + len(mod_overlap) + len(sha_overlap) + len(tr_vs_exist) + len(ev_vs_exist)

    return {
        "clean": total_leaks == 0,
        "totalLeaks": total_leaks,
        "trainUniqueRepos": len(tr_repos),
        "evalUniqueRepos": len(ev_repos),
        "trainRepos": sorted(tr_repos),
        "evalRepos": sorted(ev_repos),
        "trainUniqueModules": len(tr_mods),
        "evalUniqueModules": len(ev_mods),
        "trainVsEvalRepoOverlap": repo_overlap,
        "trainVsEvalModuleOverlap": mod_overlap,
        "trainVsEvalSourceShaOverlap": sha_overlap,
        "existingEvalFilesScanned": scanned,
        "trainVsExistingEvalRepos": tr_vs_exist,
        "evalVsExistingEvalRepos": ev_vs_exist,
    }


def _check_structured_thinking(rows: list[dict[str, Any]]) -> bool:
    for r in rows:
        asst_msgs = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
        if not asst_msgs:
            return False
        for m in asst_msgs:
            c = m.get("content")
            if not (
                isinstance(c, list)
                and any(isinstance(p, dict) and p.get("type") == "thinking" and len(str(p.get("thinking") or "").strip()) >= 60 for p in c)
                and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
            ):
                return False
    return True


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification & audits on existing JSONLs")
    parser.add_argument("--train-per-track", type=int, default=60)
    parser.add_argument("--eval-per-track", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    print(f"[wave28e] Using iverilog={find_iverilog()}, vvp={find_vvp()}", file=sys.stderr, flush=True)

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print("[wave28e] Harvesting EVAL OSS Verilog modules first (strictly repo-disjoint)...", file=sys.stderr, flush=True)
        eval_pool = harvest_oss_modules(EVAL_REPOS, max_workers=args.workers)
        eval_mod_names = {m.module_name for m in eval_pool}
        print(
            f"[wave28e] Eval pool harvested: {len(eval_pool)} active OSS modules across "
            f"{len({m.repo for m in eval_pool})} repos",
            file=sys.stderr,
            flush=True,
        )

        print("[wave28e] Harvesting TRAIN OSS Verilog modules (excluding eval module names)...", file=sys.stderr, flush=True)
        train_pool = harvest_oss_modules(
            TRAIN_REPOS,
            max_workers=args.workers,
            disallowed_mod_names=eval_mod_names,
        )
        print(
            f"[wave28e] Train pool harvested: {len(train_pool)} active OSS modules across "
            f"{len({m.repo for m in train_pool})} repos",
            file=sys.stderr,
            flush=True,
        )

        train_rows = build_split_rows(train_pool, split="train", target_per_track=args.train_per_track, max_workers=args.workers)
        eval_rows = build_split_rows(eval_pool, split="eval", target_per_track=args.eval_per_track, max_workers=args.workers)

        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(
        f"[wave28e] Running 100% native `iverilog`/`vvp` gold + negative verification audit "
        f"(train={len(train_rows)}, eval={len(eval_rows)})...",
        file=sys.stderr,
        flush=True,
    )
    train_ver = run_verification_audit(train_rows, "train", max_workers=args.workers)
    eval_ver = run_verification_audit(eval_rows, "eval", max_workers=args.workers)
    overlap_audit = run_overlap_audit(train_rows, eval_rows)
    thinking_ok = _check_structured_thinking(train_rows + eval_rows)

    print("[wave28e] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": "wave28e-verilog-rtl-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "iverilogBin": find_iverilog(),
        "vvpBin": find_vvp(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in train_rows).items())),
            "trainByBugFamily": dict(
                sorted(Counter(r["metadata"].get("bug_family") for r in train_rows if r["metadata"].get("bug_family")).items())
            ),
            "trainByTrajectoryMode": dict(
                sorted(Counter(r["metadata"].get("trajectory_mode") for r in train_rows if r["metadata"].get("trajectory_mode")).items())
            ),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in eval_rows).items())),
            "evalByBugFamily": dict(
                sorted(Counter(r["metadata"].get("bug_family") for r in eval_rows if r["metadata"].get("bug_family")).items())
            ),
            "evalByTrajectoryMode": dict(
                sorted(Counter(r["metadata"].get("trajectory_mode") for r in eval_rows if r["metadata"].get("trajectory_mode")).items())
            ),
        },
        "structuredThinkingTracesOk": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "overlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
