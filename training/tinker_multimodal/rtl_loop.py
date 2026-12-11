"""Multi-Turn Interactive Hardware RTL Simulation Loop (`RtlLoopEnv`) for Verilog-2005 / SystemVerilog.

Provides a clock-cycle parallel hardware verification environment backed by real local
`iverilog` (Icarus Verilog) and `vvp` with cycle-accurate VCD waveform parsing and comparison:
  - Tool: `simulate_verilog(verilog_code)`
  - Compiles candidate Verilog module (+ any repo support files) with a golden reference testbench
    using `iverilog`, executes `vvp` to dump a real `.vcd` waveform, and parses every `$var`,
    `#<timestamp>`, and signal value transition.
  - Compares EVERY monitored output signal at EVERY clock edge against the golden reference VCD.
  - On compile error: returns exact `iverilog` stderr diagnostics and line numbers.
  - On functional mismatch: returns exact first diverging clock cycles, a signal-by-signal diff
    table (`expected` vs `got`, e.g., `cycle 14: valid expected=1 got=0, data expected=0x3a got=0x39`),
    per-signal mismatch counts, and cycle/signal accuracy scores.
  - Uses the exact same `<tool_call>...</tool_call>` wire format as `FormalLoopEnv` and
    `VisualLoopEnv` so unified RL trainers and distillation pipelines can run all of them together.
"""

from __future__ import annotations

from bisect import bisect_right
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from .visual_loop import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)


RTL_TOOL_SPEC: dict[str, str] = {
    "name": "simulate_verilog",
    "arg_key": "verilog_code",
    "fence": "verilog",
    "description": (
        "Compile your candidate Verilog module with `iverilog` against the reference testbench, "
        "simulate with `vvp` to capture a real `.vcd` waveform, and compare every monitored output "
        "signal at every clock edge against the golden reference waveform. Returns `passed`, "
        "`compile_ok`, `cycle_accuracy`, `mismatch_cycles`, exact `iverilog` compiler diagnostics "
        "on compile error, or the exact first diverging clock cycles and signal-by-signal diff table."
    ),
}

_VERILOG_FENCE_RE = re.compile(
    r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```",
    re.S | re.I,
)
_MODULE_DECL_RE = re.compile(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)\b")
_FORBIDDEN_DUT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\$finish\b"), "$finish"),
    (re.compile(r"\$stop\b"), "$stop"),
    (re.compile(r"\$dumpfile\b"), "$dumpfile"),
    (re.compile(r"\$dumpvars\b"), "$dumpvars"),
    (re.compile(r"\$dumpoff\b"), "$dumpoff"),
    (re.compile(r"\$dumpon\b"), "$dumpon"),
    (re.compile(r"\bforce\s+[A-Za-z_]"), "force"),
    (re.compile(r"\brelease\s+[A-Za-z_]"), "release"),
    (re.compile(r"\bmodule\s+tb\b"), "module_tb_spoof"),
    (re.compile(r"\btb\.[A-Za-z_]"), "tb_hierarchical_ref"),
)

# In-memory cache of golden VCD simulations keyed by sha256(golden + tb + support + config)
_GOLDEN_VCD_CACHE: dict[str, dict[str, Any]] = {}


def find_iverilog() -> str:
    """Locate the installed `iverilog` binary (PATH or `~/.local/bin/iverilog`)."""
    return shutil.which("iverilog") or str(Path.home() / ".local/bin/iverilog")


def find_vvp() -> str:
    """Locate the installed `vvp` binary (PATH or `~/.local/bin/vvp`)."""
    return shutil.which("vvp") or str(Path.home() / ".local/bin/vvp")


def format_rtl_tool_contract(*, max_turns: int = 4) -> str:
    """Render the `simulate_verilog` tool-call instructions appended to multi-turn RTL prompts."""
    name = RTL_TOOL_SPEC["name"]
    arg_key = RTL_TOOL_SPEC["arg_key"]
    return (
        f"Hardware RTL simulator tool available (up to {max_turns - 1} simulation checks before your final answer):\n"
        f"- `{name}({arg_key})`: {RTL_TOOL_SPEC['description']}\n"
        "To simulate a candidate Verilog module, emit ONLY a tool call block:\n"
        f"{TOOL_CALL_OPEN}\n"
        f'{{"name": "{name}", "arguments": {{"{arg_key}": "..."}}}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect the returned `iverilog` diagnostics or cycle-by-cycle VCD waveform diff table, "
        "fix the root cause, and iterate until `passed` is `true`, then submit ONLY the final "
        "verified ```verilog ... ``` module without `<tool_call>`."
    )


def strip_verilog_comments(code: str) -> str:
    """Strip `//` line comments and `/* ... */` block comments from Verilog source."""
    no_block = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", no_block)


def extract_verilog_code(text: str | None) -> str | None:
    """Extract candidate Verilog module code from a fenced code block or raw module source."""
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None
    matches = _VERILOG_FENCE_RE.findall(s)
    if matches:
        # Prefer the last fenced block that actually contains a `module` declaration
        for blk in reversed(matches):
            if _MODULE_DECL_RE.search(strip_verilog_comments(blk)):
                return blk.strip()
        return matches[-1].strip()
    if _MODULE_DECL_RE.search(strip_verilog_comments(s)) and re.search(r"\bendmodule\b", s):
        return s
    return None


def check_dut_integrity(code: str, expected_module: str | None = None) -> tuple[bool, str]:
    """Verify candidate DUT defines the expected module and contains no testbench cheats."""
    if not code or not code.strip():
        return False, "empty_code"
    cleaned = strip_verilog_comments(code)
    for pat, label in _FORBIDDEN_DUT_PATTERNS:
        if pat.search(cleaned):
            return False, f"cheat_detected:{label}"
    found_modules = _MODULE_DECL_RE.findall(cleaned)
    if not found_modules:
        return False, "missing_module"
    if expected_module and expected_module not in found_modules:
        return False, f"missing_expected_module:{expected_module}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Real IEEE-1364 VCD Waveform Parser & Cycle-Accurate Comparator
# ---------------------------------------------------------------------------


@dataclass
class VcdSignal:
    id_code: str
    width: int
    var_type: str
    name: str
    full_name: str
    bit_range: str = ""


@dataclass
class VcdData:
    timescale: str
    signals: dict[str, VcdSignal]
    id_to_names: dict[str, list[str]]
    changes: dict[str, list[tuple[int, str]]]
    end_time: int

    def resolve_signal(self, query: str) -> VcdSignal | None:
        """Resolve a signal by full hierarchical name (`tb.q`) or unique short suffix (`q`)."""
        if query in self.signals:
            return self.signals[query]
        # Prefer top-level `tb.<query>` match
        tb_key = f"tb.{query}"
        if tb_key in self.signals:
            return self.signals[tb_key]
        # Fallback: suffix match `.query`
        suffix = f".{query}"
        matches = [sig for full, sig in self.signals.items() if full.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            # Prefer shallowest scope
            matches.sort(key=lambda s: (s.full_name.count("."), s.full_name))
            return matches[0]
        return None


def normalize_vcd_value(raw_val: str, width: int) -> str:
    """Normalize a VCD value string according to IEEE 1364 left-extension rules."""
    v = raw_val.strip().lower()
    if width <= 1:
        if not v:
            return "x"
        ch = v[-1]
        return ch if ch in ("0", "1", "x", "z") else "x"
    if not v:
        return "x" * width
    if len(v) > width:
        return v[-width:]
    if len(v) < width:
        pad_ch = v[0] if v[0] in ("x", "z") else "0"
        return (pad_ch * (width - len(v))) + v
    return v


def format_signal_value(bits: str, width: int) -> str:
    """Format a normalized bitstring cleanly (`0`/`1` for 1-bit, `0x..` hex for multi-bit)."""
    if width <= 1:
        return bits[-1] if bits else "x"
    if bits and all(c in ("0", "1") for c in bits):
        hex_digits = max(1, math.ceil(width / 4))
        return f"0x{int(bits, 2):0{hex_digits}x}"
    return f"{width}'b{bits}"


def parse_vcd(vcd_text: str) -> VcdData:
    """Parse a real IEEE-1364 `.vcd` waveform file emitted by `iverilog`/`vvp`."""
    timescale = ""
    scope_stack: list[str] = []
    signals: dict[str, VcdSignal] = {}
    id_to_names: dict[str, list[str]] = {}
    id_to_width: dict[str, int] = {}
    changes: dict[str, list[tuple[int, str]]] = {}

    lines = vcd_text.splitlines()
    n = len(lines)
    i = 0
    in_defs = True
    cur_time = 0
    end_time = 0

    while i < n:
        line = lines[i].strip()
        i += 1
        if not line:
            continue

        if in_defs:
            if line.startswith("$timescale"):
                parts = [line]
                while "$end" not in parts[-1] and i < n:
                    parts.append(lines[i].strip())
                    i += 1
                joined = " ".join(parts)
                m = re.search(r"\$timescale\s+(.*?)\s*\$end", joined)
                if m:
                    timescale = m.group(1).strip()
                continue
            if line.startswith("$scope"):
                # e.g. $scope module tb $end
                toks = line.split()
                if len(toks) >= 3:
                    scope_stack.append(toks[2])
                continue
            if line.startswith("$upscope"):
                if scope_stack:
                    scope_stack.pop()
                continue
            if line.startswith("$var"):
                # e.g. $var wire 4 ! q [3:0] $end  OR  $var reg 1 " clk $end
                parts = [line]
                while "$end" not in parts[-1] and i < n:
                    parts.append(lines[i].strip())
                    i += 1
                toks = " ".join(parts).split()
                # Remove trailing $end
                if toks and toks[-1] == "$end":
                    toks = toks[:-1]
                # toks: ['$var', var_type, width, id_code, ref, (optional bit_range)]
                if len(toks) >= 5:
                    var_type = toks[1]
                    try:
                        width = int(toks[2])
                    except ValueError:
                        width = 1
                    id_code = toks[3]
                    ref_name = toks[4]
                    bit_range = " ".join(toks[5:]) if len(toks) > 5 else ""
                    # Strip any embedded bit range like q[3:0] from ref_name if present
                    clean_ref = ref_name
                    full_name = ".".join(scope_stack + [clean_ref]) if scope_stack else clean_ref
                    sig = VcdSignal(
                        id_code=id_code,
                        width=width,
                        var_type=var_type,
                        name=clean_ref,
                        full_name=full_name,
                        bit_range=bit_range,
                    )
                    signals[full_name] = sig
                    id_to_names.setdefault(id_code, []).append(full_name)
                    id_to_width[id_code] = max(id_to_width.get(id_code, 0), width)
                    changes.setdefault(id_code, [])
                continue
            if line.startswith("$enddefinitions"):
                in_defs = False
                continue
            # Skip other header directives ($date, $version, $comment)
            if line.startswith("$") and "$end" not in line:
                while i < n and "$end" not in lines[i]:
                    i += 1
                i += 1
            continue

        # Value change section
        if line.startswith("#"):
            try:
                cur_time = int(line[1:].strip())
                if cur_time > end_time:
                    end_time = cur_time
            except ValueError:
                pass
            continue

        if line.startswith("$"):
            if line.startswith(("$comment", "$date", "$version")):
                while "$end" not in line and i < n:
                    line = lines[i].strip()
                    i += 1
            # $dumpvars, $dumpall, $dumpoff, $dumpon, $end — values follow on subsequent lines
            continue

        c0 = line[0]
        if c0 in ("0", "1", "x", "X", "z", "Z"):
            val_ch = c0.lower()
            id_code = line[1:].strip()
            if id_code in changes:
                w = id_to_width.get(id_code, 1)
                norm = normalize_vcd_value(val_ch, w)
                hist = changes[id_code]
                if hist and hist[-1][0] == cur_time:
                    hist[-1] = (cur_time, norm)
                else:
                    hist.append((cur_time, norm))
        elif c0 in ("b", "B"):
            parts = line[1:].split()
            if len(parts) >= 2:
                raw_bits, id_code = parts[0], parts[1]
                if id_code in changes:
                    w = id_to_width.get(id_code, len(raw_bits))
                    norm = normalize_vcd_value(raw_bits, w)
                    hist = changes[id_code]
                    if hist and hist[-1][0] == cur_time:
                        hist[-1] = (cur_time, norm)
                    else:
                        hist.append((cur_time, norm))
        elif c0 in ("r", "R"):
            parts = line[1:].split()
            if len(parts) >= 2:
                raw_real, id_code = parts[0], parts[1]
                if id_code in changes:
                    hist = changes[id_code]
                    if hist and hist[-1][0] == cur_time:
                        hist[-1] = (cur_time, raw_real)
                    else:
                        hist.append((cur_time, raw_real))

    return VcdData(
        timescale=timescale,
        signals=signals,
        id_to_names=id_to_names,
        changes=changes,
        end_time=end_time,
    )


def _value_at_time(
    times: list[int],
    vals: list[str],
    t: int,
    width: int,
) -> str:
    """Return the settled signal value at timestamp `t` (taking all updates with ts <= t)."""
    idx = bisect_right(times, t) - 1
    if idx < 0:
        return "x" * max(1, width)
    return vals[idx]


def sample_vcd_at_clock_edges(
    vcd: VcdData,
    clock_signal: str,
    monitored_signals: list[str],
    *,
    edge: str = "posedge",
    settle_delay: int = 0,
    start_time: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Sample all `monitored_signals` at every clock edge of `clock_signal`.

    Returns `(samples, signal_widths, missing_signals)`.
    Each sample dict has `{"cycle": int, "time": int, "values": {sig_name: normalized_bits}}`.
    """
    clk_sig = vcd.resolve_signal(clock_signal)
    if clk_sig is None:
        return [], {}, [clock_signal]

    resolved: dict[str, VcdSignal] = {}
    missing: list[str] = []
    widths: dict[str, int] = {}
    for sig_q in monitored_signals:
        sig = vcd.resolve_signal(sig_q)
        if sig is None:
            missing.append(sig_q)
        else:
            resolved[sig_q] = sig
            widths[sig_q] = sig.width

    if missing:
        return [], widths, missing

    # Pre-extract parallel timestamp/value arrays for fast bisect lookup
    sig_series: dict[str, tuple[list[int], list[str], int]] = {}
    for sig_q, sig in resolved.items():
        hist = vcd.changes.get(sig.id_code, [])
        sig_series[sig_q] = ([p[0] for p in hist], [p[1] for p in hist], sig.width)

    clk_hist = vcd.changes.get(clk_sig.id_code, [])
    edge_times: list[int] = []
    prev_val: str | None = None
    for t, v in clk_hist:
        bit = v[-1] if v else "x"
        if prev_val is not None and t >= start_time:
            is_pos = prev_val == "0" and bit == "1"
            is_neg = prev_val == "1" and bit == "0"
            if (
                (edge == "posedge" and is_pos)
                or (edge == "negedge" and is_neg)
                or (edge == "both" and (is_pos or is_neg))
            ):
                edge_times.append(t)
        prev_val = bit

    samples: list[dict[str, Any]] = []
    for cyc, t_edge in enumerate(edge_times):
        t_sample = t_edge + settle_delay
        vals: dict[str, str] = {}
        for sig_q, (times, svals, w) in sig_series.items():
            vals[sig_q] = _value_at_time(times, svals, t_sample, w)
        samples.append({"cycle": cyc, "time": t_edge, "values": vals})

    return samples, widths, []


def _short_sig_name(sig: str) -> str:
    return sig.split(".")[-1] if "." in sig else sig


def compare_vcd_samples(
    golden_samples: list[dict[str, Any]],
    cand_samples: list[dict[str, Any]],
    monitored_signals: list[str],
    *,
    signal_widths: dict[str, int] | None = None,
    max_diff_cycles: int = 8,
) -> dict[str, Any]:
    """Compare golden and candidate VCD edge samples signal-by-signal across all clock cycles."""
    widths = signal_widths or {}
    n_gold = len(golden_samples)
    n_cand = len(cand_samples)
    if n_gold == 0:
        return {
            "passed": False,
            "reason": "no_golden_clock_edges",
            "total_cycles": 0,
            "golden_cycles": 0,
            "candidate_cycles": n_cand,
            "matched_cycles": 0,
            "mismatch_cycles": 0,
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "first_mismatches": [],
            "per_signal_mismatches": {},
            "diff_summary": "Golden VCD contained 0 clock edges.",
        }

    n_common = min(n_gold, n_cand)
    matched_cycles = 0
    mismatch_cycles = 0
    matched_pairs = 0
    total_pairs = n_gold * max(1, len(monitored_signals))
    per_sig: dict[str, int] = {_short_sig_name(s): 0 for s in monitored_signals}
    first_mismatches: list[dict[str, Any]] = []

    for idx in range(n_common):
        g_row = golden_samples[idx]
        c_row = cand_samples[idx]
        g_vals = g_row["values"]
        c_vals = c_row["values"]
        cyc_diffs: list[dict[str, str]] = []
        for sig in monitored_signals:
            short = _short_sig_name(sig)
            gv = g_vals.get(sig, "x")
            cv = c_vals.get(sig, "x")
            w = widths.get(sig, max(len(gv), len(cv), 1))
            if gv == cv:
                matched_pairs += 1
            else:
                per_sig[short] = per_sig.get(short, 0) + 1
                cyc_diffs.append(
                    {
                        "signal": short,
                        "expected": format_signal_value(gv, w),
                        "got": format_signal_value(cv, w),
                    }
                )
        if not cyc_diffs:
            matched_cycles += 1
        else:
            mismatch_cycles += 1
            if len(first_mismatches) < max_diff_cycles:
                first_mismatches.append(
                    {
                        "cycle": int(g_row["cycle"]),
                        "time": int(g_row["time"]),
                        "diffs": cyc_diffs,
                    }
                )

    # Account for missing or extra cycles
    if n_cand != n_gold:
        extra_missing = abs(n_gold - n_cand)
        mismatch_cycles += extra_missing
        if len(first_mismatches) < max_diff_cycles:
            first_mismatches.append(
                {
                    "cycle": n_common,
                    "time": int(golden_samples[n_common]["time"]) if n_common < n_gold else -1,
                    "diffs": [
                        {
                            "signal": "<cycle_count>",
                            "expected": str(n_gold),
                            "got": str(n_cand),
                        }
                    ],
                }
            )

    cycle_acc = round(matched_cycles / max(1, n_gold), 4)
    sig_acc = round(matched_pairs / max(1, total_pairs), 4)
    passed = mismatch_cycles == 0 and n_cand == n_gold and n_gold > 0

    if passed:
        summary = (
            f"PASS: 100% VCD waveform match across all {n_gold} clock cycles "
            f"({len(monitored_signals)} monitored output signals)."
        )
    else:
        lines = [
            f"Cycle accuracy: {matched_cycles}/{n_gold} ({cycle_acc * 100:.1f}%), "
            f"{mismatch_cycles} mismatching cycles across {len(monitored_signals)} monitored signals.",
            "First diverging clock cycles:",
        ]
        for mm in first_mismatches:
            parts = ", ".join(
                f"{d['signal']} expected={d['expected']} got={d['got']}" for d in mm["diffs"]
            )
            lines.append(f"  cycle {mm['cycle']}: {parts}")
        nonzero_sigs = {k: v for k, v in per_sig.items() if v > 0}
        if nonzero_sigs:
            sig_line = ", ".join(f"{k}={v}" for k, v in sorted(nonzero_sigs.items(), key=lambda kv: -kv[1]))
            lines.append(f"Per-signal mismatch counts: {sig_line}")
        summary = "\n".join(lines)

    return {
        "passed": passed,
        "reason": "passed" if passed else "vcd_mismatch",
        "total_cycles": n_gold,
        "golden_cycles": n_gold,
        "candidate_cycles": n_cand,
        "matched_cycles": matched_cycles,
        "mismatch_cycles": mismatch_cycles,
        "cycle_accuracy": cycle_acc,
        "signal_accuracy": sig_acc,
        "first_mismatches": first_mismatches,
        "per_signal_mismatches": {k: v for k, v in per_sig.items() if v > 0},
        "diff_summary": summary,
    }


# ---------------------------------------------------------------------------
# Real `iverilog` + `vvp` Compilation & Simulation Engine
# ---------------------------------------------------------------------------


def _clip_diagnostic(text: str, max_chars: int = 2400) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[: int(max_chars * 0.65)].rstrip()
    tail = s[-int(max_chars * 0.30) :].lstrip()
    return f"{head}\n... [truncated {len(s) - max_chars} chars] ...\n{tail}"


def parse_iverilog_diagnostics(stderr: str) -> dict[str, Any]:
    """Extract line numbers, error categories, and headline from `iverilog` compiler stderr."""
    text = str(stderr or "").strip()
    lines: list[int] = []
    first_err = ""
    for m in re.finditer(r"([A-Za-z0-9_./-]+\.s?vh?):(\d+):\s*(.*)", text):
        fname = m.group(1)
        ln = int(m.group(2))
        msg = m.group(3).strip()
        if "dut.v" in fname or not lines:
            if ln not in lines:
                lines.append(ln)
        if not first_err:
            first_err = f"{fname}:{ln}: {msg[:180]}"
    if not first_err and text:
        first_err = text.splitlines()[0].strip()[:180]

    low = text.lower()
    cats: list[str] = []
    for pat, label in (
        ("syntax error", "syntax_error"),
        ("malformed statement", "syntax_error"),
        ("unable to bind wire/reg", "undeclared_identifier"),
        ("not a valid l-value", "invalid_lvalue"),
        ("cannot be assigned in", "procedural_assign_error"),
        ("port ", "port_mismatch"),
        ("unknown module type", "unknown_module"),
        ("already declared", "redeclaration"),
        ("part select", "bit_select_error"),
        ("sorry:", "unsupported_construct"),
    ):
        if pat in low and label not in cats:
            cats.append(label)

    return {
        "error_lines": lines[:8],
        "error_categories": cats[:6],
        "first_error": first_err,
    }


def run_verilog_simulation(
    dut_verilog: str,
    testbench_verilog: str,
    *,
    clock_signal: str = "tb.clk",
    monitored_signals: list[str],
    support_files: dict[str, str] | None = None,
    iverilog_flags: list[str] | None = None,
    vcd_filename: str = "sim.vcd",
    sample_edge: str = "posedge",
    settle_delay: int = 0,
    start_time: int = 0,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Compile `dut_verilog` + `testbench_verilog` with `iverilog`, run `vvp`, and parse VCD."""
    iv_bin = find_iverilog()
    vvp_bin = find_vvp()
    flags = list(iverilog_flags) if iverilog_flags else ["-g2005"]

    with tempfile.TemporaryDirectory(prefix="rtl_sim_") as td:
        tmp = Path(td)
        compile_sources: list[str] = []
        if support_files:
            for rel_name, content in sorted(support_files.items()):
                fpath = tmp / rel_name
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text(content, encoding="utf-8")
                if rel_name.endswith((".v", ".sv")):
                    compile_sources.append(rel_name)

        (tmp / "dut.v").write_text(dut_verilog, encoding="utf-8")
        (tmp / "tb.v").write_text(testbench_verilog, encoding="utf-8")
        compile_sources.extend(["dut.v", "tb.v"])

        # Collect include dirs for any nested support headers
        inc_dirs = {"."}
        if support_files:
            for rel_name in support_files:
                parent = str(Path(rel_name).parent)
                if parent and parent != ".":
                    inc_dirs.add(parent)

        cmd = [iv_bin, *flags]
        for inc in sorted(inc_dirs):
            cmd.extend(["-I", inc])
        cmd.extend(["-o", "sim.vvp", *compile_sources])

        try:
            c_res = subprocess.run(
                cmd,
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "compile_ok": False,
                "sim_ok": False,
                "reason": "compile_timeout",
                "compiler_stderr": f"iverilog timed out after {timeout_s}s",
                "samples": [],
                "signal_widths": {},
            }

        if c_res.returncode != 0:
            err = (c_res.stderr or c_res.stdout or "iverilog failed with non-zero exit").strip()
            return {
                "compile_ok": False,
                "sim_ok": False,
                "reason": "compile_error",
                "compiler_stderr": err,
                "samples": [],
                "signal_widths": {},
                **parse_iverilog_diagnostics(err),
            }

        try:
            s_res = subprocess.run(
                [vvp_bin, "sim.vvp"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "compile_ok": True,
                "sim_ok": False,
                "reason": "sim_timeout",
                "compiler_stderr": c_res.stderr.strip(),
                "sim_stderr": f"vvp simulation timed out after {timeout_s}s (possible combinational loop)",
                "samples": [],
                "signal_widths": {},
            }

        if s_res.returncode != 0:
            return {
                "compile_ok": True,
                "sim_ok": False,
                "reason": "sim_error",
                "compiler_stderr": c_res.stderr.strip(),
                "sim_stderr": (s_res.stderr or s_res.stdout or "vvp failed").strip(),
                "samples": [],
                "signal_widths": {},
            }

        vcd_path = tmp / vcd_filename
        if not vcd_path.is_file():
            return {
                "compile_ok": True,
                "sim_ok": False,
                "reason": "missing_vcd",
                "compiler_stderr": c_res.stderr.strip(),
                "sim_stderr": f"Expected VCD file {vcd_filename!r} was not produced by vvp.",
                "sim_stdout": s_res.stdout.strip(),
                "samples": [],
                "signal_widths": {},
            }

        vcd_text = vcd_path.read_text(encoding="utf-8", errors="replace")
        vcd = parse_vcd(vcd_text)
        samples, widths, missing = sample_vcd_at_clock_edges(
            vcd,
            clock_signal,
            monitored_signals,
            edge=sample_edge,
            settle_delay=settle_delay,
            start_time=start_time,
        )
        if missing:
            return {
                "compile_ok": True,
                "sim_ok": False,
                "reason": f"missing_vcd_signals:{','.join(missing)}",
                "compiler_stderr": c_res.stderr.strip(),
                "sim_stdout": s_res.stdout.strip(),
                "samples": [],
                "signal_widths": widths,
            }

        return {
            "compile_ok": True,
            "sim_ok": True,
            "reason": "ok",
            "compiler_stderr": c_res.stderr.strip(),
            "sim_stdout": s_res.stdout.strip(),
            "samples": samples,
            "signal_widths": widths,
            "vcd_end_time": vcd.end_time,
        }


def _get_golden_simulation(verifier: dict[str, Any]) -> dict[str, Any]:
    """Return golden VCD samples for a verifier spec, caching by content hash."""
    if verifier.get("golden_samples") is not None:
        return {
            "compile_ok": True,
            "sim_ok": True,
            "samples": verifier["golden_samples"],
            "signal_widths": verifier.get("signal_widths") or {},
        }

    golden_v = str(verifier.get("golden_verilog") or "")
    tb_v = str(verifier.get("testbench_verilog") or "")
    support = verifier.get("support_files") or {}
    clock_sig = str(verifier.get("clock_signal") or "tb.clk")
    monitored = list(verifier.get("monitored_signals") or [])
    flags = list(verifier.get("iverilog_flags") or ["-g2005"])
    vcd_file = str(verifier.get("vcd_filename") or "sim.vcd")
    edge = str(verifier.get("sample_edge") or "posedge")
    settle_delay = int(verifier.get("settle_delay") or 0)
    start_time = int(verifier.get("start_time") or 0)

    key_blob = json.dumps(
        {
            "g": golden_v,
            "tb": tb_v,
            "sup": sorted(support.items()),
            "clk": clock_sig,
            "mon": monitored,
            "flags": flags,
            "edge": edge,
            "sd": settle_delay,
            "st": start_time,
        },
        sort_keys=True,
    ).encode("utf-8")
    cache_key = hashlib.sha256(key_blob).hexdigest()
    cached = _GOLDEN_VCD_CACHE.get(cache_key)
    if cached is not None:
        return cached

    res = run_verilog_simulation(
        golden_v,
        tb_v,
        clock_signal=clock_sig,
        monitored_signals=monitored,
        support_files=support,
        iverilog_flags=flags,
        vcd_filename=vcd_file,
        sample_edge=edge,
        settle_delay=settle_delay,
        start_time=start_time,
    )
    if res.get("compile_ok") and res.get("sim_ok"):
        _GOLDEN_VCD_CACHE[cache_key] = res
    return res


def verify_rtl_candidate(
    row: dict[str, Any],
    candidate_text: str | None,
    *,
    max_diag_chars: int = 2400,
    max_diff_cycles: int = 8,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Deterministically compile, simulate, and VCD-verify a candidate Verilog prediction against `row`."""
    verifier = row.get("verifier") or row
    module_name = str(verifier.get("module_name") or "")
    tb_v = str(verifier.get("testbench_verilog") or "")
    support = verifier.get("support_files") or {}
    clock_sig = str(verifier.get("clock_signal") or "tb.clk")
    monitored = list(verifier.get("monitored_signals") or [])
    flags = list(verifier.get("iverilog_flags") or ["-g2005"])
    vcd_file = str(verifier.get("vcd_filename") or "sim.vcd")
    edge = str(verifier.get("sample_edge") or "posedge")
    settle_delay = int(verifier.get("settle_delay") or 0)
    start_time = int(verifier.get("start_time") or 0)

    cand_code = extract_verilog_code(candidate_text)
    if not cand_code:
        return {
            "passed": False,
            "score": 0.0,
            "compile_ok": False,
            "sim_ok": False,
            "reason": "no_verilog_module_found",
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "total_cycles": 0,
            "matched_cycles": 0,
            "mismatch_cycles": 0,
            "compiler_stderr": "Could not extract a Verilog `module ... endmodule` block from submission.",
            "diff_summary": "",
        }

    ok_int, int_reason = check_dut_integrity(cand_code, expected_module=module_name or None)
    if not ok_int:
        return {
            "passed": False,
            "score": 0.0,
            "compile_ok": False,
            "sim_ok": False,
            "reason": int_reason,
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "total_cycles": 0,
            "matched_cycles": 0,
            "mismatch_cycles": 0,
            "compiler_stderr": f"DUT integrity check failed: {int_reason}",
            "diff_summary": "",
        }

    gold = _get_golden_simulation(verifier)
    if not (gold.get("compile_ok") and gold.get("sim_ok")):
        return {
            "passed": False,
            "score": 0.0,
            "compile_ok": False,
            "sim_ok": False,
            "reason": f"golden_sim_failed:{gold.get('reason')}",
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "compiler_stderr": _clip_diagnostic(gold.get("compiler_stderr", ""), max_diag_chars),
            "diff_summary": "",
        }

    cand = run_verilog_simulation(
        cand_code,
        tb_v,
        clock_signal=clock_sig,
        monitored_signals=monitored,
        support_files=support,
        iverilog_flags=flags,
        vcd_filename=vcd_file,
        sample_edge=edge,
        settle_delay=settle_delay,
        start_time=start_time,
        timeout_s=timeout_s,
    )

    if not cand.get("compile_ok"):
        stderr_clipped = _clip_diagnostic(cand.get("compiler_stderr", ""), max_diag_chars)
        return {
            "passed": False,
            "score": 0.0,
            "compile_ok": False,
            "sim_ok": False,
            "reason": cand.get("reason", "compile_error"),
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "total_cycles": len(gold["samples"]),
            "matched_cycles": 0,
            "mismatch_cycles": len(gold["samples"]),
            "compiler_stderr": stderr_clipped,
            "error_lines": cand.get("error_lines", []),
            "error_categories": cand.get("error_categories", []),
            "first_error": cand.get("first_error", ""),
            "diff_summary": f"iverilog compile error: {cand.get('first_error') or stderr_clipped[:200]}",
        }

    if not cand.get("sim_ok"):
        sim_err = _clip_diagnostic(cand.get("sim_stderr") or cand.get("reason") or "", max_diag_chars)
        return {
            "passed": False,
            "score": 0.0,
            "compile_ok": True,
            "sim_ok": False,
            "reason": cand.get("reason", "sim_error"),
            "cycle_accuracy": 0.0,
            "signal_accuracy": 0.0,
            "total_cycles": len(gold["samples"]),
            "matched_cycles": 0,
            "mismatch_cycles": len(gold["samples"]),
            "compiler_stderr": _clip_diagnostic(cand.get("compiler_stderr", ""), max_diag_chars),
            "sim_stderr": sim_err,
            "diff_summary": f"vvp simulation failed: {sim_err}",
        }

    cmp_res = compare_vcd_samples(
        gold["samples"],
        cand["samples"],
        monitored,
        signal_widths=gold.get("signal_widths"),
        max_diff_cycles=max_diff_cycles,
    )
    fwt: dict[str, Any] | None = None
    if not cmp_res["passed"]:
        tot_cyc = max(1, int(cmp_res.get("total_cycles") or len(gold["samples"])))
        first_cyc = cmp_res.get("first_mismatch_cycle")
        first_diffs = cmp_res.get("cycle_diffs") or []
        first_sig = None
        if first_diffs and isinstance(first_diffs[0], dict):
            mism = first_diffs[0].get("mismatches") or []
            if mism and isinstance(mism[0], dict):
                first_sig = mism[0].get("signal")
        step_idx = int(first_cyc) + 1 if first_cyc is not None else 1
        fwt = {
            "kind": "clock_cycle",
            "step": step_idx,
            "total_steps": tot_cyc,
            "fraction": round(float(step_idx) / float(tot_cyc), 4),
            "signal": first_sig,
        }
    return {
        **cmp_res,
        "first_wrong_transition": fwt,
        "score": 1.0 if cmp_res["passed"] else 0.0,
        "compile_ok": True,
        "sim_ok": True,
        "compiler_stderr": _clip_diagnostic(cand.get("compiler_stderr", ""), 800),
    }


# ---------------------------------------------------------------------------
# Live Multi-Turn `RtlLoopEnv`
# ---------------------------------------------------------------------------


@dataclass
class RtlStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class RtlLoopEnv:
    """Multi-turn interactive Verilog RTL simulation & VCD waveform debugging environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 4,
        obs_role: str = "tool",
        max_diag_chars: int = 2400,
        max_diff_cycles: int = 8,
        timeout_s: float = 12.0,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.tool_name = RTL_TOOL_SPEC["name"]
        self.arg_key = RTL_TOOL_SPEC["arg_key"]
        self.fence = RTL_TOOL_SPEC["fence"]
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.max_diag_chars = max(256, int(max_diag_chars))
        self.max_diff_cycles = max(1, int(max_diff_cycles))
        self.timeout_s = float(timeout_s)
        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[RtlStepResult] = []
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        raw_msgs = list(self.row.get("messages") or [])
        # Keep only initial prompt prefix (system + first user message)
        base_msgs: list[dict[str, Any]] = []
        for m in raw_msgs:
            role = m.get("role")
            if role == "system":
                base_msgs.append(copy.deepcopy(m))
            elif role == "user":
                base_msgs.append(copy.deepcopy(m))
                break
        contract = format_rtl_tool_contract(max_turns=self.max_turns)
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if self.tool_name not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if self.tool_name not in joined:
                        c.append({"type": "text", "text": f"\n\n{contract}"})
                break
        self.messages = base_msgs
        return self.messages

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def _run_sim(self, raw_code: str) -> dict[str, Any]:
        return verify_rtl_candidate(
            self.row,
            raw_code,
            max_diag_chars=self.max_diag_chars,
            max_diff_cycles=self.max_diff_cycles,
            timeout_s=self.timeout_s,
        )

    def step(self, assistant_text: str, *, thinking: str | None = None) -> RtlStepResult:
        if self.done:
            raise RuntimeError("RtlLoopEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            obs_payload = {
                "ok": False,
                "passed": False,
                "error": parse_err,
                "remaining_turns": max(0, self.max_turns - self.turn),
            }
            obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            res = RtlStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={"passed": False, "score": 0.0, "cycle_accuracy": 0.0, "reason": parse_err},
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            call_name, call_args = parsed_call
            if call_name != self.tool_name:
                obs_payload = {
                    "ok": False,
                    "passed": False,
                    "error": f"Unknown tool {call_name!r}; expected {self.tool_name!r}",
                    "remaining_turns": max(0, self.max_turns - self.turn),
                }
                obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
                self.messages.append(obs_msg)
                done = self.turn >= self.max_turns
                self.done = done
                res = RtlStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=done,
                    passed=False,
                    reward=0.0,
                    tool_name=call_name,
                    tool_result=obs_payload,
                    metrics={"passed": False, "score": 0.0, "cycle_accuracy": 0.0, "reason": "wrong_tool"},
                    observation_message=obs_msg,
                )
                self.history.append(res)
                return res

            cand_code = str(call_args.get(self.arg_key) or call_args.get("code") or "")
            ver = self._run_sim(cand_code)
            passed = bool(ver.get("passed"))
            rem = max(0, self.max_turns - self.turn)
            obs_payload: dict[str, Any] = {
                "passed": passed,
                "reason": ver.get("reason"),
                "compile_ok": bool(ver.get("compile_ok")),
                "sim_ok": bool(ver.get("sim_ok")),
                "cycle_accuracy": float(ver.get("cycle_accuracy", 0.0)),
                "signal_accuracy": float(ver.get("signal_accuracy", 0.0)),
                "total_cycles": int(ver.get("total_cycles", 0)),
                "matched_cycles": int(ver.get("matched_cycles", 0)),
                "mismatch_cycles": int(ver.get("mismatch_cycles", 0)),
                "remaining_turns": rem,
            }
            if not ver.get("compile_ok"):
                obs_payload["compiler_stderr"] = ver.get("compiler_stderr", "")
                if ver.get("error_lines"):
                    obs_payload["error_lines"] = ver["error_lines"]
                if ver.get("error_categories"):
                    obs_payload["error_categories"] = ver["error_categories"]
                if ver.get("first_error"):
                    obs_payload["first_error"] = ver["first_error"]
            elif not ver.get("sim_ok"):
                obs_payload["sim_stderr"] = ver.get("sim_stderr", "")
                obs_payload["diff_summary"] = ver.get("diff_summary", "")
            elif not passed:
                obs_payload["first_mismatches"] = ver.get("first_mismatches", [])
                obs_payload["per_signal_mismatches"] = ver.get("per_signal_mismatches", {})
                obs_payload["diff_summary"] = ver.get("diff_summary", "")
            else:
                obs_payload["diff_summary"] = ver.get("diff_summary", "")
                obs_payload["hint"] = (
                    "VCD waveform verification SUCCEEDED across 100% of clock edges! "
                    "Emit ONLY the verified ```verilog ... ``` module as your final answer with no `<tool_call>`."
                )
            if not passed and rem == 1:
                obs_payload["hint"] = (
                    "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit ONLY your best "
                    "```verilog ... ``` module now. Calling a tool on the final turn scores 0.0."
                )

            obs_msg = {
                "role": self.obs_role,
                "name": self.tool_name,
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            score = 1.0 if passed else float(ver.get("cycle_accuracy", 0.0)) * 0.5
            res = RtlStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=passed if done else False,
                reward=score if done else 0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={
                    "passed": passed,
                    "score": score,
                    "cycle_accuracy": float(ver.get("cycle_accuracy", 0.0)),
                    "mismatch_cycles": int(ver.get("mismatch_cycles", 0)),
                    "reason": ver.get("reason"),
                },
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        # Final submission (no `<tool_call>`) -> run authoritative native `iverilog`/`vvp` VCD verification
        ver = self._run_sim(assistant_text)
        passed = bool(ver.get("passed"))
        score = 1.0 if passed else 0.0
        self.done = True
        res = RtlStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=score,
            metrics={**ver, "score": score},
        )
        self.history.append(res)
        return res


__all__ = [
    "RTL_TOOL_SPEC",
    "RtlLoopEnv",
    "RtlStepResult",
    "VcdData",
    "VcdSignal",
    "check_dut_integrity",
    "compare_vcd_samples",
    "extract_verilog_code",
    "find_iverilog",
    "find_vvp",
    "format_rtl_tool_contract",
    "format_signal_value",
    "format_tool_call",
    "normalize_vcd_value",
    "parse_iverilog_diagnostics",
    "parse_vcd",
    "run_verilog_simulation",
    "sample_vcd_at_clock_edges",
    "strip_verilog_comments",
    "verify_rtl_candidate",
]
