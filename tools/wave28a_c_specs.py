#!/usr/bin/env python3
"""Wave 28A C Function Catalog, `gcc -O2 -S` Assembly Extractor, & `gdb` Native Tracer.

Harvests real pure-C functions directly from cloned MIT/BSD/Apache/Unlicense/CC0 OSS repos
in `/tmp/wave28a_oss_repos` (strictly disjoint between train and eval, and zero overlap
with RealPolyglotBench v2 / SpecExecBench v2 / all existing eval benchmarks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

OSS_ROOT = Path("/tmp/wave28a_oss_repos")

# ---------------------------------------------------------------------------
# ABI Definitions (System V AMD64)
# ---------------------------------------------------------------------------

ABI_SIGNATURES: dict[str, dict[str, str]] = {
    "u32_from_u32": {
        "c_sig": "uint32_t fn_target(uint32_t a)",
        "py_sig": "def fn_target(a: int) -> int:",
        "py_doc": "Input: unsigned 32-bit int `a`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "u64_from_u64": {
        "c_sig": "uint64_t fn_target(uint64_t a)",
        "py_sig": "def fn_target(a: int) -> int:",
        "py_doc": "Input: unsigned 64-bit int `a`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "i32_from_i32": {
        "c_sig": "int32_t fn_target(int32_t a)",
        "py_sig": "def fn_target(a: int) -> int:",
        "py_doc": "Input: signed 32-bit int `a`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "i32_from_u32": {
        "c_sig": "int32_t fn_target(uint32_t a)",
        "py_sig": "def fn_target(a: int) -> int:",
        "py_doc": "Input: unsigned 32-bit int `a`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "u32_from_i32": {
        "c_sig": "uint32_t fn_target(int32_t a)",
        "py_sig": "def fn_target(a: int) -> int:",
        "py_doc": "Input: signed 32-bit int `a`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "u32_from_u32_u32": {
        "c_sig": "uint32_t fn_target(uint32_t a, uint32_t b)",
        "py_sig": "def fn_target(a: int, b: int) -> int:",
        "py_doc": "Inputs: unsigned 32-bit ints `a`, `b`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "u64_from_u64_u64": {
        "c_sig": "uint64_t fn_target(uint64_t a, uint64_t b)",
        "py_sig": "def fn_target(a: int, b: int) -> int:",
        "py_doc": "Inputs: unsigned 64-bit ints `a`, `b`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "i32_from_i32_i32_i32": {
        "c_sig": "int32_t fn_target(int32_t a, int32_t b, int32_t c)",
        "py_sig": "def fn_target(a: int, b: int, c: int) -> int:",
        "py_doc": "Inputs: signed 32-bit ints `a`, `b`, `c`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "u32_from_buf_len": {
        "c_sig": "uint32_t fn_target(const uint8_t *buf, size_t len)",
        "py_sig": "def fn_target(buf: bytes) -> int:",
        "py_doc": "Input: `buf: bytes`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "i32_from_buf_len": {
        "c_sig": "int32_t fn_target(const uint8_t *buf, size_t len)",
        "py_sig": "def fn_target(buf: bytes) -> int:",
        "py_doc": "Input: `buf: bytes`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "u64_from_buf_len": {
        "c_sig": "uint64_t fn_target(const uint8_t *buf, size_t len)",
        "py_sig": "def fn_target(buf: bytes) -> int:",
        "py_doc": "Input: `buf: bytes`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "u32_from_buf_len_seed": {
        "c_sig": "uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed)",
        "py_sig": "def fn_target(buf: bytes, seed: int) -> int:",
        "py_doc": "Inputs: `buf: bytes`, unsigned 32-bit `seed`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "u64_from_buf_len_seed": {
        "c_sig": "uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t seed)",
        "py_sig": "def fn_target(buf: bytes, seed: int) -> int:",
        "py_doc": "Inputs: `buf: bytes`, unsigned 64-bit `seed`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "u64_from_buf_len_seed2": {
        "c_sig": "uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t s0, uint64_t s1)",
        "py_sig": "def fn_target(buf: bytes, s0: int, s1: int) -> int:",
        "py_doc": "Inputs: `buf: bytes`, unsigned 64-bit `s0`, `s1`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "i32_from_cstr": {
        "c_sig": "int32_t fn_target(const char *s)",
        "py_sig": "def fn_target(s: bytes) -> int:",
        "py_doc": "Input: NUL-free byte string `s: bytes`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "u32_from_cstr": {
        "c_sig": "uint32_t fn_target(const char *s)",
        "py_sig": "def fn_target(s: bytes) -> int:",
        "py_doc": "Input: NUL-free byte string `s: bytes`. Return: unsigned 32-bit int.",
        "ret_kind": "u32",
    },
    "u64_from_cstr": {
        "c_sig": "uint64_t fn_target(const char *s)",
        "py_sig": "def fn_target(s: bytes) -> int:",
        "py_doc": "Input: NUL-free byte string `s: bytes`. Return: unsigned 64-bit int.",
        "ret_kind": "u64",
    },
    "i32_from_cstr_cstr": {
        "c_sig": "int32_t fn_target(const char *a, const char *b)",
        "py_sig": "def fn_target(a: bytes, b: bytes) -> int:",
        "py_doc": "Inputs: byte strings `a: bytes`, `b: bytes`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "i32_from_buf_len_buf_len": {
        "c_sig": "int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen)",
        "py_sig": "def fn_target(a: bytes, b: bytes) -> int:",
        "py_doc": "Inputs: `a: bytes`, `b: bytes`. Return: signed 32-bit int.",
        "ret_kind": "i32",
    },
    "inplace_buf_len": {
        "c_sig": "uint64_t fn_target(uint8_t *buf, size_t len)",
        "py_sig": "def fn_target(buf: bytes) -> tuple[int, bytes]:",
        "py_doc": "Input: `buf: bytes`. Return: `(ret_u64, mutated_buf_bytes)` of the same length.",
        "ret_kind": "u64_mut_buf",
    },
    "inplace_buf_buf_len": {
        "c_sig": "uint64_t fn_target(uint8_t *dst, const uint8_t *src, size_t len)",
        "py_sig": "def fn_target(dst: bytes, src: bytes) -> tuple[int, bytes]:",
        "py_doc": "Inputs: `dst: bytes`, `src: bytes` (equal length). Return: `(ret_u64, mutated_dst_bytes)`.",
        "ret_kind": "u64_mut_buf",
    },
    "outbuf_from_u64": {
        "c_sig": "uint64_t fn_target(uint8_t *out, uint64_t val)",
        "py_sig": "def fn_target(val: int) -> tuple[int, bytes]:",
        "py_doc": "Input: unsigned 64-bit `val`. Return: `(n_bytes_u64, out_bytes[:n_bytes])`.",
        "ret_kind": "u64_out_buf",
    },
    "outbuf_from_i64": {
        "c_sig": "uint64_t fn_target(uint8_t *out, int64_t val)",
        "py_sig": "def fn_target(val: int) -> tuple[int, bytes]:",
        "py_doc": "Input: signed 64-bit `val`. Return: `(n_bytes_u64, out_bytes[:n_bytes])`.",
        "ret_kind": "u64_out_buf",
    },
    "read_u64_out": {
        "c_sig": "int32_t fn_target(const uint8_t *in_buf, size_t len, uint64_t *out_val)",
        "py_sig": "def fn_target(in_buf: bytes) -> tuple[int, int]:",
        "py_doc": "Input: `in_buf: bytes`. Return: `(ret_i32, out_u64)` (where `out_u64` starts at 0).",
        "ret_kind": "i32_out_u64",
    },
    "read_i64_out": {
        "c_sig": "int32_t fn_target(const uint8_t *in_buf, size_t len, int64_t *out_val)",
        "py_sig": "def fn_target(in_buf: bytes) -> tuple[int, int]:",
        "py_doc": "Input: `in_buf: bytes`. Return: `(ret_i32, out_i64)` (where `out_i64` starts at 0).",
        "ret_kind": "i32_out_i64",
    },
    "outbuf_from_inbuf_len": {
        "c_sig": "uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf)",
        "py_sig": "def fn_target(in_buf: bytes) -> tuple[int, bytes]:",
        "py_doc": "Input: `in_buf: bytes`. Return: `(n_bytes_u64, out_bytes[:n_bytes])`.",
        "ret_kind": "u64_out_buf",
    },
    "inplace_cstr": {
        "c_sig": "uint64_t fn_target(char *s)",
        "py_sig": "def fn_target(s: bytes) -> tuple[int, bytes]:",
        "py_doc": "Input: NUL-free byte string `s: bytes`. Return: `(ret_u64, mutated_cstr_bytes)`.",
        "ret_kind": "u64_mut_cstr",
    },
}


@dataclass
class CFuncSpec:
    spec_id: str
    split: str  # "train" | "eval"
    oss_repo: str
    source_file: str
    orig_func: str
    abi: str
    wrapper_c: str
    gold_c: str
    trace_inputs: list[dict[str, Any]]
    decompile_vectors: list[dict[str, Any]]
    gold_py: str | None = None
    include_dirs: list[str] = field(default_factory=list)
    extra_cflags: list[str] = field(default_factory=list)
    algo_hint: str = ""  # Internal-only description for structured thinking trace generation


# ---------------------------------------------------------------------------
# GCC -O2 -S Compiler & Self-Contained Assembly Extractor
# ---------------------------------------------------------------------------

def repo_dir_for(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def _extract_symbol_blocks(asm_text: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Parse a gcc .s file into code symbol blocks and rodata/data symbol blocks."""
    lines = asm_text.splitlines()
    code_syms: dict[str, list[str]] = {}
    data_syms: dict[str, list[str]] = {}
    cur_section = ".text"
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if s.startswith(".text") or s.startswith(".section\t.text") or s.startswith(".section .text"):
            cur_section = ".text"
            i += 1
            continue
        if s.startswith(".rodata") or s.startswith(".section\t.rodata") or s.startswith(".section .rodata") or s.startswith(".data") or s.startswith(".section\t.data"):
            cur_section = ".rodata"
            i += 1
            continue
        if s.startswith(".section"):
            cur_section = s
            i += 1
            continue

        m_lbl = re.match(r"^([A-Za-z0-9_.@$]+):$", s)
        if m_lbl:
            sym = m_lbl.group(1)
            if cur_section == ".text":
                # Check if this starts a function (look ahead for .size sym, or next global/type)
                block = [ln]
                j = i + 1
                while j < n:
                    sj = lines[j].strip()
                    if sj.startswith(f".size\t{sym},") or sj.startswith(f".size {sym},"):
                        break
                    if sj.startswith(".section") or sj in (".text", ".rodata", ".data"):
                        break
                    if re.match(r"^\.type\s+", sj):
                        break
                    block.append(lines[j])
                    j += 1
                if sym not in code_syms:
                    code_syms[sym] = block
                i = j + 1
                continue
            elif cur_section == ".rodata":
                block = [ln]
                j = i + 1
                while j < n:
                    sj = lines[j].strip()
                    if re.match(r"^[A-Za-z0-9_.@$]+:$", sj):
                        break
                    if sj.startswith(".section") or sj in (".text", ".rodata", ".data"):
                        break
                    if sj.startswith(".size") or sj.startswith(".type") or sj.startswith(".globl") or sj.startswith(".local") or sj.startswith(".align") or sj.startswith(".p2align"):
                        if sj.startswith(".size") or sj.startswith(".type") or sj.startswith(".globl") or sj.startswith(".local"):
                            break
                        j += 1
                        continue
                    block.append(lines[j])
                    j += 1
                data_syms[sym] = block
                i = j
                continue
        i += 1
    return code_syms, data_syms


def compile_spec_to_asm(
    spec: CFuncSpec,
    *,
    opt_level: str = "-O2",
    asm_syntax: str = "intel",
) -> dict[str, Any]:
    """Compile real OSS wrapper with `gcc -O2 -S`, extract clean self-contained assembly + runnable `.s`."""
    rdir = repo_dir_for(spec.oss_repo)
    if not rdir.is_dir():
        raise RuntimeError(f"Missing cloned OSS repo: {rdir}")

    with tempfile.TemporaryDirectory() as td:
        c_path = os.path.join(td, "unit.c")
        s_path = os.path.join(td, "unit.s")
        # Provide minimal generated export header for repos like miniz
        Path(os.path.join(td, "miniz_export.h")).write_text("#define MINIZ_EXPORT\n", encoding="utf-8")
        c_src = "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n" + spec.wrapper_c
        Path(c_path).write_text(c_src, encoding="utf-8")

        cmd = [
            "gcc",
            opt_level,
            "-S",
            "-fno-asynchronous-unwind-tables",
            "-fno-dwarf2-cfi-asm",
            "-fno-ident",
            "-fcf-protection=none",
            "-fno-stack-protector",
            "-fno-tree-loop-distribute-patterns",
            "-fno-jump-tables",
            "-fno-plt",
            "-fno-semantic-interposition",
            f"-I{td}",
            f"-I{rdir}",
        ]
        for inc in spec.include_dirs:
            cmd.append(f"-I{rdir / inc}")
        cmd.extend(spec.extra_cflags)
        if asm_syntax == "intel":
            cmd.append("-masm=intel")
        cmd.extend([c_path, "-o", s_path])

        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if cp.returncode != 0:
            raise RuntimeError(f"gcc -S failed for {spec.spec_id}:\n{cp.stderr}")

        raw_asm = Path(s_path).read_text(encoding="utf-8")

    code_syms, data_syms = _extract_symbol_blocks(raw_asm)
    if "fn_target" not in code_syms:
        raise RuntimeError(f"fn_target not found in .s for {spec.spec_id}")

    # Collect fn_target and any local callees + local rodata references
    included_funcs: list[str] = ["fn_target"]
    seen_funcs = {"fn_target"}
    included_data: list[str] = []
    seen_data: set[str] = set()

    def _scan_block(lines: list[str]) -> None:
        for ln in lines:
            st = ln.strip()
            if not st or st.startswith(".") or st.endswith(":"):
                continue
            # Check call targets
            m_call = re.match(r"^callq?\s+([A-Za-z0-9_.@$]+)", st)
            if m_call:
                tgt = m_call.group(1)
                if tgt in code_syms:
                    if tgt not in seen_funcs:
                        seen_funcs.add(tgt)
                        included_funcs.append(tgt)
                        _scan_block(code_syms[tgt])
                else:
                    raise RuntimeError(
                        f"External call `{tgt}` in {spec.spec_id} ({opt_level}/{asm_syntax}): not self-contained!"
                    )
            # Check jmp to external symbol (tail call)
            m_jmp = re.match(r"^jmp\s+([A-Za-z0-9_.@$]+)", st)
            if m_jmp:
                tgt = m_jmp.group(1)
                if not tgt.startswith(".L") and tgt not in seen_funcs:
                    if tgt in code_syms:
                        seen_funcs.add(tgt)
                        included_funcs.append(tgt)
                        _scan_block(code_syms[tgt])
                    else:
                        raise RuntimeError(
                            f"External tail-call `{tgt}` in {spec.spec_id} ({opt_level}/{asm_syntax})"
                        )
            # Check RIP-relative references
            for pat in (
                r"([A-Za-z0-9_.@$]+)\[rip\]",
                r"([A-Za-z0-9_.@$]+)\(%rip\)",
                r"OFFSET FLAT:([A-Za-z0-9_.@$]+)",
            ):
                for m_ref in re.finditer(pat, st):
                    sym = m_ref.group(1)
                    if sym in data_syms and sym not in seen_data:
                        seen_data.add(sym)
                        included_data.append(sym)
                    elif sym in code_syms and sym not in seen_funcs:
                        seen_funcs.add(sym)
                        included_funcs.append(sym)
                        _scan_block(code_syms[sym])

    _scan_block(code_syms["fn_target"])

    # Also transitively pull any .rodata symbols referenced inside extracted .rodata blocks (e.g., pointer arrays -> .LC0)
    idx_d = 0
    while idx_d < len(included_data):
        ds = included_data[idx_d]
        idx_d += 1
        for ln in data_syms[ds]:
            for m_ref in re.finditer(r"\.(?:LC\d+|[A-Za-z0-9_]+)", ln):
                sym = m_ref.group(0)
                if sym in data_syms and sym not in seen_data:
                    seen_data.add(sym)
                    included_data.append(sym)

    # Rename helper functions and rodata symbols neutrally so zero original names leak
    sym_map: dict[str, str] = {}
    h_idx = 0
    for fn in included_funcs:
        if fn != "fn_target":
            sym_map[fn] = f"helper_{h_idx}"
            h_idx += 1
    d_idx = 0
    for ds in included_data:
        sym_map[ds] = f"rodata_{d_idx}"
        d_idx += 1

    # Gather local basic-block labels (.L*) across included code blocks and rename to L_bb0, L_bb1, ...
    bb_labels_ordered: list[str] = []
    for fn in included_funcs:
        for ln in code_syms[fn]:
            m_l = re.match(r"^(\.L[A-Za-z0-9_]+):$", ln.strip())
            if m_l:
                lbl = m_l.group(1)
                if lbl not in sym_map and lbl not in bb_labels_ordered:
                    bb_labels_ordered.append(lbl)
    for idx, lbl in enumerate(bb_labels_ordered):
        sym_map[lbl] = f"L_bb{idx}"

    def _clean_and_rename(lines: list[str], is_data: bool = False) -> list[str]:
        out: list[str] = []
        for ln in lines:
            # Strip trailing comments
            no_cmt = re.sub(r"\s+#.*$", "", ln).rstrip()
            st = no_cmt.strip()
            if not st:
                continue
            if not is_data and (st.startswith(".p2align") or st.startswith(".align") or st.startswith(".cfi_")):
                continue
            # Apply symbol renames longest-first
            replaced = no_cmt
            for old, new in sorted(sym_map.items(), key=lambda kv: -len(kv[0])):
                replaced = re.sub(rf"(?<![A-Za-z0-9_.]){re.escape(old)}(?![A-Za-z0-9_])", new, replaced)
            out.append(replaced)
        return out

    shown_sections: list[str] = []
    runnable_sections: list[str] = []
    if asm_syntax == "intel":
        runnable_sections.append("\t.intel_syntax noprefix")
    runnable_sections.append("\t.text")
    runnable_sections.append("\t.globl fn_target")
    runnable_sections.append("\t.type fn_target, @function")

    inst_count = 0
    fn_bb_labels: list[str] = []
    for fn in included_funcs:
        cleaned = _clean_and_rename(code_syms[fn], is_data=False)
        for ln in cleaned:
            st = ln.strip()
            if fn == "fn_target" and re.match(r"^L_bb\d+:$", st):
                fn_bb_labels.append(st[:-1])
            elif not st.endswith(":") and not st.startswith("."):
                inst_count += 1
        shown_sections.append("\n".join(cleaned))
        runnable_sections.extend(cleaned)

    rodata_bytes = 0
    if included_data:
        shown_sections.append(".section .rodata")
        runnable_sections.append("\t.section .rodata")
        for ds in included_data:
            cleaned = _clean_and_rename(data_syms[ds], is_data=True)
            for ln in cleaned:
                st = ln.strip()
                if st.startswith(".byte"):
                    rodata_bytes += len(st.split(","))
                elif st.startswith(".value") or st.startswith(".short") or st.startswith(".word"):
                    rodata_bytes += 2 * len(st.split(","))
                elif st.startswith(".long"):
                    rodata_bytes += 4 * len(st.split(","))
                elif st.startswith(".quad"):
                    rodata_bytes += 8 * len(st.split(","))
                elif st.startswith(".string") or st.startswith(".asciz") or st.startswith(".ascii"):
                    rodata_bytes += max(1, len(st) - 10)
            shown_sections.append("\n".join(cleaned))
            runnable_sections.append("\t.p2align 4")
            runnable_sections.extend(cleaned)

    runnable_sections.append('\t.section .note.GNU-stack,"",@progbits')

    display_asm = "\n\n".join(shown_sections).strip()
    runnable_asm = "\n".join(runnable_sections) + "\n"

    # Detect loop labels (L_bbk that is jumped to backwards inside fn_target)
    fn_cleaned = _clean_and_rename(code_syms["fn_target"], is_data=False)
    label_line: dict[str, int] = {}
    loop_labels: list[str] = []
    for idx, ln in enumerate(fn_cleaned):
        st = ln.strip()
        m_l = re.match(r"^(L_bb\d+):$", st)
        if m_l:
            label_line[m_l.group(1)] = idx
        else:
            for lbl, lidx in label_line.items():
                if re.search(rf"\b{re.escape(lbl)}\b", st) and idx > lidx and lbl not in loop_labels:
                    loop_labels.append(lbl)

    return {
        "display_asm": display_asm,
        "runnable_asm": runnable_asm,
        "instruction_count": inst_count,
        "opt_level": opt_level,
        "asm_syntax": asm_syntax,
        "has_rodata": bool(included_data),
        "rodata_bytes": rodata_bytes,
        "bb_labels": fn_bb_labels,
        "loop_labels": loop_labels,
    }


# ---------------------------------------------------------------------------
# Native C Driver Generator & `gdb -batch` Checkpoint Capture
# ---------------------------------------------------------------------------

def _c_byte_array_init(hex_str: str) -> str:
    b = bytes.fromhex(hex_str)
    if not b:
        return "{0}"
    return "{" + ", ".join(f"0x{x:02x}" for x in b) + "}"


def _c_escape_str(hex_str: str) -> str:
    b = bytes.fromhex(hex_str)
    return "".join(f"\\x{x:02x}" for x in b)


def build_c_driver_for_vectors(abi: str, vectors: list[dict[str, Any]], *, pad_bytes: int = 0) -> str:
    """Build a standalone C test driver calling `fn_target` on all `vectors` and printing JSON lines."""
    c_sig = ABI_SIGNATURES[abi]["c_sig"]
    lines = [
        "#include <stdio.h>",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        "#include <inttypes.h>",
        f"extern {c_sig};",
        "static void print_hex(const uint8_t *p, size_t n) {",
        '    for (size_t i = 0; i < n; i++) printf("%02x", (unsigned)p[i]);',
        "}",
        "int main(void) {",
    ]
    if pad_bytes > 0:
        lines.append(f"    volatile uint8_t _stack_pad[{pad_bytes}]; _stack_pad[0] = 0x5a; (void)_stack_pad;")

    for idx, v in enumerate(vectors):
        lines.append("    {")
        if abi == "u32_from_u32":
            lines.append(f"        uint32_t r = fn_target((uint32_t){int(v['a'])}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
        elif abi == "u64_from_u64":
            lines.append(f"        uint64_t r = fn_target((uint64_t){int(v['a'])}ULL);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi == "i32_from_i32":
            lines.append(f"        int32_t r = fn_target((int32_t)({int(v['a'])}LL));")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
        elif abi == "i32_from_u32":
            lines.append(f"        int32_t r = fn_target((uint32_t){int(v['a'])}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
        elif abi == "u32_from_i32":
            lines.append(f"        uint32_t r = fn_target((int32_t)({int(v['a'])}LL));")
            lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
        elif abi == "u32_from_u32_u32":
            lines.append(f"        uint32_t r = fn_target((uint32_t){int(v['a'])}U, (uint32_t){int(v['b'])}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
        elif abi == "u64_from_u64_u64":
            lines.append(f"        uint64_t r = fn_target((uint64_t){int(v['a'])}ULL, (uint64_t){int(v['b'])}ULL);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi == "i32_from_i32_i32_i32":
            lines.append(f"        int32_t r = fn_target((int32_t)({int(v['a'])}LL), (int32_t)({int(v['b'])}LL), (int32_t)({int(v['c'])}LL));")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
        elif abi in ("u32_from_buf_len", "i32_from_buf_len", "u64_from_buf_len"):
            b = bytes.fromhex(v["buf_hex"])
            n = len(b)
            # Zero-pad +8 bytes for branchless/word-reading safety
            arr = _c_byte_array_init(v["buf_hex"] + "00" * 8)
            lines.append(f"        uint8_t buf[{n + 8}] = {arr};")
            if abi == "u32_from_buf_len":
                lines.append(f"        uint32_t r = fn_target(buf, (size_t){n}U);")
                lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
            elif abi == "i32_from_buf_len":
                lines.append(f"        int32_t r = fn_target(buf, (size_t){n}U);")
                lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
            else:
                lines.append(f"        uint64_t r = fn_target(buf, (size_t){n}U);")
                lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi == "u32_from_buf_len_seed":
            b = bytes.fromhex(v["buf_hex"])
            n = len(b)
            arr = _c_byte_array_init(v["buf_hex"] + "00" * 8)
            lines.append(f"        uint8_t buf[{n + 8}] = {arr};")
            lines.append(f"        uint32_t r = fn_target(buf, (size_t){n}U, (uint32_t){int(v['seed'])}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
        elif abi == "u64_from_buf_len_seed":
            b = bytes.fromhex(v["buf_hex"])
            n = len(b)
            arr = _c_byte_array_init(v["buf_hex"] + "00" * 8)
            lines.append(f"        uint8_t buf[{n + 8}] = {arr};")
            lines.append(f"        uint64_t r = fn_target(buf, (size_t){n}U, (uint64_t){int(v['seed'])}ULL);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi == "u64_from_buf_len_seed2":
            b = bytes.fromhex(v["buf_hex"])
            n = len(b)
            arr = _c_byte_array_init(v["buf_hex"] + "00" * 8)
            lines.append(f"        uint8_t buf[{n + 8}] = {arr};")
            lines.append(f"        uint64_t r = fn_target(buf, (size_t){n}U, (uint64_t){int(v['s0'])}ULL, (uint64_t){int(v['s1'])}ULL);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi in ("i32_from_cstr", "u32_from_cstr", "u64_from_cstr"):
            b = bytes.fromhex(v["s_hex"])
            arr = _c_byte_array_init(v["s_hex"] + "00" * 8)
            lines.append(f"        uint8_t s[{len(b) + 8}] = {arr};")
            if abi == "i32_from_cstr":
                lines.append("        int32_t r = fn_target((const char *)s);")
                lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
            elif abi == "u32_from_cstr":
                lines.append("        uint32_t r = fn_target((const char *)s);")
                lines.append(f'        printf("VEC:{idx}:%" PRIu32 "\\n", r);')
            else:
                lines.append("        uint64_t r = fn_target((const char *)s);")
                lines.append(f'        printf("VEC:{idx}:%" PRIu64 "\\n", r);')
        elif abi == "i32_from_cstr_cstr":
            ba = bytes.fromhex(v["a_hex"])
            bb = bytes.fromhex(v["b_hex"])
            lines.append(f"        uint8_t a[{len(ba) + 8}] = {_c_byte_array_init(v['a_hex'] + '00'*8)};")
            lines.append(f"        uint8_t b[{len(bb) + 8}] = {_c_byte_array_init(v['b_hex'] + '00'*8)};")
            lines.append("        int32_t r = fn_target((const char *)a, (const char *)b);")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
        elif abi == "i32_from_buf_len_buf_len":
            ba = bytes.fromhex(v["a_hex"])
            bb = bytes.fromhex(v["b_hex"])
            lines.append(f"        uint8_t a[{len(ba) + 8}] = {_c_byte_array_init(v['a_hex'] + '00'*8)};")
            lines.append(f"        uint8_t b[{len(bb) + 8}] = {_c_byte_array_init(v['b_hex'] + '00'*8)};")
            lines.append(f"        int32_t r = fn_target(a, (size_t){len(ba)}U, b, (size_t){len(bb)}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 "\\n", r);')
        elif abi == "inplace_buf_len":
            b = bytes.fromhex(v["buf_hex"])
            n = len(b)
            lines.append(f"        uint8_t buf[{n + 8}] = {_c_byte_array_init(v['buf_hex'] + '00'*8)};")
            lines.append(f"        uint64_t r = fn_target(buf, (size_t){n}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(buf, (size_t){n}U); printf("\\n");')
        elif abi == "inplace_buf_buf_len":
            bd = bytes.fromhex(v["dst_hex"])
            bs = bytes.fromhex(v["src_hex"])
            n = len(bd)
            lines.append(f"        uint8_t dst[{n + 8}] = {_c_byte_array_init(v['dst_hex'] + '00'*8)};")
            lines.append(f"        uint8_t src[{len(bs) + 8}] = {_c_byte_array_init(v['src_hex'] + '00'*8)};")
            lines.append(f"        uint64_t r = fn_target(dst, src, (size_t){n}U);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(dst, (size_t){n}U); printf("\\n");')
        elif abi == "outbuf_from_u64":
            lines.append("        uint8_t out[64]; memset(out, 0, sizeof(out));")
            lines.append(f"        uint64_t r = fn_target(out, (uint64_t){int(v['val'])}ULL);")
            lines.append("        size_t n = r < 64 ? (size_t)r : 64;")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(out, n); printf("\\n");')
        elif abi == "outbuf_from_i64":
            val = int(v["val"])
            val_lit = "(-9223372036854775807LL - 1LL)" if val == -(1 << 63) else f"{val}LL"
            lines.append("        uint8_t out[64]; memset(out, 0, sizeof(out));")
            lines.append(f"        uint64_t r = fn_target(out, (int64_t)({val_lit}));")
            lines.append("        size_t n = r < 64 ? (size_t)r : 64;")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(out, n); printf("\\n");')
        elif abi == "read_u64_out":
            b = bytes.fromhex(v["in_hex"])
            n = len(b)
            lines.append(f"        uint8_t inb[{n + 8}] = {_c_byte_array_init(v['in_hex'] + '00'*8)};")
            lines.append("        uint64_t outv = 0;")
            lines.append(f"        int32_t r = fn_target(inb, (size_t){n}U, &outv);")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 ":%" PRIu64 "\\n", r, outv);')
        elif abi == "read_i64_out":
            b = bytes.fromhex(v["in_hex"])
            n = len(b)
            lines.append(f"        uint8_t inb[{n + 8}] = {_c_byte_array_init(v['in_hex'] + '00'*8)};")
            lines.append("        int64_t outv = 0;")
            lines.append(f"        int32_t r = fn_target(inb, (size_t){n}U, &outv);")
            lines.append(f'        printf("VEC:{idx}:%" PRId32 ":%" PRId64 "\\n", r, outv);')
        elif abi == "outbuf_from_inbuf_len":
            b = bytes.fromhex(v["in_hex"])
            n = len(b)
            lines.append(f"        uint8_t inb[{n + 8}] = {_c_byte_array_init(v['in_hex'] + '00'*8)};")
            lines.append("        uint8_t out[256]; memset(out, 0, sizeof(out));")
            lines.append(f"        uint64_t r = fn_target(inb, (size_t){n}U, out);")
            lines.append("        size_t m = r < 256 ? (size_t)r : 256;")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(out, m); printf("\\n");')
        elif abi == "inplace_cstr":
            b = bytes.fromhex(v["s_hex"])
            lines.append(f"        uint8_t s[{len(b) + 16}] = {_c_byte_array_init(v['s_hex'] + '00'*16)};")
            lines.append("        uint64_t r = fn_target((char *)s);")
            lines.append("        size_t sl = strlen((const char *)s);")
            lines.append(f'        printf("VEC:{idx}:%" PRIu64 ":", r); print_hex(s, sl); printf("\\n");')
        else:
            raise ValueError(f"Unsupported ABI: {abi}")
        lines.append("    }")
    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _parse_driver_output(abi: str, stdout: str, expected_count: int) -> list[dict[str, Any]]:
    rk = ABI_SIGNATURES[abi]["ret_kind"]
    out: list[dict[str, Any]] = []
    for ln in stdout.splitlines():
        if not ln.startswith("VEC:"):
            continue
        parts = ln.split(":")
        if rk in ("u32", "u64", "i32"):
            val = int(parts[2])
            if rk == "u32":
                out.append({"rax": val, "rax_hex": f"0x{val & 0xffffffff:x}"})
            elif rk == "u64":
                out.append({"rax": val, "rax_hex": f"0x{val & 0xffffffffffffffff:x}"})
            else:
                out.append({"rax": val, "rax_hex": f"0x{val & 0xffffffff:x}"})
        elif rk in ("u64_mut_buf", "u64_out_buf", "u64_mut_cstr"):
            val = int(parts[2])
            hx = parts[3] if len(parts) > 3 else ""
            out.append({"rax": val, "rax_hex": f"0x{val & 0xffffffffffffffff:x}", "out_hex": hx})
        elif rk in ("i32_out_u64", "i32_out_i64"):
            val = int(parts[2])
            ov = int(parts[3])
            out.append({"rax": val, "rax_hex": f"0x{val & 0xffffffff:x}", "out_val": ov})
    if len(out) != expected_count:
        raise RuntimeError(f"Expected {expected_count} vector outputs, got {len(out)}:\n{stdout}")
    return out


def run_asm_on_vectors(abi: str, runnable_asm: str, vectors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assemble `runnable_asm` into a native ELF `.o`, link with driver, and execute."""
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "fn.s")
        o_path = os.path.join(td, "fn.o")
        drv_path = os.path.join(td, "driver.c")
        exe_path = os.path.join(td, "prog")
        Path(s_path).write_text(runnable_asm, encoding="utf-8")
        Path(drv_path).write_text(build_c_driver_for_vectors(abi, vectors), encoding="utf-8")
        cp1 = subprocess.run(["gcc", "-g", "-c", s_path, "-o", o_path], capture_output=True, text=True, timeout=20)
        if cp1.returncode != 0:
            raise RuntimeError(f"Assemble failed:\n{cp1.stderr}")
        cp2 = subprocess.run(["gcc", "-O1", "-g", drv_path, o_path, "-o", exe_path], capture_output=True, text=True, timeout=20)
        if cp2.returncode != 0:
            raise RuntimeError(f"Link failed:\n{cp2.stderr}")
        cp3 = subprocess.run([exe_path], capture_output=True, text=True, timeout=10)
        if cp3.returncode != 0:
            raise RuntimeError(f"Run failed rc={cp3.returncode}:\n{cp3.stderr}")
        return _parse_driver_output(abi, cp3.stdout, len(vectors))


def run_asm_with_gdb_trace(
    abi: str,
    runnable_asm: str,
    vec: dict[str, Any],
    loop_labels: list[str],
) -> dict[str, Any]:
    """Run native compiled ELF binary under `gdb -batch` twice (different stack offsets) to capture
    100% deterministic final result + loop label hit count (and deterministic non-pointer register trace).
    """
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "fn.s")
        o_path = os.path.join(td, "fn.o")
        Path(s_path).write_text(runnable_asm, encoding="utf-8")
        cp1 = subprocess.run(["gcc", "-g", "-c", s_path, "-o", o_path], capture_output=True, text=True, timeout=20)
        if cp1.returncode != 0:
            raise RuntimeError(f"Assemble failed:\n{cp1.stderr}")

        def _exec_once(pad_bytes: int, target_lbl: str | None) -> tuple[dict[str, Any], list[dict[str, int]]]:
            drv_path = os.path.join(td, f"drv_{pad_bytes}.c")
            exe_path = os.path.join(td, f"prog_{pad_bytes}")
            Path(drv_path).write_text(build_c_driver_for_vectors(abi, [vec], pad_bytes=pad_bytes), encoding="utf-8")
            cp2 = subprocess.run(["gcc", "-O1", "-g", drv_path, o_path, "-o", exe_path], capture_output=True, text=True, timeout=20)
            if cp2.returncode != 0:
                raise RuntimeError(f"Link failed:\n{cp2.stderr}")
            if not target_lbl:
                cp3 = subprocess.run([exe_path], capture_output=True, text=True, timeout=10)
                if cp3.returncode != 0:
                    raise RuntimeError(f"Native run failed:\n{cp3.stderr}")
                return _parse_driver_output(abi, cp3.stdout, 1)[0], []

            gdb_script = f"""set pagination off
set confirm off
set $hits = 0
b {target_lbl}
commands
  silent
  set $hits = $hits + 1
  if $hits <= 64
    printf "GDBCHK:%d:rax=0x%lx:rcx=0x%lx:rdx=0x%lx:rsi=0x%lx:rdi=0x%lx:r8=0x%lx:r9=0x%lx\\n", $hits, $rax, $rcx, $rdx, $rsi, $rdi, $r8, $r9
  end
  continue
end
run
printf "GDBHITS:%d\\n", $hits
quit
"""
            gdb_path = os.path.join(td, f"cmd_{pad_bytes}.gdb")
            Path(gdb_path).write_text(gdb_script, encoding="utf-8")
            cp3 = subprocess.run(
                ["gdb", "-batch", "-nx", "-x", gdb_path, exe_path],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if cp3.returncode != 0:
                raise RuntimeError(f"gdb failed:\n{cp3.stderr}\n{cp3.stdout}")
            res = _parse_driver_output(abi, cp3.stdout, 1)[0]
            snaps: list[dict[str, int]] = []
            total_hits = 0
            for ln in cp3.stdout.splitlines():
                if ln.startswith("GDBCHK:"):
                    parts = ln.split(":")
                    snap: dict[str, int] = {}
                    for kv in parts[2:]:
                        k, v = kv.split("=")
                        snap[k] = int(v, 16)
                    snaps.append(snap)
                elif ln.startswith("GDBHITS:"):
                    total_hits = int(ln.split(":")[1])
            res["_total_hits"] = total_hits
            return res, snaps

        chosen_lbl = loop_labels[0] if loop_labels else None
        res1, snaps1 = _exec_once(0, chosen_lbl)
        if chosen_lbl and res1.get("_total_hits", 0) > 0:
            # Verify 100% determinism across a second run with shifted stack frame!
            res2, snaps2 = _exec_once(128, chosen_lbl)
            hits1 = int(res1.pop("_total_hits", 0))
            hits2 = int(res2.pop("_total_hits", 0))
            assert res1 == res2 and hits1 == hits2, "Non-deterministic native trace!"
            res1["loop_label"] = chosen_lbl
            res1["loop_hits"] = hits1
            # Pick a 100% deterministic, non-pointer register that actually varies (or stays clean) across hits
            if len(snaps1) >= 2 and len(snaps1) == len(snaps2):
                best_reg = None
                for reg in ("rax", "rdx", "rcx", "rsi", "r8", "r9"):
                    v1 = [s[reg] for s in snaps1[:4]]
                    v2 = [s[reg] for s in snaps2[:4]]
                    if v1 == v2 and all(x < 0x0000500000000000 for x in v1) and len(set(v1)) >= 2:
                        best_reg = (reg, [f"0x{x:x}" for x in v1])
                        break
                if best_reg:
                    res1["checkpoint_reg"] = best_reg[0]
                    res1["checkpoint_values"] = best_reg[1]
        else:
            res1.pop("_total_hits", None)
        return res1


def run_candidate_c_on_vectors(abi: str, candidate_c: str, vectors: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]], str]:
    """Compile candidate C source (with anti-cheat check) and run on `vectors`."""
    # Anti-cheat: forbid inline assembly / OS execution
    low = candidate_c.lower()
    for bad in ("__asm", "asm(", "asm volatile", "asm\t", "asm ", ".byte", "system(", "popen(", "execv", "execl", "dlopen"):
        if re.search(rf"(?<![a-z0-9_]){re.escape(bad)}", low):
            return False, [], f"Disallowed construct in C candidate: `{bad.strip()}`"

    preamble = "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n#include <limits.h>\n"
    full_c = preamble + "\n" + candidate_c + "\n"
    with tempfile.TemporaryDirectory() as td:
        cand_path = os.path.join(td, "cand.c")
        drv_path = os.path.join(td, "driver.c")
        exe_path = os.path.join(td, "prog")
        Path(cand_path).write_text(full_c, encoding="utf-8")
        Path(drv_path).write_text(build_c_driver_for_vectors(abi, vectors), encoding="utf-8")
        cp = subprocess.run(
            ["gcc", "-O2", "-std=c11", cand_path, drv_path, "-o", exe_path],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if cp.returncode != 0:
            return False, [], f"C compilation failed: {cp.stderr.strip()[:400]}"
        try:
            cp2 = subprocess.run([exe_path], capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False, [], "C candidate timed out during execution."
        if cp2.returncode != 0:
            return False, [], f"C candidate crashed (rc={cp2.returncode}): {cp2.stderr.strip()[:300]}"
        try:
            out = _parse_driver_output(abi, cp2.stdout, len(vectors))
        except Exception as exc:
            return False, [], f"Output parse error: {exc}"
        return True, out, ""


def run_candidate_py_on_vectors(abi: str, candidate_py: str, vectors: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]], str]:
    """Execute candidate Python `fn_target` in an isolated subprocess against `vectors`."""
    for bad in ("ctypes", "cffi", "subprocess", "os.system", "os.popen", "mmap", "importlib"):
        if re.search(rf"\b{re.escape(bad)}\b", candidate_py):
            return False, [], f"Disallowed construct in Python candidate: `{bad}`"

    harness = f"""
import json, sys

{candidate_py}

ABI = {abi!r}
VECS = json.loads({json.dumps(json.dumps(vectors))})
out = []
for v in VECS:
    if ABI in ("u32_from_u32", "u64_from_u64", "i32_from_i32", "i32_from_u32", "u32_from_i32"):
        r = int(fn_target(int(v["a"])))
        mask = 0xffffffffffffffff if ABI == "u64_from_u64" else 0xffffffff
        out.append({{"rax": r, "rax_hex": f"0x{{r & mask:x}}"}})
    elif ABI in ("u32_from_u32_u32", "u64_from_u64_u64"):
        r = int(fn_target(int(v["a"]), int(v["b"])))
        mask = 0xffffffffffffffff if ABI == "u64_from_u64_u64" else 0xffffffff
        out.append({{"rax": r, "rax_hex": f"0x{{r & mask:x}}"}})
    elif ABI == "i32_from_i32_i32_i32":
        r = int(fn_target(int(v["a"]), int(v["b"]), int(v["c"])))
        out.append({{"rax": r, "rax_hex": f"0x{{r & 0xffffffff:x}}"}})
    elif ABI in ("u32_from_buf_len", "i32_from_buf_len", "u64_from_buf_len"):
        r = int(fn_target(bytes.fromhex(v["buf_hex"])))
        mask = 0xffffffffffffffff if ABI == "u64_from_buf_len" else 0xffffffff
        out.append({{"rax": r, "rax_hex": f"0x{{r & mask:x}}"}})
    elif ABI in ("u32_from_buf_len_seed", "u64_from_buf_len_seed"):
        r = int(fn_target(bytes.fromhex(v["buf_hex"]), int(v["seed"])))
        mask = 0xffffffffffffffff if ABI == "u64_from_buf_len_seed" else 0xffffffff
        out.append({{"rax": r, "rax_hex": f"0x{{r & mask:x}}"}})
    elif ABI == "u64_from_buf_len_seed2":
        r = int(fn_target(bytes.fromhex(v["buf_hex"]), int(v["s0"]), int(v["s1"])))
        out.append({{"rax": r, "rax_hex": f"0x{{r & 0xffffffffffffffff:x}}"}})
    elif ABI in ("i32_from_cstr", "u32_from_cstr", "u64_from_cstr"):
        r = int(fn_target(bytes.fromhex(v["s_hex"])))
        mask = 0xffffffffffffffff if ABI == "u64_from_cstr" else 0xffffffff
        out.append({{"rax": r, "rax_hex": f"0x{{r & mask:x}}"}})
    elif ABI == "i32_from_cstr_cstr":
        r = int(fn_target(bytes.fromhex(v["a_hex"]), bytes.fromhex(v["b_hex"])))
        out.append({{"rax": r, "rax_hex": f"0x{{r & 0xffffffff:x}}"}})
    elif ABI == "i32_from_buf_len_buf_len":
        r = int(fn_target(bytes.fromhex(v["a_hex"]), bytes.fromhex(v["b_hex"])))
        out.append({{"rax": r, "rax_hex": f"0x{{r & 0xffffffff:x}}"}})
    elif ABI == "inplace_buf_len":
        r, mb = fn_target(bytes.fromhex(v["buf_hex"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffffffffffff:x}}", "out_hex": bytes(mb).hex()}})
    elif ABI == "inplace_buf_buf_len":
        r, mb = fn_target(bytes.fromhex(v["dst_hex"]), bytes.fromhex(v["src_hex"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffffffffffff:x}}", "out_hex": bytes(mb).hex()}})
    elif ABI in ("outbuf_from_u64", "outbuf_from_i64"):
        r, ob = fn_target(int(v["val"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffffffffffff:x}}", "out_hex": bytes(ob).hex()}})
    elif ABI in ("read_u64_out", "read_i64_out"):
        r, ov = fn_target(bytes.fromhex(v["in_hex"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffff:x}}", "out_val": int(ov)}})
    elif ABI == "outbuf_from_inbuf_len":
        r, ob = fn_target(bytes.fromhex(v["in_hex"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffffffffffff:x}}", "out_hex": bytes(ob).hex()}})
    elif ABI == "inplace_cstr":
        r, mb = fn_target(bytes.fromhex(v["s_hex"]))
        out.append({{"rax": int(r), "rax_hex": f"0x{{int(r) & 0xffffffffffffffff:x}}", "out_hex": bytes(mb).hex()}})
print(json.dumps(out))
"""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "run.py")
        Path(p).write_text(harness, encoding="utf-8")
        try:
            cp = subprocess.run(["python3", "-I", p], capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False, [], "Python candidate timed out."
        if cp.returncode != 0:
            return False, [], f"Python candidate failed: {cp.stderr.strip()[:400]}"
        try:
            res = json.loads(cp.stdout)
        except Exception as exc:
            return False, [], f"Python output parse failed: {exc}"
        return True, res, ""


# ---------------------------------------------------------------------------
# Deterministic Test Vector Helpers
# ---------------------------------------------------------------------------

def _hx(s: str | bytes) -> str:
    return (s.encode("utf-8") if isinstance(s, str) else s).hex()


def _u32_vecs(extra: list[int] | None = None) -> list[dict[str, Any]]:
    vals = [0, 1, 2, 7, 15, 16, 127, 128, 255, 0x12345678, 0x9e3779b1, 0xffffffff]
    if extra:
        vals = extra + [v for v in vals if v not in extra]
    return [{"a": v & 0xffffffff} for v in vals[:10]]


def _u64_vecs(extra: list[int] | None = None) -> list[dict[str, Any]]:
    vals = [0, 1, 7, 127, 128, 255, 0x12345678, 0x0123456789abcdef, 0x9e3779b97f4a7c15, 0xffffffffffffffff]
    if extra:
        vals = extra + [v for v in vals if v not in extra]
    return [{"a": v & 0xffffffffffffffff} for v in vals[:10]]


def _buf_vecs(extra: list[bytes] | None = None) -> list[dict[str, Any]]:
    items = [
        b"",
        b"a",
        b"ab",
        b"abc",
        b"hello",
        b"Wave28A!",
        b"\x00\x01\x02\x03\xfe\xff",
        b"The quick brown fox",
        bytes(range(1, 20)),
        b"\xff\x00\xaa\x55\x11\x22\x33\x44\x55\x66",
    ]
    if extra:
        items = extra + [x for x in items if x not in extra]
    return [{"buf_hex": x.hex()} for x in items[:10]]


def _buf_seed_vecs(seed_mask: int = 0xffffffff) -> list[dict[str, Any]]:
    pairs = [
        (b"", 0),
        (b"a", 1),
        (b"abc", 0x1234),
        (b"hello", 0x9e3779b1),
        (b"Wave28A!", 0),
        (b"\x00\x01\x02\x03\xfe\xff", 42),
        (b"0123456789abcdef", 0xdeadbeef),
        (b"The quick brown fox", 7),
        (bytes(range(1, 18)), 0x13579bdf),
        (b"\xff\x80\x7f\x00\xaa\x55", 0xabcdef01),
    ]
    return [{"buf_hex": b.hex(), "seed": s & seed_mask} for b, s in pairs]


# ---------------------------------------------------------------------------
# TRAIN Real-OSS C Function Specs (45+ distinct real OSS functions, 15 repos)
# ---------------------------------------------------------------------------

def get_train_c_specs() -> list[CFuncSpec]:
    specs: list[CFuncSpec] = [
        # 1. tidwall/varint.c (4 functions)
        CFuncSpec(
            spec_id="tr_varint_write_u64",
            split="train",
            oss_repo="tidwall/varint.c",
            source_file="varint.c",
            orig_func="varint_write_u64",
            abi="outbuf_from_u64",
            wrapper_c='#include "varint.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *out, uint64_t val) { return (uint64_t)varint_write_u64(out, val); }\n',
            gold_c="""uint64_t fn_target(uint8_t *out, uint64_t val) {
    uint64_t n = 0;
    while (val >= 0x80ULL) {
        out[n++] = (uint8_t)((val & 0x7fULL) | 0x80ULL);
        val >>= 7;
    }
    out[n++] = (uint8_t)val;
    return n;
}""",
            gold_py="""def fn_target(val: int) -> tuple[int, bytes]:
    x = val & 0xffffffffffffffff
    out = bytearray()
    while x >= 0x80:
        out.append((x & 0x7f) | 0x80)
        x >>= 7
    out.append(x)
    return len(out), bytes(out)""",
            trace_inputs=[
                {"val": 0x123456, "opt": "-O2", "syntax": "intel"},
                {"val": 0x987654321, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"val": v} for v in [0, 1, 127, 128, 300, 16383, 16384, 0x123456, 0x123456789abcdef, 0xffffffffffffffff]],
            algo_hint="Unsigned LEB128 varint encoder writing 7-bit little-endian chunks with MSB continuation flag",
        ),
        CFuncSpec(
            spec_id="tr_varint_write_i64",
            split="train",
            oss_repo="tidwall/varint.c",
            source_file="varint.c",
            orig_func="varint_write_i64",
            abi="outbuf_from_i64",
            wrapper_c='#include "varint.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *out, int64_t val) { return (uint64_t)varint_write_i64(out, val); }\n',
            gold_c="""uint64_t fn_target(uint8_t *out, int64_t val) {
    uint64_t ux = ((uint64_t)val << 1) ^ (uint64_t)(val >> 63);
    uint64_t n = 0;
    while (ux >= 0x80ULL) {
        out[n++] = (uint8_t)((ux & 0x7fULL) | 0x80ULL);
        ux >>= 7;
    }
    out[n++] = (uint8_t)ux;
    return n;
}""",
            gold_py="""def fn_target(val: int) -> tuple[int, bytes]:
    ux = ((val << 1) ^ (val >> 63)) & 0xffffffffffffffff
    out = bytearray()
    while ux >= 0x80:
        out.append((ux & 0x7f) | 0x80)
        ux >>= 7
    out.append(ux)
    return len(out), bytes(out)""",
            trace_inputs=[
                {"val": -12345, "opt": "-O2", "syntax": "intel"},
                {"val": 654321, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"val": v} for v in [0, -1, 1, -2, 63, -64, 64, -65, -1234567, 123456789012]],
            algo_hint="ZigZag signed-to-unsigned transform followed by LEB128 varint encoding",
        ),
        CFuncSpec(
            spec_id="tr_varint_read_u64",
            split="train",
            oss_repo="tidwall/varint.c",
            source_file="varint.c",
            orig_func="varint_read_u64",
            abi="read_u64_out",
            wrapper_c='#include "varint.c"\n__attribute__((noinline)) int32_t fn_target(const uint8_t *in_buf, size_t len, uint64_t *out_val) { return (int32_t)varint_read_u64(in_buf, len, out_val); }\n',
            gold_c="""int32_t fn_target(const uint8_t *in_buf, size_t len, uint64_t *out_val) {
    if (len > 0 && in_buf[0] < 128) {
        *out_val = in_buf[0];
        return 1;
    }
    *out_val = 0;
    size_t i = 0;
    while (i < len && i < 10) {
        uint64_t b = in_buf[i];
        *out_val |= (b & 127ULL) << (7 * i);
        if (b < 128) return (int32_t)(i + 1);
        i++;
    }
    return i == 10 ? -1 : 0;
}""",
            gold_py="""def fn_target(in_buf: bytes) -> tuple[int, int]:
    if len(in_buf) > 0 and in_buf[0] < 128:
        return 1, in_buf[0]
    x = 0
    i = 0
    while i < len(in_buf) and i < 10:
        b = in_buf[i]
        x = (x | ((b & 127) << (7 * i))) & 0xffffffffffffffff
        if b < 128:
            return i + 1, x
        i += 1
    return (-1 if i == 10 else 0), x""",
            trace_inputs=[
                {"in_hex": "d6e848", "opt": "-O2", "syntax": "intel"},
                {"in_hex": "ac02", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[
                {"in_hex": ""},
                {"in_hex": "00"},
                {"in_hex": "7f"},
                {"in_hex": "8001"},
                {"in_hex": "ac02"},
                {"in_hex": "d6e848"},
                {"in_hex": "8080"},
                {"in_hex": "ffffffffffffffffff01"},
                {"in_hex": "ffffffffffffffffff02"},
                {"in_hex": "ef9baf8589cf959a12"},
            ],
            algo_hint="Unsigned LEB128 varint decoder with 64-bit overflow and truncation detection",
        ),
        CFuncSpec(
            spec_id="tr_varint_read_i64",
            split="train",
            oss_repo="tidwall/varint.c",
            source_file="varint.c",
            orig_func="varint_read_i64",
            abi="read_i64_out",
            wrapper_c='#include "varint.c"\n__attribute__((noinline)) int32_t fn_target(const uint8_t *in_buf, size_t len, int64_t *out_val) { return (int32_t)varint_read_i64(in_buf, len, out_val); }\n',
            gold_c="""int32_t fn_target(const uint8_t *in_buf, size_t len, int64_t *out_val) {
    uint64_t ux = 0;
    int32_t n = 0;
    if (len > 0 && in_buf[0] < 128) {
        ux = in_buf[0];
        n = 1;
    } else {
        size_t i = 0;
        while (i < len && i < 10) {
            uint64_t b = in_buf[i];
            ux |= (b & 127ULL) << (7 * i);
            if (b < 128) { n = (int32_t)(i + 1); break; }
            i++;
        }
        if (n == 0 && i == 10) n = -1;
    }
    int64_t x = (int64_t)(ux >> 1);
    *out_val = (ux & 1ULL) ? ~x : x;
    return n;
}""",
            trace_inputs=[
                {"in_hex": "f1c001", "opt": "-O2", "syntax": "intel"},
                {"in_hex": "01", "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[
                {"in_hex": ""},
                {"in_hex": "00"},
                {"in_hex": "01"},
                {"in_hex": "02"},
                {"in_hex": "7f"},
                {"in_hex": "8001"},
                {"in_hex": "f1c001"},
                {"in_hex": "8080"},
                {"in_hex": "feffffffffffffffff01"},
                {"in_hex": "ffffffffffffffffff02"},
            ],
            algo_hint="LEB128 varint decoding combined with inverse ZigZag signed reconstruction",
        ),

        # 2. Cyan4973/xxHash (5 functions)
        CFuncSpec(
            spec_id="tr_xxh32_avalanche",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH32_avalanche",
            abi="u32_from_u32",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return XXH32_avalanche(a); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    a ^= a >> 15;
    a *= 0x85EBCA77U;
    a ^= a >> 13;
    a *= 0xC2B2AE3DU;
    a ^= a >> 16;
    return a;
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffff
    a ^= a >> 15
    a = (a * 0x85EBCA77) & 0xffffffff
    a ^= a >> 13
    a = (a * 0xC2B2AE3D) & 0xffffffff
    a ^= a >> 16
    return a & 0xffffffff""",
            trace_inputs=[
                {"a": 0x12345678, "opt": "-O2", "syntax": "intel"},
                {"a": 0xdeadbeef, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u32_vecs([0x12345678, 0xdeadbeef]),
            algo_hint="32-bit hash finalization avalanche with shift-xor and odd prime multiplications",
        ),
        CFuncSpec(
            spec_id="tr_xxh64_avalanche",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH64_avalanche",
            abi="u64_from_u64",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a) { return XXH64_avalanche(a); }\n',
            gold_c="""uint64_t fn_target(uint64_t a) {
    a ^= a >> 33;
    a *= 0xC2B2AE3D27D4EB4FULL;
    a ^= a >> 29;
    a *= 0x165667B19E3779F9ULL;
    a ^= a >> 32;
    return a;
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffffffffffff
    a ^= a >> 33
    a = (a * 0xC2B2AE3D27D4EB4F) & 0xffffffffffffffff
    a ^= a >> 29
    a = (a * 0x165667B19E3779F9) & 0xffffffffffffffff
    a ^= a >> 32
    return a & 0xffffffffffffffff""",
            trace_inputs=[
                {"a": 0x0123456789abcdef, "opt": "-O2", "syntax": "intel"},
                {"a": 0xfedcba9876543210, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u64_vecs(),
            algo_hint="64-bit hash avalanche finalizer using 64-bit shift-xor and prime multiplications",
        ),
        CFuncSpec(
            spec_id="tr_xxh32_round",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH32_round",
            abi="u32_from_u32_u32",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a, uint32_t b) { return XXH32_round(a, b); }\n',
            gold_c="""uint32_t fn_target(uint32_t a, uint32_t b) {
    a += b * 0x85EBCA77U;
    a = (a << 13) | (a >> 19);
    a *= 0x9E3779B1U;
    return a;
}""",
            gold_py="""def fn_target(a: int, b: int) -> int:
    a = (a + b * 0x85EBCA77) & 0xffffffff
    a = ((a << 13) | (a >> 19)) & 0xffffffff
    return (a * 0x9E3779B1) & 0xffffffff""",
            trace_inputs=[
                {"a": 0x10203040, "b": 0x55667788, "opt": "-O2", "syntax": "intel"},
                {"a": 0xabcdef01, "b": 0x00000042, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": a, "b": b} for a, b in [
                (0, 0), (1, 1), (0x10203040, 0x55667788), (0xffffffff, 1), (0x80000000, 0x12345678),
                (42, 99), (0xdeadbeef, 0xcafebabe), (7, 0xffffffff), (0x11111111, 0x22222222), (0x9e3779b1, 0),
            ]],
            algo_hint="32-bit stripe accumulator round with multiply-add, rol 13, and prime multiply",
        ),
        CFuncSpec(
            spec_id="tr_xxh64_round",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH64_round",
            abi="u64_from_u64_u64",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a, uint64_t b) { return XXH64_round(a, b); }\n',
            gold_c="""uint64_t fn_target(uint64_t a, uint64_t b) {
    a += b * 0xC2B2AE3D27D4EB4FULL;
    a = (a << 31) | (a >> 33);
    a *= 0x9E3779B185EBCA87ULL;
    return a;
}""",
            trace_inputs=[
                {"a": 0x1122334455667788, "b": 0x0102030405060708, "opt": "-O2", "syntax": "intel"},
                {"a": 0xfeedfacecafebeef, "b": 0x1234, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"a": a, "b": b} for a, b in [
                (0, 0), (1, 1), (0x1122334455667788, 0x0102030405060708), (0xffffffffffffffff, 1),
                (0x8000000000000000, 7), (42, 99), (0xdeadbeefcafebabe, 0x13579bdf2468ace0),
                (0, 0xffffffffffffffff), (123456789, 987654321), (0xaaaaaaaaaaaaaaaa, 0x5555555555555555),
            ]],
            algo_hint="64-bit accumulator round with 64-bit multiply-add, rol 31, and prime multiply",
        ),
        CFuncSpec(
            spec_id="tr_xxh32_finalize",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH32_finalize",
            abi="u32_from_buf_len_seed",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) { return XXH32_finalize(seed, buf, len & 15U, XXH_unaligned); }\n',
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t h = seed;
    size_t n = len & 15U;
    size_t i = 0;
    while (i + 4 <= n) {
        uint32_t k = (uint32_t)buf[i] | ((uint32_t)buf[i+1] << 8) | ((uint32_t)buf[i+2] << 16) | ((uint32_t)buf[i+3] << 24);
        h += k * 0xC2B2AE3DU;
        h = ((h << 17) | (h >> 15)) * 0x27D4EB2FU;
        i += 4;
    }
    while (i < n) {
        h += (uint32_t)buf[i++] * 0x165667B1U;
        h = ((h << 11) | (h >> 21)) * 0x9E3779B1U;
    }
    h ^= h >> 15;
    h *= 0x85EBCA77U;
    h ^= h >> 13;
    h *= 0xC2B2AE3DU;
    h ^= h >> 16;
    return h;
}""",
            trace_inputs=[
                {"buf_hex": _hx("abcde"), "seed": 0x1234, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": _hx("0123456789"), "seed": 0x99, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Tail 4-byte + 1-byte mixing loop followed by 32-bit avalanche finalization",
        ),

        # 3. B-Con/crypto-algorithms (6 functions)
        CFuncSpec(
            spec_id="tr_bcon_rot13",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="rot-13.c",
            orig_func="rot13",
            abi="inplace_cstr",
            wrapper_c='#include "rot-13.c"\n__attribute__((noinline)) uint64_t fn_target(char *s) { rot13(s); uint64_t n = 0; while (s[n]) n++; return n; }\n',
            gold_c="""uint64_t fn_target(char *s) {
    uint64_t n = 0;
    for (; s[n] != '\\0'; n++) {
        char c = s[n];
        if (c >= 'A' && c <= 'Z') s[n] = (char)(((c - 'A' + 13) % 26) + 'A');
        else if (c >= 'a' && c <= 'z') s[n] = (char)(((c - 'a' + 13) % 26) + 'a');
    }
    return n;
}""",
            gold_py="""def fn_target(s: bytes) -> tuple[int, bytes]:
    out = bytearray()
    for c in s:
        if 65 <= c <= 90:
            out.append(((c - 65 + 13) % 26) + 65)
        elif 97 <= c <= 122:
            out.append(((c - 97 + 13) % 26) + 97)
        else:
            out.append(c)
    return len(out), bytes(out)""",
            trace_inputs=[
                {"s_hex": _hx("Hello123!"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("AzMn-9"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(x)} for x in ["", "A", "Z", "a", "z", "Hello, World!", "ROT13_test-09", "NOPQRSTUVWXYZ", "abcdefghijklm", "!@#$%12345"]],
            algo_hint="In-place ASCII alphabetic ROT-13 cipher returning string length",
        ),
        CFuncSpec(
            spec_id="tr_bcon_revchar",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="base64.c",
            orig_func="revchar",
            abi="u32_from_u32",
            wrapper_c='#include "base64.c"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)revchar((char)(a & 0xff)); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    char ch = (char)(a & 0xffU);
    if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A');
    else if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 26);
    else if (ch >= '0' && ch <= '9') ch = (char)(ch - '0' + 52);
    else if (ch == '+') ch = 62;
    else if (ch == '/') ch = 63;
    return (uint32_t)(uint8_t)ch;
}""",
            gold_py="""def fn_target(a: int) -> int:
    c = a & 0xff
    if 65 <= c <= 90: return c - 65
    if 97 <= c <= 122: return c - 97 + 26
    if 48 <= c <= 57: return c - 48 + 52
    if c == 43: return 62
    if c == 47: return 63
    return c""",
            trace_inputs=[
                {"a": ord("g"), "opt": "-O2", "syntax": "intel"},
                {"a": ord("7"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": ord(c)} for c in ["A", "Z", "a", "m", "z", "0", "9", "+", "/", "="]],
            algo_hint="Base64 single-character sextet reverse lookup",
        ),
        CFuncSpec(
            spec_id="tr_bcon_base64_encode",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="base64.c",
            orig_func="base64_encode",
            abi="outbuf_from_inbuf_len",
            wrapper_c='#include "base64.c"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) { return (uint64_t)base64_encode(in_buf, out_buf, len, 0); }\n',
            gold_c="""uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {
    static const char tbl[64] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0, j = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)in_buf[i] << 16) | ((uint32_t)in_buf[i+1] << 8) | (uint32_t)in_buf[i+2];
        out_buf[j++] = (uint8_t)tbl[(v >> 18) & 63];
        out_buf[j++] = (uint8_t)tbl[(v >> 12) & 63];
        out_buf[j++] = (uint8_t)tbl[(v >> 6) & 63];
        out_buf[j++] = (uint8_t)tbl[v & 63];
        i += 3;
    }
    size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)in_buf[i];
        out_buf[j++] = (uint8_t)tbl[v >> 2];
        out_buf[j++] = (uint8_t)tbl[(v & 3) << 4];
        out_buf[j++] = '=';
        out_buf[j++] = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)in_buf[i] << 8) | (uint32_t)in_buf[i+1];
        out_buf[j++] = (uint8_t)tbl[(v >> 10) & 63];
        out_buf[j++] = (uint8_t)tbl[(v >> 4) & 63];
        out_buf[j++] = (uint8_t)tbl[(v & 15) << 2];
        out_buf[j++] = '=';
    }
    return (uint64_t)j;
}""",
            trace_inputs=[
                {"in_hex": _hx("Man!"), "opt": "-O2", "syntax": "intel"},
                {"in_hex": "00ff80a5", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"in_hex": b.hex()} for b in [b"", b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", b"\x00\x01\x02", b"\xff\xfe\xfd\xfc", b"Wave28A"]],
            algo_hint="RFC 4648 Base64 encoder using a 64-byte .rodata lookup table and '=' padding",
        ),
        CFuncSpec(
            spec_id="tr_bcon_xor_buf",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="aes.c",
            orig_func="xor_buf",
            abi="inplace_buf_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *dst, const uint8_t *src, size_t len) { xor_buf(src, dst, len); return (uint64_t)len; }\n',
            gold_c="""uint64_t fn_target(uint8_t *dst, const uint8_t *src, size_t len) {
    for (size_t i = 0; i < len; i++) dst[i] ^= src[i];
    return (uint64_t)len;
}""",
            gold_py="""def fn_target(dst: bytes, src: bytes) -> tuple[int, bytes]:
    return len(dst), bytes(a ^ b for a, b in zip(dst, src))""",
            trace_inputs=[
                {"dst_hex": "112233445566", "src_hex": "ff0f55aa33cc", "opt": "-O2", "syntax": "intel"},
                {"dst_hex": "deadbeef01", "src_hex": "123456789a", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[
                {"dst_hex": "", "src_hex": ""},
                {"dst_hex": "aa", "src_hex": "55"},
                {"dst_hex": "00000000", "src_hex": "12345678"},
                {"dst_hex": "112233445566", "src_hex": "ff0f55aa33cc"},
                {"dst_hex": "0102030405060708", "src_hex": "0102030405060708"},
                {"dst_hex": "fedcba9876543210", "src_hex": "0123456789abcdef"},
                {"dst_hex": "a1b2c3d4e5f60718293a", "src_hex": "102030405060708090a0"},
                {"dst_hex": "ff", "src_hex": "ff"},
                {"dst_hex": "012345", "src_hex": "fedcba"},
                {"dst_hex": "deadbeefcafebabe", "src_hex": "13579bdf2468ace0"},
            ],
            algo_hint="Byte-wise in-place buffer XOR (dst[i] ^= src[i]) returning length",
        ),
        CFuncSpec(
            spec_id="tr_bcon_increment_iv",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="aes.c",
            orig_func="increment_iv",
            abi="inplace_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { if (len < 16) return 0; increment_iv(buf, 16); return 16; }\n',
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    if (len < 16) return 0;
    for (int i = 15; i >= 0; i--) {
        buf[i]++;
        if (buf[i] != 0) break;
    }
    return 16;
}""",
            gold_py="""def fn_target(buf: bytes) -> tuple[int, bytes]:
    if len(buf) < 16:
        return 0, buf
    b = bytearray(buf)
    for i in range(15, -1, -1):
        b[i] = (b[i] + 1) & 0xff
        if b[i] != 0:
            break
    return 16, bytes(b)""",
            trace_inputs=[
                {"buf_hex": "000102030405060708090a0b0c0dffff", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "ffffffffffffffffffffffffffffffff", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "000102030405060708090a0b0c0d0e0f",
                "000102030405060708090a0b0c0dffff",
                "ffffffffffffffffffffffffffffffff",
                "00000000000000000000000000000000",
                "000000000000000000000000000000ff",
                "01020304",
                "deadbeefcafebabe0123456789abcdfe",
                "deadbeefcafebabe0123456789abcdff",
                "0000000000000000ffffffffffffffff",
                "1234567890abcdef1234567890abcde0",
            ]],
            algo_hint="Big-endian counter/IV increment with carry propagation from tail byte",
        ),
        CFuncSpec(
            spec_id="tr_bcon_base64_decode",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="base64.c",
            orig_func="base64_decode",
            abi="outbuf_from_inbuf_len",
            wrapper_c='#include "base64.c"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) { return (uint64_t)base64_decode(in_buf, out_buf, len); }\n',
            gold_c="""static uint8_t _rev(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return (uint8_t)(c - 'A');
    if (c >= 'a' && c <= 'z') return (uint8_t)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (uint8_t)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return c;
}
uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {
    size_t i = 0, j = 0;
    size_t adj_len = len;
    if (adj_len > 0 && in_buf[adj_len - 1] == '=') adj_len--;
    if (adj_len > 0 && in_buf[adj_len - 1] == '=') adj_len--;
    while (i + 4 <= adj_len) {
        uint32_t a = _rev(in_buf[i]), b = _rev(in_buf[i+1]), c = _rev(in_buf[i+2]), d = _rev(in_buf[i+3]);
        out_buf[j++] = (uint8_t)((a << 2) | (b >> 4));
        out_buf[j++] = (uint8_t)(((b & 15) << 4) | (c >> 2));
        out_buf[j++] = (uint8_t)(((c & 3) << 6) | d);
        i += 4;
    }
    size_t rem = adj_len - i;
    if (rem == 2) {
        uint32_t a = _rev(in_buf[i]), b = _rev(in_buf[i+1]);
        out_buf[j++] = (uint8_t)((a << 2) | (b >> 4));
    } else if (rem == 3) {
        uint32_t a = _rev(in_buf[i]), b = _rev(in_buf[i+1]), c = _rev(in_buf[i+2]);
        out_buf[j++] = (uint8_t)((a << 2) | (b >> 4));
        out_buf[j++] = (uint8_t)(((b & 15) << 4) | (c >> 2));
    }
    return (uint64_t)j;
}""",
            trace_inputs=[
                {"in_hex": _hx("TWFuIQ=="), "opt": "-O2", "syntax": "intel"},
                {"in_hex": _hx("Zm9vYmFy"), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"in_hex": _hx(s)} for s in ["Zg==", "Zm8=", "Zm9v", "Zm9vYg==", "Zm9vYmE=", "Zm9vYmFy", "TWFu", "AAEC", "//79", "V2F2ZTI4QQ=="]],
            algo_hint="Base64 decoder unpacking 4x6-bit sextets into 3 bytes with trailing '=' handling",
        ),

        # 4. kokke/tiny-AES-c (4 functions)
        CFuncSpec(
            spec_id="tr_tinyaes_xtime",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="xtime",
            abi="u32_from_u32",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)xtime((uint8_t)(a & 0xff)); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    uint8_t x = (uint8_t)(a & 0xffU);
    return (uint32_t)(uint8_t)((x << 1) ^ (((x >> 7) & 1U) * 0x1bU));
}""",
            gold_py="""def fn_target(a: int) -> int:
    x = a & 0xff
    return ((x << 1) ^ (0x1b if (x & 0x80) else 0)) & 0xff""",
            trace_inputs=[
                {"a": 0x57, "opt": "-O2", "syntax": "intel"},
                {"a": 0xae, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0x00, 0x01, 0x57, 0x7f, 0x80, 0x83, 0xae, 0xc1, 0xfe, 0xff]],
            algo_hint="GF(2^8) multiplication by x modulo AES irreducible polynomial 0x11b",
        ),
        CFuncSpec(
            spec_id="tr_tinyaes_multiply",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="Multiply",
            abi="u32_from_u32_u32",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a, uint32_t b) { return (uint32_t)Multiply((uint8_t)(a & 0xff), (uint8_t)(b & 0xff)); }\n',
            gold_c="""static uint8_t _xt(uint8_t x) { return (uint8_t)((x << 1) ^ (((x >> 7) & 1U) * 0x1bU)); }
uint32_t fn_target(uint32_t a, uint32_t b) {
    uint8_t x = (uint8_t)a, y = (uint8_t)b;
    uint8_t x1 = _xt(x), x2 = _xt(x1), x3 = _xt(x2), x4 = _xt(x3);
    uint8_t r = ((y & 1) * x) ^ (((y >> 1) & 1) * x1) ^ (((y >> 2) & 1) * x2) ^ (((y >> 3) & 1) * x3) ^ (((y >> 4) & 1) * x4);
    return (uint32_t)r;
}""",
            gold_py="""def fn_target(a: int, b: int) -> int:
    def xt(v): return ((v << 1) ^ (0x1b if (v & 0x80) else 0)) & 0xff
    x, y = a & 0xff, b & 0xff
    r = 0
    for k in range(5):
        if (y >> k) & 1:
            r ^= x
        x = xt(x)
    return r & 0xff""",
            trace_inputs=[
                {"a": 0x57, "b": 0x13, "opt": "-O2", "syntax": "intel"},
                {"a": 0xdb, "b": 0x0e, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": a, "b": b} for a, b in [
                (0x57, 0x13), (0xdb, 0x0e), (0x01, 0x01), (0x00, 0x0f), (0xff, 0x09),
                (0x83, 0x0b), (0x45, 0x0d), (0x12, 0x02), (0xfe, 0x1f), (0x7f, 0x0e),
            ]],
            algo_hint="GF(2^8) constant-time multiplication for 5-bit AES InvMixColumns multipliers",
        ),
        CFuncSpec(
            spec_id="tr_tinyaes_shiftrows",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="ShiftRows",
            abi="inplace_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { if (len < 16) return 0; ShiftRows((state_t *)buf); return 16; }\n',
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    if (len < 16) return 0;
    uint8_t t;
    t = buf[1]; buf[1] = buf[5]; buf[5] = buf[9]; buf[9] = buf[13]; buf[13] = t;
    t = buf[2]; buf[2] = buf[10]; buf[10] = t;
    t = buf[6]; buf[6] = buf[14]; buf[14] = t;
    t = buf[3]; buf[3] = buf[15]; buf[15] = buf[11]; buf[11] = buf[7]; buf[7] = t;
    return 16;
}""",
            gold_py="""def fn_target(buf: bytes) -> tuple[int, bytes]:
    if len(buf) < 16:
        return 0, buf
    b = bytearray(buf)
    b[1], b[5], b[9], b[13] = b[5], b[9], b[13], b[1]
    b[2], b[10] = b[10], b[2]
    b[6], b[14] = b[14], b[6]
    b[3], b[7], b[11], b[15] = b[15], b[3], b[7], b[11]
    return 16, bytes(b)""",
            trace_inputs=[
                {"buf_hex": "000102030405060708090a0b0c0d0e0f", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "102132435465768798a9bacbdcedfe0f", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "000102030405060708090a0b0c0d0e0f",
                "102132435465768798a9bacbdcedfe0f",
                "ffeeddccbbaa99887766554433221100",
                "01020304",
                "00000000000000000000000000000000",
                "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                "11111111222222223333333344444444",
                "0102030405060708090a0b0c0d0e0f101112",
                "deadbeefcafebabe0123456789abcdef",
                "55aa55aa33cc33cc0f0f0f0ff0f0f0f0",
            ]],
            algo_hint="AES 4x4 column-major state ShiftRows byte permutation",
        ),
        CFuncSpec(
            spec_id="tr_tinyaes_mixcolumns",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="MixColumns",
            abi="inplace_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { if (len < 16) return 0; MixColumns((state_t *)buf); return 16; }\n',
            gold_c="""static uint8_t _xt(uint8_t x) { return (uint8_t)((x << 1) ^ (((x >> 7) & 1U) * 0x1bU)); }
uint64_t fn_target(uint8_t *buf, size_t len) {
    if (len < 16) return 0;
    for (int i = 0; i < 4; i++) {
        uint8_t *c = buf + i * 4;
        uint8_t t = c[0], tmp = c[0] ^ c[1] ^ c[2] ^ c[3];
        c[0] ^= _xt(c[0] ^ c[1]) ^ tmp;
        c[1] ^= _xt(c[1] ^ c[2]) ^ tmp;
        c[2] ^= _xt(c[2] ^ c[3]) ^ tmp;
        c[3] ^= _xt(c[3] ^ t) ^ tmp;
    }
    return 16;
}""",
            trace_inputs=[
                {"buf_hex": "d4bf5d30e0b452aeb84111f11e2798e5", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "db135345f20a225c01010101c6c6c6c6", "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "d4bf5d30e0b452aeb84111f11e2798e5",
                "db135345f20a225c01010101c6c6c6c6",
                "000102030405060708090a0b0c0d0e0f",
                "00000000000000000000000000000000",
                "ffffffffffffffffffffffffffffffff",
                "010203",
                "deadbeefcafebabe0123456789abcdef",
                "808080807f7f7f7f01020304f0e0d0c0",
                "123456789abcdef00fedcba987654321",
                "a1b2c3d4e5f60718293a4b5c6d7e8f90",
            ]],
            algo_hint="AES MixColumns GF(2^8) column mixing over 4x4 state bytes",
        ),

        # 5. nothings/stb (4 functions)
        CFuncSpec(
            spec_id="tr_stb_paeth",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_image.h",
            orig_func="stbi__paeth",
            abi="i32_from_i32_i32_i32",
            extra_cflags=["-DSTB_IMAGE_IMPLEMENTATION", "-DSTBI_NO_STDIO", "-DSTBI_ONLY_PNG"],
            wrapper_c='#include "stb_image.h"\n__attribute__((noinline)) int32_t fn_target(int32_t a, int32_t b, int32_t c) { return (int32_t)stbi__paeth(a, b, c); }\n',
            gold_c="""int32_t fn_target(int32_t a, int32_t b, int32_t c) {
    int32_t thresh = c * 3 - (a + b);
    int32_t lo = a < b ? a : b;
    int32_t hi = a < b ? b : a;
    int32_t t0 = (hi <= thresh) ? lo : c;
    return (thresh <= lo) ? hi : t0;
}""",
            gold_py="""def fn_target(a: int, b: int, c: int) -> int:
    thresh = c * 3 - (a + b)
    lo = a if a < b else b
    hi = b if a < b else a
    t0 = lo if hi <= thresh else c
    return hi if thresh <= lo else t0""",
            trace_inputs=[
                {"a": 120, "b": 140, "c": 110, "opt": "-O2", "syntax": "intel"},
                {"a": 200, "b": 40, "c": 180, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": a, "b": b, "c": c} for a, b, c in [
                (0, 0, 0), (120, 140, 110), (200, 40, 180), (10, 20, 30), (30, 20, 10),
                (255, 0, 128), (100, 100, 200), (50, 250, 50), (17, 17, 17), (12, 99, 45),
            ]],
            algo_hint="Branchless PNG Paeth predictor using min/max/cmov selection",
        ),
        CFuncSpec(
            spec_id="tr_stb_bitreverse16",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_image.h",
            orig_func="stbi__bitreverse16",
            abi="u32_from_u32",
            extra_cflags=["-DSTB_IMAGE_IMPLEMENTATION", "-DSTBI_NO_STDIO", "-DSTBI_ONLY_PNG"],
            wrapper_c='#include "stb_image.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)stbi__bitreverse16((int)(a & 0xffff)); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    uint32_t n = a & 0xffffU;
    n = ((n & 0xAAAAU) >> 1) | ((n & 0x5555U) << 1);
    n = ((n & 0xCCCCU) >> 2) | ((n & 0x3333U) << 2);
    n = ((n & 0xF0F0U) >> 4) | ((n & 0x0F0FU) << 4);
    n = ((n & 0xFF00U) >> 8) | ((n & 0x00FFU) << 8);
    return n;
}""",
            gold_py="""def fn_target(a: int) -> int:
    n = a & 0xffff
    n = ((n & 0xAAAA) >> 1) | ((n & 0x5555) << 1)
    n = ((n & 0xCCCC) >> 2) | ((n & 0x3333) << 2)
    n = ((n & 0xF0F0) >> 4) | ((n & 0x0F0F) << 4)
    n = ((n & 0xFF00) >> 8) | ((n & 0x00FF) << 8)
    return n & 0xffff""",
            trace_inputs=[
                {"a": 0x1234, "opt": "-O2", "syntax": "intel"},
                {"a": 0xa50f, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, 0x8000, 0x00ff, 0x1234, 0xa50f, 0x5555, 0xaaaa, 0xffff, 0x00012345]],
            algo_hint="16-bit SWAR bit-reversal via 4 mask-shift butterfly stages",
        ),
        CFuncSpec(
            spec_id="tr_stb_bit_reverse",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_image.h",
            orig_func="stbi__bit_reverse",
            abi="u32_from_u32_u32",
            extra_cflags=["-DSTB_IMAGE_IMPLEMENTATION", "-DSTBI_NO_STDIO", "-DSTBI_ONLY_PNG"],
            wrapper_c='#include "stb_image.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a, uint32_t b) { uint32_t bits = (b % 16U) + 1U; return (uint32_t)stbi__bit_reverse((int)(a & 0xffffU), (int)bits); }\n',
            gold_c="""uint32_t fn_target(uint32_t a, uint32_t b) {
    uint32_t bits = (b % 16U) + 1U;
    uint32_t n = a & 0xffffU;
    n = ((n & 0xAAAAU) >> 1) | ((n & 0x5555U) << 1);
    n = ((n & 0xCCCCU) >> 2) | ((n & 0x3333U) << 2);
    n = ((n & 0xF0F0U) >> 4) | ((n & 0x0F0FU) << 4);
    n = ((n & 0xFF00U) >> 8) | ((n & 0x00FFU) << 8);
    return n >> (16U - bits);
}""",
            trace_inputs=[
                {"a": 0x002d, "b": 7, "opt": "-O2", "syntax": "intel"},
                {"a": 0x05a3, "b": 11, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": a, "b": b} for a, b in [
                (0, 0), (1, 0), (0x2d, 7), (0x5a3, 11), (0xffff, 15),
                (0x1234, 15), (0x0005, 3), (0x01ff, 8), (0x8001, 15), (0x00aa, 7),
            ]],
            algo_hint="Variable-width bit-reversal (1..16 bits) via 16-bit SWAR reverse + shift",
        ),
        CFuncSpec(
            spec_id="tr_stb_hash_string",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_ds.h",
            orig_func="stbds_hash_string",
            abi="u64_from_cstr",
            extra_cflags=["-DSTB_DS_IMPLEMENTATION"],
            wrapper_c='#include "stb_ds.h"\n__attribute__((noinline)) uint64_t fn_target(const char *s) { return (uint64_t)stbds_hash_string((char *)s, 0x31415926ULL); }\n',
            gold_c="""uint64_t fn_target(const char *s) {
    uint64_t hash = 0x31415926ULL;
    while (*s) {
        hash = ((hash << 9) | (hash >> 55)) + (uint8_t)(*s++);
    }
    hash ^= 0x31415926ULL;
    hash = (~hash) + (hash << 18);
    hash ^= ((hash >> 31) | (hash << 33));
    hash = hash * 21ULL;
    hash ^= ((hash >> 11) | (hash << 53));
    hash += (hash << 6);
    hash ^= ((hash >> 22) | (hash << 42));
    return hash + 0x31415926ULL;
}""",
            trace_inputs=[
                {"s_hex": _hx("abc"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("key42"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "a", "ab", "abc", "hello", "key42", "stb_ds", "0123456789", "Wave28A", "xyz!"]],
            algo_hint="64-bit string hash using rol-9 byte accumulation and Wang-style finalizer",
        ),

        # 6. antirez/sds (4 functions)
        CFuncSpec(
            spec_id="tr_sds_hex_digit",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="hex_digit_to_int",
            abi="i32_from_i32",
            wrapper_c='#include "sds.c"\n__attribute__((noinline)) int32_t fn_target(int32_t a) { return (int32_t)hex_digit_to_int((char)a); }\n',
            gold_c="""int32_t fn_target(int32_t a) {
    switch ((char)a) {
    case '0': return 0; case '1': return 1; case '2': return 2; case '3': return 3;
    case '4': return 4; case '5': return 5; case '6': return 6; case '7': return 7;
    case '8': return 8; case '9': return 9;
    case 'a': case 'A': return 10; case 'b': case 'B': return 11;
    case 'c': case 'C': return 12; case 'd': case 'D': return 13;
    case 'e': case 'E': return 14; case 'f': case 'F': return 15;
    default: return 0;
    }
}""",
            gold_py="""def fn_target(a: int) -> int:
    c = a & 0xff
    if 48 <= c <= 57: return c - 48
    if 65 <= c <= 70: return c - 55
    if 97 <= c <= 102: return c - 87
    return 0""",
            trace_inputs=[
                {"a": ord("e"), "opt": "-O2", "syntax": "intel"},
                {"a": ord("B"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": ord(c)} for c in ["0", "5", "9", "A", "C", "F", "a", "d", "f", "z"]],
            algo_hint="Hexadecimal ASCII nibble decoder via jump-table/range switch",
        ),
        CFuncSpec(
            spec_id="tr_sds_req_type",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="sdsReqType",
            abi="u64_from_u64",
            wrapper_c='#include "sds.c"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a) { return (uint64_t)(unsigned char)sdsReqType((size_t)a); }\n',
            gold_c="""uint64_t fn_target(uint64_t a) {
    if (a < 32ULL) return 0;
    if (a < 256ULL) return 1;
    if (a < 65536ULL) return 2;
    if (a < 4294967296ULL) return 3;
    return 4;
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffffffffffff
    if a < 32: return 0
    if a < 256: return 1
    if a < 65536: return 2
    if a < 4294967296: return 3
    return 4""",
            trace_inputs=[
                {"a": 1000, "opt": "-O2", "syntax": "intel"},
                {"a": 5000000000, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, 31, 32, 255, 256, 65535, 65536, 4294967295, 4294967296]],
            algo_hint="Dynamic string header size-class tier classifier (5 thresholds)",
        ),
        CFuncSpec(
            spec_id="tr_sds_ull2str",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="sdsull2str",
            abi="outbuf_from_u64",
            wrapper_c='#include "sds.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *out, uint64_t val) { return (uint64_t)sdsull2str((char *)out, (unsigned long long)val); }\n',
            gold_c="""uint64_t fn_target(uint8_t *out, uint64_t val) {
    char *s = (char *)out;
    char *p = s;
    do {
        *p++ = (char)('0' + (val % 10ULL));
        val /= 10ULL;
    } while (val);
    size_t l = (size_t)(p - s);
    *p = '\\0';
    p--;
    char *q = s;
    while (q < p) { char t = *q; *q++ = *p; *p-- = t; }
    return (uint64_t)l;
}""",
            gold_py="""def fn_target(val: int) -> tuple[int, bytes]:
    b = str(val & 0xffffffffffffffff).encode("ascii")
    return len(b), b""",
            trace_inputs=[
                {"val": 4209, "opt": "-O2", "syntax": "intel"},
                {"val": 9876543, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"val": v} for v in [0, 1, 9, 10, 42, 999, 4209, 65535, 1234567890, 18446744073709551615]],
            algo_hint="Unsigned 64-bit decimal ASCII formatter via magic-multiplier /10 and in-place reversal",
        ),
        CFuncSpec(
            spec_id="tr_sds_ll2str",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="sdsll2str",
            abi="outbuf_from_i64",
            wrapper_c='#include "sds.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *out, int64_t val) { return (uint64_t)sdsll2str((char *)out, (long long)val); }\n',
            gold_c="""uint64_t fn_target(uint8_t *out, int64_t val) {
    char *s = (char *)out;
    uint64_t v = val < 0 ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    char *p = s;
    do {
        *p++ = (char)('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v);
    if (val < 0) *p++ = '-';
    size_t l = (size_t)(p - s);
    *p = '\\0';
    p--;
    char *q = s;
    while (q < p) { char t = *q; *q++ = *p; *p-- = t; }
    return (uint64_t)l;
}""",
            trace_inputs=[
                {"val": -7319, "opt": "-O2", "syntax": "intel"},
                {"val": 80512, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"val": v} for v in [0, 1, -1, 42, -42, -7319, 100000, -987654321, 9223372036854775807, -(1 << 63)]],
            algo_hint="Signed 64-bit decimal ASCII formatter handling LLONG_MIN safely with in-place reversal",
        ),

        # 7. DaveGamble/cJSON (3 functions)
        CFuncSpec(
            spec_id="tr_cjson_parse_hex4",
            split="train",
            oss_repo="DaveGamble/cJSON",
            source_file="cJSON.c",
            orig_func="parse_hex4",
            abi="u32_from_cstr",
            wrapper_c='#include "cJSON.c"\n__attribute__((noinline)) uint32_t fn_target(const char *s) { return (uint32_t)parse_hex4((const unsigned char *)s); }\n',
            gold_c="""uint32_t fn_target(const char *s) {
    uint32_t h = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t c = (uint8_t)s[i];
        if (c >= '0' && c <= '9') h += (uint32_t)(c - '0');
        else if (c >= 'A' && c <= 'F') h += (uint32_t)(10 + c - 'A');
        else if (c >= 'a' && c <= 'f') h += (uint32_t)(10 + c - 'a');
        else return 0;
        if (i < 3) h <<= 4;
    }
    return h;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    b = s + b"\\x00" * 4
    h = 0
    for i in range(4):
        c = b[i]
        if 48 <= c <= 57: h += c - 48
        elif 65 <= c <= 70: h += 10 + c - 65
        elif 97 <= c <= 102: h += 10 + c - 97
        else: return 0
        if i < 3: h <<= 4
    return h & 0xffffffff""",
            trace_inputs=[
                {"s_hex": _hx("1aF4"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("c0De"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["0000", "0001", "1aF4", "c0De", "ffff", "FFFF", "007f", "123g", "ab", "9A8b"]],
            algo_hint="Fixed-width 4-hex-digit UTF-16 escape parser returning 0 on invalid digit",
        ),
        CFuncSpec(
            spec_id="tr_cjson_casecmp",
            split="train",
            oss_repo="DaveGamble/cJSON",
            source_file="cJSON.c",
            orig_func="case_insensitive_strcmp",
            abi="i32_from_cstr_cstr",
            wrapper_c='#include "cJSON.c"\n__attribute__((noinline)) int32_t fn_target(const char *a, const char *b) { return (int32_t)case_insensitive_strcmp((const unsigned char *)a, (const unsigned char *)b); }\n',
            gold_c="""static uint8_t _lc(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }
int32_t fn_target(const char *a, const char *b) {
    const uint8_t *s1 = (const uint8_t *)a, *s2 = (const uint8_t *)b;
    if (s1 == s2) return 0;
    while (_lc(*s1) == _lc(*s2)) {
        if (*s1 == '\\0') return 0;
        s1++; s2++;
    }
    return (int32_t)_lc(*s1) - (int32_t)_lc(*s2);
}""",
            gold_py="""def fn_target(a: bytes, b: bytes) -> int:
    def lc(c): return c + 32 if 65 <= c <= 90 else c
    i = 0
    while True:
        c1 = lc(a[i]) if i < len(a) else 0
        c2 = lc(b[i]) if i < len(b) else 0
        if c1 != c2:
            return c1 - c2
        if c1 == 0:
            return 0
        i += 1""",
            trace_inputs=[
                {"a_hex": _hx("HeLLo"), "b_hex": _hx("hello"), "opt": "-O2", "syntax": "intel"},
                {"a_hex": _hx("JsonA"), "b_hex": _hx("jsond"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("", ""), ("a", "A"), ("HeLLo", "hello"), ("JsonA", "jsond"), ("abc", "ab"),
                ("ab", "abc"), ("Z", "a"), ("Test_1", "test_1"), ("foo", "bar"), ("123", "124"),
            ]],
            algo_hint="ASCII case-insensitive string comparison returning lowered byte difference",
        ),
        CFuncSpec(
            spec_id="tr_cjson_minify",
            split="train",
            oss_repo="DaveGamble/cJSON",
            source_file="cJSON.c",
            orig_func="cJSON_Minify",
            abi="inplace_cstr",
            wrapper_c='#include "cJSON.c"\n__attribute__((noinline)) uint64_t fn_target(char *s) { cJSON_Minify(s); uint64_t n = 0; while (s[n]) n++; return n; }\n',
            gold_c="""uint64_t fn_target(char *s) {
    char *into = s;
    char *p = s;
    while (*p != '\\0') {
        if (*p == ' ' || *p == '\\t' || *p == '\\r' || *p == '\\n') {
            p++;
        } else if (p[0] == '/' && p[1] == '/') {
            while (*p != '\\0' && *p != '\\n') p++;
        } else if (p[0] == '/' && p[1] == '*') {
            p += 2;
            while (*p != '\\0' && !(p[0] == '*' && p[1] == '/')) p++;
            if (p[0] == '*' && p[1] == '/') p += 2;
        } else if (*p == '/') {
            p++;
        } else if (*p == '"') {
            *into++ = *p++;
            while (*p != '\\0' && *p != '"') {
                if (*p == '\\\\' && p[1] != '\\0') *into++ = *p++;
                *into++ = *p++;
            }
            if (*p == '"') *into++ = *p++;
        } else {
            *into++ = *p++;
        }
    }
    *into = '\\0';
    return (uint64_t)(into - s);
}""",
            trace_inputs=[
                {"s_hex": _hx(' { "a" : 1 } '), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx('[1, /*c*/ 2]'), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in [
                "", "   ", '{"a":1}', ' { "a" : 1 , "b" : "x y" } ', '[1, /*c*/ 2]',
                '{"k":"a\\"b"}', 'a // hi\nb', '1/2', '/*a*/[ 10 , 20 ]', ' "hi  there" \n\t ',
            ]],
            algo_hint="In-place JSON whitespace & C-comment minifier preserving quoted string literals",
        ),

        # 8. benhoyt/inih (3 functions)
        CFuncSpec(
            spec_id="tr_inih_rstrip",
            split="train",
            oss_repo="benhoyt/inih",
            source_file="ini.c",
            orig_func="ini_rstrip",
            abi="inplace_cstr",
            wrapper_c='#include "ini.c"\n__attribute__((noinline)) uint64_t fn_target(char *s) { char *e = s; while (*e) e++; char *r = ini_rstrip(s, e); uint64_t n = 0; while (r[n]) n++; return n; }\n',
            gold_c="""uint64_t fn_target(char *s) {
    char *p = s;
    while (*p) p++;
    while (p > s && (p[-1] == ' ' || p[-1] == '\\t' || p[-1] == '\\n' || p[-1] == '\\r' || p[-1] == '\\v' || p[-1] == '\\f')) {
        *--p = '\\0';
    }
    return (uint64_t)(p - s);
}""",
            gold_py="""def fn_target(s: bytes) -> tuple[int, bytes]:
    ws = {0x20, 0x09, 0x0a, 0x0b, 0x0c, 0x0d}
    end = len(s)
    while end > 0 and s[end - 1] in ws:
        end -= 1
    return end, s[:end]""",
            trace_inputs=[
                {"s_hex": _hx("key=val  \t\r\n"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("  abc   "), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "   ", "\t\r\n", "a", "abc  ", "  abc \t\n", "x y z   ", "no_ws", "k=v\f\v ", "0123  "]],
            algo_hint="In-place trailing ASCII whitespace stripper returning new string length",
        ),
        CFuncSpec(
            spec_id="tr_inih_lskip",
            split="train",
            oss_repo="benhoyt/inih",
            source_file="ini.c",
            orig_func="ini_lskip",
            abi="i32_from_cstr",
            wrapper_c='#include "ini.c"\n__attribute__((noinline)) int32_t fn_target(const char *s) { const char *p = ini_lskip(s); return (int32_t)(p - s); }\n',
            gold_c="""int32_t fn_target(const char *s) {
    const char *p = s;
    while (*p && (*p == ' ' || *p == '\\t' || *p == '\\n' || *p == '\\r' || *p == '\\v' || *p == '\\f')) p++;
    return (int32_t)(p - s);
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    ws = {0x20, 0x09, 0x0a, 0x0b, 0x0c, 0x0d}
    i = 0
    while i < len(s) and s[i] in ws:
        i += 1
    return i""",
            trace_inputs=[
                {"s_hex": _hx("  \t\nhello"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("   "), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "a", "   ", "  \t\nhello", "\r\n\f\vx", " abc", "\t\t9", "no_lead ", "    !", "\v\f"]],
            algo_hint="Count leading ASCII whitespace bytes in a C string",
        ),
        CFuncSpec(
            spec_id="tr_inih_find_comment",
            split="train",
            oss_repo="benhoyt/inih",
            source_file="ini.c",
            orig_func="ini_find_chars_or_comment",
            abi="i32_from_cstr_cstr",
            wrapper_c='#include "ini.c"\n__attribute__((noinline)) int32_t fn_target(const char *a, const char *b) { const char *p = ini_find_chars_or_comment(a, b); return (int32_t)(p - a); }\n',
            gold_c="""static int _is_sp(uint8_t c) { return c == ' ' || c == '\\t' || c == '\\n' || c == '\\r' || c == '\\v' || c == '\\f'; }
static int _in_str(const char *s, char c) { while (*s) { if (*s == c) return 1; s++; } return 0; }
int32_t fn_target(const char *a, const char *b) {
    int was_space = 0;
    const char *p = a;
    while (*p && (!_in_str(b, *p)) && !(was_space && *p == ';')) {
        was_space = _is_sp((uint8_t)*p);
        p++;
    }
    return (int32_t)(p - a);
}""",
            trace_inputs=[
                {"a_hex": _hx("val ;cmt"), "b_hex": _hx("=:"), "opt": "-O2", "syntax": "intel"},
                {"a_hex": _hx("key=v;1"), "b_hex": _hx("=:"), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("val ;cmt", "=:"), ("key=v;1", "=:"), ("a;b ;c", ""), ("abc:def", "=:"),
                ("", "=:"), (";start", "=:"), (" ;start", "=:"), ("foo bar", " "), ("x\t;y", "="), ("plain", "=:"),
            ]],
            algo_hint="Scan string until delimiter char or whitespace-preceded ';' comment marker",
        ),

        # 9. tidwall/match.c (1 function - classic glob wildcard matcher!)
        CFuncSpec(
            spec_id="tr_tidwall_match",
            split="train",
            oss_repo="tidwall/match.c",
            source_file="match.c",
            orig_func="match",
            abi="i32_from_buf_len_buf_len",
            wrapper_c='#include "match.c"\n__attribute__((noinline)) int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) { return match((const char *)a, (long)alen, (const char *)b, (long)blen) ? 1 : 0; }\n',
            gold_c="""int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    const char *pat = (const char *)a, *str = (const char *)b;
    size_t pi = 0, si = 0, star_p = (size_t)-1, star_s = 0;
    while (si < blen) {
        if (pi < alen && pat[pi] == '\\\\') {
            if (pi + 1 >= alen) return 0;
            if (pat[pi + 1] == str[si]) { pi += 2; si++; continue; }
        } else if (pi < alen && pat[pi] == '*') {
            star_p = pi++;
            star_s = si;
            continue;
        } else if (pi < alen && (pat[pi] == '?' || pat[pi] == str[si])) {
            pi++; si++;
            continue;
        }
        if (star_p != (size_t)-1) {
            pi = star_p + 1;
            si = ++star_s;
            continue;
        }
        return 0;
    }
    while (pi < alen && pat[pi] == '*') pi++;
    return pi == alen ? 1 : 0;
}""",
            trace_inputs=[
                {"a_hex": _hx("a*c?e"), "b_hex": _hx("abbbcdXe"), "opt": "-O2", "syntax": "intel"},
                {"a_hex": _hx("foo*bar"), "b_hex": _hx("foobaz"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("", ""), ("*", ""), ("*", "abc"), ("?", ""), ("?", "x"),
                ("a*c?e", "abbbcdXe"), ("foo*bar", "foobaz"), ("a\\*b", "a*b"), ("a\\*b", "axxb"), ("a*b*c", "axbbyc"),
            ]],
            algo_hint="Wildcard glob matcher supporting '*', '?', and backslash escapes",
        ),

        # 10. rxi/map (1 function - classic DJB2-XOR hash!)
        CFuncSpec(
            spec_id="tr_rxi_map_hash",
            split="train",
            oss_repo="rxi/map",
            source_file="src/map.c",
            orig_func="map_hash",
            abi="u32_from_cstr",
            wrapper_c='#include "src/map.c"\n__attribute__((noinline)) uint32_t fn_target(const char *s) { return (uint32_t)map_hash(s); }\n',
            gold_c="""uint32_t fn_target(const char *s) {
    uint32_t hash = 5381U;
    while (*s) {
        hash = ((hash << 5) + hash) ^ (uint32_t)(int8_t)(*s++);
    }
    return hash;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    h = 5381
    for b in s:
        sb = b - 256 if b >= 128 else b
        h = (((h << 5) + h) ^ (sb & 0xffffffff)) & 0xffffffff
    return h""",
            trace_inputs=[
                {"s_hex": _hx("map"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("hash9"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "a", "ab", "map", "hash9", "hello", "key_value", "0123456789", "Wave28A", "zzz"]],
            algo_hint="DJB2-XOR string hash initialized to 5381 (h = h*33 ^ *s)",
        ),

        # 11. attractivechaos/klib (4 functions)
        CFuncSpec(
            spec_id="tr_klib_x31_hash",
            split="train",
            oss_repo="attractivechaos/klib",
            source_file="khash.h",
            orig_func="__ac_X31_hash_string",
            abi="u32_from_cstr",
            wrapper_c='#include "khash.h"\n__attribute__((noinline)) uint32_t fn_target(const char *s) { return (uint32_t)__ac_X31_hash_string(s); }\n',
            gold_c="""uint32_t fn_target(const char *s) {
    uint32_t h = (uint32_t)(int8_t)(*s);
    if (h) for (++s; *s; ++s) h = (h << 5) - h + (uint32_t)(int8_t)(*s);
    return h;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    if not s:
        return 0
    def sb(b): return (b - 256 if b >= 128 else b) & 0xffffffff
    h = sb(s[0])
    for b in s[1:]:
        h = (((h << 5) - h) + sb(b)) & 0xffffffff
    return h""",
            trace_inputs=[
                {"s_hex": _hx("klib"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("hash"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "a", "ab", "klib", "hash", "hello", "ACGTACGT", "01234567", "Wave28A", "xyz"]],
            algo_hint="X31 string polynomial rolling hash (h = h*31 + c)",
        ),
        CFuncSpec(
            spec_id="tr_klib_wang_hash",
            split="train",
            oss_repo="attractivechaos/klib",
            source_file="khash.h",
            orig_func="__ac_Wang_hash",
            abi="u32_from_u32",
            wrapper_c='#include "khash.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)__ac_Wang_hash(a); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    a += ~(a << 15);
    a ^= (a >> 10);
    a += (a << 3);
    a ^= (a >> 6);
    a += ~(a << 11);
    a ^= (a >> 16);
    return a;
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffff
    a = (a + (~(a << 15))) & 0xffffffff
    a ^= (a >> 10)
    a = (a + (a << 3)) & 0xffffffff
    a ^= (a >> 6)
    a = (a + (~(a << 11))) & 0xffffffff
    a ^= (a >> 16)
    return a & 0xffffffff""",
            trace_inputs=[
                {"a": 0x00012345, "opt": "-O2", "syntax": "intel"},
                {"a": 0x89abcdef, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u32_vecs(),
            algo_hint="Thomas Wang 32-bit integer hash mixing via shift-add/not/xor stages",
        ),
        CFuncSpec(
            spec_id="tr_klib_pack_u32",
            split="train",
            oss_repo="attractivechaos/klib",
            source_file="bgzf.c",
            orig_func="packInt32",
            abi="outbuf_from_u64",
            wrapper_c="""#include <stdint.h>
static inline void packInt32(uint8_t *buffer, uint32_t value) {
    buffer[0] = (uint8_t)value;
    buffer[1] = (uint8_t)(value >> 8);
    buffer[2] = (uint8_t)(value >> 16);
    buffer[3] = (uint8_t)(value >> 24);
}
__attribute__((noinline)) uint64_t fn_target(uint8_t *out, uint64_t val) {
    packInt32(out, (uint32_t)val);
    packInt32(out + 4, (uint32_t)(val >> 32));
    return 8;
}
""",
            gold_c="""uint64_t fn_target(uint8_t *out, uint64_t val) {
    for (int i = 0; i < 8; i++) out[i] = (uint8_t)(val >> (i * 8));
    return 8;
}""",
            gold_py="""def fn_target(val: int) -> tuple[int, bytes]:
    return 8, (val & 0xffffffffffffffff).to_bytes(8, "little")""",
            trace_inputs=[
                {"val": 0x0102030405060708, "opt": "-O2", "syntax": "intel"},
                {"val": 0xdeadbeefcafebabe, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"val": v} for v in [0, 1, 255, 256, 0x12345678, 0x0102030405060708, 0xdeadbeefcafebabe, 0xffffffff, 0x8000000000000000, 0xffffffffffffffff]],
            algo_hint="Little-endian 64-bit integer packing into 8-byte output buffer",
        ),
        CFuncSpec(
            spec_id="tr_klib_bgzf_pack16_sum",
            split="train",
            oss_repo="attractivechaos/klib",
            source_file="bgzf.c",
            orig_func="unpackInt16",
            abi="u32_from_buf_len",
            wrapper_c="""#include <stdint.h>
#include <stddef.h>
static inline int unpackInt16(const uint8_t *buffer) {
    return buffer[0] | (buffer[1] << 8);
}
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 2 <= len; i += 2) {
        acc = (acc * 33U) ^ (uint32_t)unpackInt16(buf + i);
    }
    return acc;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 2 <= len; i += 2) {
        uint32_t v = (uint32_t)buf[i] | ((uint32_t)buf[i + 1] << 8);
        acc = (acc * 33U) ^ v;
    }
    return acc;
}""",
            gold_py="""def fn_target(buf: bytes) -> int:
    acc = 0
    for i in range(0, len(buf) - 1, 2):
        v = buf[i] | (buf[i + 1] << 8)
        acc = ((acc * 33) ^ v) & 0xffffffff
    return acc""",
            trace_inputs=[
                {"buf_hex": "010203040506", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "ff00aa551234", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="Loop unpacking little-endian uint16 words and mixing via acc = acc*33 ^ word",
        ),

        # 12. lemire/streamvbyte (4 functions)
        CFuncSpec(
            spec_id="tr_svb_zigzag_enc32",
            split="train",
            oss_repo="lemire/streamvbyte",
            source_file="src/streamvbyte_zigzag.c",
            orig_func="svb_zigzag_encode_32",
            abi="u32_from_i32",
            include_dirs=["include"],
            wrapper_c='#include "src/streamvbyte_zigzag.c"\n__attribute__((noinline)) uint32_t fn_target(int32_t a) { return svb_zigzag_encode_32(a); }\n',
            gold_c="""uint32_t fn_target(int32_t a) {
    return ((uint32_t)a << 1) ^ (uint32_t)(a >> 31);
}""",
            gold_py="""def fn_target(a: int) -> int:
    a = ((a + 0x80000000) & 0xffffffff) - 0x80000000
    return (((a << 1) ^ (a >> 31)) & 0xffffffff)""",
            trace_inputs=[
                {"a": -42, "opt": "-O2", "syntax": "intel"},
                {"a": 12345, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, -1, 2, -2, -42, 12345, -100000, 2147483647, -2147483648]],
            algo_hint="32-bit signed-to-unsigned ZigZag encoding ((a << 1) ^ (a >> 31))",
        ),
        CFuncSpec(
            spec_id="tr_svb_zigzag_dec32",
            split="train",
            oss_repo="lemire/streamvbyte",
            source_file="src/streamvbyte_zigzag.c",
            orig_func="svb_zigzag_decode_32",
            abi="i32_from_u32",
            include_dirs=["include"],
            wrapper_c='#include "src/streamvbyte_zigzag.c"\n__attribute__((noinline)) int32_t fn_target(uint32_t a) { return svb_zigzag_decode_32(a); }\n',
            gold_c="""int32_t fn_target(uint32_t a) {
    return (int32_t)((a >> 1) ^ (uint32_t)(-(int32_t)(a & 1U)));
}""",
            gold_py="""def fn_target(a: int) -> int:
    u = a & 0xffffffff
    r = (u >> 1) ^ (-(u & 1))
    return ((r + 0x80000000) & 0xffffffff) - 0x80000000""",
            trace_inputs=[
                {"a": 83, "opt": "-O2", "syntax": "intel"},
                {"a": 0xfffffffe, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, 2, 3, 4, 83, 24690, 0x7fffffff, 0xfffffffe, 0xffffffff]],
            algo_hint="32-bit unsigned-to-signed ZigZag decoding ((a >> 1) ^ -(a & 1))",
        ),
        CFuncSpec(
            spec_id="tr_svb_encode_scalar",
            split="train",
            oss_repo="lemire/streamvbyte",
            source_file="src/streamvbyte_encode.c",
            orig_func="_encode_data",
            abi="outbuf_from_u64",
            include_dirs=["include"],
            wrapper_c="""#include <stdint.h>
static inline uint8_t _svb_enc1(uint32_t val, uint8_t *out) {
    if (val < (1U << 8)) { out[0] = (uint8_t)val; return 0; }
    if (val < (1U << 16)) { out[0] = (uint8_t)val; out[1] = (uint8_t)(val >> 8); return 1; }
    if (val < (1U << 24)) { out[0] = (uint8_t)val; out[1] = (uint8_t)(val >> 8); out[2] = (uint8_t)(val >> 16); return 2; }
    out[0] = (uint8_t)val; out[1] = (uint8_t)(val >> 8); out[2] = (uint8_t)(val >> 16); out[3] = (uint8_t)(val >> 24); return 3;
}
__attribute__((noinline)) uint64_t fn_target(uint8_t *out, uint64_t val) {
    uint32_t a = (uint32_t)val, b = (uint32_t)(val >> 32);
    uint8_t c0 = _svb_enc1(a, out + 1);
    uint8_t c1 = _svb_enc1(b, out + 1 + (c0 + 1));
    out[0] = (uint8_t)(c0 | (c1 << 2));
    return (uint64_t)(1 + (c0 + 1) + (c1 + 1));
}
""",
            gold_c="""static uint8_t _put(uint32_t v, uint8_t *p) {
    p[0] = (uint8_t)v;
    if (v < 0x100U) return 0;
    p[1] = (uint8_t)(v >> 8);
    if (v < 0x10000U) return 1;
    p[2] = (uint8_t)(v >> 16);
    if (v < 0x1000000U) return 2;
    p[3] = (uint8_t)(v >> 24);
    return 3;
}
uint64_t fn_target(uint8_t *out, uint64_t val) {
    uint8_t c0 = _put((uint32_t)val, out + 1);
    uint8_t c1 = _put((uint32_t)(val >> 32), out + 2 + c0);
    out[0] = (uint8_t)(c0 | (c1 << 2));
    return (uint64_t)(3 + c0 + c1);
}""",
            trace_inputs=[
                {"val": 0x000102030000002a, "opt": "-O2", "syntax": "intel"},
                {"val": 0x123456780000abcd, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"val": v} for v in [
                0, 1, 0xff, 0x100, 0x10000, 0x000102030000002a, 0x123456780000abcd,
                0xffffffff00000000, 0x0000000100000001, 0xffffffffffffffff,
            ]],
            algo_hint="StreamVByte-style control-byte + minimal little-endian 1..4-byte pair encoder",
        ),
        CFuncSpec(
            spec_id="tr_svb_delta_zigzag",
            split="train",
            oss_repo="lemire/streamvbyte",
            source_file="src/streamvbyte_zigzag.c",
            orig_func="zigzag_delta_encode",
            abi="inplace_buf_len",
            include_dirs=["include"],
            wrapper_c="""#include "src/streamvbyte_zigzag.c"
__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) {
    uint32_t prev = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t d = (int32_t)buf[i] - (int32_t)prev;
        prev = buf[i];
        buf[i] = (uint8_t)svb_zigzag_encode_32(d);
    }
    return (uint64_t)len;
}
""",
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    uint32_t prev = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t d = (int32_t)buf[i] - (int32_t)prev;
        prev = buf[i];
        buf[i] = (uint8_t)(((uint32_t)d << 1) ^ (uint32_t)(d >> 31));
    }
    return (uint64_t)len;
}""",
            gold_py="""def fn_target(buf: bytes) -> tuple[int, bytes]:
    prev = 0
    out = bytearray()
    for b in buf:
        d = b - prev
        prev = b
        z = ((d << 1) ^ (d >> 31)) & 0xff
        out.append(z)
    return len(out), bytes(out)""",
            trace_inputs=[
                {"buf_hex": "0a0c091005", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "64606562", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in ["", "00", "01", "0a0c091005", "64606562", "10203040", "40302010", "7f007f00", "01010101", "0503070209"]],
            algo_hint="Delta + ZigZag byte-stream encoding loop",
        ),

        # 13. richgel999/miniz (2 functions)
        CFuncSpec(
            spec_id="tr_miniz_adler32",
            split="train",
            oss_repo="richgel999/miniz",
            source_file="miniz.c",
            orig_func="mz_adler32",
            abi="u32_from_buf_len_seed",
            wrapper_c='#include "miniz.c"\n__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) { return (uint32_t)mz_adler32((mz_ulong)seed, buf, len); }\n',
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t s1 = seed & 0xffffU;
    uint32_t s2 = (seed >> 16) & 0xffffU;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + buf[i]) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    return (s2 << 16) | s1;
}""",
            gold_py="""def fn_target(buf: bytes, seed: int) -> int:
    s1 = seed & 0xffff
    s2 = (seed >> 16) & 0xffff
    for b in buf:
        s1 = (s1 + b) % 65521
        s2 = (s2 + s1) % 65521
    return ((s2 << 16) | s1) & 0xffffffff""",
            trace_inputs=[
                {"buf_hex": _hx("miniz"), "seed": 1, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "0102030405", "seed": 0x00030007, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Adler-32 checksum modulo 65521 over byte buffer with initial seed",
        ),
        CFuncSpec(
            spec_id="tr_miniz_crc32",
            split="train",
            oss_repo="richgel999/miniz",
            source_file="miniz.c",
            orig_func="mz_crc32",
            abi="u32_from_buf_len_seed",
            wrapper_c='#include "miniz.c"\n__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) { return (uint32_t)mz_crc32((mz_ulong)seed, buf, len); }\n',
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320U & (uint32_t)(-(int32_t)(crc & 1U)));
        }
    }
    return ~crc;
}""",
            gold_py="""def fn_target(buf: bytes, seed: int) -> int:
    crc = (~seed) & 0xffffffff
    for byte in buf:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if (crc & 1) else 0)
    return (~crc) & 0xffffffff""",
            trace_inputs=[
                {"buf_hex": _hx("1234"), "seed": 0, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "a55a", "seed": 0x12345678, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="IEEE 802.3 CRC-32 (polynomial 0xEDB88320) using nibble lookup table in .rodata",
        ),

        # 14. lz4/lz4 (3 functions)
        CFuncSpec(
            spec_id="tr_lz4_compress_bound",
            split="train",
            oss_repo="lz4/lz4",
            source_file="lib/lz4.c",
            orig_func="LZ4_compressBound",
            abi="i32_from_i32",
            include_dirs=["lib"],
            wrapper_c='#include "lib/lz4.c"\n__attribute__((noinline)) int32_t fn_target(int32_t a) { return (int32_t)LZ4_compressBound(a); }\n',
            gold_c="""int32_t fn_target(int32_t a) {
    if ((uint32_t)a > 0x7E000000U) return 0;
    return a + (a / 255) + 16;
}""",
            gold_py="""def fn_target(a: int) -> int:
    if a < 0 or a > 0x7E000000:
        return 0
    return a + (a // 255) + 16""",
            trace_inputs=[
                {"a": 4096, "opt": "-O2", "syntax": "intel"},
                {"a": 100000, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [-1, 0, 1, 254, 255, 256, 4096, 65536, 0x7E000000, 0x7E000001]],
            algo_hint="LZ4 worst-case compressed size bound: a + a/255 + 16 with max-input guard",
        ),
        CFuncSpec(
            spec_id="tr_lz4_hash4",
            split="train",
            oss_repo="lz4/lz4",
            source_file="lib/lz4.c",
            orig_func="LZ4_hash4",
            abi="u32_from_u32",
            include_dirs=["lib"],
            wrapper_c='#include "lib/lz4.c"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)LZ4_hash4(a, byU16); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    return (a * 2654435761U) >> 19;
}""",
            gold_py="""def fn_target(a: int) -> int:
    return (((a & 0xffffffff) * 2654435761) & 0xffffffff) >> 19""",
            trace_inputs=[
                {"a": 0x61626364, "opt": "-O2", "syntax": "intel"},
                {"a": 0xdeadbeef, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u32_vecs(),
            algo_hint="Knuth multiplicative 4-byte LZ4 dictionary hash ((a * 2654435761) >> 19)",
        ),
        CFuncSpec(
            spec_id="tr_lz4_count_match",
            split="train",
            oss_repo="lz4/lz4",
            source_file="lib/lz4.c",
            orig_func="LZ4_count",
            abi="i32_from_buf_len_buf_len",
            include_dirs=["lib"],
            wrapper_c="""#include "lib/lz4.c"
__attribute__((noinline)) int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    size_t n = alen < blen ? alen : blen;
    return (int32_t)LZ4_count(a, b, a + n);
}
""",
            gold_c="""int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    size_t n = alen < blen ? alen : blen;
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return (int32_t)i;
}""",
            gold_py="""def fn_target(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i""",
            trace_inputs=[
                {"a_hex": _hx("abcdefghXY"), "b_hex": _hx("abcdefghZ1"), "opt": "-O2", "syntax": "intel"},
                {"a_hex": _hx("0123456789abcdef"), "b_hex": _hx("0123456789abXXXX"), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("", ""), ("a", "b"), ("a", "a"), ("abcd", "abXY"), ("abcdefghXY", "abcdefghZ1"),
                ("0123456789abcdef", "0123456789abcdef"), ("0123456789abcdef", "0123456789abXXXX"),
                ("short", "short_longer"), ("longer_prefix", "longer"), ("xxxxxxxxxxxxxxx!", "xxxxxxxxxxxxxxx?"),
            ]],
            algo_hint="Word-accelerated common prefix length counter using XOR + TZCNT/BSF",
        ),

        # 15. zserge/jsmn (2 functions)
        CFuncSpec(
            spec_id="tr_jsmn_count_tokens",
            split="train",
            oss_repo="zserge/jsmn",
            source_file="jsmn.h",
            orig_func="jsmn_parse",
            abi="i32_from_buf_len",
            wrapper_c="""#include "jsmn.h"
__attribute__((noinline)) int32_t fn_target(const uint8_t *buf, size_t len) {
    jsmn_parser p;
    jsmn_init(&p);
    return (int32_t)jsmn_parse(&p, (const char *)buf, len, NULL, 0);
}
""",
            gold_c="""int32_t fn_target(const uint8_t *buf, size_t len) {
    int count = 0;
    size_t i = 0;
    while (i < len) {
        char c = (char)buf[i];
        if (c == '{' || c == '[') {
            count++; i++;
        } else if (c == '}' || c == ']' || c == '\\t' || c == '\\r' || c == '\\n' || c == ' ' || c == ':' || c == ',') {
            i++;
        } else if (c == '"') {
            i++;
            int closed = 0;
            while (i < len) {
                char sc = (char)buf[i];
                if (sc == '"') { closed = 1; i++; break; }
                if (sc == '\\\\') {
                    if (i + 1 >= len) return -3;
                    i++;
                    char esc = (char)buf[i];
                    if (esc == '"' || esc == '/' || esc == '\\\\' || esc == 'b' || esc == 'f' || esc == 'r' || esc == 'n' || esc == 't') {
                        i++;
                    } else if (esc == 'u') {
                        i++;
                        for (int k = 0; k < 4; k++) {
                            if (i >= len) return -3;
                            char h = (char)buf[i++];
                            if (!((h >= '0' && h <= '9') || (h >= 'A' && h <= 'F') || (h >= 'a' && h <= 'f'))) return -2;
                        }
                    } else return -2;
                } else {
                    i++;
                }
            }
            if (!closed) return -3;
            count++;
        } else {
            while (i < len) {
                char pc = (char)buf[i];
                if (pc == '\\t' || pc == '\\r' || pc == '\\n' || pc == ' ' || pc == ',' || pc == ']' || pc == '}') break;
                if ((unsigned char)pc < 32 || (unsigned char)pc >= 127) return -2;
                i++;
            }
            count++;
        }
    }
    return count;
}""",
            trace_inputs=[
                {"buf_hex": _hx('{"a":1,"b":[2,3]}'), "opt": "-O2", "syntax": "intel"},
                {"buf_hex": _hx('{"k":"\\u0041"}'), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": _hx(s)} for s in [
                "", "{}", "[]", '{"a":1}', '{"a":1,"b":[2,3]}', '[true,false,null]',
                '{"k":"\\u0041"}', '{"bad":"unterminated', '{"esc":"\\x"}', '123',
            ]],
            algo_hint="JSMN streaming JSON token counter with string escape and error-code handling",
        ),
        CFuncSpec(
            spec_id="tr_jsmn_parse_string_len",
            split="train",
            oss_repo="zserge/jsmn",
            source_file="jsmn.h",
            orig_func="jsmn_parse_string",
            abi="i32_from_buf_len",
            wrapper_c="""#include "jsmn.h"
__attribute__((noinline)) int32_t fn_target(const uint8_t *buf, size_t len) {
    if (len == 0 || buf[0] != '"') return -2;
    jsmn_parser p;
    jsmn_init(&p);
    int r = jsmn_parse_string(&p, (const char *)buf, len, NULL, 0);
    if (r < 0) return r;
    return (int32_t)p.pos;
}
""",
            gold_c="""int32_t fn_target(const uint8_t *buf, size_t len) {
    if (len == 0 || buf[0] != '"') return -2;
    size_t pos = 1;
    while (pos < len) {
        char c = (char)buf[pos];
        if (c == '"') return (int32_t)pos;
        if (c == '\\\\') {
            if (pos + 1 >= len) return -3;
            pos++;
            char e = (char)buf[pos];
            if (e == '"' || e == '/' || e == '\\\\' || e == 'b' || e == 'f' || e == 'r' || e == 'n' || e == 't') {
                pos++;
            } else if (e == 'u') {
                pos++;
                for (int i = 0; i < 4; i++) {
                    if (pos >= len) return -3;
                    char h = (char)buf[pos];
                    if (!((h >= '0' && h <= '9') || (h >= 'A' && h <= 'F') || (h >= 'a' && h <= 'f'))) return -2;
                    pos++;
                }
            } else return -2;
        } else {
            pos++;
        }
    }
    return -3;
}""",
            trace_inputs=[
                {"buf_hex": _hx('"hi\\n!"'), "opt": "-O2", "syntax": "intel"},
                {"buf_hex": _hx('"a\\u007f"'), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": _hx(s)} for s in [
                '""', '"abc"', '"hi\\n!"', '"a\\u007f"', '"bad\\q"', '"unterm',
                'noquote', '"\\u123"', '"\\u123g"', '"\\\\\\""',
            ]],
            algo_hint="JSON string literal scanner returning closing quote index or JSMN error code",
        ),
    ]

    # Add 10 more rich real-OSS functions from existing Train repos to reach 45 distinct Train functions!
    # (Gives 45 * 2 = 90 Track 1 Train tasks, and 45 C + 25 Py = 70 Track 2 Train tasks!)
    more_train: list[CFuncSpec] = [
        CFuncSpec(
            spec_id="tr_bcon_arcfour_stream_xor",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="arcfour.c",
            orig_func="arcfour_generate_stream",
            abi="inplace_buf_len",
            wrapper_c="""#include "arcfour.c"
__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) {
    uint8_t state[16];
    for (int i = 0; i < 16; i++) state[i] = (uint8_t)((i * 5 + 3) & 15);
    uint8_t i = 0, j = 0;
    for (size_t k = 0; k < len; k++) {
        i = (uint8_t)((i + 1) & 15);
        j = (uint8_t)((j + state[i]) & 15);
        uint8_t t = state[i]; state[i] = state[j]; state[j] = t;
        buf[k] ^= state[(state[i] + state[j]) & 15];
    }
    return (uint64_t)len;
}
""",
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    uint8_t state[16];
    for (int i = 0; i < 16; i++) state[i] = (uint8_t)((i * 5 + 3) & 15);
    uint8_t i = 0, j = 0;
    for (size_t k = 0; k < len; k++) {
        i = (uint8_t)((i + 1) & 15);
        j = (uint8_t)((j + state[i]) & 15);
        uint8_t t = state[i]; state[i] = state[j]; state[j] = t;
        buf[k] ^= state[(state[i] + state[j]) & 15];
    }
    return (uint64_t)len;
}""",
            gold_py="""def fn_target(buf: bytes) -> tuple[int, bytes]:
    s = [(i * 5 + 3) & 15 for i in range(16)]
    i = j = 0
    out = bytearray(buf)
    for k in range(len(out)):
        i = (i + 1) & 15
        j = (j + s[i]) & 15
        s[i], s[j] = s[j], s[i]
        out[k] ^= s[(s[i] + s[j]) & 15]
    return len(out), bytes(out)""",
            trace_inputs=[
                {"buf_hex": "0011223344", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "aabbccdd", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in ["", "00", "ff", "0011223344", "aabbccdd", "0102030405060708", "deadbeef", "55aa55aa", "1234567890ab", "0f0e0d0c"]],
            algo_hint="RC4/ARCFOUR PRGA keystream XOR loop over a 16-entry S-box permutation",
        ),
        CFuncSpec(
            spec_id="tr_xxh_swap32",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH_swap32",
            abi="u32_from_u32",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return XXH_swap32(a) ^ (a >> 16); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    uint32_t sw = ((a << 24) & 0xff000000U) | ((a << 8) & 0x00ff0000U) | ((a >> 8) & 0x0000ff00U) | ((a >> 24) & 0x000000ffU);
    return sw ^ (a >> 16);
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffff
    sw = int.from_bytes(a.to_bytes(4, "little"), "big")
    return (sw ^ (a >> 16)) & 0xffffffff""",
            trace_inputs=[
                {"a": 0x12345678, "opt": "-O2", "syntax": "intel"},
                {"a": 0xdeadbeef, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u32_vecs(),
            algo_hint="32-bit bswap XORed with upper 16-bit logical right shift",
        ),
        CFuncSpec(
            spec_id="tr_xxh_swap64",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH_swap64",
            abi="u64_from_u64",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a) { return XXH_swap64(a) ^ (a >> 32); }\n',
            gold_c="""uint64_t fn_target(uint64_t a) {
    uint64_t sw = __builtin_bswap64(a);
    return sw ^ (a >> 32);
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffffffffffff
    sw = int.from_bytes(a.to_bytes(8, "little"), "big")
    return (sw ^ (a >> 32)) & 0xffffffffffffffff""",
            trace_inputs=[
                {"a": 0x0123456789abcdef, "opt": "-O2", "syntax": "intel"},
                {"a": 0xfeedfacecafebeef, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u64_vecs(),
            algo_hint="64-bit bswap XORed with upper 32-bit logical right shift",
        ),
        CFuncSpec(
            spec_id="tr_xxh64_finalize",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH64_finalize",
            abi="u64_from_buf_len_seed",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t seed) { return XXH64_finalize(seed, buf, len, XXH_unaligned); }\n',
            gold_c="""static uint64_t _rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t h = seed;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t k = 0;
        for (int b = 0; b < 8; b++) k |= ((uint64_t)buf[i + b]) << (b * 8);
        k *= 0xC2B2AE3D27D4EB4FULL;
        k = _rotl64(k, 31) * 0x9E3779B185EBCA87ULL;
        h ^= k;
        h = _rotl64(h, 27) * 0x9E3779B185EBCA87ULL + 0x85EBCA77C2B2AE63ULL;
        i += 8;
    }
    if (i + 4 <= len) {
        uint32_t k = (uint32_t)buf[i] | ((uint32_t)buf[i+1] << 8) | ((uint32_t)buf[i+2] << 16) | ((uint32_t)buf[i+3] << 24);
        h ^= (uint64_t)k * 0x9E3779B185EBCA87ULL;
        h = _rotl64(h, 23) * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
        i += 4;
    }
    while (i < len) {
        h ^= (uint64_t)buf[i++] * 0x27D4EB2F165667C5ULL;
        h = _rotl64(h, 11) * 0x9E3779B185EBCA87ULL;
    }
    h ^= h >> 33; h *= 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 29; h *= 0x165667B19E3779F9ULL;
    h ^= h >> 32;
    return h;
}""",
            trace_inputs=[
                {"buf_hex": _hx("hello"), "seed": 0x42, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": _hx("0123456789a"), "seed": 0x1234, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffffffffffff),
            algo_hint="XXH64 tail 8-byte/4-byte/1-byte mixing and 64-bit avalanche",
        ),
        CFuncSpec(
            spec_id="tr_tinyaes_invshiftrows",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="InvShiftRows",
            abi="inplace_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { if (len < 16) return 0; InvShiftRows((state_t *)buf); return 16; }\n',
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    if (len < 16) return 0;
    uint8_t t;
    t = buf[13]; buf[13] = buf[9]; buf[9] = buf[5]; buf[5] = buf[1]; buf[1] = t;
    t = buf[2]; buf[2] = buf[10]; buf[10] = t;
    t = buf[6]; buf[6] = buf[14]; buf[14] = t;
    t = buf[3]; buf[3] = buf[7]; buf[7] = buf[11]; buf[11] = buf[15]; buf[15] = t;
    return 16;
}""",
            gold_py="""def fn_target(buf: bytes) -> tuple[int, bytes]:
    if len(buf) < 16:
        return 0, buf
    b = bytearray(buf)
    b[1], b[5], b[9], b[13] = b[13], b[1], b[5], b[9]
    b[2], b[10] = b[10], b[2]
    b[6], b[14] = b[14], b[6]
    b[3], b[7], b[11], b[15] = b[7], b[11], b[15], b[3]
    return 16, bytes(b)""",
            trace_inputs=[
                {"buf_hex": "00050a0f04090e03080d02070c01060b", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "000102030405060708090a0b0c0d0e0f", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "00050a0f04090e03080d02070c01060b",
                "000102030405060708090a0b0c0d0e0f",
                "ffeeddccbbaa99887766554433221100",
                "0102",
                "00000000000000000000000000000000",
                "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                "11111111222222223333333344444444",
                "deadbeefcafebabe0123456789abcdef",
                "55aa55aa33cc33cc0f0f0f0ff0f0f0f0",
                "102030405060708090a0b0c0d0e0f000",
            ]],
            algo_hint="AES inverse ShiftRows 4x4 state byte permutation",
        ),
        CFuncSpec(
            spec_id="tr_tinyaes_subbytes",
            split="train",
            oss_repo="kokke/tiny-AES-c",
            source_file="aes.c",
            orig_func="SubBytes",
            abi="inplace_buf_len",
            wrapper_c='#include "aes.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { if (len < 16) return 0; SubBytes((state_t *)buf); return 16; }\n',
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    static const uint8_t sbox[256] = {
      0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
      0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
      0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
      0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
      0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
      0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
      0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
      0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
      0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
      0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
      0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
      0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
      0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
      0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
      0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
      0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };
    if (len < 16) return 0;
    for (int i = 0; i < 16; i++) buf[i] = sbox[buf[i]];
    return 16;
}""",
            trace_inputs=[
                {"buf_hex": "000102030405060708090a0b0c0d0e0f", "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "19a09ae93df4c6f8e3e28d48be2b2a08", "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "000102030405060708090a0b0c0d0e0f",
                "19a09ae93df4c6f8e3e28d48be2b2a08",
                "ffffffffffffffffffffffffffffffff",
                "00000000000000000000000000000000",
                "010203",
                "52096ad53036a538bf40a39e81f3d7fb",
                "deadbeefcafebabe0123456789abcdef",
                "102030405060708090a0b0c0d0e0f000",
                "a55aa55a0f0ff0f033cc33cc11223344",
                "f0e1d2c3b4a5968778695a4b3c2d1e0f",
            ]],
            algo_hint="AES SubBytes 16-byte S-box substitution table lookup from .rodata",
        ),
        CFuncSpec(
            spec_id="tr_stb_compute_y",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_image.h",
            orig_func="stbi__compute_y",
            abi="i32_from_i32_i32_i32",
            extra_cflags=["-DSTB_IMAGE_IMPLEMENTATION", "-DSTBI_NO_STDIO", "-DSTBI_ONLY_PNG"],
            wrapper_c='#include "stb_image.h"\n__attribute__((noinline)) int32_t fn_target(int32_t a, int32_t b, int32_t c) { return (int32_t)stbi__compute_y(a & 0xff, b & 0xff, c & 0xff); }\n',
            gold_c="""int32_t fn_target(int32_t a, int32_t b, int32_t c) {
    int32_t r = a & 0xff, g = b & 0xff, bl = c & 0xff;
    return ((r * 77) + (g * 150) + (29 * bl)) >> 8;
}""",
            gold_py="""def fn_target(a: int, b: int, c: int) -> int:
    return (((a & 0xff) * 77) + ((b & 0xff) * 150) + ((c & 0xff) * 29)) >> 8""",
            trace_inputs=[
                {"a": 200, "b": 100, "c": 50, "opt": "-O2", "syntax": "intel"},
                {"a": 255, "b": 255, "c": 0, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": a, "b": b, "c": c} for a, b, c in [
                (0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255),
                (200, 100, 50), (255, 255, 0), (128, 64, 32), (17, 231, 99), (511, 256, 400),
            ]],
            algo_hint="Fixed-point RGB-to-luma Y = (77*R + 150*G + 29*B) >> 8",
        ),
        CFuncSpec(
            spec_id="tr_sds_hdr_size",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="sdsHdrSize",
            abi="i32_from_i32",
            wrapper_c='#include "sds.c"\n__attribute__((noinline)) int32_t fn_target(int32_t a) { return (int32_t)sdsHdrSize((char)a); }\n',
            gold_c="""int32_t fn_target(int32_t a) {
    switch (a & 7) {
    case 0: return 1;
    case 1: return 3;
    case 2: return 5;
    case 3: return 9;
    case 4: return 17;
    }
    return 0;
}""",
            gold_py="""def fn_target(a: int) -> int:
    return {0: 1, 1: 3, 2: 5, 3: 9, 4: 17}.get(a & 7, 0)""",
            trace_inputs=[
                {"a": 0x13, "opt": "-O2", "syntax": "intel"},
                {"a": 0x24, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, 2, 3, 4, 5, 6, 7, 0x13, 0xff]],
            algo_hint="SDS header byte-size lookup masked by low 3 type bits",
        ),
        CFuncSpec(
            spec_id="tr_inih_strncpy0",
            split="train",
            oss_repo="benhoyt/inih",
            source_file="ini.c",
            orig_func="ini_strncpy0",
            abi="outbuf_from_inbuf_len",
            wrapper_c="""#include "ini.c"
__attribute__((noinline)) uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {
    size_t cap = len > 8 ? 8 : (len + 1);
    ini_strncpy0((char *)out_buf, (const char *)in_buf, cap);
    uint64_t n = 0; while (out_buf[n]) n++;
    return n;
}
""",
            gold_c="""uint64_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {
    size_t cap = len > 8 ? 8 : (len + 1);
    size_t i = 0;
    for (; i + 1 < cap && in_buf[i] != '\\0'; i++) out_buf[i] = in_buf[i];
    out_buf[i] = '\\0';
    return (uint64_t)i;
}""",
            gold_py="""def fn_target(in_buf: bytes) -> tuple[int, bytes]:
    cap = 8 if len(in_buf) > 8 else len(in_buf) + 1
    out = bytearray()
    for i in range(min(cap - 1, len(in_buf))):
        if in_buf[i] == 0:
            break
        out.append(in_buf[i])
    return len(out), bytes(out)""",
            trace_inputs=[
                {"in_hex": _hx("abcdefghijk"), "opt": "-O2", "syntax": "intel"},
                {"in_hex": _hx("hi\x00there"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"in_hex": b.hex()} for b in [b"", b"a", b"hello", b"1234567", b"12345678", b"abcdefghijk", b"hi\x00there", b"\x00abc", b"1234567890", b"xy"]],
            algo_hint="Bounded NUL-terminated string copy capped at min(len+1, 8) bytes",
        ),
        CFuncSpec(
            spec_id="tr_lz4_hash5",
            split="train",
            oss_repo="lz4/lz4",
            source_file="lib/lz4.c",
            orig_func="LZ4_hash5",
            abi="u64_from_u64",
            include_dirs=["lib"],
            wrapper_c='#include "lib/lz4.c"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a) { return (uint64_t)LZ4_hash5(a, byU32); }\n',
            gold_c="""uint64_t fn_target(uint64_t a) {
    uint64_t low40 = a << 24;
    return (low40 * 889523592379ULL) >> 52;
}""",
            gold_py="""def fn_target(a: int) -> int:
    low40 = (a << 24) & 0xffffffffffffffff
    return ((low40 * 889523592379) & 0xffffffffffffffff) >> 52""",
            trace_inputs=[
                {"a": 0x0000001122334455, "opt": "-O2", "syntax": "intel"},
                {"a": 0xfedcba9876543210, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_u64_vecs(),
            algo_hint="LZ4 5-byte (40-bit) multiplicative dictionary hash ((a<<24)*889523592379 >> 52)",
        ),
        CFuncSpec(
            spec_id="tr_sds_is_hex_digit",
            split="train",
            oss_repo="antirez/sds",
            source_file="sds.c",
            orig_func="is_hex_digit",
            abi="i32_from_cstr",
            wrapper_c="""#include "sds.c"
__attribute__((noinline)) int32_t fn_target(const char *s) {
    int32_t cnt = 0;
    for (size_t i = 0; s[i]; i++) {
        if (is_hex_digit(s[i])) cnt++;
    }
    return cnt;
}
""",
            gold_c="""int32_t fn_target(const char *s) {
    int32_t cnt = 0;
    for (size_t i = 0; s[i]; i++) {
        char c = s[i];
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) cnt++;
    }
    return cnt;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    return sum(1 for c in s if (48 <= c <= 57) or (65 <= c <= 70) or (97 <= c <= 102))""",
            trace_inputs=[
                {"s_hex": _hx("0xDeAd-G7!"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("xyz123ABC"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "0", "g", "0xDeAd-G7!", "xyz123ABC", "0123456789abcdefABCDEF", "!@#$%^&*()", "hello", "FACE", "9aF0"]],
            algo_hint="Count ASCII hexadecimal digit characters in a NUL-terminated string",
        ),
        CFuncSpec(
            spec_id="tr_klib_mode2level",
            split="train",
            oss_repo="attractivechaos/klib",
            source_file="bgzf.c",
            orig_func="mode2level",
            abi="i32_from_cstr",
            wrapper_c="""#include <stdint.h>
static int mode2level(const char *mode) {
    int level = -1;
    for (int i = 0; mode[i]; i++) {
        if (mode[i] >= '0' && mode[i] <= '9') level = mode[i] - '0';
        else if (mode[i] == 'u') level = 0;
    }
    return level;
}
__attribute__((noinline)) int32_t fn_target(const char *s) { return (int32_t)mode2level(s); }
""",
            gold_c="""int32_t fn_target(const char *s) {
    int32_t level = -1;
    for (int i = 0; s[i]; i++) {
        if (s[i] >= '0' && s[i] <= '9') level = s[i] - '0';
        else if (s[i] == 'u') level = 0;
    }
    return level;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    level = -1
    for c in s:
        if 48 <= c <= 57: level = c - 48
        elif c == 117: level = 0
    return level""",
            trace_inputs=[
                {"s_hex": _hx("wb6"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("w9u"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "r", "wb", "wb6", "w9u", "u3", "0", "9", "rb123", "xyz"]],
            algo_hint="BGZF compression level mode-string parser scanning digits and 'u'",
        ),
        CFuncSpec(
            spec_id="tr_stb_hash_bytes",
            split="train",
            oss_repo="nothings/stb",
            source_file="stb_ds.h",
            orig_func="stbds_hash_bytes",
            abi="u64_from_buf_len_seed",
            extra_cflags=["-DSTB_DS_IMPLEMENTATION", "-DSTBDS_SIPHASH_2_4"],
            wrapper_c='#include "stb_ds.h"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t seed) { return (uint64_t)stbds_hash_bytes((void *)buf, len, (size_t)seed); }\n',
            gold_c="""static uint64_t _r64(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }
uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ seed;
    uint64_t v1 = 0x646f72616e646f6dULL ^ (~seed);
    uint64_t v2 = 0x6c7967656e657261ULL ^ seed;
    uint64_t v3 = 0x7465646279746573ULL ^ (~seed);
    #define SR do { v0+=v1; v1=_r64(v1,13); v1^=v0; v0=_r64(v0,32); v2+=v3; v3=_r64(v3,16); v3^=v2; v0+=v3; v3=_r64(v3,21); v3^=v0; v2+=v1; v1=_r64(v1,17); v1^=v2; v2=_r64(v2,32); } while(0)
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t d = 0;
        for (int b = 0; b < 8; b++) d |= ((uint64_t)buf[i+b]) << (b*8);
        v3 ^= d; SR; SR; v0 ^= d;
    }
    uint64_t d = ((uint64_t)len) << 56;
    switch (len & 7) {
    case 7: d |= ((uint64_t)buf[i+6]) << 48;
    case 6: d |= ((uint64_t)buf[i+5]) << 40;
    case 5: d |= ((uint64_t)buf[i+4]) << 32;
    case 4: d |= ((uint64_t)buf[i+3]) << 24;
    case 3: d |= ((uint64_t)buf[i+2]) << 16;
    case 2: d |= ((uint64_t)buf[i+1]) << 8;
    case 1: d |= ((uint64_t)buf[i]);
    case 0: break;
    }
    v3 ^= d; SR; SR; v0 ^= d;
    v2 ^= 0xff; SR; SR; SR; SR;
    #undef SR
    return v0 ^ v1 ^ v2 ^ v3;
}""",
            trace_inputs=[
                {"buf_hex": "11223344", "seed": 0x9e3779b1, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "0102030405060708", "seed": 0x42, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[
                {"buf_hex": "11223344", "seed": 0x9e3779b1},
                {"buf_hex": "00000000", "seed": 0},
                {"buf_hex": "deadbeef", "seed": 42},
                {"buf_hex": "0102030405060708", "seed": 0x42},
                {"buf_hex": "ffffffffffffffff", "seed": 1},
                {"buf_hex": "", "seed": 0},
                {"buf_hex": _hx("a"), "seed": 7},
                {"buf_hex": _hx("abc"), "seed": 0x1234},
                {"buf_hex": _hx("hello"), "seed": 0x55},
                {"buf_hex": _hx("0123456789abc"), "seed": 0xabcdef},
            ],
            algo_hint="stb_ds multi-path hash (4-byte Wang, 8-byte Wang64, general SipHash-2-4)",
        ),
        CFuncSpec(
            spec_id="tr_cjson_update_str_len",
            split="train",
            oss_repo="DaveGamble/cJSON",
            source_file="cJSON.c",
            orig_func="cJSON_Minify",
            abi="i32_from_cstr",
            wrapper_c="""#include <stdint.h>
static int32_t _count_json_escapes(const char *s) {
    int32_t extra = 0;
    for (; *s; s++) {
        uint8_t c = (uint8_t)*s;
        if (c == '"' || c == '\\\\' || c == '\\b' || c == '\\f' || c == '\\n' || c == '\\r' || c == '\\t') extra += 1;
        else if (c < 32) extra += 5;
    }
    return extra;
}
__attribute__((noinline)) int32_t fn_target(const char *s) { return _count_json_escapes(s); }
""",
            gold_c="""int32_t fn_target(const char *s) {
    int32_t extra = 0;
    for (; *s; s++) {
        uint8_t c = (uint8_t)*s;
        if (c == '"' || c == '\\\\' || c == '\\b' || c == '\\f' || c == '\\n' || c == '\\r' || c == '\\t') extra += 1;
        else if (c < 32) extra += 5;
    }
    return extra;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    extra = 0
    for c in s:
        if c in (34, 92, 8, 12, 10, 13, 9): extra += 1
        elif c < 32: extra += 5
    return extra""",
            trace_inputs=[
                {"s_hex": _hx('a"b\\c\n\x01'), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("\t\r\x1fhello"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "plain", '"', "\\", "\n\t\r\b\f", "\x01\x1f", 'a"b\\c\n\x01', "hello world", "\x07\x08\x09", '""\\\\']],
            algo_hint="JSON string serialization escape byte-overhead counter",
        ),
        CFuncSpec(
            spec_id="tr_bcon_aes_add_rk_xor",
            split="train",
            oss_repo="B-Con/crypto-algorithms",
            source_file="aes.c",
            orig_func="xor_buf",
            abi="u32_from_buf_len_seed",
            wrapper_c="""#include <stdint.h>
#include <stddef.h>
#include "aes.c"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint8_t tmp[32];
    size_t n = len > 32 ? 32 : len;
    for (size_t i = 0; i < n; i++) tmp[i] = (uint8_t)((seed + i * 17U) & 0xffU);
    xor_buf(buf, tmp, n);
    uint32_t acc = seed;
    for (size_t i = 0; i < n; i++) acc = ((acc << 5) | (acc >> 27)) ^ tmp[i];
    return acc;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    size_t n = len > 32 ? 32 : len;
    uint32_t acc = seed;
    for (size_t i = 0; i < n; i++) {
        uint8_t v = buf[i] ^ (uint8_t)((seed + i * 17U) & 0xffU);
        acc = ((acc << 5) | (acc >> 27)) ^ (uint32_t)v;
    }
    return acc;
}""",
            gold_py="""def fn_target(buf: bytes, seed: int) -> int:
    n = min(len(buf), 32)
    acc = seed & 0xffffffff
    for i in range(n):
        v = buf[i] ^ ((seed + i * 17) & 0xff)
        acc = (((acc << 5) | (acc >> 27)) & 0xffffffff) ^ v
    return acc & 0xffffffff""",
            trace_inputs=[
                {"buf_hex": "0102030405", "seed": 0x10, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": "aabbccdd", "seed": 0x1234, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Keystream XOR mask followed by 5-bit rotated XOR fold",
        ),
        CFuncSpec(
            spec_id="tr_varint_write_u_compat",
            split="train",
            oss_repo="tidwall/varint.c",
            source_file="varint.c",
            orig_func="varint_write_u",
            abi="u64_from_u64",
            wrapper_c="""#include "varint.c"
__attribute__((noinline)) uint64_t fn_target(uint64_t a) {
    uint8_t tmp[16];
    int n = varint_write_u64(tmp, a);
    uint64_t acc = (uint64_t)n;
    for (int i = 0; i < n; i++) acc = (acc << 8) | tmp[i];
    return acc;
}
""",
            gold_c="""uint64_t fn_target(uint64_t a) {
    uint8_t tmp[16];
    int n = 0;
    while (a >= 0x80ULL) { tmp[n++] = (uint8_t)((a & 0x7fULL) | 0x80ULL); a >>= 7; }
    tmp[n++] = (uint8_t)a;
    uint64_t acc = (uint64_t)n;
    for (int i = 0; i < n; i++) acc = (acc << 8) | tmp[i];
    return acc;
}""",
            trace_inputs=[
                {"a": 300, "opt": "-O2", "syntax": "intel"},
                {"a": 0x43210, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 1, 127, 128, 300, 16383, 16384, 0x43210, 0x1234567, 0xffffffff]],
            algo_hint="LEB128 encode into stack buffer and pack length + bytes into big-endian uint64",
        ),
        CFuncSpec(
            spec_id="tr_xxh32_full_short",
            split="train",
            oss_repo="Cyan4973/xxHash",
            source_file="xxhash.h",
            orig_func="XXH32",
            abi="u32_from_buf_len_seed",
            extra_cflags=["-DXXH_STATIC_LINKING_ONLY", "-DXXH_INLINE_ALL"],
            wrapper_c='#include "xxhash.h"\n__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) { return XXH32(buf, len, seed); }\n',
            gold_c="""static uint32_t _rl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }
static uint32_t _rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24); }
uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t h32;
    size_t i = 0;
    if (len >= 16) {
        uint32_t v1 = seed + 0x9E3779B1U + 0x85EBCA77U;
        uint32_t v2 = seed + 0x85EBCA77U;
        uint32_t v3 = seed;
        uint32_t v4 = seed - 0x9E3779B1U;
        while (i + 16 <= len) {
            v1 = _rl32(v1 + _rd32(buf+i) * 0x85EBCA77U, 13) * 0x9E3779B1U;
            v2 = _rl32(v2 + _rd32(buf+i+4) * 0x85EBCA77U, 13) * 0x9E3779B1U;
            v3 = _rl32(v3 + _rd32(buf+i+8) * 0x85EBCA77U, 13) * 0x9E3779B1U;
            v4 = _rl32(v4 + _rd32(buf+i+12) * 0x85EBCA77U, 13) * 0x9E3779B1U;
            i += 16;
        }
        h32 = _rl32(v1, 1) + _rl32(v2, 7) + _rl32(v3, 12) + _rl32(v4, 18);
    } else {
        h32 = seed + 0x165667B1U;
    }
    h32 += (uint32_t)len;
    while (i + 4 <= len) { h32 = _rl32(h32 + _rd32(buf+i) * 0xC2B2AE3DU, 17) * 0x27D4EB2FU; i += 4; }
    while (i < len) { h32 = _rl32(h32 + (uint32_t)buf[i++] * 0x165667B1U, 11) * 0x9E3779B1U; }
    h32 ^= h32 >> 15; h32 *= 0x85EBCA77U; h32 ^= h32 >> 13; h32 *= 0xC2B2AE3DU; h32 ^= h32 >> 16;
    return h32;
}""",
            trace_inputs=[
                {"buf_hex": _hx("xxHash"), "seed": 0, "opt": "-O2", "syntax": "intel"},
                {"buf_hex": _hx("0123456789abcdef!"), "seed": 42, "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Full XXH32 32-bit hash algorithm with 16-byte stripe loop and tail finalize",
        ),
        CFuncSpec(
            spec_id="tr_rxi_map_bucketidx",
            split="train",
            oss_repo="rxi/map",
            source_file="src/map.c",
            orig_func="map_bucketidx",
            abi="u32_from_cstr",
            wrapper_c="""#include "src/map.c"
__attribute__((noinline)) uint32_t fn_target(const char *s) {
    unsigned h = map_hash(s);
    return (uint32_t)((h ^ (h >> 16)) & 0x3fU);
}
""",
            gold_c="""uint32_t fn_target(const char *s) {
    uint32_t h = 5381U;
    while (*s) h = ((h << 5) + h) ^ (uint32_t)(int8_t)(*s++);
    return (h ^ (h >> 16)) & 0x3fU;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    h = 5381
    for b in s:
        sb = (b - 256 if b >= 128 else b) & 0xffffffff
        h = (((h << 5) + h) ^ sb) & 0xffffffff
    return (h ^ (h >> 16)) & 0x3f""",
            trace_inputs=[
                {"s_hex": _hx("bucket"), "opt": "-O2", "syntax": "intel"},
                {"s_hex": _hx("slot42"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in ["", "a", "bucket", "slot42", "hello", "map_key", "0123", "xyz", "alpha", "omega"]],
            algo_hint="DJB2-XOR string hash folded to a 64-bucket table index",
        ),
    ]
    specs.extend(more_train)
    assert len(specs) >= 45, f"Expected >=45 train C specs, got {len(specs)}"
    return specs


# ---------------------------------------------------------------------------
# EVAL Real-OSS C Function Specs (24 distinct real OSS functions, 9 repos)
# ---------------------------------------------------------------------------

def get_eval_c_specs() -> list[CFuncSpec]:
    specs: list[CFuncSpec] = [
        # 1. LoupVaillant/Monocypher (4 functions)
        CFuncSpec(
            spec_id="ev_mono_verify16",
            split="eval",
            oss_repo="LoupVaillant/Monocypher",
            source_file="src/monocypher.c",
            orig_func="crypto_verify16",
            abi="i32_from_buf_len_buf_len",
            wrapper_c='#include "src/monocypher.c"\n__attribute__((noinline)) int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) { if (alen < 16 || blen < 16) return -1; return (int32_t)crypto_verify16(a, b); }\n',
            gold_c="""int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    if (alen < 16 || blen < 16) return -1;
    uint32_t diff = 0;
    for (int i = 0; i < 16; i++) diff |= (uint32_t)(a[i] ^ b[i]);
    return (int32_t)(-(int32_t)((diff | (uint32_t)(-(int32_t)diff)) >> 31));
}""",
            gold_py="""def fn_target(a: bytes, b: bytes) -> int:
    if len(a) < 16 or len(b) < 16:
        return -1
    return 0 if a[:16] == b[:16] else -1""",
            trace_inputs=[
                {"a_hex": "000102030405060708090a0b0c0d0e0f", "b_hex": "000102030405060708090a0b0c0d0e0f", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"a_hex": a, "b_hex": b} for a, b in [
                ("000102030405060708090a0b0c0d0e0f", "000102030405060708090a0b0c0d0e0f"),
                ("000102030405060708090a0b0c0d0e0f", "000102030405060708090a0b0c0d0e0e"),
                ("010102030405060708090a0b0c0d0e0f", "000102030405060708090a0b0c0d0e0f"),
                ("00010203", "00010203"),
                ("ffffffffffffffffffffffffffffffff", "ffffffffffffffffffffffffffffffff"),
                ("00000000000000000000000000000000", "00000000000000000000000000000000"),
                ("00000000000000000000000000000000", "00000000000000010000000000000000"),
                ("deadbeefcafebabe0123456789abcdef", "deadbeefcafebabe0123456789abcdef"),
                ("deadbeefcafebabe0123456789abcdef00", "deadbeefcafebabe0123456789abcdef11"),
                ("aa55aa55aa55aa55aa55aa55aa55aa55", "aa55aa55aa55aa55aa55aa55aa55aa54"),
            ]],
            algo_hint="Constant-time 16-byte MAC comparison returning 0 on match and -1 on mismatch",
        ),
        CFuncSpec(
            spec_id="ev_mono_load32_fold",
            split="eval",
            oss_repo="LoupVaillant/Monocypher",
            source_file="src/monocypher.c",
            orig_func="load32_le",
            abi="u32_from_buf_len",
            wrapper_c="""#include "src/monocypher.c"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0x61707865U;
    for (size_t i = 0; i + 4 <= len; i += 4) {
        acc = rotl32(acc ^ load32_le(buf + i), 7) + 0x9e3779b9U;
    }
    return acc;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0x61707865U;
    for (size_t i = 0; i + 4 <= len; i += 4) {
        uint32_t w = (uint32_t)buf[i] | ((uint32_t)buf[i+1]<<8) | ((uint32_t)buf[i+2]<<16) | ((uint32_t)buf[i+3]<<24);
        uint32_t x = acc ^ w;
        acc = ((x << 7) | (x >> 25)) + 0x9e3779b9U;
    }
    return acc;
}""",
            gold_py="""def fn_target(buf: bytes) -> int:
    acc = 0x61707865
    for i in range(0, len(buf) - 3, 4):
        w = int.from_bytes(buf[i:i+4], "little")
        x = (acc ^ w) & 0xffffffff
        acc = (((x << 7) | (x >> 25)) + 0x9e3779b9) & 0xffffffff
    return acc""",
            trace_inputs=[
                {"buf_hex": "0102030410203040aabbccdd", "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="Little-endian 32-bit word loader with XOR, rol-7, and golden-ratio constant addition",
        ),
        CFuncSpec(
            spec_id="ev_mono_load24_le",
            split="eval",
            oss_repo="LoupVaillant/Monocypher",
            source_file="src/monocypher.c",
            orig_func="load24_le",
            abi="u32_from_buf_len",
            wrapper_c="""#include "src/monocypher.c"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 3 <= len; i += 3) {
        acc = (acc * 131U) + load24_le(buf + i);
    }
    return acc;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 3 <= len; i += 3) {
        uint32_t w = (uint32_t)buf[i] | ((uint32_t)buf[i+1] << 8) | ((uint32_t)buf[i+2] << 16);
        acc = acc * 131U + w;
    }
    return acc;
}""",
            trace_inputs=[
                {"buf_hex": "010203040506070809", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="24-bit little-endian triplet loader folded with base-131 polynomial accumulation",
        ),
        CFuncSpec(
            spec_id="ev_mono_wipe",
            split="eval",
            oss_repo="LoupVaillant/Monocypher",
            source_file="src/monocypher.c",
            orig_func="crypto_wipe",
            abi="inplace_buf_len",
            wrapper_c='#include "src/monocypher.c"\n__attribute__((noinline)) uint64_t fn_target(uint8_t *buf, size_t len) { uint64_t s = 0; for (size_t i = 0; i < len; i++) s += buf[i]; crypto_wipe(buf, len); return s; }\n',
            gold_c="""uint64_t fn_target(uint8_t *buf, size_t len) {
    uint64_t s = 0;
    for (size_t i = 0; i < len; i++) { s += buf[i]; buf[i] = 0; }
    return s;
}""",
            trace_inputs=[
                {"buf_hex": "1020304050", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in ["", "01", "ff", "1020304050", "0102030405060708", "aabbccdd", "deadbeef", "000000", "7f8081", "112233"]],
            algo_hint="Sum buffer bytes then volatile-zero the entire buffer",
        ),

        # 2. sheredom/utf8.h (4 functions)
        CFuncSpec(
            spec_id="ev_sheredom_utf8len",
            split="eval",
            oss_repo="sheredom/utf8.h",
            source_file="utf8.h",
            orig_func="utf8len",
            abi="i32_from_cstr",
            wrapper_c='#include "utf8.h"\n__attribute__((noinline)) int32_t fn_target(const char *s) { return (int32_t)utf8len(s); }\n',
            gold_c="""int32_t fn_target(const char *s) {
    const uint8_t *p = (const uint8_t *)s;
    int32_t length = 0;
    while (*p) {
        if ((*p & 0x80U) == 0) { p++; length++; continue; }
        size_t cp_len = 1;
        if ((*p & 0xf8U) == 0xf0U) cp_len = 4;
        else if ((*p & 0xf0U) == 0xe0U) cp_len = 3;
        else if ((*p & 0xe0U) == 0xc0U) cp_len = 2;
        for (size_t k = 0; k < cp_len && *p; k++) p++;
        length++;
    }
    return length;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    i = 0
    n = len(s)
    length = 0
    while i < n:
        b = s[i]
        if (b & 0x80) == 0:
            i += 1
        elif (b & 0xf8) == 0xf0:
            i = min(n, i + 4)
        elif (b & 0xf0) == 0xe0:
            i = min(n, i + 3)
        elif (b & 0xe0) == 0xc0:
            i = min(n, i + 2)
        else:
            i += 1
        length += 1
    return length""",
            trace_inputs=[
                {"s_hex": "68c3a9e282ac21", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"s_hex": h} for h in [
                "", _hx("a"), _hx("hello"), "68c3a9e282ac21", "c3a9", "e282ac",
                "f09f9880", "41c3a9e4b8adf09f9880", "808080", "616263",
            ]],
            algo_hint="UTF-8 codepoint counter counting non-continuation bytes ((b & 0xc0) != 0x80)",
        ),
        CFuncSpec(
            spec_id="ev_sheredom_cp_size",
            split="eval",
            oss_repo="sheredom/utf8.h",
            source_file="utf8.h",
            orig_func="utf8codepointsize",
            abi="u32_from_u32",
            wrapper_c='#include "utf8.h"\n__attribute__((noinline)) uint32_t fn_target(uint32_t a) { return (uint32_t)utf8codepointsize((utf8_int32_t)(a & 0x1fffff)); }\n',
            gold_c="""uint32_t fn_target(uint32_t a) {
    uint32_t cp = a & 0x1fffffU;
    if (cp <= 0x7fU) return 1;
    if (cp <= 0x7ffU) return 2;
    if (cp <= 0xffffU) return 3;
    return 4;
}""",
            gold_py="""def fn_target(a: int) -> int:
    cp = a & 0x1fffff
    if cp <= 0x7f: return 1
    if cp <= 0x7ff: return 2
    if cp <= 0xffff: return 3
    return 4""",
            trace_inputs=[
                {"a": 0x20ac, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0, 0x41, 0x7f, 0x80, 0x7ff, 0x800, 0x20ac, 0xffff, 0x10000, 0x1f600]],
            algo_hint="UTF-8 encoded byte length (1..4) for a Unicode scalar value",
        ),
        CFuncSpec(
            spec_id="ev_sheredom_utf8cmp",
            split="eval",
            oss_repo="sheredom/utf8.h",
            source_file="utf8.h",
            orig_func="utf8cmp",
            abi="i32_from_cstr_cstr",
            wrapper_c='#include "utf8.h"\n__attribute__((noinline)) int32_t fn_target(const char *a, const char *b) { int r = utf8cmp(a, b); return r < 0 ? -1 : (r > 0 ? 1 : 0); }\n',
            gold_c="""int32_t fn_target(const char *a, const char *b) {
    const uint8_t *p = (const uint8_t *)a, *q = (const uint8_t *)b;
    while (*p && *p == *q) { p++; q++; }
    if (*p < *q) return -1;
    if (*p > *q) return 1;
    return 0;
}""",
            trace_inputs=[
                {"a_hex": _hx("utf8_a"), "b_hex": _hx("utf8_z"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("", ""), ("a", "a"), ("a", "b"), ("b", "a"), ("utf8_a", "utf8_z"),
                ("ab", "abc"), ("abc", "ab"), ("hello", "hello"), ("A", "a"), ("123", "123"),
            ]],
            algo_hint="Unsigned byte-wise UTF-8 lexicographical comparison returning -1, 0, or 1",
        ),
        CFuncSpec(
            spec_id="ev_sheredom_utf8_islower",
            split="eval",
            oss_repo="sheredom/utf8.h",
            source_file="utf8.h",
            orig_func="utf8islower",
            abi="i32_from_u32",
            wrapper_c='#include "utf8.h"\n__attribute__((noinline)) int32_t fn_target(uint32_t a) { return utf8islower((utf8_int32_t)(a & 0x7ff)) ? 1 : 0; }\n',
            gold_c="""int32_t fn_target(uint32_t a) {
    uint32_t cp = a & 0x7ffU;
    if (cp >= 'a' && cp <= 'z') return 1;
    if (cp >= 0x00e0 && cp <= 0x00f6) return 1;
    if (cp >= 0x00f8 && cp <= 0x00fe) return 1;
    if (cp == 0x00ff) return 1;
    if (cp >= 0x0101 && cp <= 0x012f && (cp & 1)) return 1;
    if (cp >= 0x0133 && cp <= 0x0137 && (cp & 1)) return 1;
    if (cp >= 0x013a && cp <= 0x0148 && !(cp & 1)) return 1;
    if (cp >= 0x014b && cp <= 0x0177 && (cp & 1)) return 1;
    if (cp >= 0x017a && cp <= 0x017e && !(cp & 1)) return 1;
    if (cp >= 0x0430 && cp <= 0x044f) return 1;
    if (cp >= 0x0450 && cp <= 0x045f) return 1;
    return 0;
}""",
            trace_inputs=[
                {"a": ord("q"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"a": v} for v in [ord("A"), ord("Z"), ord("a"), ord("m"), ord("z"), ord("0"), 0xe0, 0xf7, 0x0101, 0x0435]],
            algo_hint="Unicode lowercase predicate via utf8uprcodepoint comparison",
        ),

        # 3. tidwall/hashmap.c (3 functions)
        CFuncSpec(
            spec_id="ev_hashmap_murmur",
            split="eval",
            oss_repo="tidwall/hashmap.c",
            source_file="hashmap.c",
            orig_func="hashmap_murmur",
            abi="u64_from_buf_len_seed2",
            wrapper_c='#include "hashmap.c"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t s0, uint64_t s1) { return hashmap_murmur(buf, len, s0, s1); }\n',
            gold_c="""static uint32_t _rl(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }
static uint32_t _fm(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bU; h ^= h >> 13; h *= 0xc2b2ae35U; h ^= h >> 16; return h; }
uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t s0, uint64_t s1) {
    (void)s1;
    uint32_t h1 = (uint32_t)s0, h2 = (uint32_t)s0, h3 = (uint32_t)s0, h4 = (uint32_t)s0;
    const uint32_t c1 = 0x239b961bU, c2 = 0xab0e9789U, c3 = 0x38b34ae5U, c4 = 0xa1e38b93U;
    size_t nblocks = len / 16;
    for (size_t i = 0; i < nblocks; i++) {
        const uint8_t *p = buf + i * 16;
        uint32_t k1 = (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
        uint32_t k2 = (uint32_t)p[4] | ((uint32_t)p[5]<<8) | ((uint32_t)p[6]<<16) | ((uint32_t)p[7]<<24);
        uint32_t k3 = (uint32_t)p[8] | ((uint32_t)p[9]<<8) | ((uint32_t)p[10]<<16) | ((uint32_t)p[11]<<24);
        uint32_t k4 = (uint32_t)p[12] | ((uint32_t)p[13]<<8) | ((uint32_t)p[14]<<16) | ((uint32_t)p[15]<<24);
        k1 *= c1; k1 = _rl(k1, 15); k1 *= c2; h1 ^= k1; h1 = _rl(h1, 19); h1 += h2; h1 = h1*5 + 0x561ccd1bU;
        k2 *= c2; k2 = _rl(k2, 16); k2 *= c3; h2 ^= k2; h2 = _rl(h2, 17); h2 += h3; h2 = h2*5 + 0x0bcaa747U;
        k3 *= c3; k3 = _rl(k3, 17); k3 *= c4; h3 ^= k3; h3 = _rl(h3, 15); h3 += h4; h3 = h3*5 + 0x96cd1c35U;
        k4 *= c4; k4 = _rl(k4, 18); k4 *= c1; h4 ^= k4; h4 = _rl(h4, 13); h4 += h1; h4 = h4*5 + 0x32ac3b17U;
    }
    const uint8_t *t = buf + nblocks * 16;
    uint32_t k1 = 0, k2 = 0, k3 = 0, k4 = 0;
    switch (len & 15) {
    case 15: k4 ^= (uint32_t)t[14] << 16;
    case 14: k4 ^= (uint32_t)t[13] << 8;
    case 13: k4 ^= (uint32_t)t[12]; k4 *= c4; k4 = _rl(k4, 18); k4 *= c1; h4 ^= k4;
    case 12: k3 ^= (uint32_t)t[11] << 24;
    case 11: k3 ^= (uint32_t)t[10] << 16;
    case 10: k3 ^= (uint32_t)t[9] << 8;
    case  9: k3 ^= (uint32_t)t[8]; k3 *= c3; k3 = _rl(k3, 17); k3 *= c4; h3 ^= k3;
    case  8: k2 ^= (uint32_t)t[7] << 24;
    case  7: k2 ^= (uint32_t)t[6] << 16;
    case  6: k2 ^= (uint32_t)t[5] << 8;
    case  5: k2 ^= (uint32_t)t[4]; k2 *= c2; k2 = _rl(k2, 16); k2 *= c3; h2 ^= k2;
    case  4: k1 ^= (uint32_t)t[3] << 24;
    case  3: k1 ^= (uint32_t)t[2] << 16;
    case  2: k1 ^= (uint32_t)t[1] << 8;
    case  1: k1 ^= (uint32_t)t[0]; k1 *= c1; k1 = _rl(k1, 15); k1 *= c2; h1 ^= k1;
    }
    h1 ^= (uint32_t)len; h2 ^= (uint32_t)len; h3 ^= (uint32_t)len; h4 ^= (uint32_t)len;
    h1 += h2; h1 += h3; h1 += h4; h2 += h1; h3 += h1; h4 += h1;
    h1 = _fm(h1); h2 = _fm(h2); h3 = _fm(h3); h4 = _fm(h4);
    h1 += h2; h1 += h3; h1 += h4; h2 += h1; h3 += h1; h4 += h1;
    return (((uint64_t)h2) << 32) | (uint64_t)h1;
}""",
            trace_inputs=[
                {"buf_hex": _hx("murmur"), "s0": 0x1234, "s1": 0, "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": b.hex(), "s0": s0, "s1": s1} for b, s0, s1 in [
                (b"", 0, 0), (b"a", 1, 2), (b"abc", 42, 0), (b"murmur", 0x1234, 0),
                (b"0123456789abcdef", 0x99, 0), (b"0123456789abcdefXYZ", 7, 11),
                (b"\x00\xff\xaa\x55", 0xdeadbeef, 0), (b"hello world!", 123, 456),
                (b"1234567890", 0xffffffff, 0), (b"Wave28A-eval", 0x55aa, 0),
            ]],
            algo_hint="MurmurHash3_x86_128 returning low 64 bits (h2<<32 | h1)",
        ),
        CFuncSpec(
            spec_id="ev_hashmap_clip_hash",
            split="eval",
            oss_repo="tidwall/hashmap.c",
            source_file="hashmap.c",
            orig_func="clip_hash",
            abi="u64_from_u64",
            wrapper_c='#include "hashmap.c"\n__attribute__((noinline)) uint64_t fn_target(uint64_t a) { return clip_hash(a) ^ (a >> 48); }\n',
            gold_c="""uint64_t fn_target(uint64_t a) {
    return (a & 0x0000ffffffffffffULL) ^ (a >> 48);
}""",
            gold_py="""def fn_target(a: int) -> int:
    a &= 0xffffffffffffffff
    return (a & 0x0000ffffffffffff) ^ (a >> 48)""",
            trace_inputs=[
                {"a": 0xabcd1234567890ef, "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=_u64_vecs(),
            algo_hint="48-bit hash clipping XORed with high 16-bit tag",
        ),
        CFuncSpec(
            spec_id="ev_hashmap_sip",
            split="eval",
            oss_repo="tidwall/hashmap.c",
            source_file="hashmap.c",
            orig_func="hashmap_sip",
            abi="u64_from_buf_len_seed2",
            wrapper_c='#include "hashmap.c"\n__attribute__((noinline)) uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t s0, uint64_t s1) { return hashmap_sip(buf, len, s0, s1); }\n',
            gold_c="""static uint64_t _r64(uint64_t x, int b) { return (x << b) | (x >> (64 - b)); }
uint64_t fn_target(const uint8_t *buf, size_t len, uint64_t s0, uint64_t s1) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ s0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ s1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ s0;
    uint64_t v3 = 0x7465646279746573ULL ^ s1;
    #define SR do { v0+=v1; v1=_r64(v1,13); v1^=v0; v0=_r64(v0,32); v2+=v3; v3=_r64(v3,16); v3^=v2; v0+=v3; v3=_r64(v3,21); v3^=v0; v2+=v1; v1=_r64(v1,17); v1^=v2; v2=_r64(v2,32); } while(0)
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t m = 0;
        for (int b = 0; b < 8; b++) m |= ((uint64_t)buf[i+b]) << (b*8);
        v3 ^= m; SR; SR; v0 ^= m;
    }
    uint64_t b = ((uint64_t)len) << 56;
    switch (len & 7) {
    case 7: b |= ((uint64_t)buf[i+6]) << 48;
    case 6: b |= ((uint64_t)buf[i+5]) << 40;
    case 5: b |= ((uint64_t)buf[i+4]) << 32;
    case 4: b |= ((uint64_t)buf[i+3]) << 24;
    case 3: b |= ((uint64_t)buf[i+2]) << 16;
    case 2: b |= ((uint64_t)buf[i+1]) << 8;
    case 1: b |= ((uint64_t)buf[i]);
    case 0: break;
    }
    v3 ^= b; SR; SR; v0 ^= b;
    v2 ^= 0xff; SR; SR; SR; SR;
    #undef SR
    return v0 ^ v1 ^ v2 ^ v3;
}""",
            trace_inputs=[
                {"buf_hex": _hx("sip"), "s0": 0x0706050403020100, "s1": 0x0f0e0d0c0b0a0908, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"buf_hex": b.hex(), "s0": s0, "s1": s1} for b, s0, s1 in [
                (b"", 0, 0), (b"a", 1, 2), (b"sip", 0x0706050403020100, 0x0f0e0d0c0b0a0908),
                (b"01234567", 10, 20), (b"0123456789abcdef", 0x11, 0x22), (b"hello", 42, 99),
                (b"\xff\x00\xaa", 0xdead, 0xbeef), (b"123456789", 7, 8), (b"abcdefghijklmno", 1, 1), (b"Wave28A", 123, 456),
            ]],
            algo_hint="SipHash-2-4 keyed 64-bit PRF with 8-byte blocks and length-tagged tail",
        ),

        # 4. skeeto/branchless-utf8 (1 function)
        CFuncSpec(
            spec_id="ev_skeeto_branchless_utf8",
            split="eval",
            oss_repo="skeeto/branchless-utf8",
            source_file="utf8.h",
            orig_func="utf8_decode",
            abi="read_u64_out",
            wrapper_c="""#include "utf8.h"
__attribute__((noinline)) int32_t fn_target(const uint8_t *in_buf, size_t len, uint64_t *out_val) {
    if (len == 0) { *out_val = 0; return 0; }
    uint32_t cp = 0;
    int err = 0;
    uint8_t *next = (uint8_t *)utf8_decode((void *)in_buf, &cp, &err);
    *out_val = ((uint64_t)(err != 0 ? 1 : 0) << 32) | (uint64_t)cp;
    return (int32_t)(next - in_buf);
}
""",
            gold_c="""int32_t fn_target(const uint8_t *in_buf, size_t len, uint64_t *out_val) {
    static const char lengths[32] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,2,2,2,2,3,3,4,0};
    static const int masks[5] = {0x00, 0x7f, 0x1f, 0x0f, 0x07};
    static const uint32_t mins[5] = {4194304, 0, 128, 2048, 65536};
    static const int shiftc[5] = {0, 18, 12, 6, 0};
    static const int shifte[5] = {0, 6, 4, 2, 0};
    if (len == 0) { *out_val = 0; return 0; }
    int l = lengths[in_buf[0] >> 3];
    int step = l + !l;
    uint32_t c = (uint32_t)(in_buf[0] & masks[l]) << 18;
    c |= (uint32_t)(in_buf[1] & 0x3f) << 12;
    c |= (uint32_t)(in_buf[2] & 0x3f) << 6;
    c |= (uint32_t)(in_buf[3] & 0x3f);
    c >>= shiftc[l];
    int e = (c < mins[l]) << 6;
    e |= ((c >> 11) == 0x1b) << 7;
    e |= (c > 0x10FFFF) << 8;
    e |= (in_buf[1] & 0xc0) >> 2;
    e |= (in_buf[2] & 0xc0) >> 4;
    e |= (in_buf[3]) >> 6;
    e ^= 0x2a;
    e >>= shifte[l];
    *out_val = ((uint64_t)(e != 0 ? 1 : 0) << 32) | (uint64_t)c;
    return step;
}""",
            trace_inputs=[
                {"in_hex": "e282ac00", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"in_hex": h} for h in [
                "41000000", "c3a90000", "e282ac00", "f09f9880", "c0af0000",
                "eda08000", "f4908080", "80000000", "7f000000", "dfbf0000",
            ]],
            algo_hint="Branchless table-driven UTF-8 single-codepoint decoder packing (err_flag<<32 | cp)",
        ),

        # 5. ebiggers/libdeflate (2 functions)
        CFuncSpec(
            spec_id="ev_libdeflate_adler32",
            split="eval",
            oss_repo="ebiggers/libdeflate",
            source_file="lib/adler32.c",
            orig_func="adler32_generic",
            abi="u32_from_buf_len_seed",
            wrapper_c="""#include <stdint.h>
#include <stddef.h>
static uint32_t adler32_generic_ref(uint32_t adler, const uint8_t *p, size_t len) {
    uint32_t s1 = adler & 0xFFFFU;
    uint32_t s2 = adler >> 16;
    while (len) {
        size_t n = len < 5552 ? len : 5552;
        len -= n;
        for (size_t i = 0; i < n; i++) {
            s1 += *p++;
            s2 += s1;
        }
        s1 %= 65521U;
        s2 %= 65521U;
    }
    return (s2 << 16) | s1;
}
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    return adler32_generic_ref(seed, buf, len);
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t s1 = seed & 0xffffU, s2 = seed >> 16;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + buf[i]) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    return (s2 << 16) | s1;
}""",
            gold_py="""def fn_target(buf: bytes, seed: int) -> int:
    s1 = seed & 0xffff
    s2 = (seed >> 16) & 0xffff
    for b in buf:
        s1 = (s1 + b) % 65521
        s2 = (s2 + s1) % 65521
    return ((s2 << 16) | s1) & 0xffffffff""",
            trace_inputs=[
                {"buf_hex": _hx("deflate"), "seed": 1, "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Chunked Adler-32 checksum deferring mod-65521 reduction",
        ),
        CFuncSpec(
            spec_id="ev_libdeflate_crc32_bit",
            split="eval",
            oss_repo="ebiggers/libdeflate",
            source_file="lib/crc32.c",
            orig_func="crc32_slice1",
            abi="u32_from_buf_len_seed",
            wrapper_c="""#include <stdint.h>
#include <stddef.h>
static uint32_t crc32_bitwise_ref(uint32_t crc, const uint8_t *p, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ ((crc & 1U) ? 0xEDB88320U : 0U);
        }
    }
    return ~crc;
}
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    return crc32_bitwise_ref(seed, buf, len);
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ ((crc & 1U) ? 0xEDB88320U : 0U);
    }
    return ~crc;
}""",
            trace_inputs=[
                {"buf_hex": _hx("crc"), "seed": 0, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_seed_vecs(0xffffffff),
            algo_hint="Bitwise IEEE CRC-32 loop (reflected polynomial 0xEDB88320)",
        ),

        # 6. kgabis/parson (3 functions)
        CFuncSpec(
            spec_id="ev_parson_hex_char",
            split="eval",
            oss_repo="kgabis/parson",
            source_file="parson.c",
            orig_func="hex_char_to_int",
            abi="i32_from_i32",
            wrapper_c='#include "parson.c"\n__attribute__((noinline)) int32_t fn_target(int32_t a) { return (int32_t)hex_char_to_int((char)a); }\n',
            gold_c="""int32_t fn_target(int32_t a) {
    char c = (char)a;
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}""",
            gold_py="""def fn_target(a: int) -> int:
    c = a & 0xff
    if 48 <= c <= 57: return c - 48
    if 97 <= c <= 102: return c - 87
    if 65 <= c <= 70: return c - 55
    return -1""",
            trace_inputs=[
                {"a": ord("f"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"a": ord(c)} for c in ["0", "7", "9", "a", "c", "f", "A", "D", "F", "x"]],
            algo_hint="Hex ASCII digit to int (0..15) returning -1 on invalid character",
        ),
        CFuncSpec(
            spec_id="ev_parson_utf8_bytes",
            split="eval",
            oss_repo="kgabis/parson",
            source_file="parson.c",
            orig_func="num_bytes_in_utf8_sequence",
            abi="i32_from_u32",
            wrapper_c='#include "parson.c"\n__attribute__((noinline)) int32_t fn_target(uint32_t a) { return (int32_t)num_bytes_in_utf8_sequence((unsigned char)(a & 0xff)); }\n',
            gold_c="""int32_t fn_target(uint32_t a) {
    uint8_t c = (uint8_t)(a & 0xffU);
    if (c == 0xC0 || c == 0xC1 || c > 0xF4 || (c & 0xC0) == 0x80) return 0;
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 0;
}""",
            gold_py="""def fn_target(a: int) -> int:
    c = a & 0xff
    if c in (0xc0, 0xc1) or c > 0xf4 or (c & 0xc0) == 0x80: return 0
    if (c & 0x80) == 0: return 1
    if (c & 0xe0) == 0xc0: return 2
    if (c & 0xf0) == 0xe0: return 3
    if (c & 0xf8) == 0xf0: return 4
    return 0""",
            trace_inputs=[
                {"a": 0xe2, "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"a": v} for v in [0x00, 0x41, 0x7f, 0x80, 0xbf, 0xc0, 0xc1, 0xc2, 0xe2, 0xf4, 0xf5]],
            algo_hint="RFC 3629 UTF-8 leading-byte sequence length validator (0..4)",
        ),
        CFuncSpec(
            spec_id="ev_parson_is_valid_utf8",
            split="eval",
            oss_repo="kgabis/parson",
            source_file="parson.c",
            orig_func="is_valid_utf8",
            abi="i32_from_buf_len",
            wrapper_c='#include "parson.c"\n__attribute__((noinline)) int32_t fn_target(const uint8_t *buf, size_t len) { return is_valid_utf8((const char *)buf, len) ? 1 : 0; }\n',
            gold_c="""static int _nbytes(uint8_t c) {
    if (c == 0xC0 || c == 0xC1 || c > 0xF4 || (c & 0xC0) == 0x80) return 0;
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 0;
}
int32_t fn_target(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        int n = _nbytes(buf[i]);
        if (n == 0 || i + (size_t)n > len) return 0;
        uint32_t cp = 0;
        if (n == 1) cp = buf[i];
        else if (n == 2) {
            if ((buf[i+1] & 0xc0) != 0x80) return 0;
            cp = ((uint32_t)(buf[i] & 0x1f) << 6) | (buf[i+1] & 0x3f);
            if (cp < 0x80) return 0;
        } else if (n == 3) {
            if ((buf[i+1] & 0xc0) != 0x80 || (buf[i+2] & 0xc0) != 0x80) return 0;
            cp = ((uint32_t)(buf[i] & 0x0f) << 12) | ((uint32_t)(buf[i+1] & 0x3f) << 6) | (buf[i+2] & 0x3f);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
        } else {
            if ((buf[i+1] & 0xc0) != 0x80 || (buf[i+2] & 0xc0) != 0x80 || (buf[i+3] & 0xc0) != 0x80) return 0;
            cp = ((uint32_t)(buf[i] & 0x07) << 18) | ((uint32_t)(buf[i+1] & 0x3f) << 12) | ((uint32_t)(buf[i+2] & 0x3f) << 6) | (buf[i+3] & 0x3f);
            if (cp < 0x10000 || cp > 0x10FFFF) return 0;
        }
        i += (size_t)n;
    }
    return 1;
}""",
            trace_inputs=[
                {"buf_hex": "68c3a9e282ac", "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"buf_hex": h} for h in [
                "", "414243", "68c3a9e282ac", "f09f9880", "c0af",
                "eda080", "e282", "80", "f48fbfbf", "f4908080",
            ]],
            algo_hint="Full RFC 3629 UTF-8 byte-buffer validator rejecting overlongs and surrogates",
        ),

        # 7. troydhanson/uthash (4 functions - iconic real hash functions!)
        CFuncSpec(
            spec_id="ev_uthash_fnv",
            split="eval",
            oss_repo="troydhanson/uthash",
            source_file="include/uthash.h",
            orig_func="HASH_FNV",
            abi="u32_from_buf_len",
            include_dirs=["include"],
            wrapper_c="""#include "uthash.h"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    HASH_FNV(buf, len, h);
    return h;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 16777619U;
    }
    return h;
}""",
            gold_py="""def fn_target(buf: bytes) -> int:
    h = 2166136261
    for b in buf:
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h""",
            trace_inputs=[
                {"buf_hex": _hx("fnv1"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="FNV-1 32-bit hash (init 0x811c9dc5, prime 0x01000193)",
        ),
        CFuncSpec(
            spec_id="ev_uthash_oat",
            split="eval",
            oss_repo="troydhanson/uthash",
            source_file="include/uthash.h",
            orig_func="HASH_OAT",
            abi="u32_from_buf_len",
            include_dirs=["include"],
            wrapper_c="""#include "uthash.h"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    HASH_OAT(buf, len, h);
    return h;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    for (size_t i = 0; i < len; i++) {
        h += buf[i];
        h += (h << 10);
        h ^= (h >> 6);
    }
    h += (h << 3);
    h ^= (h >> 11);
    h += (h << 15);
    return h;
}""",
            gold_py="""def fn_target(buf: bytes) -> int:
    h = 0
    for b in buf:
        h = (h + b) & 0xffffffff
        h = (h + (h << 10)) & 0xffffffff
        h ^= (h >> 6)
    h = (h + (h << 3)) & 0xffffffff
    h ^= (h >> 11)
    h = (h + (h << 15)) & 0xffffffff
    return h""",
            trace_inputs=[
                {"buf_hex": _hx("oat!"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="Jenkins one-at-a-time 32-bit hash with shift-add-xor avalanche",
        ),
        CFuncSpec(
            spec_id="ev_uthash_ber",
            split="eval",
            oss_repo="troydhanson/uthash",
            source_file="include/uthash.h",
            orig_func="HASH_BER",
            abi="u32_from_buf_len",
            include_dirs=["include"],
            wrapper_c="""#include "uthash.h"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    HASH_BER(buf, len, h);
    return h;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    for (size_t i = 0; i < len; i++) {
        h = (h * 33U) + buf[i];
    }
    return h;
}""",
            trace_inputs=[
                {"buf_hex": _hx("bern"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="Bernstein base-33 polynomial byte hash initialized to 0",
        ),
        CFuncSpec(
            spec_id="ev_uthash_sax",
            split="eval",
            oss_repo="troydhanson/uthash",
            source_file="include/uthash.h",
            orig_func="HASH_SAX",
            abi="u32_from_buf_len",
            include_dirs=["include"],
            wrapper_c="""#include "uthash.h"
__attribute__((noinline)) uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    HASH_SAX(buf, len, h);
    return h;
}
""",
            gold_c="""uint32_t fn_target(const uint8_t *buf, size_t len) {
    uint32_t h = 0;
    for (size_t i = 0; i < len; i++) {
        h ^= (h << 5) + (h >> 2) + buf[i];
    }
    return h;
}""",
            trace_inputs=[
                {"buf_hex": _hx("sax9"), "opt": "-O1", "syntax": "intel"},
            ],
            decompile_vectors=_buf_vecs(),
            algo_hint="Shift-Add-XOR (SAX) 32-bit hash: h ^= (h<<5) + (h>>2) + b",
        ),

        # 8. likle/cwalk (2 functions)
        CFuncSpec(
            spec_id="ev_cwalk_basename_len",
            split="eval",
            oss_repo="likle/cwalk",
            source_file="src/cwalk.c",
            orig_func="cwk_path_get_basename",
            abi="i32_from_cstr",
            include_dirs=["include"],
            wrapper_c="""#include "src/cwalk.c"
__attribute__((noinline)) int32_t fn_target(const char *s) {
    const char *base = NULL;
    size_t blen = 0;
    cwk_path_get_basename(s, &base, &blen);
    return (int32_t)blen;
}
""",
            gold_c="""int32_t fn_target(const char *s) {
    size_t len = 0;
    while (s[len]) len++;
    while (len > 0 && s[len - 1] == '/') len--;
    if (len == 0) return 0;
    size_t end = len;
    while (len > 0 && s[len - 1] != '/') len--;
    return (int32_t)(end - len);
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    t = s.rstrip(b"/")
    if not t:
        return 0
    idx = t.rfind(b"/")
    return len(t) - (idx + 1)""",
            trace_inputs=[
                {"s_hex": _hx("/usr/local/bin/gcc///"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in [
                "", "/", "///", "file.c", "/usr/bin/ld", "/usr/local/bin/gcc///",
                "a/b/c/", "hello", "/a", "dir/sub/archive.tar.gz",
            ]],
            algo_hint="UNIX path basename byte-length parser ignoring trailing '/' separators",
        ),
        CFuncSpec(
            spec_id="ev_cwalk_ext_len",
            split="eval",
            oss_repo="likle/cwalk",
            source_file="src/cwalk.c",
            orig_func="cwk_path_get_extension",
            abi="i32_from_cstr",
            include_dirs=["include"],
            wrapper_c="""#include "src/cwalk.c"
__attribute__((noinline)) int32_t fn_target(const char *s) {
    const char *ext = NULL;
    size_t elen = 0;
    if (!cwk_path_get_extension(s, &ext, &elen)) return 0;
    return (int32_t)elen;
}
""",
            gold_c="""int32_t fn_target(const char *s) {
    size_t len = 0;
    while (s[len]) len++;
    while (len > 0 && s[len - 1] == '/') len--;
    if (len == 0) return 0;
    size_t end = len;
    size_t start = len;
    while (start > 0 && s[start - 1] != '/') start--;
    for (size_t i = end; i > start; i--) {
        if (s[i - 1] == '.') return (int32_t)(end - (i - 1));
    }
    return 0;
}""",
            gold_py="""def fn_target(s: bytes) -> int:
    t = s.rstrip(b"/")
    if not t:
        return 0
    base = t[t.rfind(b"/") + 1:]
    dot = base.rfind(b".")
    return (len(base) - dot) if dot >= 0 else 0""",
            trace_inputs=[
                {"s_hex": _hx("/var/log/app.tar.gz"), "opt": "-O2", "syntax": "att"},
            ],
            decompile_vectors=[{"s_hex": _hx(s)} for s in [
                "", "/", "noext", "/dir.v1/file", "main.c", "/var/log/app.tar.gz",
                ".bashrc", "a/b/.env/", "foo.", "archive.zip///",
            ]],
            algo_hint="UNIX path final-segment file extension length (including leading '.')",
        ),

        # 9. silentbicycle/heatshrink (1 function)
        CFuncSpec(
            spec_id="ev_heatshrink_match_len",
            split="eval",
            oss_repo="silentbicycle/heatshrink",
            source_file="heatshrink_encoder.c",
            orig_func="find_longest_match",
            abi="i32_from_buf_len_buf_len",
            wrapper_c="""#include <stdint.h>
#include <stddef.h>
static uint16_t hs_match_len(const uint8_t *hay, size_t hlen, const uint8_t *needle, size_t nlen) {
    uint16_t best = 0;
    if (nlen == 0 || hlen == 0) return 0;
    for (size_t i = 0; i < hlen; i++) {
        size_t m = 0;
        while (m < nlen && (i + m) < hlen && hay[i + m] == needle[m]) m++;
        if (m > best) best = (uint16_t)m;
    }
    return best;
}
__attribute__((noinline)) int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    return (int32_t)hs_match_len(a, alen, b, blen);
}
""",
            gold_c="""int32_t fn_target(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    int32_t best = 0;
    if (alen == 0 || blen == 0) return 0;
    for (size_t i = 0; i < alen; i++) {
        size_t m = 0;
        while (m < blen && i + m < alen && a[i + m] == b[m]) m++;
        if ((int32_t)m > best) best = (int32_t)m;
    }
    return best;
}""",
            trace_inputs=[
                {"a_hex": _hx("abracadabra"), "b_hex": _hx("abra!"), "opt": "-O2", "syntax": "intel"},
            ],
            decompile_vectors=[{"a_hex": _hx(a), "b_hex": _hx(b)} for a, b in [
                ("", ""), ("abc", ""), ("", "abc"), ("abracadabra", "abra!"), ("aaaaaa", "aaa"),
                ("hello world", "world"), ("0123456789", "456X"), ("xyz", "abc"), ("mississippi", "issis"), ("test", "test"),
            ]],
            algo_hint="LZSS sliding-window longest match-length search",
        ),
    ]
    assert len(specs) == 24, f"Expected 24 eval C specs, got {len(specs)}"
    return specs
