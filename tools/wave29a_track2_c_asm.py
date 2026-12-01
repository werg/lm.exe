#!/usr/bin/env python3
"""Wave 29A Track 2: Counterfactual C Source vs Compiled `-O2` x86-64 Assembly Pairs (`cf-source-vs-asm-o2-pairs`).

Harvests real C functions verbatim from 10 Train OSS C repos and 5 strictly disjoint Eval OSS C repos,
compiles each as `fn_target` with real `gcc -O2 -S -masm=intel`, executes both counterfactual inputs
`(x_A, x_B)` via native `-O2` binary execution AND live `gdb -batch` `$rax` register checkpointing,
and pairs:
  - `(c_source::a, c_source::b)`
  - `(asm_o2::a, asm_o2::b)`
with zero original function/repo leakage in the `asm_o2` prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

OSS_ROOT = Path("/tmp/wave29a_oss_repos")
GCC_ASM_FLAGS = ["-O2", "-DNDEBUG", "-S", "-fno-asynchronous-unwind-tables", "-fno-ident", "-fno-stack-protector", "-masm=intel"]

SYSTEM_PROMPT_C_SOURCE = (
    "You are an expert C systems engineer. "
    "Given a real C function (`fn_target`) and concrete inputs, trace every integer width, "
    "signedness rule, guard condition, early return, and buffer mutation precisely, then output ONLY "
    "the exact flat JSON result object inside a ```json ... ``` code fence."
)

SYSTEM_PROMPT_ASM_O2 = (
    "You are an expert x86-64 systems engineer and reverse-engineering analyst. "
    "Given real GCC `-O2` Intel-syntax x86-64 assembly (`fn_target`) and concrete System V AMD64 ABI inputs, "
    "trace registers, branch jumps (`je`/`jne`/`ja`/`jb`/`jg`/`jl`/`cmov*`), bit operations, and memory mutations precisely, "
    "then output ONLY the exact flat JSON result object inside a ```json ... ``` code fence."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _repo_dir(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def _git_commit(oss_repo: str) -> str:
    d = _repo_dir(oss_repo)
    if not d.exists():
        return ""
    cp = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
    return cp.stdout.strip() if cp.returncode == 0 else ""


def extract_c_function_verbatim(oss_repo: str, rel_path: str, header_regex: str) -> tuple[str, str]:
    """Extract a brace-balanced C function definition verbatim from a cloned OSS file."""
    p = _repo_dir(oss_repo) / rel_path
    full = p.read_text(encoding="utf-8", errors="ignore")
    fhash = _sha256(f"{oss_repo}:{rel_path}:{full}")
    m = re.search(header_regex, full, re.M)
    if not m:
        raise RuntimeError(f"Could not locate `{header_regex}` in {oss_repo}/{rel_path}")
    start = m.start()
    brace_open = full.find("{", m.end() - 1)
    if brace_open < 0:
        raise RuntimeError(f"No opening brace after `{header_regex}` in {oss_repo}/{rel_path}")
    depth = 0
    in_str = False
    in_chr = False
    in_line_cmt = False
    in_blk_cmt = False
    i = brace_open
    n = len(full)
    while i < n:
        ch = full[i]
        nxt = full[i + 1] if i + 1 < n else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
            i += 1
            continue
        if in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_cmt = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_blk_cmt = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'":
            in_chr = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return full[start : i + 1].strip(), fhash
        i += 1
    raise RuntimeError(f"Unbalanced braces for `{header_regex}` in {oss_repo}/{rel_path}")


def extract_c_macro_or_lines(oss_repo: str, rel_path: str, marker: str, nlines: int = 8) -> tuple[str, str]:
    p = _repo_dir(oss_repo) / rel_path
    full = p.read_text(encoding="utf-8", errors="ignore")
    fhash = _sha256(f"{oss_repo}:{rel_path}:{full}")
    lines = full.splitlines()
    for i, ln in enumerate(lines):
        if marker in ln:
            return "\n".join(lines[i : i + nlines]), fhash
    raise RuntimeError(f"Marker `{marker}` not found in {oss_repo}/{rel_path}")


# ---------------------------------------------------------------------------
# Supported ABIs & Native + GDB Compiler/Executor
# ---------------------------------------------------------------------------

ABI_INFO: dict[str, dict[str, str]] = {
    "u32_from_cstr": {"c_sig": "uint32_t fn_target(const char *s)", "ret_bits": "32", "signed": "0"},
    "i32_from_cstr": {"c_sig": "int32_t fn_target(const char *s)", "ret_bits": "32", "signed": "1"},
    "i32_from_cstr_cstr": {"c_sig": "int32_t fn_target(const char *a, const char *b)", "ret_bits": "32", "signed": "1"},
    "i32_from_cstr_char": {"c_sig": "int32_t fn_target(const char *s, int c)", "ret_bits": "32", "signed": "1"},
    "i32_from_i32": {"c_sig": "int32_t fn_target(int32_t a)", "ret_bits": "32", "signed": "1"},
    "u32_from_u32": {"c_sig": "uint32_t fn_target(uint32_t a)", "ret_bits": "32", "signed": "0"},
    "u32_from_u32_u32": {"c_sig": "uint32_t fn_target(uint32_t a, uint32_t b)", "ret_bits": "32", "signed": "0"},
    "i32_from_i32_i32_out_i32": {"c_sig": "int32_t fn_target(int32_t a, int32_t b, int32_t *out)", "ret_bits": "32", "signed": "1"},
    "i32_from_buf_len": {"c_sig": "int32_t fn_target(const uint8_t *buf, size_t len)", "ret_bits": "32", "signed": "1"},
    "i32_from_buf_len_size": {"c_sig": "int32_t fn_target(const uint8_t *buf, size_t len, size_t blk)", "ret_bits": "32", "signed": "1"},
    "i32_outbuf_from_i64": {"c_sig": "int32_t fn_target(char *out, int64_t val)", "ret_bits": "32", "signed": "1"},
    "i32_outbuf_from_buf_len": {"c_sig": "int32_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf)", "ret_bits": "32", "signed": "1"},
    "i32_inplace_cstr": {"c_sig": "int32_t fn_target(char *s)", "ret_bits": "32", "signed": "1"},
}


def _clean_asm_output(asm_text: str) -> tuple[str, int]:
    """Extract clean Intel x86-64 instructions & labels for `fn_target` (plus local `.LC*` constants)."""
    lines = asm_text.splitlines()
    keep: list[str] = []
    inst_count = 0
    in_fn = False
    in_ro = False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith((".file", ".ident", ".size", ".type", ".globl", ".p2align", ".align", ".section\t.note")):
            continue
        if s.startswith(".section\t.rodata"):
            in_ro = True
            in_fn = False
            keep.append(s)
            continue
        if s == ".text":
            in_ro = False
            continue
        if s == "fn_target:":
            in_fn = True
            in_ro = False
            keep.append(s)
            continue
        if in_fn or in_ro:
            if s.startswith(".LFE") or s.startswith(".LFB"):
                continue
            keep.append(ln.rstrip())
            if in_fn and not s.endswith(":") and not s.startswith("."):
                inst_count += 1
    return "\n".join(keep).strip(), inst_count


def _c_hex_bytes(b: bytes) -> str:
    if not b:
        return "{0}"
    return "{" + ", ".join(f"0x{x:02x}" for x in b) + "}"


def _c_str_lit(s: str) -> str:
    return json.dumps(s)


def _build_harness_c(abi: str, vec: dict[str, Any]) -> str:
    sig = ABI_INFO[abi]["c_sig"]
    hdr = (
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
        "#include <stdio.h>\n#include <string.h>\n\n"
        f"extern {sig};\n\n"
        "static void print_hex(const uint8_t *p, size_t n) {\n"
        "    for (size_t i = 0; i < n; i++) printf(\"%02x\", p[i]);\n"
        "}\n\n"
        "int main(void) {\n"
    )
    if abi == "u32_from_cstr":
        body = (
            f"    const char *s = {_c_str_lit(vec['s'])};\n"
            "    uint32_t r = fn_target(s);\n"
            '    printf("{\\"return_value\\":%u,\\"return_hex\\":\\"0x%x\\"}\\n", r, r);\n'
        )
    elif abi == "i32_from_cstr":
        body = (
            f"    const char *s = {_c_str_lit(vec['s'])};\n"
            "    int32_t r = fn_target(s);\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "i32_from_cstr_cstr":
        body = (
            f"    const char *a = {_c_str_lit(vec['a'])};\n"
            f"    const char *b = {_c_str_lit(vec['b'])};\n"
            "    int32_t r = fn_target(a, b);\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "i32_from_cstr_char":
        c_ord = ord(vec["c"]) if isinstance(vec["c"], str) else int(vec["c"])
        body = (
            f"    const char *s = {_c_str_lit(vec['s'])};\n"
            f"    int32_t r = fn_target(s, {c_ord});\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "i32_from_i32":
        body = (
            f"    int32_t r = fn_target((int32_t){int(vec['a'])});\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "u32_from_u32":
        body = (
            f"    uint32_t r = fn_target((uint32_t){int(vec['a'])}u);\n"
            '    printf("{\\"return_value\\":%u,\\"return_hex\\":\\"0x%x\\"}\\n", r, r);\n'
        )
    elif abi == "u32_from_u32_u32":
        body = (
            f"    uint32_t r = fn_target((uint32_t){int(vec['a'])}u, (uint32_t){int(vec['b'])}u);\n"
            '    printf("{\\"return_value\\":%u,\\"return_hex\\":\\"0x%x\\"}\\n", r, r);\n'
        )
    elif abi == "i32_from_i32_i32_out_i32":
        body = (
            "    int32_t out = 0;\n"
            f"    int32_t r = fn_target((int32_t){int(vec['a'])}, (int32_t){int(vec['b'])}, &out);\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\",\\"out_val\\":%d}\\n", r, (uint32_t)r, out);\n'
        )
    elif abi == "i32_from_buf_len":
        raw = bytes.fromhex(vec["buf_hex"])
        body = (
            f"    const uint8_t buf[{max(1, len(raw))}] = {_c_hex_bytes(raw)};\n"
            f"    int32_t r = fn_target(buf, {len(raw)});\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "i32_from_buf_len_size":
        raw = bytes.fromhex(vec["buf_hex"])
        body = (
            f"    const uint8_t buf[{max(1, len(raw))}] = {_c_hex_bytes(raw)};\n"
            f"    int32_t r = fn_target(buf, {len(raw)}, {int(vec['blk'])});\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\"}\\n", r, (uint32_t)r);\n'
        )
    elif abi == "i32_outbuf_from_i64":
        body = (
            "    char out[64]; memset(out, 0, sizeof(out));\n"
            f"    int32_t r = fn_target(out, (int64_t){int(vec['val'])}LL);\n"
            "    size_t n = (r > 0 && r < 64) ? (size_t)r : 0;\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\",\\"out_hex\\":\\"", r, (uint32_t)r);\n'
            "    print_hex((const uint8_t*)out, n);\n"
            '    printf("\\"}\\n");\n'
        )
    elif abi == "i32_outbuf_from_buf_len":
        raw = bytes.fromhex(vec["buf_hex"])
        body = (
            f"    const uint8_t inb[{max(1, len(raw))}] = {_c_hex_bytes(raw)};\n"
            "    uint8_t out[128]; memset(out, 0, sizeof(out));\n"
            f"    int32_t r = fn_target(inb, {len(raw)}, out);\n"
            "    size_t n = (r > 0 && r < 128) ? (size_t)r : 0;\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\",\\"out_hex\\":\\"", r, (uint32_t)r);\n'
            "    print_hex(out, n);\n"
            '    printf("\\"}\\n");\n'
        )
    elif abi == "i32_inplace_cstr":
        raw = vec["s"].encode("utf-8")
        body = (
            f"    char buf[128]; memset(buf, 0, sizeof(buf));\n"
            f"    memcpy(buf, {_c_str_lit(vec['s'])}, {len(raw)});\n"
            "    int32_t r = fn_target(buf);\n"
            "    size_t n = (r > 0 && r < 128) ? (size_t)r : 0;\n"
            '    printf("{\\"return_value\\":%d,\\"return_hex\\":\\"0x%x\\",\\"out_hex\\":\\"", r, (uint32_t)r);\n'
            "    print_hex((const uint8_t*)buf, n);\n"
            '    printf("\\"}\\n");\n'
        )
    else:
        raise ValueError(f"Unsupported ABI: {abi}")
    return hdr + body + "    return 0;\n}\n"


def compile_and_verify_c_family(
    c_unit_src: str,
    abi: str,
    vec_a: dict[str, Any],
    vec_b: dict[str, Any],
    include_dirs: list[str] | None = None,
) -> tuple[str, int, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compile `fn_target` with `gcc -O2 -S`, run native binaries + `gdb -batch` on A and B."""
    inc_flags: list[str] = []
    for d in (include_dirs or []):
        inc_flags.extend(["-I", d])

    with tempfile.TemporaryDirectory(prefix="w29a_t2_") as td:
        tdir = Path(td)
        fn_c = tdir / "fn_target.c"
        fn_s = tdir / "fn_target.s"
        fn_o = tdir / "fn_target.o"
        fn_c.write_text(c_unit_src, encoding="utf-8")

        # 1. Emit real GCC -O2 Intel-syntax x86-64 assembly
        cp_asm = subprocess.run(
            ["gcc"] + GCC_ASM_FLAGS + inc_flags + [str(fn_c), "-o", str(fn_s)],
            capture_output=True, text=True, timeout=30,
        )
        if cp_asm.returncode != 0:
            raise RuntimeError(f"gcc -O2 -S failed:\n{cp_asm.stderr}\n--- SRC ---\n{c_unit_src}")
        asm_clean, inst_count = _clean_asm_output(fn_s.read_text(encoding="utf-8"))

        # 2. Compile debug+O2 object file for native + gdb execution
        cp_obj = subprocess.run(
            ["gcc", "-O2", "-g", "-fno-stack-protector", "-c"] + inc_flags + [str(fn_c), "-o", str(fn_o)],
            capture_output=True, text=True, timeout=30,
        )
        if cp_obj.returncode != 0:
            raise RuntimeError(f"gcc -O2 -g -c failed:\n{cp_obj.stderr}")

        results: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for label, vec in (("a", vec_a), ("b", vec_b)):
            hc = tdir / f"harness_{label}.c"
            hb = tdir / f"harness_{label}"
            hc.write_text(_build_harness_c(abi, vec), encoding="utf-8")
            cp_link = subprocess.run(
                ["gcc", "-O2", "-g", "-fno-stack-protector", str(hc), str(fn_o), "-o", str(hb)],
                capture_output=True, text=True, timeout=30,
            )
            if cp_link.returncode != 0:
                raise RuntimeError(f"gcc link failed ({label}):\n{cp_link.stderr}")

            # Native execution
            cp_run = subprocess.run([str(hb)], capture_output=True, text=True, timeout=15)
            if cp_run.returncode != 0:
                raise RuntimeError(f"Native binary failed ({label}): {cp_run.stderr}")
            native_out = json.loads(cp_run.stdout.strip())

            # Real GDB -batch checkpoint verification of live CPU registers ($rdi, $rsi, $rax)
            cp_gdb = subprocess.run(
                [
                    "gdb", "-q", "-batch",
                    "-ex", "set pagination off",
                    "-ex", "break fn_target",
                    "-ex", "run",
                    "-ex", 'printf "GDB_ENTRY rdi=0x%lx rsi=0x%lx rdx=0x%lx\\n", $rdi, $rsi, $rdx',
                    "-ex", "finish",
                    "-ex", 'printf "GDB_EXIT rax=0x%lx eax=0x%x\\n", $rax, $eax',
                    str(hb),
                ],
                capture_output=True, text=True, timeout=20,
            )
            if cp_gdb.returncode != 0:
                raise RuntimeError(f"gdb batch failed ({label}): {cp_gdb.stderr}")
            m_exit = re.search(r"GDB_EXIT rax=(0x[0-9a-f]+) eax=(0x[0-9a-f]+)", cp_gdb.stdout)
            m_entry = re.search(r"GDB_ENTRY rdi=(0x[0-9a-f]+) rsi=(0x[0-9a-f]+) rdx=(0x[0-9a-f]+)", cp_gdb.stdout)
            if not m_exit:
                raise RuntimeError(f"Could not parse gdb exit registers:\n{cp_gdb.stdout}")
            gdb_eax = int(m_exit.group(2), 16)
            expected_u32 = int(native_out["return_hex"], 16) & 0xFFFFFFFF
            if gdb_eax != expected_u32:
                raise RuntimeError(f"GDB $eax mismatch ({label}): gdb={hex(gdb_eax)} vs native={hex(expected_u32)}")
            gdb_chk = {
                "gdb_verified": True,
                "entry_rdi": m_entry.group(1) if m_entry else "",
                "entry_rsi": m_entry.group(2) if m_entry else "",
                "entry_rdx": m_entry.group(3) if m_entry else "",
                "exit_rax": m_exit.group(1),
                "exit_eax": hex(gdb_eax),
            }
            results.append((native_out, gdb_chk))

        return asm_clean, inst_count, results[0][0], results[1][0], results[0][1], results[1][1]


# ---------------------------------------------------------------------------
# Track 2 Catalog: 20 Train C Families (10 repos) + 6 Eval C Families (5 repos)
# ---------------------------------------------------------------------------

@dataclass
class Track2CFamily:
    slug: str
    split: str
    oss_repo: str
    oss_license: str
    oss_file: str
    orig_symbol: str
    abi: str
    build_c_unit: Any  # callable() -> tuple[str, str, list[str]]  (c_unit_src, file_sha, include_dirs)
    vec_a: dict[str, Any]
    vec_b: dict[str, Any]
    branch_predicate: str
    counterfactual_delta: str
    trace_a: str
    trace_b: str


def _wrap_simple(
    oss_repo: str,
    oss_file: str,
    header_regex: str,
    *,
    preamble: str,
    wrapper_body: str,
    include_dirs: list[str] | None = None,
    extra_fn_regexes: list[str] | None = None,
) -> tuple[str, str, list[str]]:
    extras: list[str] = []
    for rx in (extra_fn_regexes or []):
        code_ex, _ = extract_c_function_verbatim(oss_repo, oss_file, rx)
        extras.append(code_ex)
    code_main, fhash = extract_c_function_verbatim(oss_repo, oss_file, header_regex)
    # Mark extracted OSS helper static so only `fn_target` is exported and inlined cleanly by gcc -O2!
    c_parts = [preamble.strip()] + extras + [code_main, wrapper_body.strip()]
    return "\n\n".join(p for p in c_parts if p) + "\n", fhash, include_dirs or []


def _make_static_inline(code: str) -> str:
    """Ensure helper function is static inline so gcc -O2 emits a single clean `fn_target` symbol."""
    s = code.lstrip()
    if s.startswith("static inline "):
        return s
    if s.startswith("static "):
        return "static inline " + s[len("static "):]
    if s.startswith("testable "):
        return "static inline " + s[len("testable "):]
    return "static inline " + s


def _build_train_c_families() -> list[Track2CFamily]:
    fams: list[Track2CFamily] = []

    # 1. DaveGamble/cJSON :: parse_hex4
    def _cjson_hex4():
        fn, fh = extract_c_function_verbatim("DaveGamble/cJSON", "cJSON.c", r"^static unsigned parse_hex4\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "uint32_t fn_target(const char *s) {\n    return (uint32_t)parse_hex4((const unsigned char *)s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="cjson-parse-hex4", split="train", oss_repo="DaveGamble/cJSON", oss_license="MIT",
        oss_file="cJSON.c", orig_symbol="parse_hex4", abi="u32_from_cstr", build_c_unit=_cjson_hex4,
        vec_a={"s": "1a2F"}, vec_b={"s": "1a2G"},
        branch_predicate="Loop over 4 bytes checks `'0'..'9'`, `'A'..'F'`, `'a'..'f'`; any non-hex byte executes `else return 0`.",
        counterfactual_delta="Changing the 4th character `'F'` (0x46) to `'G'` (0x47) trips the invalid-nibble early return (`0x1a2f` -> `0`).",
        trace_a="All 4 chars (`'1'`, `'a'`, `'2'`, `'F'`) decode to nibbles `1, 10, 2, 15`, shifting to `0x1a2f` (6703).",
        trace_b="First 3 nibbles decode to `0x1a20`, then `'G'` fails all 3 range checks and immediately returns `0`.",
    ))

    # 2. DaveGamble/cJSON :: case_insensitive_strcmp
    def _cjson_casecmp():
        fn, fh = extract_c_function_verbatim("DaveGamble/cJSON", "cJSON.c", r"^static int case_insensitive_strcmp\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <ctype.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const char *a, const char *b) {\n"
            + "    return (int32_t)case_insensitive_strcmp((const unsigned char *)a, (const unsigned char *)b);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="cjson-case-insensitive-strcmp", split="train", oss_repo="DaveGamble/cJSON", oss_license="MIT",
        oss_file="cJSON.c", orig_symbol="case_insensitive_strcmp", abi="i32_from_cstr_cstr", build_c_unit=_cjson_casecmp,
        vec_a={"a": "Content-Type", "b": "content-type"}, vec_b={"a": "Content-Type", "b": "content-tzpe"},
        branch_predicate="`for (; tolower(*s1) == tolower(*s2); ...)` exits with `0` on NUL or returns `tolower(*s1) - tolower(*s2)` on first mismatch.",
        counterfactual_delta="Changing `'y'` to `'z'` in `b` breaks loop equality at index 9 and returns `'y' - 'z' = -1`.",
        trace_a="Every byte matches case-insensitively until `\\0`, taking `if (*string1 == '\\0') return 0`.",
        trace_b="At index 9, `tolower('y')=121 != tolower('z')=122`; loop terminates and returns `121 - 122 = -1`.",
    ))

    # 3. benhoyt/inih :: ini_rstrip
    def _inih_rstrip():
        fn, fh = extract_c_function_verbatim("benhoyt/inih", "ini.c", r"^static char\* ini_rstrip\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <ctype.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(char *s) {\n"
            + "    size_t n = strlen(s);\n"
            + "    ini_rstrip(s, s + n);\n"
            + "    return (int32_t)strlen(s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="inih-rstrip-trailing-ws", split="train", oss_repo="benhoyt/inih", oss_license="BSD-3-Clause",
        oss_file="ini.c", orig_symbol="ini_rstrip", abi="i32_inplace_cstr", build_c_unit=_inih_rstrip,
        vec_a={"s": "host=db   \t"}, vec_b={"s": "host=db   !"},
        branch_predicate="`while (end > s && isspace((unsigned char)(*--end))) *end = '\\0';` strips trailing ASCII whitespace until hitting a non-space byte.",
        counterfactual_delta="Replacing trailing `'\\t'` with `'!'` stops the backward loop on iteration 1, preserving all 11 bytes instead of trimming to 7.",
        trace_a="Backward scan sees `'\\t'` and 3 spaces, NUL-terminating at index 7 (`\"host=db\"`, len 7).",
        trace_b="Last byte `'!'` fails `isspace`, exiting immediately with string unchanged (len 11).",
    ))

    # 4. benhoyt/inih :: ini_find_chars_or_comment
    def _inih_find_comment():
        fn, fh = extract_c_function_verbatim("benhoyt/inih", "ini.c", r"^static char\* ini_find_chars_or_comment\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <ctype.h>\n"
            "#define INI_ALLOW_INLINE_COMMENTS 1\n"
            '#define INI_INLINE_COMMENT_PREFIXES ";"\n\n'
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const char *s) {\n"
            + "    const char *p = ini_find_chars_or_comment(s, NULL);\n"
            + "    return (int32_t)(p - s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="inih-inline-comment-space", split="train", oss_repo="benhoyt/inih", oss_license="BSD-3-Clause",
        oss_file="ini.c", orig_symbol="ini_find_chars_or_comment", abi="i32_from_cstr", build_c_unit=_inih_find_comment,
        vec_a={"s": "val ;note"}, vec_b={"s": "val;note"},
        branch_predicate="Inline comment `;` terminates scan ONLY when `was_space` is nonzero (preceded by whitespace).",
        counterfactual_delta="Removing the space before `;` keeps `was_space == 0` at `;`, scanning all the way to NUL (index 4 -> index 8).",
        trace_a="At index 3 (`' '`), `was_space` becomes 1; at index 4 (`';'`), `was_space && strchr(\";\", ';')` halts loop, returning offset `4`.",
        trace_b="At index 3 (`';'`), preceding `'l'` had `was_space=0`, so `;` is NOT treated as comment; loop finishes at NUL offset `8`.",
    ))

    # 5. akheron/jansson :: utf8_check_first (overlong 0xC1 vs valid 2-byte 0xC2)
    def _jansson_utf8_first():
        fn, fh = extract_c_function_verbatim("akheron/jansson", "src/utf.c", r"^size_t utf8_check_first\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(int32_t a) {\n    return (int32_t)utf8_check_first((char)a);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="jansson-utf8-check-first-overlong", split="train", oss_repo="akheron/jansson", oss_license="MIT",
        oss_file="src/utf.c", orig_symbol="utf8_check_first", abi="i32_from_i32", build_c_unit=_jansson_utf8_first,
        vec_a={"a": 0xC2}, vec_b={"a": 0xC1},
        branch_predicate="`if (u == 0xC0 || u == 0xC1) return 0;` rejects overlong 2-byte UTF-8 lead bytes while `0xC2 <= u <= 0xDF` returns `2`.",
        counterfactual_delta="Decrementing lead byte from `0xC2` (194) to `0xC1` (193) trips the overlong-ASCII guard, flipping return `2` -> `0`.",
        trace_a="`u = 0xC2` satisfies `0xC2 <= u <= 0xDF` (valid 2-byte lead), returning `2`.",
        trace_b="`u = 0xC1` hits `else if (u == 0xC0 || u == 0xC1)` (overlong ASCII), returning `0`.",
    ))

    # 6. akheron/jansson :: utf8_encode (2-byte 0x07FF vs 3-byte 0x0800 boundary)
    def _jansson_utf8_encode():
        fn, fh = extract_c_function_verbatim("akheron/jansson", "src/utf.c", r"^int utf8_encode\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(char *out, int64_t val) {\n"
            + "    size_t sz = 0;\n"
            + "    if (utf8_encode((int32_t)val, out, &sz) != 0) return -1;\n"
            + "    return (int32_t)sz;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="jansson-utf8-encode-boundary", split="train", oss_repo="akheron/jansson", oss_license="MIT",
        oss_file="src/utf.c", orig_symbol="utf8_encode", abi="i32_outbuf_from_i64", build_c_unit=_jansson_utf8_encode,
        vec_a={"val": 0x07FF}, vec_b={"val": 0x0800},
        branch_predicate="`else if (codepoint < 0x800)` writes 2 UTF-8 bytes vs `else if (codepoint < 0x10000)` writing 3 UTF-8 bytes.",
        counterfactual_delta="Incrementing Unicode codepoint by 1 from `0x07FF` (2047) to `0x0800` (2048) crosses the 2-byte/3-byte threshold (`dfbf` len 2 -> `e0a080` len 3).",
        trace_a="`0x07FF < 0x800` encodes as 2 bytes `0xDF 0xBF` (`dfbf`), returning `2`.",
        trace_b="`0x0800 >= 0x800` enters the 3-byte branch, encoding `0xE0 0xA0 0x80` (`e0a080`), returning `3`.",
    ))

    # 7. tidwall/match.c :: match (wildcard ? boundary)
    def _tidwall_match():
        fn, fh = extract_c_function_verbatim("tidwall/match.c", "match.c", r"^bool match\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const char *a, const char *b) {\n    return match(a, -1, b, -1) ? 1 : 0;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="matchc-wildcard-star-qmark", split="train", oss_repo="tidwall/match.c", oss_license="MIT",
        oss_file="match.c", orig_symbol="match", abi="i32_from_cstr_cstr", build_c_unit=_tidwall_match,
        vec_a={"a": "api/*/v?", "b": "api/users/v2"}, vec_b={"a": "api/*/v?", "b": "api/users/v20"},
        branch_predicate="`?` matches exactly 1 character; at end of pattern, `return slen == 0 && plen == 0` rejects extra trailing bytes.",
        counterfactual_delta="Appending `'0'` (`v2` -> `v20`) leaves `slen == 1` after `?`, flipping match result `1` -> `0`.",
        trace_a="`*` consumes `users`, `/v` matches literally, `?` consumes `'2'`, leaving `plen=0, slen=0` -> `1`.",
        trace_b="`?` consumes `'2'`, leaving `'0'` unmatched (`slen=1 != 0`) -> `0`.",
    ))

    # 8. tidwall/match.c :: match (backslash escape disables *)
    fams.append(Track2CFamily(
        slug="matchc-escaped-asterisk", split="train", oss_repo="tidwall/match.c", oss_license="MIT",
        oss_file="match.c", orig_symbol="match", abi="i32_from_cstr_cstr", build_c_unit=_tidwall_match,
        vec_a={"a": r"a\*b", "b": "a*b"}, vec_b={"a": r"a\*b", "b": "axb"},
        branch_predicate="`if (pat[0] == '\\\\') { pat++; plen--; }` bypasses the `else if (pat[0] == '*')` wildcard branch and enforces literal `str[0] == '*'`.",
        counterfactual_delta="Replacing `'*'` with `'x'` in `b` fails literal equality against escaped `\\*`, flipping `1` -> `0`.",
        trace_a="`\\*` advances past backslash to literal `'*'`, which equals `b[1] == '*'`, matching `'a*b'` -> `1`.",
        trace_b="`\\*` requires literal `'*'`, which mismatches `b[1] == 'x'`, returning `0`.",
    ))

    # 9. attractivechaos/klib :: kroundup32
    def _klib_roundup32():
        snippet, fh = extract_c_macro_or_lines("attractivechaos/klib", "kstring.h", "#define kroundup32(", 1)
        src = (
            "#include <stdint.h>\n\n"
            + snippet + "\n\n"
            + "uint32_t fn_target(uint32_t a) {\n    kroundup32(a);\n    return a;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="klib-kroundup32-pow2-edge", split="train", oss_repo="attractivechaos/klib", oss_license="MIT",
        oss_file="kstring.h", orig_symbol="kroundup32", abi="u32_from_u32", build_c_unit=_klib_roundup32,
        vec_a={"a": 16}, vec_b={"a": 17},
        branch_predicate="Bit-smearing `--a; a|=a>>1; ...; ++a` leaves exact powers of 2 unchanged (`16 -> 16`) while promoting `2^k + 1` to `2^(k+1)` (`17 -> 32`).",
        counterfactual_delta="Incrementing input by 1 (`16` -> `17`) crosses the power-of-2 boundary, doubling the output from `16` to `32`.",
        trace_a="`16 - 1 = 15 (0b1111)`; all shifts OR to `0b1111`; `+ 1 = 16 (0x10)`.",
        trace_b="`17 - 1 = 16 (0b10000)`; bit-smearing fills lower 5 bits to `31 (0b11111)`; `+ 1 = 32 (0x20)`.",
    ))

    # 10. attractivechaos/klib :: __ac_X31_hash_string
    def _klib_x31_hash():
        fn, fh = extract_c_function_verbatim("attractivechaos/klib", "khash.h", r"^static kh_inline khint_t __ac_X31_hash_string\(")
        src = (
            "#include <stdint.h>\n#define kh_inline inline\ntypedef uint32_t khint_t;\n\n"
            + fn + "\n\n"
            + "uint32_t fn_target(const char *s) {\n    return __ac_X31_hash_string(s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="klib-x31-hash-empty-vs-char", split="train", oss_repo="attractivechaos/klib", oss_license="MIT",
        oss_file="khash.h", orig_symbol="__ac_X31_hash_string", abi="u32_from_cstr", build_c_unit=_klib_x31_hash,
        vec_a={"s": "AB"}, vec_b={"s": "AC"},
        branch_predicate="Loop accumulates `h = (h << 5) - h + (uint32_t)*s` (i.e. `h * 31 + c`) per non-NUL byte.",
        counterfactual_delta="Incrementing second character `'B'` (66) to `'C'` (67) increments hash by 1 (`65*31+66 = 2081` -> `2082`).",
        trace_a="Start `h = 65 ('A')`; next `'B' (66)`: `h = 65*31 + 66 = 2081 (0x821)`.",
        trace_b="Start `h = 65 ('A')`; next `'C' (67)`: `h = 65*31 + 67 = 2082 (0x822)`.",
    ))

    # 11. B-Con/crypto-algorithms :: revchar
    def _bcon_revchar():
        fn, fh = extract_c_function_verbatim("B-Con/crypto-algorithms", "base64.c", r"^BYTE revchar\(")
        src = (
            "#include <stdint.h>\ntypedef unsigned char BYTE;\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(int32_t a) {\n    return (int32_t)revchar((char)a);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="bcon-base64-revchar", split="train", oss_repo="B-Con/crypto-algorithms", oss_license="Public Domain",
        oss_file="base64.c", orig_symbol="revchar", abi="i32_from_i32", build_c_unit=_bcon_revchar,
        vec_a={"a": ord("A")}, vec_b={"a": ord("a")},
        branch_predicate="`if (ch >= 'A' && ch <= 'Z') ch -= 'A'` vs `else if (ch >= 'a' && ch <= 'z') ch = ch - 'a' + 26`.",
        counterfactual_delta="Flipping ASCII bit 5 (`'A'=65` -> `'a'=97`) switches from uppercase branch (`0`) to lowercase branch (`26`).",
        trace_a="`ch = 'A' (65)` satisfies `'A'..'Z'`, returning `65 - 65 = 0`.",
        trace_b="`ch = 'a' (97)` misses `'A'..'Z'`, matches `'a'..'z'`, returning `97 - 97 + 26 = 26 (0x1a)`.",
    ))

    # 12. B-Con/crypto-algorithms :: base64_encode (3-byte aligned vs 2-byte leftover padding)
    def _bcon_b64_encode():
        p = _repo_dir("B-Con/crypto-algorithms") / "base64.c"
        full = p.read_text(encoding="utf-8", errors="ignore")
        tbl = re.search(r"static const BYTE charset\[\]=\{[^}]+\};", full, re.S)
        assert tbl, "charset table not found"
        fn, fh = extract_c_function_verbatim("B-Con/crypto-algorithms", "base64.c", r"^size_t base64_encode\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#define NEWLINE_INVL 76\ntypedef unsigned char BYTE;\n\n"
            + tbl.group(0) + "\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {\n"
            + "    return (int32_t)base64_encode(in_buf, out_buf, len, 0);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="bcon-base64-encode-padding", split="train", oss_repo="B-Con/crypto-algorithms", oss_license="Public Domain",
        oss_file="base64.c", orig_symbol="base64_encode", abi="i32_outbuf_from_buf_len", build_c_unit=_bcon_b64_encode,
        vec_a={"buf_hex": b"Man".hex()}, vec_b={"buf_hex": b"Ma".hex()},
        branch_predicate="`left_over = len % 3`: `0` skips trailing padding, while `2` emits 3 sextets plus one `'='` (0x3d).",
        counterfactual_delta="Dropping the 3rd byte `'n'` (`\"Man\"` -> `\"Ma\"`) enters the `left_over == 2` branch, emitting `\"TWE=\"` instead of `\"TWFu\"`.",
        trace_a="`len=3` has `blks=1, left_over=0`: encodes `4d 61 6e` to `\"TWFu\"` (`54574675`), returns `4`.",
        trace_b="`len=2` has `blks=0, left_over=2`: encodes `4d 61` with trailing `'='` to `\"TWE=\"` (`5457453d`), returns `4`.",
    ))

    # 13. rxi/ini :: unescape_quoted_value (\\n escape vs default escape)
    def _rxi_unescape():
        fn, fh = extract_c_function_verbatim("rxi/ini", "src/ini.c", r"^static char \*unescape_quoted_value\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n"
            "typedef struct { char *data; char *end; } ini_t;\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(char *s) {\n"
            + "    ini_t ini = { s, s + strlen(s) };\n"
            + "    char *end = unescape_quoted_value(&ini, s);\n"
            + "    *end = '\\0';\n"
            + "    return (int32_t)(end - s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="rxi-ini-unescape-switch", split="train", oss_repo="rxi/ini", oss_license="MIT",
        oss_file="src/ini.c", orig_symbol="unescape_quoted_value", abi="i32_inplace_cstr", build_c_unit=_rxi_unescape,
        vec_a={"s": '"a\\nb"'}, vec_b={"s": '"a\\zb"'},
        branch_predicate="`switch (*p)` maps `'n'` -> `'\\n'` (0x0a), `'r'` -> 0x0d, `'t'` -> 0x09, and `default` -> literal `*p`.",
        counterfactual_delta="Changing escaped char from `'n'` to `'z'` shifts from `case 'n'` (writes `0x0a`) to `default` (writes `0x7a`).",
        trace_a="Input `\"a\\nb\"` unescapes `\\n` to LF (`0x0a`), writing `610a62` (len 3).",
        trace_b="Input `\"a\\zb\"` hits `default: *q = *p`, writing literal `'z'` (`0x7a`) -> `617a62` (len 3).",
    ))

    # 14. rxi/ini :: trim_back
    def _rxi_trim_back():
        fn, fh = extract_c_function_verbatim("rxi/ini", "src/ini.c", r"^static void trim_back\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n"
            "typedef struct { char *data; char *end; } ini_t;\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(char *s) {\n"
            + "    size_t n = strlen(s);\n"
            + "    ini_t ini = { s, s + n };\n"
            + "    if (n > 0) trim_back(&ini, s + n - 1);\n"
            + "    return (int32_t)strlen(s);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="rxi-ini-trim-back", split="train", oss_repo="rxi/ini", oss_license="MIT",
        oss_file="src/ini.c", orig_symbol="trim_back", abi="i32_inplace_cstr", build_c_unit=_rxi_trim_back,
        vec_a={"s": "key  \r\t"}, vec_b={"s": "key  \n"},
        branch_predicate="`while (p >= ini->data && (*p == ' ' || *p == '\\t' || *p == '\\r'))` trims space/tab/CR but NOT `'\\n'` (LF).",
        counterfactual_delta="Ending with `'\\n'` instead of `'\\r\\t'` fails the character check on byte 0, leaving all 6 bytes intact instead of trimming to 3.",
        trace_a="Trailing `'\\t'`, `'\\r'`, `' '`, `' '` all satisfy the loop condition and are overwritten with NUL, leaving `\"key\"` (len 3).",
        trace_b="Last byte is `'\\n'` (0x0a), which is not in `{' ', '\\t', '\\r'}`; loop executes 0 iterations, preserving all 6 bytes.",
    ))

    # 15. skeeto/optparse :: optparse_longopts_match
    def _optparse_longmatch():
        fn, fh = extract_c_function_verbatim("skeeto/optparse", "optparse.h", r"^optparse_longopts_match\(")
        src = (
            "#include <stdint.h>\n\n"
            + "static inline int " + fn + "\n\n"
            + "int32_t fn_target(const char *a, const char *b) {\n    return (int32_t)optparse_longopts_match(a, b);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="optparse-longopts-match", split="train", oss_repo="skeeto/optparse", oss_license="Unlicense",
        oss_file="optparse.h", orig_symbol="optparse_longopts_match", abi="i32_from_cstr_cstr", build_c_unit=_optparse_longmatch,
        vec_a={"a": "output", "b": "output=out.bin"}, vec_b={"a": "output", "b": "output2=out.bin"},
        branch_predicate="Loop stops at `'='` or NUL, then returns `*n == '\\0' && (*a == '\\0' || *a == '=')`.",
        counterfactual_delta="Inserting `'2'` before `'='` makes `*a == '2'` when `*n == '\\0'`, flipping return `1` -> `0`.",
        trace_a="After matching `output`, `*n == '\\0'` and `*a == '='`, satisfying the conjunction -> `1`.",
        trace_b="After matching `output`, `*n == '\\0'` but `*a == '2'` (neither `'\\0'` nor `'='`), returning `0`.",
    ))

    # 16. skeeto/optparse :: optparse_argtype
    def _optparse_argtype():
        fn, fh = extract_c_function_verbatim("skeeto/optparse", "optparse.h", r"^optparse_argtype\(")
        src = (
            "#include <stdint.h>\n#define OPTPARSE_NONE 0\n\n"
            + "static inline int " + fn + "\n\n"
            + "int32_t fn_target(const char *s, int c) {\n    return (int32_t)optparse_argtype(s, (char)c);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="optparse-argtype-colons", split="train", oss_repo="skeeto/optparse", oss_license="Unlicense",
        oss_file="optparse.h", orig_symbol="optparse_argtype", abi="i32_from_cstr_char", build_c_unit=_optparse_argtype,
        vec_a={"s": "ab:c::", "c": "c"}, vec_b={"s": "ab:c::", "c": "b"},
        branch_predicate="`if (optstring[1] == ':') count += optstring[2] == ':' ? 2 : 1;` distinguishes `::` (optional=2) from `:` (required=1).",
        counterfactual_delta="Querying option `'b'` (followed by single `:`) instead of `'c'` (followed by `::`) flips return `2` -> `1`.",
        trace_a="`'c'` is found at index 3; `optstring[4]==':'` and `optstring[5]==':'` adds 2 -> returns `2`.",
        trace_b="`'b'` is found at index 1; `optstring[2]==':'` and `optstring[3]=='c'!=':'` adds 1 -> returns `1`.",
    ))

    # 17. cesanta/mjson :: mjson_unescape (\\u00xx vs \\u01xx guard)
    def _mjson_unescape():
        f_esc, _ = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^static int mjson_esc\(")
        f_unhex, _ = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^static unsigned char unhex\(")
        f_nimble, _ = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^static unsigned char mjson_unhex_nimble\(")
        f_main, fh = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^static int mjson_unescape\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + "\n\n".join(_make_static_inline(x) for x in [f_esc, f_unhex, f_nimble, f_main]) + "\n\n"
            + "int32_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {\n"
            + "    return (int32_t)mjson_unescape((const char *)in_buf, (int)len, (char *)out_buf, 128);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="mjson-unescape-unicode-guard", split="train", oss_repo="cesanta/mjson", oss_license="MIT",
        oss_file="src/mjson.c", orig_symbol="mjson_unescape", abi="i32_outbuf_from_buf_len", build_c_unit=_mjson_unescape,
        vec_a={"buf_hex": b"hi\\u0041".hex()}, vec_b={"buf_hex": b"hi\\u0141".hex()},
        branch_predicate="For `\\uXXXX`, `if (s[i + 2] != '0' || s[i + 3] != '0') return -1;` rejects non-ASCII high bytes.",
        counterfactual_delta="Changing `\\u0041` to `\\u0141` trips `s[i+3] != '0'` and returns `-1` instead of decoding `\"hiA\"` (len 3).",
        trace_a="`\\u0041` passes `s[i+2]=='0' && s[i+3]=='0'`, decoding hex `41` -> `'A'`, producing `\"hiA\"` (`686941`, ret `3`).",
        trace_b="`\\u0141` fails `s[i+3] == '0'` (`'1' != '0'`), immediately returning `-1` (`0xffffffff`).",
    ))

    # 18. cesanta/mjson :: mjson_base64_dec (1-pad vs 2-pad branch)
    def _mjson_b64dec():
        f_rev, _ = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^static unsigned char mjson_base64rev\(")
        f_main, fh = extract_c_function_verbatim("cesanta/mjson", "src/mjson.c", r"^int mjson_base64_dec\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + _make_static_inline(f_rev) + "\n\n"
            + _make_static_inline(f_main) + "\n\n"
            + "int32_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {\n"
            + "    return (int32_t)mjson_base64_dec((const char *)in_buf, (int)len, (char *)out_buf, 128);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="mjson-base64-dec-padding", split="train", oss_repo="cesanta/mjson", oss_license="MIT",
        oss_file="src/mjson.c", orig_symbol="mjson_base64_dec", abi="i32_outbuf_from_buf_len", build_c_unit=_mjson_b64dec,
        vec_a={"buf_hex": b"SGVsbG8=".hex()}, vec_b={"buf_hex": b"SGVsbA==".hex()},
        branch_predicate="`if (src[2] != '=' && len < dlen)` skips emitting the 2nd & 3rd bytes of a 4-char quartet when `src[2] == '='`.",
        counterfactual_delta="Changing the second quartet from `bG8=` (1 pad) to `bA==` (2 pads) skips the 2nd output byte (`len` 5 -> 4, `\"Hello\"` -> `\"Hell\"`).",
        trace_a="Quartet 1 `SGVs` -> `\"Hel\"` (3B); Quartet 2 `bG8=` has `src[2]='8'!='='` and `src[3]='='`, emitting `\"lo\"` -> `\"Hello\"` (len 5).",
        trace_b="Quartet 1 `SGVs` -> `\"Hel\"` (3B); Quartet 2 `bA==` has `src[2]=='='`, emitting only `'l'` -> `\"Hell\"` (len 4).",
    ))

    # 19. lammertb/libcrc :: checksum_NMEA ($ skip + * sentinel branch)
    def _libcrc_nmea():
        fn, fh = extract_c_function_verbatim("lammertb/libcrc", "src/nmea-chk.c", r"^unsigned char \* checksum_NMEA\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const uint8_t *in_buf, size_t len, uint8_t *out_buf) {\n"
            + "    (void)len;\n"
            + "    if (!checksum_NMEA(in_buf, out_buf)) return -1;\n"
            + "    return 2;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="libcrc-nmea-star-sentinel", split="train", oss_repo="lammertb/libcrc", oss_license="MIT",
        oss_file="src/nmea-chk.c", orig_symbol="checksum_NMEA", abi="i32_outbuf_from_buf_len", build_c_unit=_libcrc_nmea,
        vec_a={"buf_hex": b"$ABC*Z\x00".hex()}, vec_b={"buf_hex": b"$ABCZ\x00".hex()},
        branch_predicate="Loop `while (*ptr && *ptr != '\\r' && *ptr != '\\n' && *ptr != '*') checksum ^= *ptr++;` skips leading `'$'` and halts at `'*'`.",
        counterfactual_delta="Removing `'*'` before `'Z'` causes `'Z'` (0x5a) to be XORed into the checksum (`'A'^'B'^'C'=0x40` -> `0x40^0x5a=0x1a`).",
        trace_a="Leading `'$'` skipped; XORs `'A'(0x41)^'B'(0x42)^'C'(0x43) = 0x40`, halts at `'*'`, writes ASCII `\"40\"` (`3430`).",
        trace_b="Leading `'$'` skipped; no `'*'`, so XORs `'A'^'B'^'C'^'Z'(0x5a) = 0x1A`, writes ASCII `\"1A\"` (`3141`).",
    ))

    # 20. lammertb/libcrc :: crc_8 (SHT75 table-driven CRC-8)
    def _libcrc_crc8():
        p = _repo_dir("lammertb/libcrc") / "src/crc8.c"
        full = p.read_text(encoding="utf-8", errors="ignore")
        tbl = re.search(r"static uint8_t sht75_crc_table\[\] = \{[^}]+\};", full, re.S)
        assert tbl, "sht75_crc_table not found"
        fn, fh = extract_c_function_verbatim("lammertb/libcrc", "src/crc8.c", r"^uint8_t crc_8\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#define CRC_START_8 0x00\n\n"
            + tbl.group(0) + "\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const uint8_t *buf, size_t len) {\n"
            + "    return (int32_t)crc_8(buf, len);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="libcrc-crc8-byte-flip", split="train", oss_repo="lammertb/libcrc", oss_license="MIT",
        oss_file="src/crc8.c", orig_symbol="crc_8", abi="i32_from_buf_len", build_c_unit=_libcrc_crc8,
        vec_a={"buf_hex": "beef01"}, vec_b={"buf_hex": "beef02"},
        branch_predicate="Loop iterates `crc = sht75_crc_table[(*ptr++) ^ crc]` over `num_bytes`; changing the last payload byte changes the final table lookup index.",
        counterfactual_delta="Changing the final byte from `0x01` to `0x02` indexes a different SHT75 CRC-8 table entry.",
        trace_a="Processes `0xbe`, `0xef`, `0x01` through `sht75_crc_table` starting from `crc=0x00`.",
        trace_b="Processes `0xbe`, `0xef`, `0x02` (diverging on step 3's table index `0x02 ^ crc`).",
    ))

    return fams


def _build_eval_c_families() -> list[Track2CFamily]:
    fams: list[Track2CFamily] = []

    # E1. nanopb/nanopb :: pb_encode_svarint (zigzag sign branch)
    def _nanopb_svarint():
        f_v32, _ = extract_c_function_verbatim("nanopb/nanopb", "pb_encode.c", r"^static bool checkreturn pb_encode_varint_32\([^;]+\)\s*\{")
        f_var, _ = extract_c_function_verbatim("nanopb/nanopb", "pb_encode.c", r"^bool checkreturn pb_encode_varint\(")
        f_svar, fh = extract_c_function_verbatim("nanopb/nanopb", "pb_encode.c", r"^bool checkreturn pb_encode_svarint\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n"
            "#define checkreturn\n"
            "typedef uint8_t pb_byte_t;\n"
            "typedef uint64_t pb_uint64_t;\n"
            "typedef int64_t pb_int64_t;\n"
            "typedef struct { uint8_t *buf; size_t pos; size_t cap; } pb_ostream_t;\n"
            "static inline bool pb_write(pb_ostream_t *s, const pb_byte_t *b, size_t n) {\n"
            "    if (s->pos + n > s->cap) return false;\n"
            "    memcpy(s->buf + s->pos, b, n); s->pos += n; return true;\n"
            "}\n\n"
            + _make_static_inline(f_v32.replace("checkreturn ", "")) + "\n\n"
            + _make_static_inline(f_var.replace("checkreturn ", "")) + "\n\n"
            + _make_static_inline(f_svar.replace("checkreturn ", "")) + "\n\n"
            + "int32_t fn_target(char *out, int64_t val) {\n"
            + "    pb_ostream_t st = { (uint8_t*)out, 0, 32 };\n"
            + "    if (!pb_encode_svarint(&st, (pb_int64_t)val)) return -1;\n"
            + "    return (int32_t)st.pos;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="nanopb-encode-svarint-zigzag", split="eval", oss_repo="nanopb/nanopb", oss_license="Zlib",
        oss_file="pb_encode.c", orig_symbol="pb_encode_svarint", abi="i32_outbuf_from_i64", build_c_unit=_nanopb_svarint,
        vec_a={"val": 75}, vec_b={"val": -75},
        branch_predicate="`if (value < 0) zigzagged = ~(((uint64_t)value & mask) << 1); else zigzagged = (uint64_t)value << 1;` maps positive `n -> 2n` and negative `-n -> 2n-1`.",
        counterfactual_delta="Negating `75` to `-75` switches from even zigzag `150` (`9601`) to odd zigzag `149` (`9501`).",
        trace_a="`75 >= 0` -> `zigzag = 150 = 0x96`: varint bytes `[(150 & 0x7f) | 0x80, 150 >> 7] = [0x96, 0x01]` (`9601`), len 2.",
        trace_b="`-75 < 0` -> `zigzag = 149 = 0x95`: varint bytes `[0x95, 0x01]` (`9501`), len 2.",
    ))

    # E2. nayuki/QR-Code-generator :: qrcodegen_isAlphanumeric
    def _qr_isalphanum():
        p = _repo_dir("nayuki/QR-Code-generator") / "c/qrcodegen.c"
        full = p.read_text(encoding="utf-8", errors="ignore")
        tbl = re.search(r'static const char \*ALPHANUMERIC_CHARSET = "[^"]+";', full)
        assert tbl, "ALPHANUMERIC_CHARSET not found"
        fn, fh = extract_c_function_verbatim("nayuki/QR-Code-generator", "c/qrcodegen.c", r"^bool qrcodegen_isAlphanumeric\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n#include <assert.h>\n\n"
            + tbl.group(0) + "\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const char *s) {\n    return qrcodegen_isAlphanumeric(s) ? 1 : 0;\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="qrcodegen-is-alphanumeric", split="eval", oss_repo="nayuki/QR-Code-generator", oss_license="MIT",
        oss_file="c/qrcodegen.c", orig_symbol="qrcodegen_isAlphanumeric", abi="i32_from_cstr", build_c_unit=_qr_isalphanum,
        vec_a={"s": "HELLO-123$"}, vec_b={"s": "HELLO-123a"},
        branch_predicate="`strchr(ALPHANUMERIC_CHARSET, *text) == NULL` returns `false` on any char outside `0-9A-Z $%*+-./:` (such as lowercase letters).",
        counterfactual_delta="Replacing `'$'` with lowercase `'a'` fails the QR alphanumeric table lookup, flipping `1` -> `0`.",
        trace_a="Every character in `\"HELLO-123$\"` belongs to QR alphanumeric set (`0-9A-Z $%*+-./:`), returning `1`.",
        trace_b="Lowercase `'a'` at index 9 is absent from `ALPHANUMERIC_CHARSET`, immediately returning `0`.",
    ))

    # E3. nayuki/QR-Code-generator :: reedSolomonMultiply
    def _qr_rs_mul():
        fn, fh = extract_c_function_verbatim("nayuki/QR-Code-generator", "c/qrcodegen.c", r"^testable uint8_t reedSolomonMultiply\([^;]+\)\s*\{")
        src = (
            "#include <stdint.h>\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "uint32_t fn_target(uint32_t a, uint32_t b) {\n    return (uint32_t)reedSolomonMultiply((uint8_t)a, (uint8_t)b);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="qrcodegen-rs-gf256-mul", split="eval", oss_repo="nayuki/QR-Code-generator", oss_license="MIT",
        oss_file="c/qrcodegen.c", orig_symbol="reedSolomonMultiply", abi="u32_from_u32_u32", build_c_unit=_qr_rs_mul,
        vec_a={"a": 0x57, "b": 0x83}, vec_b={"a": 0x57, "b": 0x82},
        branch_predicate="8-iteration GF(2^8) Russian-peasant loop reduces modulo `0x11D` and conditionally XORs `x` when `((y >> i) & 1) == 1`.",
        counterfactual_delta="Clearing bit 0 of `y` (`0x83` -> `0x82`) omits the final `z ^= 0x57`, flipping output by XOR `0x57`.",
        trace_a="Loop over bits 7..0 of `0x83` (`10000011`) accumulates `0x57 * 0x83` in GF(256) mod `0x11D`.",
        trace_b="With `y = 0x82` (`10000010`), iteration `i=0` skips `z ^= 0x57`, yielding `(result_A ^ 0x57)`.",
    ))

    # E4. nemequ/portable-snippets :: psnip_safe_int32_add (signed 32-bit overflow guard)
    def _psnip_safe_add():
        p = _repo_dir("nemequ/portable-snippets") / "safe-math/safe-math.h"
        fh = _sha256(f"nemequ/portable-snippets:safe-math/safe-math.h:{p.read_text(errors='ignore')}")
        inc = str(_repo_dir("nemequ/portable-snippets") / "safe-math")
        src = (
            "#include <stdint.h>\n"
            "#define PSNIP_SAFE_FORCE_PORTABLE 1\n"
            '#include "safe-math.h"\n\n'
            "int32_t fn_target(int32_t a, int32_t b, int32_t *out) {\n"
            "    return psnip_safe_int32_add(out, a, b) ? 1 : 0;\n"
            "}\n"
        )
        return src, fh, [inc]
    fams.append(Track2CFamily(
        slug="psnip-safe-int32-add-overflow", split="eval", oss_repo="nemequ/portable-snippets", oss_license="CC0",
        oss_file="safe-math/safe-math.h", orig_symbol="psnip_safe_int32_add", abi="i32_from_i32_i32_out_i32", build_c_unit=_psnip_safe_add,
        vec_a={"a": 2147483640, "b": 7}, vec_b={"a": 2147483640, "b": 8},
        branch_predicate="Overflow guard checks `(b > 0 && a > INT32_MAX - b)`: `2147483640 + 7 == INT32_MAX` succeeds (`1`), while `+ 8` overflows and returns `0`.",
        counterfactual_delta="Incrementing `b` from `7` to `8` crosses `INT32_MAX` (`2147483647`), flipping return `1` (out=`2147483647`) to `0` (out=`0`).",
        trace_a="`a = 2147483640 <= INT32_MAX - 7 = 2147483640`: safe add writes `*out = 2147483647` and returns `1`.",
        trace_b="`a = 2147483640 > INT32_MAX - 8 = 2147483639`: overflow check triggers, leaving `*out = 0` and returning `0`.",
    ))

    # E5. jedisct1/libhydrogen :: hydro_unpad (ISO/IEC 7816-4 constant-time unpad guard)
    def _hydro_unpad():
        fn, fh = extract_c_function_verbatim("jedisct1/libhydrogen", "impl/core.h", r"^int\nhydro_unpad\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <limits.h>\n"
            "#define hydro_optblocker_size ((size_t)0U)\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const uint8_t *buf, size_t len, size_t blk) {\n"
            + "    return (int32_t)hydro_unpad(buf, len, blk);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="libhydrogen-unpad-ct-guard", split="eval", oss_repo="jedisct1/libhydrogen", oss_license="ISC",
        oss_file="impl/core.h", orig_symbol="hydro_unpad", abi="i32_from_buf_len_size", build_c_unit=_hydro_unpad,
        vec_a={"buf_hex": "4142438000000000", "blk": 8}, vec_b={"buf_hex": "4142438000000001", "blk": 8},
        branch_predicate="Constant-time reverse scan verifies all trailing bytes after `0x80` are `0x00`; non-zero trailing byte sets `valid = 0` and returns `-1`.",
        counterfactual_delta="Flipping the last padding byte from `0x00` to `0x01` invalidates ISO 7816-4 padding, flipping return from `3` to `-1`.",
        trace_a="Block ends with `0x80 0x00 0x00 0x00 0x00` (5 valid padding bytes), returning unpadded length `8 - 5 = 3`.",
        trace_b="Last byte `0x01` is neither `0x00` nor `0x80` before marker, failing validation and returning `-1` (`0xffffffff`).",
    ))

    # E6. lloyd/yajl :: yajl_string_validate_utf8 (continuation byte guard)
    def _yajl_utf8():
        adv_def, _ = extract_c_macro_or_lines("lloyd/yajl", "src/yajl_encode.c", "#define ADV_PTR", 1)
        fn, fh = extract_c_function_verbatim("lloyd/yajl", "src/yajl_encode.c", r"^int yajl_string_validate_utf8\(")
        src = (
            "#include <stdint.h>\n#include <stddef.h>\n\n"
            + adv_def + "\n\n"
            + _make_static_inline(fn) + "\n\n"
            + "int32_t fn_target(const uint8_t *buf, size_t len) {\n"
            + "    return (int32_t)yajl_string_validate_utf8((const unsigned char *)buf, len);\n}\n"
        )
        return src, fh, []
    fams.append(Track2CFamily(
        slug="yajl-validate-utf8-cont", split="eval", oss_repo="lloyd/yajl", oss_license="ISC",
        oss_file="src/yajl_encode.c", orig_symbol="yajl_string_validate_utf8", abi="i32_from_buf_len", build_c_unit=_yajl_utf8,
        vec_a={"buf_hex": "e282ac"}, vec_b={"buf_hex": "e228ac"},
        branch_predicate="After 3-byte lead `0xE2` (`(*s >> 4) == 0x0e`), continuation byte 1 must satisfy `(b & 0xC0) == 0x80`; `0x28` fails and returns `0`.",
        counterfactual_delta="Changing byte 1 from `0x82` (valid continuation) to `0x28` (ASCII `'('`) flips valid UTF-8 (`1`) to invalid (`0`).",
        trace_a="`e2 82 ac` (`€`, U+20AC) has valid 3-byte lead `0xe2` and two `10xxxxxx` continuation bytes `0x82, 0xac` -> returns `1`.",
        trace_b="Byte 1 is `0x28` (`00101000`, top two bits `00 != 10`), failing the UTF-8 continuation guard -> returns `0`.",
    ))

    return fams


def _format_abi_input(abi: str, vec: dict[str, Any]) -> str:
    sig = ABI_INFO[abi]["c_sig"]
    return f"Function signature: `{sig}`\nInputs (JSON): `{json.dumps(vec, sort_keys=True)}`"


def build_track2_rows(split: str) -> list[dict[str, Any]]:
    """Build all Track 2 (`cf-source-vs-asm-o2-pairs`) rows for `train` or `eval`."""
    fams = _build_train_c_families() if split == "train" else _build_eval_c_families()
    rows: list[dict[str, Any]] = []

    for fam in fams:
        commit = _git_commit(fam.oss_repo)
        c_unit_src, file_hash, inc_dirs = fam.build_c_unit()
        asm_clean, inst_count, out_a, out_b, gdb_a, gdb_b = compile_and_verify_c_family(
            c_unit_src, fam.abi, fam.vec_a, fam.vec_b, inc_dirs
        )
        if _json_compact(out_a) == _json_compact(out_b):
            raise RuntimeError(f"Track 2 C family {fam.slug} did NOT diverge: A==B=={out_a}")

        # Strict anti-leakage check on emitted asm
        if len(fam.orig_symbol) >= 6 and fam.orig_symbol in asm_clean:
            raise RuntimeError(f"Asm leaked orig_symbol `{fam.orig_symbol}` in {fam.slug}!")

        family_id = f"w29a-t2-{fam.slug}"
        id_c_a = f"w29a::t2::{fam.slug}::c_source::a"
        id_c_b = f"w29a::t2::{fam.slug}::c_source::b"
        id_asm_a = f"w29a::t2::{fam.slug}::asm_o2::a"
        id_asm_b = f"w29a::t2::{fam.slug}::asm_o2::b"

        pair_c = f"w29a-pair::t2::{fam.slug}::c_source"
        pair_asm = f"w29a-pair::t2::{fam.slug}::asm_o2"

        variants = [
            ("c_source", "c", "A", id_c_a, id_c_b, id_asm_a, pair_c, fam.vec_a, out_a, gdb_a, fam.trace_a),
            ("c_source", "c", "B", id_c_b, id_c_a, id_asm_b, pair_c, fam.vec_b, out_b, gdb_b, fam.trace_b),
            ("asm_o2", "x86_64_asm", "A", id_asm_a, id_asm_b, id_c_a, pair_asm, fam.vec_a, out_a, gdb_a, fam.trace_a),
            ("asm_o2", "x86_64_asm", "B", id_asm_b, id_asm_a, id_c_b, pair_asm, fam.vec_b, out_b, gdb_b, fam.trace_b),
        ]

        output_keys_desc = ", ".join(f"`{k}`" for k in sorted(out_a.keys()))

        for rep, lang, var, rid, cf_partner, rep_partner, pid, vec, expected, gdb_chk, trace in variants:
            if rep == "c_source":
                sys_prompt = SYSTEM_PROMPT_C_SOURCE
                user_prompt = (
                    f"Execute the following C function (`fn_target`) on the concrete inputs below.\n\n"
                    f"### C Source (`{fam.oss_file}`, symbol `{fam.orig_symbol}`)\n"
                    f"```c\n{c_unit_src.strip()}\n```\n\n"
                    f"### Concrete Inputs\n"
                    f"{_format_abi_input(fam.abi, vec)}\n\n"
                    f"Output ONLY a flat JSON object with keys ({output_keys_desc}) inside a ```json ... ``` fence."
                )
                thinking = (
                    f"Representation: C source (variant {var}).\n"
                    f"Branch predicate: {fam.branch_predicate}\n"
                    f"Trace: {trace}\n"
                    f"Verified output: {_json_compact(expected)}"
                )
            else:
                sys_prompt = SYSTEM_PROMPT_ASM_O2
                user_prompt = (
                    f"Trace the following real GCC `-O2` Intel-syntax x86-64 assembly (`fn_target`) on the concrete System V AMD64 ABI inputs below.\n\n"
                    f"### x86-64 `-O2` Assembly (`fn_target`, {inst_count} instructions)\n"
                    f"```nasm\n{asm_clean}\n```\n\n"
                    f"### Concrete ABI Inputs\n"
                    f"{_format_abi_input(fam.abi, vec)}\n\n"
                    f"Output ONLY a flat JSON object with keys ({output_keys_desc}) inside a ```json ... ``` fence."
                )
                thinking = (
                    f"Representation: GCC -O2 x86-64 assembly (variant {var}, {inst_count} instructions).\n"
                    f"ABI entry registers verified by gdb: rdi={gdb_chk['entry_rdi']}, rsi={gdb_chk['entry_rsi']}, rdx={gdb_chk['entry_rdx']}.\n"
                    f"Branch predicate: {fam.branch_predicate}\n"
                    f"Trace: {trace}\n"
                    f"Live gdb exit register: eax={gdb_chk['exit_eax']} (rax={gdb_chk['exit_rax']}).\n"
                    f"Verified output: {_json_compact(expected)}"
                )

            ans_text = f"```json\n{json.dumps(expected, indent=2, sort_keys=True)}\n```"

            row = {
                "schema": "wave29a-counterfactual-triplets/v1",
                "id": rid,
                "split": split,
                "track": "cf-source-vs-asm-o2-pairs",
                "family": family_id,
                "language": lang,
                "pairId": pid,
                "counterfactualPartnerId": cf_partner,
                "representationPartnerId": rep_partner,
                "variant": var,
                "representation": rep,
                "sourceHash": file_hash,
                "taskHash": _sha256(f"{rid}\n{user_prompt}"),
                "split_component": fam.oss_repo.lower(),
                "verifier": {
                    "kind": "cf_source_vs_asm_o2",
                    "entrypoint": "tools/wave29a_counterfactual_triplets.py:verify_wave29a_prediction",
                },
                "task": {
                    "representation": rep,
                    "variant": var,
                    "abi": fam.abi,
                    "input": vec,
                    "expectedJson": expected,
                    "gdbCheckpoint": gdb_chk,
                    "branchPredicate": fam.branch_predicate,
                    "counterfactualDelta": fam.counterfactual_delta,
                },
                "metadata": {
                    "oss_repo": fam.oss_repo,
                    "oss_url": f"https://github.com/{fam.oss_repo}",
                    "oss_commit": commit,
                    "oss_license": fam.oss_license,
                    "oss_file": fam.oss_file,
                    "orig_symbol": fam.orig_symbol,
                    "realOss": True,
                    "nativeVerified": True,
                    "gdb_verified": True,
                    "gdb_checkpoint": gdb_chk,
                    "instruction_count": inst_count,
                    "gcc_flags": " ".join(GCC_ASM_FLAGS),
                    "pairId": pid,
                    "pair_id": pid,
                    "counterfactualPartnerId": cf_partner,
                    "representationPartnerId": rep_partner,
                    "familyId": family_id,
                    "variant": var,
                    "representation": rep,
                    "branchPredicate": fam.branch_predicate,
                    "counterfactualDelta": fam.counterfactual_delta,
                },
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": ans_text},
                        ],
                    },
                ],
            }
            rows.append(row)

    return rows


if __name__ == "__main__":
    tr = build_track2_rows("train")
    ev = build_track2_rows("eval")
    print(f"Track 2 OK: train={len(tr)} rows ({len(tr)//2} pairs), eval={len(ev)} rows ({len(ev)//2} pairs)")
