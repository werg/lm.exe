"""Automated Go, C, and JavaScript Library -> Deterministic JSON CLI Harness Builders.

Zero hand-curation: inspects exported pure functions directly from real permissive OSS
repositories and generates minimal deterministic JSON-stdio CLI harnesses verified live
inside Bubblewrap. Used by Assembly Line 2 (stripped ELF/WASI binaries) and Assembly Line 3
(no-crutch multi-file refactors).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .common import text_has_bug_comment


# ---------------------------------------------------------------------------
# 1. Go Pure Library -> Standalone `package main` JSON CLI Harness
# ---------------------------------------------------------------------------

_GO_FUNC_RE = re.compile(
    r"(?m)^func\s+([A-Z][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*([^\n{]+?)\s*\{"
)


def _parse_go_simple_sig(params_raw: str, ret_raw: str) -> tuple[str, str] | None:
    """Classify simple pure Go function signatures into (arg_kind, ret_kind)."""
    # Normalize params
    p = params_raw.strip()
    if not p:
        return None
    # Strip parameter names to types
    parts = [x.strip() for x in p.split(",") if x.strip()]
    types: list[str] = []
    # Handle Go grouped params like `a, b string`
    pending_names = 0
    for part in parts:
        toks = part.split()
        if len(toks) == 1:
            # Either a grouped name (waiting for type) or unnamed type
            if toks[0] in ("string", "[]byte", "int", "int64", "uint", "uint32", "uint64", "float64", "bool"):
                for _ in range(pending_names):
                    types.append(toks[0])
                pending_names = 0
                types.append(toks[0])
            else:
                pending_names += 1
        elif len(toks) == 2:
            t = toks[1]
            for _ in range(pending_names):
                types.append(t)
            pending_names = 0
            types.append(t)
        else:
            return None
    if pending_names > 0:
        return None

    arg_map = {
        ("string",): "s",
        ("[]byte",): "b",
        ("string", "string"): "ss",
        ("int",): "i",
        ("int64",): "i64",
        ("uint64",): "u64",
    }
    arg_kind = arg_map.get(tuple(types))
    if not arg_kind:
        return None

    r = ret_raw.strip()
    # Strip optional parentheses around return types (handle named returns poorly -> reject if spaces inside)
    if r.startswith("(") and r.endswith(")"):
        r_inner = [x.strip() for x in r[1:-1].split(",")]
        r_clean = []
        for item in r_inner:
            toks = item.split()
            r_clean.append(toks[-1] if len(toks) in (1, 2) else "")
        r_tuple = tuple(r_clean)
    else:
        r_tuple = (r,)

    ret_map = {
        ("string",): "val",
        ("bool",): "val",
        ("int",): "val",
        ("int64",): "val",
        ("uint",): "val",
        ("uint32",): "val",
        ("uint64",): "val",
        ("float64",): "val",
        ("[]string",): "val",
        ("[]byte",): "bytes",
        ("string", "error"): "val_err",
        ("bool", "error"): "val_err",
        ("int", "error"): "val_err",
        ("int64", "error"): "val_err",
        ("uint64", "error"): "val_err",
        ("float64", "error"): "val_err",
        ("[]string", "error"): "val_err",
        ("[]byte", "error"): "bytes_err",
    }
    ret_kind = ret_map.get(r_tuple)
    if not ret_kind:
        return None
    return arg_kind, ret_kind


def build_go_library_harness(repo_dir: Path, *, max_bytes: int = 65_000) -> dict[str, Any] | None:
    """Wrap a real permissive stdlib-only Go library package into a standalone `package main` JSON CLI.
    Note: ignores test-only `require` in go.mod (e.g. testify) by verifying non-test *.go files have 0 external imports.
    """
    go_files = sorted(
        p for p in repo_dir.glob("*.go")
        if p.is_file()
        and not p.name.endswith("_test.go")
        and not any(tag in p.name for tag in ("_windows", "_darwin", "_freebsd", "_plan9", "_js", "_asm", "_amd64", "_arm64", "_386"))
    )
    if not go_files or len(go_files) > 12:
        return None

    pkg_name: str | None = None
    src_files: dict[str, str] = {}
    ops: list[tuple[str, str, str]] = []  # (func_name, arg_kind, ret_kind)
    seen_funcs: set[str] = set()
    total_bytes = 0

    for gf in go_files:
        raw = gf.read_bytes()
        if text_has_bug_comment(raw) or b"\x00" in raw:
            return None
        txt = raw.decode("utf-8", errors="replace")
        # Reject third-party imports, unsafe/cgo, or init side effects
        if 'import "C"' in txt or re.search(r'"[a-zA-Z0-9_-]+\.[a-zA-Z0-9_.-]+/', txt):
            return None
        if "//go:embed" in txt:
            return None
        m_pkg = re.search(r"(?m)^package\s+([A-Za-z_][A-Za-z0-9_]*)\b", txt)
        if not m_pkg:
            continue
        pn = m_pkg.group(1)
        if pn == "main":
            return None  # Already handled by CLI finder
        if pkg_name is None:
            pkg_name = pn
        elif pn != pkg_name:
            continue

        # Rename package -> package main (strip build constraints so wasm/linux both compile)
        renamed = re.sub(r"(?m)^package\s+" + re.escape(pn) + r"\b", "package main", txt, count=1)
        renamed = re.sub(r"(?m)^//(?:go:build|\s*\+build).*\n?", "", renamed)
        total_bytes += len(renamed)
        src_files["lib_" + gf.name] = renamed

        for fm in _GO_FUNC_RE.finditer(txt):
            fn, pr, rr = fm.group(1), fm.group(2), fm.group(3)
            if fn in seen_funcs or fn in ("Main", "Init"):
                continue
            # Avoid functions likely touching filesystem/network/time
            low = fn.lower()
            if any(bad in low for bad in ("file", "read", "write", "open", "load", "save", "http", "dial", "listen", "serve", "rand", "random", "uuid", "now", "time", "sleep", "env", "exec", "cmd", "print", "log")):
                continue
            cls = _parse_go_simple_sig(pr, rr)
            if cls:
                seen_funcs.add(fn)
                ops.append((fn, cls[0], cls[1]))

    if not pkg_name or not ops or total_bytes > max_bytes or total_bytes < 200:
        return None

    ops = ops[:10]
    cases_code: list[str] = []
    need_strconv = False
    for fn, ak, rk in ops:
        if ak == "s":
            call_expr = f"{fn}(s)"
        elif ak == "b":
            call_expr = f"{fn}(raw)"
        elif ak == "ss":
            call_expr = f"{fn}(p1, p2)"
        elif ak == "i":
            need_strconv = True
            call_expr = f"{fn}(iv)"
        elif ak == "i64":
            need_strconv = True
            call_expr = f"{fn}(i64v)"
        elif ak == "u64":
            need_strconv = True
            call_expr = f"{fn}(u64v)"
        else:
            continue

        lines = [f'\tcase "{fn}":']
        if ak == "ss":
            lines.append('\t\tparts := strings.SplitN(s, "\\n", 2)')
            lines.append('\t\tp1, p2 := parts[0], ""')
            lines.append('\t\tif len(parts) > 1 { p2 = parts[1] }')
        elif ak == "i":
            lines.append('\t\tiv, perr := strconv.Atoi(strings.TrimSpace(s))')
            lines.append('\t\tif perr != nil { _emitErr(op, perr.Error()); return }')
        elif ak == "i64":
            lines.append('\t\ti64v, perr := strconv.ParseInt(strings.TrimSpace(s), 10, 64)')
            lines.append('\t\tif perr != nil { _emitErr(op, perr.Error()); return }')
        elif ak == "u64":
            lines.append('\t\tu64v, perr := strconv.ParseUint(strings.TrimSpace(s), 10, 64)')
            lines.append('\t\tif perr != nil { _emitErr(op, perr.Error()); return }')

        if rk == "val":
            lines.append(f"\t\t_emitOK(op, {call_expr})")
        elif rk == "bytes":
            lines.append(f"\t\t_emitOK(op, string({call_expr}))")
        elif rk == "val_err":
            lines.append(f"\t\tv, err := {call_expr}")
            lines.append('\t\tif err != nil { _emitErr(op, err.Error()); return }')
            lines.append('\t\t_emitOK(op, v)')
        elif rk == "bytes_err":
            lines.append(f"\t\tv, err := {call_expr}")
            lines.append('\t\tif err != nil { _emitErr(op, err.Error()); return }')
            lines.append('\t\t_emitOK(op, string(v))')
        cases_code.append("\n".join(lines))

    imports = ['"encoding/json"', '"fmt"', '"io"', '"os"', '"strings"']
    if need_strconv:
        imports.append('"strconv"')

    harness_go = (
        "package main\n\n"
        "import (\n" + "\n".join(f"\t{im}" for im in sorted(imports)) + "\n)\n\n"
        "func _emitOK(op string, val any) {\n"
        '\tb, err := json.Marshal(map[string]any{"ok": true, "op": op, "result": val})\n'
        "\tif err != nil { os.Exit(3) }\n"
        "\tfmt.Println(string(b))\n"
        "}\n\n"
        "func _emitErr(op, msg string) {\n"
        '\tb, _ := json.Marshal(map[string]any{"ok": false, "op": op, "error": msg})\n'
        "\tfmt.Println(string(b))\n"
        "\tos.Exit(1)\n"
        "}\n\n"
        "func main() {\n"
        '\tif len(os.Args) < 2 || os.Args[1] == "-h" || os.Args[1] == "--help" {\n'
        f'\t\tfmt.Println("Usage: prog <op> (ops: {", ".join(fn for fn, _, _ in ops)})")\n'
        "\t\treturn\n"
        "\t}\n"
        "\top := os.Args[1]\n"
        "\traw, _ := io.ReadAll(os.Stdin)\n"
        '\ts := strings.TrimSuffix(string(raw), "\\n")\n'
        "\t_ = raw\n"
        "\t_ = s\n"
        "\tswitch op {\n"
        + "\n".join(cases_code)
        + '\n\tdefault:\n\t\t_emitErr(op, "unknown_op")\n\t}\n}\n'
    )

    src_files["harness_main.go"] = harness_go
    return {
        "name": f"{pkg_name}_cli",
        "language": "go",
        "entry": "harness_main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "source_files": src_files,
        "ops": [fn for fn, _, _ in ops],
        "op_specs": ops,
        "is_harness": True,
    }


# ---------------------------------------------------------------------------
# 2. C Pure Library -> Standalone Static JSON CLI Harness
# ---------------------------------------------------------------------------

_C_PROTO_RE = re.compile(
    r"(?m)^\s*(?:extern\s+)?(uint32_t|uint64_t|int32_t|int64_t|int|long|size_t|double|bool)\s+"
    r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^;{}()]*)\)\s*;"
)


def _classify_c_params(params: str) -> str | None:
    p = " ".join(params.split())
    parts = [x.strip() for x in p.split(",") if x.strip()]
    if len(parts) == 1:
        t0 = parts[0]
        if re.search(r"\bconst\s+char\s*\*", t0):
            return "cstr"
    elif len(parts) == 2:
        t0, t1 = parts[0], parts[1]
        if re.search(r"\bconst\s+(?:char|uint8_t|unsigned\s+char|void)\s*\*", t0) and re.search(r"\b(?:size_t|int|unsigned|uint32_t|long)\b", t1):
            if "void" in t0:
                return "void_len"
            if "uint8_t" in t0 or "unsigned char" in t0:
                return "u8_len"
            return "cstr_len"
        if re.search(r"\bconst\s+char\s*\*", t0) and re.search(r"\bconst\s+char\s*\*", t1):
            return "cstr_cstr"
    return None


def build_c_library_harness(repo_dir: Path, *, max_bytes: int = 65_000) -> dict[str, Any] | None:
    """Wrap a real permissive self-contained C library (.c + .h) into a static JSON CLI harness."""
    c_files = sorted(
        p for p in repo_dir.glob("*.c")
        if p.is_file() and "test" not in p.name.lower() and "bench" not in p.name.lower() and "example" not in p.name.lower()
    )
    h_files = sorted(
        p for p in repo_dir.glob("*.h")
        if p.is_file() and "test" not in p.name.lower()
    )
    if not c_files or not h_files or len(c_files) > 6 or len(h_files) > 6:
        return None

    # Skip if any .c already defines main(
    src_files: dict[str, str] = {}
    total_bytes = 0
    for fp in [*c_files, *h_files]:
        raw = fp.read_bytes()
        if text_has_bug_comment(raw) or b"\x00" in raw:
            return None
        txt = raw.decode("utf-8", errors="replace")
        if fp.suffix == ".c" and re.search(r"\bmain\s*\(", txt):
            return None
        total_bytes += len(raw)
        src_files[fp.name] = txt

    if total_bytes > max_bytes or total_bytes < 250:
        return None

    ops: list[tuple[str, str, str, str]] = []  # (fn, ret_type, param_kind, header_name)
    seen: set[str] = set()
    for hf in h_files:
        txt = src_files[hf.name]
        for m in _C_PROTO_RE.finditer(txt):
            rt, fn, params = m.group(1), m.group(2), m.group(3)
            if fn in seen or fn.startswith("_"):
                continue
            low = fn.lower()
            if any(bad in low for bad in ("file", "open", "close", "free", "init", "destroy", "print", "dump", "rand", "time", "sleep")):
                continue
            pk = _classify_c_params(params)
            if pk:
                seen.add(fn)
                ops.append((fn, rt, pk, hf.name))

    if not ops:
        return None
    ops = ops[:8]

    inc_headers = sorted({h for _, _, _, h in ops})
    branches: list[str] = []
    for fn, rt, pk, _h in ops:
        if pk == "cstr":
            call = f"{fn}(buf)"
        elif pk == "cstr_len":
            call = f"{fn}(buf, len)"
        elif pk == "u8_len":
            call = f"{fn}((const uint8_t *)buf, len)"
        elif pk == "void_len":
            call = f"{fn}((const void *)buf, len)"
        elif pk == "cstr_cstr":
            call = f"{fn}(p1, p2)"
        else:
            continue

        if rt == "double":
            fmt = 'printf("{\\"ok\\":true,\\"op\\":\\"%s\\",\\"result\\":%.6f}\\n", op, (double)res);'
        elif rt == "bool":
            fmt = 'printf("{\\"ok\\":true,\\"op\\":\\"%s\\",\\"result\\":%s}\\n", op, res ? "true" : "false");'
        elif rt in ("uint64_t", "size_t"):
            fmt = 'printf("{\\"ok\\":true,\\"op\\":\\"%s\\",\\"result\\":%llu}\\n", op, (unsigned long long)res);'
        elif rt == "uint32_t":
            fmt = 'printf("{\\"ok\\":true,\\"op\\":\\"%s\\",\\"result\\":%u}\\n", op, (unsigned int)res);'
        else:
            fmt = 'printf("{\\"ok\\":true,\\"op\\":\\"%s\\",\\"result\\":%lld}\\n", op, (long long)res);'

        setup = ""
        if pk == "cstr_cstr":
            setup = (
                '        char *nl = strchr(buf, \'\\n\');\n'
                '        const char *p1 = buf;\n'
                '        const char *p2 = "";\n'
                '        if (nl) { *nl = \'\\0\'; p2 = nl + 1; }\n'
            )
        branches.append(
            f'    if (strcmp(op, "{fn}") == 0) {{\n'
            + setup
            + f"        {rt} res = {call};\n"
            + f"        {fmt}\n"
            + "        return 0;\n"
            + "    }"
        )

    harness_c = (
        "#include <stdbool.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        + "".join(f'#include "{h}"\n' for h in inc_headers)
        + "\nint main(int argc, char **argv) {\n"
        '    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {\n'
        f'        printf("Usage: prog <op> (ops: {", ".join(o[0] for o in ops)})\\n");\n'
        "        return 0;\n"
        "    }\n"
        "    const char *op = argv[1];\n"
        "    static char buf[65536];\n"
        "    size_t len = fread(buf, 1, sizeof(buf) - 1, stdin);\n"
        "    buf[len] = '\\0';\n"
        "    if (len > 0 && buf[len - 1] == '\\n') { buf[--len] = '\\0'; }\n"
        + "\n".join(branches)
        + '\n    printf("{\\"ok\\":false,\\"op\\":\\"%s\\",\\"error\\":\\"unknown_op\\"}\\n", op);\n'
        "    return 1;\n"
        "}\n"
    )

    src_files["harness_main.c"] = harness_c
    build_cmd = [
        "/usr/bin/cc", "-O2", "-std=gnu11", "-static", "-I.", "-o", "/out/program",
        "harness_main.c", *[p.name for p in c_files], "-lm",
    ]
    return {
        "name": f"{c_files[0].stem}_cli",
        "language": "c",
        "entry": "harness_main.c",
        "build_cmd": build_cmd,
        "source_files": src_files,
        "ops": [o[0] for o in ops],
        "op_specs": ops,
        "is_harness": True,
    }


def make_harness_fuzz_cases(ops: list[str]) -> list[dict[str, Any]]:
    """Build diverse (op, stdin) fuzz cases tailored specifically to multi-op library harnesses."""
    from .common import b64_bytes

    payloads = [
        b"",
        b"hello world",
        b"Hello_World-123",
        b"foo bar baz\nalpha beta",
        b"0",
        b"42",
        b"12345",
        b"-7",
        b'{"a":1,"b":[2,3]}',
        b"https://example.org/path?x=1&y=2",
        b"   spaces   around   ",
        "café naïve".encode("utf-8"),
        b"a,b,c,d",
        b"48656c6c6f",
    ]
    out: list[dict[str, Any]] = []
    for op in ops[:8]:
        for pl in payloads:
            out.append({"argv": [op], "stdin": b64_bytes(pl)})
    return out
