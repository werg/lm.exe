"""Track 3: Batch Automated Opaque Stripped Binaries Miner (`opaque_stripped_binaries`).

Target: 48-55 verified tasks (~38-44 train + ~10-11 dev), all unique permissive OSS repos!
Sub-pipelines:
  - 3A: Real-OSS Go CLIs & pure-stdlib libraries compiled to WASI WASM
        (`GOOS=wasip1 GOARCH=wasm go build -ldflags="-s -w"` + `wasm-strip`)
  - 3B: Real-OSS C & C++ CLIs & small libraries compiled to Native x86-64 ELF
        (`gcc/g++ -O2 -static` + `strip --strip-all`)
  - 3C: Real-OSS Go CLIs & pure-stdlib libraries compiled to Native x86-64 ELF
        (`CGO_ENABLED=0 go build -ldflags="-s -w"` + `strip --strip-all`)

Strict guarantees:
  - ZERO source code files in `src://` (`src://bin/<prog>` + `src://LICENSE` only!)
  - Verified stripped via `file` + `nm` (ELF) and `wasm-objdump -h` (WASM)
  - Ground truth `private_cases` recorded DIRECTLY from executing the ACTUAL stripped binary
  - Graded in `NoCrutchTransformEnv` (`public_cases: []`) with live differential self-test
    (`scratch://probe.py` + `scratch://self_test.py`) + catch-and-fix drafts on ~35% of tasks!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from tinker_js.likelihood_opsd_rl import detect_repetition_loop

from .common import (
    EMPTY_WORLD_SHA256,
    LINEAGE,
    OUT_DIR,
    b64_bytes,
    ensure_oss_repo,
    find_license_text,
    format_write_files,
    has_bug_comment,
    make_tempdir,
    normalize_repo_url,
    parallel_map_fault_tolerant,
    verify_stripped_binary_workspace,
    write_workspace_tar_gz,
)

TRACK = "opaque_stripped_binaries"

_WASI_RUNNER_JS = (
    "import fs from 'node:fs';\n"
    "import { WASI } from 'node:wasi';\n"
    "const wasmPath = process.argv[2];\n"
    "const progArgs = [wasmPath, ...process.argv.slice(3)];\n"
    "const wasi = new WASI({ version: 'preview1', args: progArgs });\n"
    "const mod = await WebAssembly.compile(fs.readFileSync(wasmPath));\n"
    "const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());\n"
    "wasi.start(inst);\n"
)

_GO_SKIP_SUFFIXES = (
    "_test.go", "_windows.go", "_darwin.go", "_freebsd.go", "_openbsd.go", "_netbsd.go",
    "_plan9.go", "_solaris.go", "_aix.go", "_js.go", "_appengine.go", "_asm.go",
    "_arm.go", "_arm64.go", "_386.go", "_ppc64.go", "_ppc64le.go", "_s390x.go",
    "_mips.go", "_riscv64.go", "_loong64.go", "_amd64.go",
)

_GO_FORBIDDEN_IMPORTS = (
    "net/http", "net", "os/exec", "syscall", "runtime/cgo", "plugin", "os/signal",
)

_GO_FUNC_RE = re.compile(
    r"^func\s+([A-Z][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*([^{\n]*)\{",
    re.MULTILINE,
)

_C_FUNC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("u32_ptr_len", re.compile(r"\b(?:uint32_t|unsigned\s+int|unsigned\s+long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z_0-9]*\s*,\s*(?:size_t|int|unsigned\s+int|uint32_t|long)\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("u64_ptr_len", re.compile(r"\b(?:uint64_t|unsigned\s+long\s+long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+(?:void|char|uint8_t|unsigned\s+char)\s*\*\s*[a-zA-Z_0-9]*\s*,\s*(?:size_t|int|unsigned\s+int|uint64_t|long)\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("u32_str", re.compile(r"\b(?:uint32_t|unsigned\s+int|int|size_t|long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("int_str_str", re.compile(r"\b(?:int|size_t|ssize_t|long)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*,\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
    ("dbl_str", re.compile(r"\bdouble\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*const\s+char\s*\*\s*[a-zA-Z_0-9]*\s*\)\s*[;{]")),
]

_STRING_SAMPLES = [
    "Hello, World!",
    "frontier_realism_v2_systems",
    "HTTPServerURLParser2026",
    "  leading and   trailing   spaces  ",
    "alpha-beta_gamma.delta/epsilon",
    "1234567890",
    "https://example.com/api/v2/items?q=hello&page=3",
    "1.2.3-beta.1",
    '{"name":"alice","count":42,"ok":true}',
    "a,b,c\n1,2,3\n",
    "#ff8800",
    "The quick brown fox jumps over the lazy dog",
    "",
]

_PAIR_SAMPLES = [
    ("kitten", "sitting"),
    ("hello_world", "hello_world"),
    ("foo/bar/*.go", "foo/bar/main.go"),
    ("abcdef", "azced"),
    ("alpha-beta", "alpha-gamma"),
    ("prefix_test", "prefix"),
    ("2026-12-06", "2026-12-07"),
    ("a,b,c", ","),
    ("", "nonempty"),
]

_INT_SAMPLES = [0, 1, 7, 42, 128, 1024, 65535, 999999]


def _slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:36]


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text).get("is_loop"))


def _extract_go_imports(src: str) -> list[str]:
    imports: list[str] = []
    for m in re.finditer(r'import\s+(?:[A-Za-z0-9_.]+\s+)?"([^"]+)"', src):
        imports.append(m.group(1))
    for blk in re.finditer(r"import\s*\((.*?)\)", src, re.DOTALL):
        for m in re.finditer(r'"([^"]+)"', blk.group(1)):
            imports.append(m.group(1))
    return imports


def _normalize_go_return(ret_raw: str) -> str:
    """Normalize Go return signature, stripping optional named return identifiers."""
    ret = re.sub(r"\s+", " ", ret_raw).strip()
    if not ret:
        return ""
    if ret.startswith("(") and ret.endswith(")"):
        inner = ret[1:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        types: list[str] = []
        for p in parts:
            toks = p.split()
            if len(toks) == 1:
                types.append(toks[0])
            elif len(toks) == 2:
                types.append(toks[1])
            else:
                return ""
        if len(types) == 1:
            return types[0]
        return "(" + ", ".join(types) + ")"
    return ret


def _parse_go_pure_funcs(src: str) -> list[tuple[str, str]]:
    """Return list of (func_name, kind) for clean pure exported Go functions (supports named returns & error pairs)."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _GO_FUNC_RE.finditer(src):
        fname, params_raw, ret_raw = m.group(1), m.group(2).strip(), m.group(3).strip()
        if fname in seen or fname.startswith(("New", "Must", "Init", "Set", "Register", "Benchmark", "Test", "Example", "Main", "Open", "Close", "Read", "Write")):
            continue
        if "[" in fname or "..." in params_raw or "*" in params_raw or "func(" in params_raw or "interface" in params_raw or "io." in params_raw or "context." in params_raw:
            continue
        params = [p.strip() for p in params_raw.split(",") if p.strip()]
        ptypes: list[str] = []
        ok = True
        for p in params:
            toks = p.split()
            if len(toks) == 1:
                ptypes.append("__SHARED__")
            elif len(toks) == 2:
                ptypes.append(toks[1])
            else:
                ok = False
                break
        if not ok or not ptypes:
            continue
        for i in range(len(ptypes) - 2, -1, -1):
            if ptypes[i] == "__SHARED__":
                ptypes[i] = ptypes[i + 1]
        if "__SHARED__" in ptypes:
            continue

        ret = _normalize_go_return(ret_raw)
        if not ret or "*" in ret or "func(" in ret or "chan " in ret:
            continue

        kind: str | None = None
        if ptypes == ["string"]:
            ret_map = {
                "string": "s_s",
                "(string, error)": "s_se",
                "bool": "s_b",
                "(bool, error)": "s_be",
                "int": "s_i",
                "(int, error)": "s_ie",
                "int64": "s_i64",
                "(int64, error)": "s_i64e",
                "uint32": "s_u32",
                "uint64": "s_u64",
                "(uint64, error)": "s_u64e",
                "float64": "s_f64",
                "(float64, error)": "s_f64e",
                "[]byte": "s_bytes",
                "([]byte, error)": "s_bytese",
                "[]string": "s_ss",
                "([]string, error)": "s_sse",
                "any": "s_any",
                "(any, error)": "s_anye",
                "interface{}": "s_any",
                "(interface{}, error)": "s_anye",
            }
            kind = ret_map.get(ret)
        elif ptypes == ["[]byte"]:
            ret_map = {
                "[]byte": "b_b",
                "([]byte, error)": "b_be",
                "string": "b_s",
                "(string, error)": "b_se",
                "uint32": "b_u32",
                "uint64": "b_u64",
                "int": "b_i",
                "bool": "b_bbool",
                "any": "b_any",
                "(any, error)": "b_anye",
                "interface{}": "b_any",
                "(interface{}, error)": "b_anye",
            }
            kind = ret_map.get(ret)
        elif ptypes == ["string", "string"]:
            ret_map = {
                "string": "ss_s",
                "(string, error)": "ss_se",
                "bool": "ss_b",
                "(bool, error)": "ss_be",
                "int": "ss_i",
                "(int, error)": "ss_ie",
                "float64": "ss_f",
                "[]string": "ss_ss",
            }
            kind = ret_map.get(ret)
        elif ptypes == ["int"]:
            if ret == "string":
                kind = "i_s"
            elif ret == "int":
                kind = "i_i"
            elif ret == "bool":
                kind = "i_b"
        elif ptypes == ["int64"] and ret == "string":
            kind = "i64_s"
        elif ptypes == ["uint64"] and ret == "string":
            kind = "u64_s"
        elif ptypes == ["uint32"] and ret == "string":
            kind = "u32_s"

        if kind:
            seen.add(fname)
            found.append((fname, kind))
    return found


def load_go_package_sources(
    repo_dir: Path,
    *,
    max_files: int = 12,
    max_bytes: int = 55_000,
    allow_main: bool = False,
) -> tuple[str, dict[str, str]] | None:
    """Find a clean pure-stdlib Go package in repo_dir (root or clean immediate subdir)."""
    cand_dirs = [repo_dir]
    for sub in sorted(repo_dir.iterdir()):
        if sub.is_dir() and not sub.name.startswith((".", "_", "test", "example", "bench", "doc", "vendor", "cmd")):
            cand_dirs.append(sub)

    for sd in cand_dirs:
        go_files: dict[str, str] = {}
        pkg_name: str | None = None
        total_bytes = 0
        bad = False
        for p in sorted(sd.glob("*.go")):
            if not p.is_file() or p.is_symlink():
                continue
            if any(p.name.endswith(sfx) for sfx in _GO_SKIP_SUFFIXES):
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            if has_bug_comment(txt) or has_rep_loop(txt):
                bad = True
                break
            head = "\n".join(txt.splitlines()[:14])
            if "//go:build ignore" in head or "// +build ignore" in head or 'import "C"' in txt:
                continue
            imps = _extract_go_imports(txt)
            if any("." in imp for imp in imps) or any(imp in _GO_FORBIDDEN_IMPORTS for imp in imps):
                bad = True
                break
            m = re.search(r"^\s*package\s+([a-zA-Z_][a-zA-Z0-9_]*)", txt, re.MULTILINE)
            if not m:
                continue
            if pkg_name is None:
                pkg_name = m.group(1)
            elif m.group(1) != pkg_name:
                continue
            go_files[p.name] = txt
            total_bytes += len(txt.encode("utf-8"))
        if bad or not go_files or not pkg_name:
            continue
        if not allow_main and pkg_name == "main":
            continue
        if len(go_files) <= max_files and 350 <= total_bytes <= max_bytes:
            return pkg_name, go_files
    return None


def _go_driver_for_funcs(funcs: list[tuple[str, str]], *, buggy: bool = False) -> str:
    cases_code: list[str] = []
    need_hex = False
    for idx, (fname, kind) in enumerate(funcs):
        if kind in ("s_s", "s_b", "s_i", "s_i64", "s_u32", "s_u64", "s_f64", "s_ss", "s_any"):
            body = f'out["val"] = {fname}(req.A)'
        elif kind in ("s_se", "s_be", "s_ie", "s_i64e", "s_u64e", "s_f64e", "s_sse", "s_anye"):
            body = f'v, err := {fname}(req.A)\n\t\tif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind == "s_bytes":
            need_hex = True
            body = f'out["hex"] = hex.EncodeToString({fname}(req.A))'
        elif kind == "s_bytese":
            need_hex = True
            body = f'v, err := {fname}(req.A)\n\t\tif err != nil {{ out["err"] = err.Error() }} else {{ out["hex"] = hex.EncodeToString(v) }}'
        elif kind == "b_b":
            need_hex = True
            body = f'out["hex"] = hex.EncodeToString({fname}([]byte(req.A)))'
        elif kind == "b_be":
            need_hex = True
            body = f'v, err := {fname}([]byte(req.A))\n\t\tif err != nil {{ out["err"] = err.Error() }} else {{ out["hex"] = hex.EncodeToString(v) }}'
        elif kind in ("b_s", "b_u32", "b_u64", "b_i", "b_bbool", "b_any"):
            body = f'out["val"] = {fname}([]byte(req.A))'
        elif kind in ("b_se", "b_anye"):
            body = f'v, err := {fname}([]byte(req.A))\n\t\tif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind in ("ss_s", "ss_b", "ss_i", "ss_f", "ss_ss"):
            body = f'out["val"] = {fname}(req.A, req.B)'
        elif kind in ("ss_se", "ss_be", "ss_ie"):
            body = f'v, err := {fname}(req.A, req.B)\n\t\tif err != nil {{ out["err"] = err.Error() }} else {{ out["val"] = v }}'
        elif kind in ("i_s", "i_i", "i_b"):
            body = f'out["val"] = {fname}(req.N)'
        elif kind == "i64_s":
            body = f'out["val"] = {fname}(int64(req.N))'
        elif kind == "u64_s":
            body = f'out["val"] = {fname}(uint64(req.N))'
        elif kind == "u32_s":
            body = f'out["val"] = {fname}(uint32(req.N))'
        else:
            continue

        if buggy and idx == 0:
            if kind in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s"):
                body = 'if req.N == 0 { out["val"] = "ZERO_DRAFT" } else {\n\t\t\t' + body + "\n\t\t}"
            else:
                body = 'if len(req.A) == 0 { out["val"] = "EMPTY_DRAFT" } else {\n\t\t\t' + body + "\n\t\t}"
        cases_code.append(f'\tcase "{fname}":\n\t\t{body}')

    hex_imp = '\t"encoding/hex"\n' if need_hex else ""
    return (
        "package main\n\n"
        "import (\n"
        f"{hex_imp}"
        '\t"encoding/json"\n'
        '\t"os"\n'
        ")\n\n"
        "type cliReq struct {\n"
        '\tOp string `json:"op"`\n'
        '\tA  string `json:"a"`\n'
        '\tB  string `json:"b"`\n'
        '\tN  int    `json:"n"`\n'
        "}\n\n"
        "func main() {\n"
        "\tvar req cliReq\n"
        "\tif err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {\n"
        "\t\tos.Exit(2)\n"
        "\t}\n"
        '\tout := map[string]any{"op": req.Op}\n'
        "\tswitch req.Op {\n"
        + "\n".join(cases_code)
        + '\n\tdefault:\n\t\tout["err"] = "unknown_op"\n'
        "\t}\n"
        "\t_ = json.NewEncoder(os.Stdout).Encode(out)\n"
        "}\n"
    )


def _build_go_cases_for_funcs(funcs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for f_idx, (fname, kind) in enumerate(funcs):
        if kind.startswith("ss_"):
            for a, b in _PAIR_SAMPLES[:5]:
                cases.append({"argv": [], "stdin": json.dumps({"op": fname, "a": a, "b": b}).encode()})
        elif kind in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s"):
            for n in _INT_SAMPLES[:5]:
                cases.append({"argv": [], "stdin": json.dumps({"op": fname, "n": n}).encode()})
        else:
            samples = _STRING_SAMPLES[:6] if f_idx == 0 else _STRING_SAMPLES[5:11]
            for s in samples:
                cases.append({"argv": [], "stdin": json.dumps({"op": fname, "a": s}).encode()})
    f0, k0 = funcs[0]
    if k0 in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s"):
        cases.append({"argv": [], "stdin": json.dumps({"op": f0, "n": 0}).encode()})
    elif k0.startswith("ss_"):
        cases.append({"argv": [], "stdin": json.dumps({"op": f0, "a": "", "b": "edge"}).encode()})
    else:
        cases.append({"argv": [], "stdin": json.dumps({"op": f0, "a": ""}).encode()})
    # Deduplicate by stdin while keeping up to 10 diverse inputs
    dedup: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    for c in cases:
        if c["stdin"] not in seen:
            seen.add(c["stdin"])
            dedup.append(c)
    return dedup[:10]


def _run_stripped_binary_once(bin_path: Path, bin_kind: str, argv: list[str], stdin_b: bytes, runner_js: Path | None) -> tuple[int, bytes, bytes]:
    if bin_kind == "wasm":
        assert runner_js is not None
        proc = subprocess.run(
            ["node", "--no-warnings", str(runner_js), str(bin_path), *argv],
            input=stdin_b,
            capture_output=True,
            timeout=10,
        )
    else:
        proc = subprocess.run(
            [str(bin_path), *argv],
            input=stdin_b,
            capture_output=True,
            timeout=10,
        )
    return proc.returncode, proc.stdout, proc.stderr


def _observe_stripped_binary(
    bin_bytes: bytes,
    bin_kind: str,
    cases_in: list[dict[str, Any]],
    *,
    stdout_codec: str | None = "json",
) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Run the ACTUAL stripped ELF or WASI WASM binary TWICE to confirm determinism and record ground truth."""
    out_cases: list[dict[str, Any]] = []
    used_stdins: list[bytes] = []
    distinct_outs: set[bytes] = set()
    with make_tempdir("fr2_bin_obs_") as td:
        root = Path(td)
        bp = root / ("target.wasm" if bin_kind == "wasm" else "target_bin")
        bp.write_bytes(bin_bytes)
        bp.chmod(0o755)
        rp: Path | None = None
        if bin_kind == "wasm":
            rp = root / "run.mjs"
            rp.write_text(_WASI_RUNNER_JS, encoding="utf-8")

        for ci in cases_in:
            argv = [str(a) for a in ci.get("argv", [])]
            stdin_b = ci.get("stdin", b"")
            try:
                rc1, out1, err1 = _run_stripped_binary_once(bp, bin_kind, argv, stdin_b, rp)
            except Exception:
                continue
            if rc1 != 0 or not out1.strip() or len(out1) > 8192:
                continue
            rc2, out2, err2 = _run_stripped_binary_once(bp, bin_kind, argv, stdin_b, rp)
            if rc2 != rc1 or out2 != out1 or err2 != err1:
                raise RuntimeError("Non-deterministic stripped binary output")
            if stdout_codec == "json":
                try:
                    parsed = json.loads(out1.decode("utf-8"))
                    # Reject all-error responses if we want real outputs
                    if isinstance(parsed, dict) and parsed.get("err") and "val" not in parsed and "hex" not in parsed:
                        # Still allow at most 1 error case (e.g. empty edge case), don't count as main output
                        pass
                except Exception:
                    continue
            distinct_outs.add(out1)
            used_stdins.append(stdin_b)
            case: dict[str, Any] = {
                "argv": argv,
                "stdin": b64_bytes(stdin_b),
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(out1),
                    "stderr": b64_bytes(err1),
                    "world_sha256": EMPTY_WORLD_SHA256,
                },
            }
            if stdout_codec:
                case["stdout_codec"] = stdout_codec
            out_cases.append(case)
            if len(out_cases) >= 8:
                break

    if len(out_cases) < 5 or len(distinct_outs) < 2:
        raise RuntimeError(f"Insufficient diverse deterministic cases (cases={len(out_cases)}, distinct={len(distinct_outs)})")
    return out_cases, used_stdins


def _make_probe_script(bin_rel: str, bin_kind: str, sample_inputs: list[bytes]) -> str:
    samples_repr = repr([s.decode("utf-8", errors="replace") for s in sample_inputs[:3]])
    if bin_kind == "wasm":
        return (
            "import pathlib, subprocess, tempfile\n"
            f'BIN = pathlib.Path("/workspace/src/{bin_rel}")\n'
            'print("file:", subprocess.check_output(["file", str(BIN)], text=True).strip())\n'
            'hdr = subprocess.check_output(["wasm-objdump", "-h", str(BIN)], text=True)\n'
            'print("wasm_sections:", len(hdr.splitlines()))\n'
            f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
            "with tempfile.NamedTemporaryFile('w', suffix='.mjs', dir='/tmp', delete=False) as tf:\n"
            "    tf.write(WASI_JS)\n"
            "    runner = tf.name\n"
            f"for idx, s in enumerate({samples_repr}):\n"
            "    r = subprocess.run(['node', '--no-warnings', runner, str(BIN)], input=s.encode(), capture_output=True, timeout=8)\n"
            "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
            "    print(f'probe[{idx}]:', r.stdout.decode(errors='replace').strip()[:160])\n"
            'print("PROBE_OK")\n'
        )
    return (
        "import pathlib, subprocess\n"
        f'BIN = pathlib.Path("/workspace/src/{bin_rel}")\n'
        'print("file:", subprocess.check_output(["file", str(BIN)], text=True).strip())\n'
        'nm = subprocess.run(["nm", str(BIN)], capture_output=True, text=True)\n'
        'print("nm_rc:", nm.returncode, (nm.stdout + nm.stderr).strip()[:120])\n'
        f"for idx, s in enumerate({samples_repr}):\n"
        "    r = subprocess.run([str(BIN)], input=s.encode(), capture_output=True, timeout=8)\n"
        "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
        "    print(f'probe[{idx}]:', r.stdout.decode(errors='replace').strip()[:160])\n"
        'print("PROBE_OK")\n'
    )


def _make_diff_self_test_script(
    bin_rel: str,
    bin_kind: str,
    build_cmd_inside_selftest: list[str],
    probe_inputs: list[bytes],
    stdout_codec: str | None,
) -> str:
    samples_repr = repr([s.decode("utf-8", errors="replace") for s in probe_inputs[:6]])
    cmp_code = (
        "    assert json.loads(ref.stdout.decode()) == json.loads(cand.stdout.decode()), "
        "f'mismatch on case {idx}: ref={ref.stdout!r} cand={cand.stdout!r}'\n"
        if stdout_codec == "json"
        else "    assert ref.stdout == cand.stdout, f'mismatch on case {idx}: ref={ref.stdout!r} cand={cand.stdout!r}'\n"
    )
    if bin_kind == "wasm":
        ref_setup = (
            f"WASI_JS = {_WASI_RUNNER_JS!r}\n"
            "runner = pathlib.Path('/tmp/wasi_run.mjs')\n"
            "runner.write_text(WASI_JS, encoding='utf-8')\n"
            "def run_ref(inp: bytes):\n"
            "    return subprocess.run(['node', '--no-warnings', str(runner), str(BIN)], input=inp, capture_output=True, timeout=8)\n"
        )
    else:
        ref_setup = (
            "def run_ref(inp: bytes):\n"
            "    return subprocess.run([str(BIN)], input=inp, capture_output=True, timeout=8)\n"
        )
    return (
        "import json, os, pathlib, shutil, subprocess\n"
        f'BIN = pathlib.Path("/workspace/src/{bin_rel}")\n'
        'WORK = pathlib.Path("/tmp/dst_build")\n'
        "if WORK.exists():\n"
        "    shutil.rmtree(WORK)\n"
        'shutil.copytree("/workspace/dst", WORK)\n'
        "env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0'}\n"
        f"b = subprocess.run({build_cmd_inside_selftest!r}, cwd=WORK, env=env, capture_output=True, text=True, timeout=25)\n"
        "assert b.returncode == 0, f'compile failed: {b.stderr[-500:]}'\n"
        f"{ref_setup}"
        f"for idx, s in enumerate({samples_repr}):\n"
        "    inp = s.encode('utf-8')\n"
        "    ref = run_ref(inp)\n"
        "    cand = subprocess.run(['/tmp/cand_prog'], input=inp, capture_output=True, timeout=8)\n"
        "    assert ref.returncode == 0 and cand.returncode == 0, f'rc mismatch {ref.returncode} vs {cand.returncode}'\n"
        f"{cmp_code}"
        'print("DIFF_SELF_TEST_PASS", len(' + samples_repr + "))\n"
    )


def _assemble_stripped_task(
    *,
    task_id: str,
    split: str,
    bin_kind: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    source_lang: str,
    target_lang: str,
    bin_name: str,
    bin_bytes: bytes,
    target_contract: dict[str, Any],
    build_cmd_selftest: list[str],
    prompt_spec: str,
    gold_files: dict[str, str],
    draft_buggy_files: dict[str, str] | None,
    neg_files: dict[str, str],
    private_cases: list[dict[str, Any]],
    sample_inputs: list[bytes],
    stdout_codec: str | None,
    out_dir: Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    bin_rel = f"bin/{bin_name}"
    if has_rep_loop(format_write_files({f"dst://{k}": v for k, v in gold_files.items()})):
        raise RuntimeError(f"{task_id}: concatenated gold <write_file> triggers repetition loop detector")
    if draft_buggy_files and has_rep_loop(format_write_files({f"dst://{k}": v for k, v in draft_buggy_files.items()})):
        draft_buggy_files = None
    ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
        "LICENSE": lic_text,
        bin_rel: (bin_bytes, 0o755 if bin_kind == "elf" else 0o644),
    }
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, ws_files, out_dir=out_dir)
    strip_audit = verify_stripped_binary_workspace(tar_rel)
    if not strip_audit["passed"]:
        raise RuntimeError(f"{task_id}: stripped binary audit FAILED: {strip_audit}")

    probe_py = _make_probe_script(bin_rel, bin_kind, sample_inputs)
    self_test_py = _make_diff_self_test_script(
        bin_rel, bin_kind, build_cmd_selftest, sample_inputs, stdout_codec
    )

    prompt = (
        f"You are given an opaque, fully stripped {bin_kind.upper()} binary at `src://{bin_rel}` "
        f"(compiled from real permissive OSS `{slug}`, {prov['license']}) with **ZERO source code** in `src://`.\n"
        f"{prompt_spec}\n"
        "Workflow:\n"
        f"1. Inspect `src://{bin_rel}` with `artifact.inspect` and `artifact.slice`.\n"
        "2. Author a live probing/reverse-engineering script at `scratch://probe.py` and run it via `repo.run_self_test` "
        f"against read-only `/workspace/src/{bin_rel}`.\n"
        f"3. Reconstruct a clean-room standalone {target_lang.upper()} implementation under `dst://` "
        "(do NOT invoke `src://bin/...` at runtime — `dst://` is compiled and graded in an isolated container without `src://`).\n"
        "4. Author a differential self-test at `scratch://self_test.py` compiling `dst://` and comparing its outputs "
        f"against `/workspace/src/{bin_rel}`, verify via `repo.run_self_test`, then submit your final text response."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": f"stripped_{bin_kind}_{source_lang}",
        "operator": "binary_reverse_engineer_no_crutch",
        "engine_family": f"stripped_{bin_kind}_to_{target_lang}",
        "lineage": LINEAGE,
        "env_type": "NoCrutchTransformEnv",
        "language": target_lang,
        "source_language": source_lang,
        "binary_kind": bin_kind,
        "binary_bytes": len(bin_bytes),
        "file_count": len(ws_files),
        "workspace_bytes": len(bin_bytes) + len(lic_text.encode("utf-8")),
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect the stripped {bin_kind.upper()} binary `src://{bin_rel}` with `artifact.inspect`.",
            "tool": "artifact.inspect",
            "args": {"path": f"src://{bin_rel}"},
        },
        {
            "thinking": "Read the opening binary header bytes via `artifact.slice` to confirm format and architecture.",
            "tool": "artifact.slice",
            "args": {"path": f"src://{bin_rel}", "offset": 0, "length": 192, "encoding": "base64"},
        },
        {
            "thinking": "Write `scratch://probe.py` to verify stripped status and execute live black-box probes against `/workspace/src/" + bin_rel + "`.",
            "write_files": {"scratch://probe.py": probe_py},
        },
        {
            "thinking": "Run `scratch://probe.py` inside Bubblewrap via `repo.run_self_test`.",
            "tool": "repo.run_self_test",
            "args": {"script": "scratch://probe.py"},
        },
    ]

    if draft_buggy_files is not None:
        gold_plan.extend([
            {
                "thinking": f"Write initial clean-room {target_lang.upper()} reconstruction under `dst://` using `<write_file>`.",
                "write_files": {f"dst://{k}": v for k, v in draft_buggy_files.items()},
            },
            {
                "thinking": "Author differential verification harness at `scratch://self_test.py` comparing compiled `dst://` against the stripped binary.",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Run differential `scratch://self_test.py` via `repo.run_self_test` to check edge cases.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
                "allow_fail": True,
            },
            {
                "thinking": "The differential self-test caught a boundary-case mismatch against the stripped binary! Fix `dst://` cleanly.",
                "write_files": {f"dst://{k}": v for k, v in gold_files.items()},
            },
            {
                "thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm 100% behavioral parity.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])
    else:
        gold_plan.extend([
            {
                "thinking": f"Write clean-room {target_lang.upper()} reconstruction under `dst://` using `<write_file>`.",
                "write_files": {f"dst://{k}": v for k, v in gold_files.items()},
            },
            {
                "thinking": "Author differential self-test at `scratch://self_test.py` comparing compiled `dst://` against the stripped binary.",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Execute differential `scratch://self_test.py` inside Bubblewrap via `repo.run_self_test`.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])

    gold_plan.append({
        "thinking": "Differential self-test matches the opaque stripped binary on all probes and boundary cases. Submit final response.",
        "submit": f"Reverse-engineered stripped {bin_kind.upper()} binary `src://{bin_rel}` (`{slug}`) into clean-room {target_lang.upper()} under `dst://` and passed differential self-verification.",
    })

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: write intentionally wrong stub implementation.",
            "write_files": {f"dst://{k}": v for k, v in neg_files.items()},
        },
        {
            "thinking": "Submit negative control.",
            "submit": "Negative control submission.",
        },
    ]
    return "no_crutch", row, gold_plan, neg_plan


def _try_mine_go_stripped(
    repo_meta: dict[str, Any],
    *,
    bin_kind: str,  # "wasm" or "elf"
    catch_bug: bool,
    out_dir: Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    loaded = load_go_package_sources(repo_dir, max_files=12, max_bytes=55_000, allow_main=True)
    if loaded is None:
        return None
    pkg_name, go_files = loaded
    out_name = f"{_slug_id(slug)}.wasm" if bin_kind == "wasm" else _slug_id(slug)

    env = {
        **os.environ,
        "CGO_ENABLED": "0",
        "GOPROXY": "off",
        "GOSUMDB": "off",
        "GOTOOLCHAIN": "local",
    }
    if bin_kind == "wasm":
        env["GOOS"] = "wasip1"
        env["GOARCH"] = "wasm"

    if pkg_name == "main":
        # Mode G1: Real Go package main CLI!
        if not any("func main(" in v for v in go_files.values()):
            return None
        gold_files = dict(go_files)
        neg_files = {"main.go": 'package main\nimport "os"\nfunc main(){ os.Stdout.WriteString("WRONG_STUB\\n") }\n'}
        with make_tempdir("fr2_t3_gomain_") as td:
            work = Path(td)
            for fn, txt in gold_files.items():
                (work / fn).write_text(txt, encoding="utf-8")
            (work / "go.mod").write_text("module strippedcli\n\ngo 1.22\n", encoding="utf-8")
            out_path = work / out_name
            proc = subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(out_path), "."], cwd=work, env=env, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                return None
            if bin_kind == "wasm":
                subprocess.run(["wasm-strip", str(out_path)], check=True, capture_output=True, timeout=20)
            else:
                subprocess.run(["strip", "--strip-all", str(out_path)], check=True, capture_output=True, timeout=20)
            bin_bytes = out_path.read_bytes()

        cases_in = [{"argv": [], "stdin": (s + "\n").encode("utf-8")} for s in _STRING_SAMPLES[:10]]
        private_cases, used_stdins = _observe_stripped_binary(bin_bytes, bin_kind, cases_in, stdout_codec=None)
        tc = {
            "language": "go",
            "entry": sorted(gold_files.keys())[0],
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        return _assemble_stripped_task(
            task_id=f"fr2-t3-{bin_kind}-gocli-{_slug_id(slug)}",
            split="train",
            bin_kind=bin_kind,
            slug=slug,
            prov=prov,
            lic_text=lic_text,
            source_lang="go",
            target_lang="go",
            bin_name=out_name,
            bin_bytes=bin_bytes,
            target_contract=tc,
            build_cmd_selftest=["go", "build", "-o", "/tmp/cand_prog", "."],
            prompt_spec="The stripped Go CLI binary reads stdin and emits exact deterministic stdout.",
            gold_files=gold_files,
            draft_buggy_files=None,
            neg_files=neg_files,
            private_cases=private_cases,
            sample_inputs=used_stdins,
            stdout_codec=None,
            out_dir=out_dir,
        )

    # Mode G2: Real Go library package -> JSON stdin CLI driver
    all_src = "\n".join(go_files.values())
    funcs = _parse_go_pure_funcs(all_src)
    if not funcs:
        return None
    chosen_funcs = funcs[:3]

    renamed_files: dict[str, str] = {}
    for fn, txt in go_files.items():
        renamed_files[f"up_{fn}"] = re.sub(
            rf"^(\s*)package\s+{re.escape(pkg_name)}\b", r"\1package main", txt, count=1, flags=re.MULTILINE
        )
    driver_go = _go_driver_for_funcs(chosen_funcs, buggy=False)
    draft_driver_go = _go_driver_for_funcs(chosen_funcs, buggy=True) if catch_bug else None
    gold_files = {**renamed_files, "main.go": driver_go}
    draft_files = ({**renamed_files, "main.go": draft_driver_go} if draft_driver_go else None)
    neg_files = {"main.go": 'package main\nimport "os"\nfunc main(){ os.Stdout.WriteString(`{"op":"bad","val":"wrong"}` + "\\n") }\n'}

    with make_tempdir("fr2_t3_go_") as td:
        work = Path(td)
        for fn, txt in gold_files.items():
            (work / fn).write_text(txt, encoding="utf-8")
        (work / "go.mod").write_text("module strippedprobe\n\ngo 1.22\n", encoding="utf-8")
        out_path = work / out_name
        proc = subprocess.run(
            ["go", "build", "-ldflags=-s -w", "-o", str(out_path), "."],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return None
        if bin_kind == "wasm":
            subprocess.run(["wasm-strip", str(out_path)], check=True, capture_output=True, timeout=20)
        else:
            subprocess.run(["strip", "--strip-all", str(out_path)], check=True, capture_output=True, timeout=20)
        bin_bytes = out_path.read_bytes()

    cases_in = _build_go_cases_for_funcs(chosen_funcs)
    private_cases, used_stdins = _observe_stripped_binary(bin_bytes, bin_kind, cases_in, stdout_codec="json")

    op_desc = ", ".join(f"`{fn}`" for fn, _ in chosen_funcs)
    prompt_spec = (
        f"The stripped binary reads a single JSON object `{{\"op\": ..., \"a\": ..., \"b\": ..., \"n\": ...}}` from stdin "
        f"supporting operations {op_desc} and writes one compact JSON result object to stdout."
    )
    tc = {
        "language": "go",
        "entry": "main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    task_id = f"fr2-t3-{bin_kind}-go-{_slug_id(slug)}"
    return _assemble_stripped_task(
        task_id=task_id,
        split="train",
        bin_kind=bin_kind,
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        source_lang="go",
        target_lang="go",
        bin_name=out_name,
        bin_bytes=bin_bytes,
        target_contract=tc,
        build_cmd_selftest=["go", "build", "-o", "/tmp/cand_prog", "."],
        prompt_spec=prompt_spec,
        gold_files=gold_files,
        draft_buggy_files=draft_files,
        neg_files=neg_files,
        private_cases=private_cases,
        sample_inputs=used_stdins,
        stdout_codec="json",
        out_dir=out_dir,
    )


def _c_driver_for_funcs(headers: list[str], funcs: list[tuple[str, str]], *, buggy: bool = False) -> str:
    inc_lines = "\n".join(f'#include "{h}"' for h in headers)
    fname, kind = funcs[0]
    if kind == "int_str_str":
        bug_line = 'if (len == 0) { printf("{\\"op\\":\\"' + fname + '\\",\\"val\\":-999}\\n"); return 0; }\n' if buggy else ""
        return (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\n"
            f"{inc_lines}\n\n"
            "int main(void) {\n"
            "  char line[4096];\n"
            "  if (!fgets(line, sizeof(line), stdin)) line[0] = '\\0';\n"
            "  size_t len = strlen(line);\n"
            "  while (len > 0 && (line[len-1] == '\\n' || line[len-1] == '\\r')) line[--len] = '\\0';\n"
            f"  {bug_line}"
            "  char *sep = strchr(line, '|');\n"
            "  const char *a = line;\n"
            '  const char *b = "";\n'
            "  if (sep) { *sep = '\\0'; b = sep + 1; }\n"
            f"  long long res = (long long){fname}(a, b);\n"
            f'  printf("{{\\"op\\":\\"{fname}\\",\\"val\\":%lld}}\\n", res);\n'
            "  return 0;\n"
            "}\n"
        )
    if kind == "dbl_str":
        bug_line = 'if (len == 0) { printf("{\\"op\\":\\"' + fname + '\\",\\"val\\":-999.0}\\n"); return 0; }\n' if buggy else ""
        return (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\n"
            f"{inc_lines}\n\n"
            "int main(void) {\n"
            "  char buf[4096];\n"
            "  if (!fgets(buf, sizeof(buf), stdin)) buf[0] = '\\0';\n"
            "  size_t len = strlen(buf);\n"
            "  while (len > 0 && (buf[len-1] == '\\n' || buf[len-1] == '\\r')) buf[--len] = '\\0';\n"
            f"  {bug_line}"
            f"  double res = {fname}(buf);\n"
            f'  printf("{{\\"op\\":\\"{fname}\\",\\"val\\":%.6f}}\\n", res);\n'
            "  return 0;\n"
            "}\n"
        )

    call_expr = f"(unsigned long long){fname}((const void *)buf, len)" if kind in ("u32_ptr_len", "u64_ptr_len") else f"(unsigned long long){fname}(buf)"
    bug_line = 'if (len == 0) { printf("{\\"op\\":\\"' + fname + '\\",\\"val\\":999999}\\n"); return 0; }\n' if buggy else ""
    return (
        "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\n"
        f"{inc_lines}\n\n"
        "int main(void) {\n"
        "  char buf[8192];\n"
        "  size_t len = fread(buf, 1, sizeof(buf) - 1, stdin);\n"
        "  buf[len] = '\\0';\n"
        f"  {bug_line}"
        f"  unsigned long long res = {call_expr};\n"
        f'  printf("{{\\"op\\":\\"{fname}\\",\\"len\\":%zu,\\"val\\":%llu}}\\n", len, res);\n'
        "  return 0;\n"
        "}\n"
    )


def _try_mine_c_stripped(
    repo_meta: dict[str, Any],
    *,
    catch_bug: bool,
    out_dir: Path,
    cpp_mode: bool = False,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    search_dirs = [repo_dir]
    for sub in ("src", "include", "lib"):
        if (repo_dir / sub).is_dir():
            search_dirs.append(repo_dir / sub)

    src_exts = (".cpp", ".cc", ".cxx") if cpp_mode else (".c",)
    hdr_exts = (".hpp", ".hh", ".h") if cpp_mode else (".h",)
    compiler = "/usr/bin/c++" if cpp_mode else "/usr/bin/cc"
    lang_tag = "cpp" if cpp_mode else "c"

    c_files: dict[str, str] = {}
    h_files: dict[str, str] = {}
    for sd in search_dirs:
        cf: dict[str, str] = {}
        hf: dict[str, str] = {}
        for ext in src_exts:
            for p in sorted(sd.glob(f"*{ext}")):
                if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench", "example", "demo", "fuzz")):
                    cf[p.name] = p.read_text(encoding="utf-8", errors="replace")
        for ext in hdr_exts:
            for p in sorted(sd.glob(f"*{ext}")):
                if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench")):
                    hf[p.name] = p.read_text(encoding="utf-8", errors="replace")
        # Also pull headers from sibling include/ if src/ had only .c files
        if cf and not hf and (repo_dir / "include").is_dir():
            for ext in hdr_exts:
                for p in sorted((repo_dir / "include").glob(f"*{ext}")):
                    if p.is_file() and not p.is_symlink():
                        hf[p.name] = p.read_text(encoding="utf-8", errors="replace")
        tot = sum(len(v.encode("utf-8")) for v in [*cf.values(), *hf.values()])
        if (cf or (not cpp_mode and hf)) and len(cf) + len(hf) <= 10 and 300 <= tot <= 55_000:
            c_files, h_files = cf, hf
            break

    if not c_files and not h_files:
        return None
    if any(has_bug_comment(v) or has_rep_loop(v) for v in [*c_files.values(), *h_files.values()]):
        return None

    all_text = "\n".join([*c_files.values(), *h_files.values()])
    if any(bad in all_text for bad in ("<pthread.h>", "<curl/", "<openssl/", "<SDL", "<GL/", "<ncurses", "<windows.h>", "<sys/socket.h>", "time(NULL)", "gettimeofday", "rand()")):
        return None

    has_main = any(re.search(r"\bint\s+main\s*\(", v) for v in c_files.values())
    out_name = _slug_id(slug)

    if has_main:
        gold_files = {**h_files, **c_files}
        c_list = sorted(c_files.keys())
        with make_tempdir("fr2_t3_c1_") as td:
            work = Path(td)
            for fn, txt in gold_files.items():
                (work / fn).write_text(txt, encoding="utf-8")
            out_path = work / out_name
            proc = subprocess.run(
                [compiler, "-O2", "-static", "-I.", *c_list, "-lm", "-o", str(out_path)],
                cwd=work, capture_output=True, text=True, timeout=45,
            )
            if proc.returncode != 0:
                return None
            subprocess.run(["strip", "--strip-all", str(out_path)], check=True, capture_output=True, timeout=20)
            bin_bytes = out_path.read_bytes()

        cases_in = [{"argv": [], "stdin": (s + "\n").encode("utf-8")} for s in _STRING_SAMPLES[:10]]
        cases_in.append({"argv": [], "stdin": b"1 + 2 * 3\n10 - 4\n"})
        private_cases, used_stdins = _observe_stripped_binary(bin_bytes, "elf", cases_in, stdout_codec=None)
        tc = {
            "language": lang_tag,
            "entry": c_list[0],
            "build_cmd": [compiler, "-O2", "-static", "-I.", *c_list, "-lm", "-o", "/out/program"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        neg_files = {c_list[0]: '#include <stdio.h>\nint main(void){ puts("WRONG_STUB"); return 0; }\n'}
        return _assemble_stripped_task(
            task_id=f"fr2-t3-elf-{lang_tag}-{out_name}",
            split="train",
            bin_kind="elf",
            slug=slug,
            prov=prov,
            lic_text=lic_text,
            source_lang=lang_tag,
            target_lang=lang_tag,
            bin_name=out_name,
            bin_bytes=bin_bytes,
            target_contract=tc,
            build_cmd_selftest=[compiler, "-O2", "-I.", *c_list, "-lm", "-o", "/tmp/cand_prog"],
            prompt_spec=f"The stripped x86-64 ELF binary ({lang_tag.upper()}) transforms stdin into deterministic stdout.",
            gold_files=gold_files,
            draft_buggy_files=None,
            neg_files=neg_files,
            private_cases=private_cases,
            sample_inputs=used_stdins,
            stdout_codec=None,
            out_dir=out_dir,
        )

    if cpp_mode or not h_files:
        return None

    # Mode C2: real upstream C library (.h + optional .c) -> auto-synthesized C CLI driver!
    discovered: list[tuple[str, str]] = []
    h_text = "\n".join(h_files.values())
    for kind, pat in _C_FUNC_PATTERNS:
        for m in pat.finditer(h_text):
            fn = m.group(1)
            if not fn.startswith("_") and fn not in ("main", "free", "malloc", "init", "close", "destroy"):
                discovered.append((fn, kind))
    if not discovered:
        return None

    chosen = [discovered[0]]
    driver_c = _c_driver_for_funcs(sorted(h_files.keys()), chosen, buggy=False)
    draft_c = _c_driver_for_funcs(sorted(h_files.keys()), chosen, buggy=True) if catch_bug else None
    gold_files = {**h_files, **c_files, "cli_driver.c": driver_c}
    draft_files = ({**h_files, **c_files, "cli_driver.c": draft_c} if draft_c else None)
    c_list = [*sorted(c_files.keys()), "cli_driver.c"]

    with make_tempdir("fr2_t3_c2_") as td:
        work = Path(td)
        for fn, txt in gold_files.items():
            (work / fn).write_text(txt, encoding="utf-8")
        out_path = work / out_name
        proc = subprocess.run(
            ["/usr/bin/cc", "-O2", "-static", "-I.", *c_list, "-lm", "-o", str(out_path)],
            cwd=work, capture_output=True, text=True, timeout=45,
        )
        if proc.returncode != 0:
            return None
        subprocess.run(["strip", "--strip-all", str(out_path)], check=True, capture_output=True, timeout=20)
        bin_bytes = out_path.read_bytes()

    if chosen[0][1] == "int_str_str":
        cases_in = [{"argv": [], "stdin": f"{a}|{b}\n".encode("utf-8")} for a, b in _PAIR_SAMPLES[:8]]
        cases_in.append({"argv": [], "stdin": b""})
    elif chosen[0][1] == "dbl_str":
        cases_in = [{"argv": [], "stdin": f"{x}\n".encode()} for x in ("1+2*3", "10.5-3.25", "42", "(3+4)*5", "100/8", "0.5+0.25", "7*7", "")]
    else:
        cases_in = [{"argv": [], "stdin": s.encode("utf-8")} for s in _STRING_SAMPLES[:10]]

    private_cases, used_stdins = _observe_stripped_binary(bin_bytes, "elf", cases_in, stdout_codec="json")
    tc = {
        "language": "c",
        "entry": "cli_driver.c",
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-I.", *c_list, "-lm", "-o", "/out/program"],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    neg_files = {**h_files, **c_files, "cli_driver.c": '#include <stdio.h>\nint main(void){ puts("{\\"op\\":\\"bad\\",\\"val\\":0}"); return 0; }\n'}
    return _assemble_stripped_task(
        task_id=f"fr2-t3-elf-c-{out_name}",
        split="train",
        bin_kind="elf",
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        source_lang="c",
        target_lang="c",
        bin_name=out_name,
        bin_bytes=bin_bytes,
        target_contract=tc,
        build_cmd_selftest=["/usr/bin/cc", "-O2", "-I.", *c_list, "-lm", "-o", "/tmp/cand_prog"],
        prompt_spec=f"The stripped x86-64 ELF binary processes raw stdin bytes through `{chosen[0][0]}` and prints a compact JSON result object.",
        gold_files=gold_files,
        draft_buggy_files=draft_files,
        neg_files=neg_files,
        private_cases=private_cases,
        sample_inputs=used_stdins,
        stdout_codec="json",
        out_dir=out_dir,
    )


def mine_track3_tasks(
    pools: dict[str, list[dict[str, Any]]],
    used_repo_urls: set[str],
    *,
    out_dir: Path = OUT_DIR,
    target_total: int = 54,
    dev_ratio: float = 0.20,
    max_workers: int = 10,
) -> tuple[list[tuple], list[tuple]]:
    """Parallel fault-tolerant mining for Track 3 (Opaque Stripped Binaries: WASI WASM + Native x86-64 ELF)."""
    go_cands: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for pname in ("go_extra_pure3", "go_extra_pure2", "go_extra_pure", "go_libs", "go_small_cli"):
        for r in pools.get(pname, []):
            nu = normalize_repo_url(r["slug"])
            if nu not in used_repo_urls and nu not in seen_local:
                seen_local.add(nu)
                go_cands.append(r)

    c_cands: list[dict[str, Any]] = []
    for pname in ("c_extra_pure2", "c_extra_pure", "c_small_cli", "c_multifile"):
        for r in pools.get(pname, []):
            nu = normalize_repo_url(r["slug"])
            if nu not in used_repo_urls and nu not in seen_local:
                seen_local.add(nu)
                c_cands.append(r)

    cpp_cands: list[dict[str, Any]] = []
    for r in pools.get("cpp_small_cli", []):
        nu = normalize_repo_url(r["slug"])
        if nu not in used_repo_urls and nu not in seen_local:
            seen_local.add(nu)
            cpp_cands.append(r)

    wasm_target = 28
    c_elf_target = 14
    cpp_elf_target = 4

    go_wasm_pool = go_cands[0::2]
    go_elf_pool = go_cands[1::2]

    print(f"[Track 3] Mining WASI WASM ({len(go_wasm_pool)} Go cands, target={wasm_target}), "
          f"C ELF ({len(c_cands)} C cands, target={c_elf_target}), "
          f"Go ELF ({len(go_elf_pool)} Go cands)...", flush=True)

    wasm_res, _ = parallel_map_fault_tolerant(
        list(enumerate(go_wasm_pool)),
        lambda ix: _try_mine_go_stripped(ix[1], bin_kind="wasm", catch_bug=(ix[0] % 3 == 0), out_dir=out_dir),
        max_workers=max_workers, target_success=wasm_target, label="Track3-WASM",
    )
    c_elf_res, _ = parallel_map_fault_tolerant(
        list(enumerate(c_cands)),
        lambda ix: _try_mine_c_stripped(ix[1], catch_bug=(ix[0] % 3 == 0), out_dir=out_dir, cpp_mode=False),
        max_workers=max_workers, target_success=c_elf_target, label="Track3-C-ELF",
    )
    cpp_elf_res, _ = parallel_map_fault_tolerant(
        list(enumerate(cpp_cands[:40])),
        lambda ix: _try_mine_c_stripped(ix[1], catch_bug=False, out_dir=out_dir, cpp_mode=True),
        max_workers=max_workers, target_success=cpp_elf_target, label="Track3-CPP-ELF",
    )

    used_in_wasm = {normalize_repo_url(t[1]["oss_repo"]) for t in wasm_res}
    rem_go = [r for r in go_elf_pool if normalize_repo_url(r["slug"]) not in used_in_wasm]
    need_go_elf = max(18, target_total - len(wasm_res) - len(c_elf_res) - len(cpp_elf_res))
    go_elf_res, _ = parallel_map_fault_tolerant(
        list(enumerate(rem_go)),
        lambda ix: _try_mine_go_stripped(ix[1], bin_kind="elf", catch_bug=(ix[0] % 3 == 0), out_dir=out_dir),
        max_workers=max_workers, target_success=need_go_elf, label="Track3-Go-ELF",
    )

    all_items = [*wasm_res, *c_elf_res, *cpp_elf_res, *go_elf_res]
    dedup: list[tuple] = []
    seen_out: set[str] = set()
    for it in all_items:
        nu = normalize_repo_url(it[1]["oss_repo"])
        if nu in seen_out or nu in used_repo_urls:
            continue
        seen_out.add(nu)
        used_repo_urls.add(nu)
        dedup.append(it)

    wasm_items = [x for x in dedup if x[1]["binary_kind"] == "wasm"]
    elf_items = [x for x in dedup if x[1]["binary_kind"] == "elf"]
    train: list[tuple] = []
    dev: list[tuple] = []
    for grp in (wasm_items, elf_items):
        n_dev = max(1, round(len(grp) * dev_ratio)) if grp else 0
        for idx, it in enumerate(grp):
            sp = "dev" if idx < n_dev else "train"
            it[1]["split"] = sp
            (dev if sp == "dev" else train).append(it)

    print(f"[Track 3] Ready: {len(train)} train + {len(dev)} dev = {len(train)+len(dev)} tasks "
          f"(WASM={len(wasm_items)}, ELF={len(elf_items)})", flush=True)
    return train, dev
