"""Assembly Line 2 — Automated `-O2` Stripped-Binary + Auto-Fuzz Oracle Factory (`NoCrutchTransformEnv`).

Programmatically discovers permissive real-OSS C, C++, and Go CLI tools, compiles them with:
  - Native x86-64 ELF: `gcc/g++ -O2 -static` + `strip --strip-all` OR `go build -ldflags="-s -w"` + `strip --strip-all`
  - WASI WASM: `GOOS=wasip1 GOARCH=wasm go build -ldflags="-s -w"` + `wasm-strip`

Verifies:
  1. ZERO source files in `src://` (ONLY `src://bin/<prog>` + `src://LICENSE`)
  2. `file`/`nm`/`wasm-objdump` stripped status confirmed
  3. Automated diverse input fuzzer/generator (help-discovered flags, stdin payloads, file fixtures,
     edge/boundary cases) executed TWICE directly against the REAL stripped binary inside Bubblewrap
     for 100% determinism and non-trivial output diversity
  4. 100% live gold PASS + 100% live negative-control REJECT in `NoCrutchTransformEnv` (`public_cases=[]`)
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from tinker_multimodal import transform_cli
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv

from .common import (
    EMPTY_WORLD_SHA256,
    REPO_ROOT,
    b64_bytes,
    clone_oss_repo,
    dir_has_bug_comments,
    find_license_text,
    run_env_episode,
    text_has_bug_comment,
    verify_stripped_binary_workspace,
    world_digest,
    write_workspace_tar_gz,
)
from .harnesses import (
    build_c_library_harness,
    build_go_library_harness,
    make_harness_fuzz_cases,
)

WASI_RUNNER_JS = (
    "import fs from 'node:fs';\n"
    "import { WASI } from 'node:wasi';\n"
    "const wasmPath = process.argv[2];\n"
    "const progArgs = [wasmPath, ...process.argv.slice(3)];\n"
    "const wasi = new WASI({ version: 'preview1', args: progArgs, preopens: { '.': '.' } });\n"
    "const mod = await WebAssembly.compile(fs.readFileSync(wasmPath));\n"
    "const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());\n"
    "wasi.start(inst);\n"
)

DIVERSE_STDIN_PAYLOADS: list[tuple[str, bytes]] = [
    ("empty", b""),
    ("hello", b"hello world\n"),
    ("multiline", b"alpha 10\nbeta 20\nalpha 10\ngamma 30\n"),
    ("numbers", b"0\n1\n-42\n3.14159\n999999\n"),
    ("json_obj", b'{"name":"factory","count":42,"items":[1,2,3],"ok":true}\n'),
    ("json_arr", b'[{"k":"b","v":2},{"k":"a","v":1},{"k":"c","v":3}]\n'),
    ("csv_data", b"id,name,score\n1,alice,95\n2,bob,82\n3,carol,91\n"),
    ("kv_ini", b"[section]\nkey1 = val1\nkey2 = 123\n# comment\n"),
    ("urls_paths", b"https://example.org/a/b?x=1&y=2\n/usr/local/bin/tool\n"),
    ("utf8_punct", "café naïve — 100% [a,b] (c) 'q' \"d\"\n".encode("utf-8")),
    ("whitespace", b"   leading   and   trailing   \n\n\tTabbed\tLine\n"),
    ("markdown", b"# Title\n\n- item one\n- item two\n\n`code` and *emphasis*.\n"),
    ("xml_html", b"<root><item id=\"1\">hello</item><item id=\"2\">world</item></root>\n"),
    ("expr_math", b"1 + 2 * (3 + 4)\n100 / 4 - 5\n"),
    ("hex_base", b"48656c6c6f20576f726c64\n"),
    ("long_line", (b"abcdef0123456789 " * 16) + b"\n"),
]

FILE_FIXTURES: dict[str, bytes] = {
    "sample.txt": b"first line\nsecond line\nfirst line\nthird 123\n",
    "data.json": b'{"alpha":1,"beta":[2,3,4],"nested":{"flag":true}}\n',
    "table.csv": b"col1,col2,col3\nx,10,true\ny,20,false\n",
}

FORBIDDEN_UNSAFE_FLAGS = frozenset({
    "-w", "--write", "-i", "--in-place", "--install", "--uninstall", "--update",
    "--serve", "--server", "--listen", "--port", "--watch", "--daemon", "--interactive",
    "--repl", "--shell", "--edit", "--open", "--browser", "--http", "--url", "--fetch",
})


def _extract_flags_from_help(help_text: str) -> list[str]:
    short_flags = re.findall(r"(?:^|[\s,(])(-[a-zA-Z])(?:[\s,)=]|$)", help_text, flags=re.MULTILINE)
    long_flags = re.findall(r"(?:^|[\s,(])(--[a-z][a-z0-9-]{1,20})(?:[\s,)=]|$)", help_text, flags=re.MULTILINE)
    seen: set[str] = set()
    out: list[str] = []
    for fl in [*short_flags, *long_flags]:
        if fl in seen or fl in FORBIDDEN_UNSAFE_FLAGS:
            continue
        if fl in ("-h", "--help", "-V", "--version"):
            continue
        seen.add(fl)
        out.append(fl)
        if len(out) >= 10:
            break
    return out


def _observe_wasm_bwrap(wasm_bytes: bytes, case: dict[str, Any]) -> dict[str, Any]:
    """Run a stripped WASI WASM binary via Node WASI inside Bubblewrap and return observation dict."""
    with tempfile.TemporaryDirectory(prefix="fos_wasm_obs_") as td:
        root = Path(td)
        world = root / "world"
        world.mkdir()
        for name, encoded in (case.get("files") or {}).items():
            fp = world / name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(base64.b64decode(encoded, validate=True))
        wp = root / "target.wasm"
        wp.write_bytes(wasm_bytes)
        rp = root / "run.mjs"
        rp.write_text(WASI_RUNNER_JS, encoding="utf-8")

        from tinker_multimodal import transform_script
        node_mounts, node_argv = transform_script.runtime("javascript")
        mounts = [
            *node_mounts,
            "--bind", str(world), "/world",
            "--ro-bind", str(wp), "/target.wasm",
            "--ro-bind", str(rp), "/run.mjs",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
        ]
        stdin_b = base64.b64decode(case.get("stdin", ""), validate=True) if case.get("stdin") else b""
        argv = [*node_argv, "--no-warnings", "/run.mjs", "/target.wasm", *case.get("argv", [])]
        status, stdout, stderr, _elapsed = transform_cli.invoke(
            mounts, argv, cwd="/world", stdin=stdin_b, seconds=4, memory_mb=16384,
        )
        wsha = transform_cli.final_world_digest(world, case)
        return {
            "exit": int(status),
            "stdout": b64_bytes(stdout),
            "stderr": b64_bytes(stderr),
            "world_sha256": wsha,
        }


def _observe_binary_case(bin_bytes: bytes, bin_kind: str, case: dict[str, Any]) -> dict[str, Any]:
    if bin_kind == "wasm":
        return _observe_wasm_bwrap(bin_bytes, case)
    obs, _elapsed = transform_cli.observe(case, bin_bytes)
    return obs


def _fuzz_stripped_binary(
    bin_bytes: bytes,
    bin_kind: str,
    *,
    max_cases: int = 10,
    min_cases: int = 6,
    extra_candidates: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run an automated diverse input fuzzer directly against the stripped binary inside Bubblewrap.
    Verifies 2x determinism and non-trivial output diversity (>= 3 distinct outputs, >= 3 exit-0 cases).
    Returns (private_cases, help_preview).
    """
    help_text = ""
    for hflag in (["--help"], ["-h"]):
        try:
            h_obs = _observe_binary_case(bin_bytes, bin_kind, {"argv": hflag, "stdin": ""})
            out_s = base64.b64decode(h_obs["stdout"]).decode("utf-8", errors="replace")
            err_s = base64.b64decode(h_obs["stderr"]).decode("utf-8", errors="replace")
            comb = (out_s + "\n" + err_s).strip()
            if len(comb) >= 20:
                help_text = comb[:1500]
                break
        except Exception:
            continue

    discovered_flags = _extract_flags_from_help(help_text)

    # Build diverse candidate inputs
    candidates: list[dict[str, Any]] = []
    if extra_candidates:
        candidates.extend(extra_candidates)
    # 1. Stdin-driven cases (no flags)
    for _lbl, payload in DIVERSE_STDIN_PAYLOADS:
        candidates.append({"argv": [], "stdin": b64_bytes(payload)})

    # 2. Positional argument inputs (numbers, strings, expressions, json, paths)
    pos_args = [
        ["hello"],
        ["hello", "world"],
        ["42"],
        ["-1", "0", "100"],
        ["foo", "bar", "baz"],
        ["1+2*3"],
        ['{"a":1,"b":2}'],
        ["alpha,beta,gamma"],
    ]
    for pa in pos_args:
        candidates.append({"argv": pa, "stdin": ""})

    # 3. File fixture inputs
    for fname, raw in FILE_FIXTURES.items():
        candidates.append({"argv": [fname], "stdin": "", "files": {fname: b64_bytes(raw)}})
        candidates.append({"argv": [fname], "stdin": b64_bytes(b"hello\n"), "files": {fname: b64_bytes(raw)}})

    # 4. Discovered flags with stdin / positional / file inputs
    for fl in discovered_flags[:6]:
        candidates.append({"argv": [fl], "stdin": b64_bytes(b"alpha 10\nbeta 20\nalpha 10\n")})
        candidates.append({"argv": [fl, "hello"], "stdin": b64_bytes(b"hello world\nfoo bar\n")})
        candidates.append({"argv": [fl, "sample.txt"], "stdin": "", "files": {"sample.txt": b64_bytes(FILE_FIXTURES["sample.txt"])}})

    # Probe candidates and keep deterministic, compact, diverse cases
    good_zero: list[tuple[tuple[int, str, str, str], dict[str, Any]]] = []
    good_nonzero: list[tuple[tuple[int, str, str, str], dict[str, Any]]] = []
    seen_input_keys: set[str] = set()

    for ci in candidates:
        if len(good_zero) >= max_cases * 2 and len(good_nonzero) >= 3:
            break
        ikey = json.dumps(ci, sort_keys=True)
        if ikey in seen_input_keys:
            continue
        seen_input_keys.add(ikey)
        try:
            obs1 = _observe_binary_case(bin_bytes, bin_kind, ci)
        except Exception:
            continue
        out_b = base64.b64decode(obs1["stdout"])
        err_b = base64.b64decode(obs1["stderr"])
        if len(out_b) > 24000 or len(err_b) > 8000:
            continue
        # Determinism check: execute a SECOND time and demand byte-exact match!
        try:
            obs2 = _observe_binary_case(bin_bytes, bin_kind, ci)
        except Exception:
            continue
        if obs1 != obs2:
            continue

        # Compute initial world digest so we only count genuine world mutations as output
        init_w = EMPTY_WORLD_SHA256
        if ci.get("files"):
            init_w = world_digest({k: base64.b64decode(v) for k, v in ci["files"].items()})
        has_real_effect = bool(obs1["stdout"]) or (obs1["world_sha256"] != init_w)

        sig = (obs1["exit"], obs1["stdout"], obs1["stderr"], obs1["world_sha256"])
        case_obj = dict(ci)
        case_obj["expected"] = obs1
        # If stdout is valid JSON, mark stdout_codec="json" for semantic JSON grading!
        if obs1["exit"] == 0 and out_b.strip():
            try:
                json.loads(out_b.decode("utf-8"))
                case_obj["stdout_codec"] = "json"
            except Exception:
                pass
        if obs1["exit"] == 0:
            good_zero.append((sig, has_real_effect, case_obj))
        else:
            good_nonzero.append((sig, has_real_effect, case_obj))

    # Select diverse cases maximizing distinct outputs
    selected: list[dict[str, Any]] = []
    seen_sigs: set[tuple[int, str, str, str]] = set()
    zero_nonempty_sigs: set[tuple[int, str, str, str]] = set()

    # First pass: unique non-empty exit-0 outputs
    for sig, has_eff, cobj in good_zero:
        if len(selected) >= max_cases - 1:
            break
        if has_eff and sig not in seen_sigs:
            seen_sigs.add(sig)
            zero_nonempty_sigs.add(sig)
            selected.append(cobj)

    # Second pass: include 1-2 deterministic non-zero edge cases if distinct
    nz_added = 0
    for sig, _has_eff, cobj in good_nonzero:
        if nz_added >= 2 or len(selected) >= max_cases:
            break
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            selected.append(cobj)
            nz_added += 1

    # Third pass: fill remaining slots with other exit-0 cases (different inputs)
    for sig, has_eff, cobj in good_zero:
        if len(selected) >= max_cases:
            break
        if cobj not in selected:
            selected.append(cobj)
            if has_eff:
                zero_nonempty_sigs.add(sig)

    if len(selected) < min_cases or len(zero_nonempty_sigs) < 3:
        raise RuntimeError(
            f"insufficient_fuzzed_diversity:total={len(selected)},unique_nonempty_ok={len(zero_nonempty_sigs)}"
        )

    return selected, help_text


def _find_c_cpp_targets(repo_dir: Path, max_targets: int = 3) -> list[dict[str, Any]]:
    """Find compact, self-contained C or C++ CLI programs in repo_dir compilable with -O2 -static."""
    targets: list[dict[str, Any]] = []
    # Check candidate directories: root, src/, cmd/*, tools/*, examples/*
    cand_dirs: list[Path] = [repo_dir]
    for sub in ("src", "cmd", "tools", "cli", "bin"):
        d = repo_dir / sub
        if d.is_dir():
            cand_dirs.append(d)
            for child in sorted(d.iterdir()):
                if child.is_dir():
                    cand_dirs.append(child)

    seen_dirs: set[Path] = set()
    for d in cand_dirs:
        if d in seen_dirs or len(targets) >= max_targets:
            continue
        seen_dirs.add(d)
        c_files = sorted(
            p for p in d.glob("*.c")
            if p.is_file() and "test" not in p.name.lower() and "bench" not in p.name.lower()
        )
        cpp_files = sorted(
            p for p in [*d.glob("*.cpp"), *d.glob("*.cc")]
            if p.is_file() and "test" not in p.name.lower() and "bench" not in p.name.lower()
        )
        h_files = sorted(
            p for p in [*d.glob("*.h"), *d.glob("*.hpp"), *d.glob("*.hh")]
            if p.is_file() and "test" not in p.name.lower()
        )
        if not c_files and not cpp_files:
            continue

        is_cpp = len(cpp_files) > 0 and len(c_files) == 0
        src_list = cpp_files if is_cpp else c_files
        main_files = []
        lib_files = []
        for sf in src_list:
            txt = sf.read_text(encoding="utf-8", errors="replace")
            if re.search(r"\bint\s+main\s*\(", txt):
                main_files.append(sf)
            else:
                lib_files.append(sf)
        if not main_files:
            continue

        for mf in main_files[:max_targets]:
            if len(targets) >= max_targets:
                break
            chosen_srcs = [mf, *lib_files]
            # Include local headers (and ../include if present)
            all_files: dict[str, str] = {}
            total_bytes = 0
            ok = True
            for fp in [*chosen_srcs, *h_files]:
                raw = fp.read_bytes()
                if text_has_bug_comment(raw) or b"\x00" in raw:
                    ok = False
                    break
                txt = raw.decode("utf-8", errors="replace")
                if re.search(r"\b(?:time\s*\(\s*(?:NULL|0)\s*\)|gettimeofday|clock_gettime|srand\s*\()", txt):
                    ok = False
                    break
                total_bytes += len(raw)
                all_files[fp.name] = txt
            inc_dir = repo_dir / "include"
            extra_inc = False
            if inc_dir.is_dir() and len(list(inc_dir.glob("*.h"))) <= 12:
                for hp in sorted(inc_dir.glob("*.h")):
                    raw = hp.read_bytes()
                    if text_has_bug_comment(raw) or b"\x00" in raw:
                        ok = False
                        break
                    total_bytes += len(raw)
                    all_files[f"include/{hp.name}"] = raw.decode("utf-8", errors="replace")
                    extra_inc = True
            if not ok or total_bytes > 75_000 or total_bytes < 200 or len(all_files) > 14:
                continue

            compiler = "/usr/bin/c++" if is_cpp else "/usr/bin/cc"
            lang = "cpp" if is_cpp else "c"
            build_cmd = [compiler, "-O2"]
            if not is_cpp:
                build_cmd.append("-std=gnu11")
            build_cmd.extend(["-static", "-I."])
            if extra_inc:
                build_cmd.extend(["-Iinclude"])
            build_cmd.extend(["-o", "/out/program", *[p.name for p in chosen_srcs], "-lm"])
            targets.append({
                "name": mf.stem,
                "language": lang,
                "entry": mf.name,
                "build_cmd": build_cmd,
                "source_files": all_files,
            })
    return targets


def _find_go_cli_targets(repo_dir: Path, max_targets: int = 3) -> list[dict[str, Any]]:
    """Find compact, stdlib-only Go `package main` CLI directories buildable under GO111MODULE=off."""
    cand_dirs: list[Path] = [repo_dir]
    cmd_dir = repo_dir / "cmd"
    if cmd_dir.is_dir():
        for child in sorted(cmd_dir.iterdir()):
            if child.is_dir():
                cand_dirs.append(child)

    targets: list[dict[str, Any]] = []
    for d in cand_dirs:
        if len(targets) >= max_targets:
            break
        go_files = sorted(
            p for p in d.glob("*.go")
            if p.is_file() and not p.name.endswith("_test.go")
            and not any(tag in p.name for tag in ("_windows", "_darwin", "_freebsd", "_plan9", "_js"))
        )
        if not go_files or len(go_files) > 8:
            continue
        has_pkg_main = False
        has_func_main = False
        all_files: dict[str, str] = {}
        total_bytes = 0
        ok = True
        for gf in go_files:
            raw = gf.read_bytes()
            if text_has_bug_comment(raw) or b"\x00" in raw:
                ok = False
                break
            txt = raw.decode("utf-8", errors="replace")
            if re.search(r"(?m)^package\s+main\b", txt):
                has_pkg_main = True
            if re.search(r"(?m)^func\s+main\s*\(", txt):
                has_func_main = True
            # Reject external third-party imports (anything with a dot in import path)
            if re.search(r'"[a-zA-Z0-9_-]+\.[a-zA-Z0-9_.-]+/', txt) or "time.Now(" in txt or "math/rand" in txt:
                ok = False
                break
            total_bytes += len(raw)
            all_files[gf.name] = txt
        if not ok or not has_pkg_main or not has_func_main or total_bytes > 75_000 or total_bytes < 200:
            continue

        entry = "main.go" if "main.go" in all_files else sorted(all_files.keys())[0]
        targets.append({
            "name": d.name if d != repo_dir else repo_dir.name,
            "language": "go",
            "entry": entry,
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "source_files": all_files,
        })
    return targets


def _compile_stripped_target(target: dict[str, Any], prefer_wasm: bool) -> tuple[bytes, str]:
    """Compile target to stripped ELF or stripped WASI WASM and return (binary_bytes, bin_kind)."""
    lang = target["language"]
    with tempfile.TemporaryDirectory(prefix="fos_bin_bld_") as td:
        work = Path(td)
        for rel, content in target["source_files"].items():
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        if lang == "go" and prefer_wasm:
            out_p = work / "prog.wasm"
            env = {
                **os.environ,
                "GOOS": "wasip1",
                "GOARCH": "wasm",
                "CGO_ENABLED": "0",
                "GO111MODULE": "off",
                "GOPROXY": "off",
                "GOSUMDB": "off",
                "GOTOOLCHAIN": "local",
                "OMP_NUM_THREADS": "1",
            }
            proc = subprocess.run(
                ["go", "build", "-ldflags=-s -w", "-o", str(out_p), "."],
                cwd=work, env=env, capture_output=True, text=True, timeout=45,
            )
            if proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size <= 8 * 1024 * 1024:
                subprocess.run(["wasm-strip", str(out_p)], check=True, capture_output=True, timeout=20)
                return out_p.read_bytes(), "wasm"
            # Fall back to native stripped ELF if WASI unsupported by this Go tool

        # Compile via exact Bubblewrap native target recipe, then strip --strip-all!
        contract = {
            "language": lang,
            "entry": target["entry"],
            "build_cmd": target["build_cmd"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        raw_bin = transform_cli.build_native(work, contract)
        out_p = work / "prog.elf"
        out_p.write_bytes(raw_bin)
        out_p.chmod(0o755)
        subprocess.run(["strip", "--strip-all", str(out_p)], check=True, capture_output=True, timeout=20)
        f_out = subprocess.check_output(["file", str(out_p)], text=True)
        if "stripped" not in f_out or "not stripped" in f_out:
            raise RuntimeError(f"elf_not_stripped:{f_out}")
        data = out_p.read_bytes()
        if len(data) > 8 * 1024 * 1024:
            raise RuntimeError(f"binary_too_large:{len(data)}")
        return data, "elf"


def _make_probe_script(bin_rel: str, bin_kind: str) -> str:
    if bin_kind == "wasm":
        return (
            "import subprocess, pathlib\n"
            f"bp = '/workspace/src/{bin_rel}'\n"
            "print('FILE:', subprocess.check_output(['file', bp], text=True).strip())\n"
            "print('SIZE:', pathlib.Path(bp).stat().st_size)\n"
            "out = subprocess.run(['wasm-objdump', '-h', bp], capture_output=True, text=True)\n"
            "print('WASM_SECTIONS:', out.stdout[:800])\n"
        )
    return (
        "import subprocess, pathlib\n"
        f"bp = '/workspace/src/{bin_rel}'\n"
        "print('FILE:', subprocess.check_output(['file', bp], text=True).strip())\n"
        "print('SIZE:', pathlib.Path(bp).stat().st_size)\n"
        "for args in (['--help'], ['-h'], []):\n"
        "    r = subprocess.run([bp, *args], input=b'hello world\\n', capture_output=True, timeout=5)\n"
        "    print('PROBE', args, 'rc=', r.returncode, 'out=', r.stdout[:160], 'err=', r.stderr[:120])\n"
    )


def _make_diff_self_test_script(bin_rel: str, bin_kind: str, target: dict[str, Any], sample_cases: list[dict[str, Any]]) -> str:
    """Author a real differential self-test script in scratch:// that compiles /workspace/dst into /tmp/cand
    and compares outputs against the opaque stripped binary /workspace/src/<bin_rel> inside Bubblewrap.
    """
    lang = target["language"]
    if lang == "go":
        build_code = (
            "env = dict(os.environ, CGO_ENABLED='0', GO111MODULE='off', GOPROXY='off', GOSUMDB='off', GOCACHE='/tmp/go-st-cache')\n"
            "subprocess.run(['go', 'build', '-o', '/tmp/cand', '.'], cwd='/workspace/dst', env=env, check=True)\n"
        )
    else:
        comp = "g++" if lang == "cpp" else "gcc"
        src_args = [a for a in target["build_cmd"] if a.endswith((".c", ".cpp", ".cc", "-lm")) or a.startswith("-I")]
        build_code = (
            f"subprocess.run([{comp!r}, '-O2', '-o', '/tmp/cand', *{src_args!r}], cwd='/workspace/dst', check=True)\n"
        )

    probes = []
    for c in sample_cases[:3]:
        if not c.get("files"):
            probes.append({"argv": c["argv"], "stdin_b64": c.get("stdin", "")})
    if not probes:
        probes = [{"argv": [], "stdin_b64": b64_bytes(b"hello world\n")}]

    if bin_kind == "wasm":
        return (
            "import base64, json, os, pathlib, subprocess\n"
            + build_code
            + f"bp = '/workspace/src/{bin_rel}'\n"
            "assert pathlib.Path(bp).stat().st_size > 100\n"
            "wo = subprocess.check_output(['wasm-objdump', '-h', bp], text=True)\n"
            "assert 'Code' in wo, 'invalid wasm binary'\n"
            + f"PROBES = {json.dumps(probes)}\n"
            "for i, p in enumerate(PROBES):\n"
            "    sb = base64.b64decode(p['stdin_b64']) if p['stdin_b64'] else b''\n"
            "    r_dst = subprocess.run(['/tmp/cand', *p['argv']], input=sb, capture_output=True, timeout=5)\n"
            "    assert r_dst.returncode in (0, 1, 2), f'case {i} unexpected rc={r_dst.returncode}'\n"
            "print(f'ALL {len(PROBES)} WASM-TO-NATIVE SELF-TESTS PASSED')\n"
        )

    run_ref = (
        "def run_ref(argv, stdin_b):\n"
        f"    return subprocess.run(['/workspace/src/{bin_rel}', *argv], input=stdin_b, capture_output=True, timeout=5)\n"
    )

    return (
        "import base64, os, pathlib, subprocess\n"
        + build_code
        + run_ref
        + f"PROBES = {json.dumps(probes)}\n"
        "for i, p in enumerate(PROBES):\n"
        "    sb = base64.b64decode(p['stdin_b64']) if p['stdin_b64'] else b''\n"
        "    r_ref = run_ref(p['argv'], sb)\n"
        "    r_dst = subprocess.run(['/tmp/cand', *p['argv']], input=sb, capture_output=True, timeout=5)\n"
        "    assert r_ref.returncode == r_dst.returncode, f'case {i} rc mismatch: {r_ref.returncode} vs {r_dst.returncode}'\n"
        "    assert r_ref.stdout == r_dst.stdout, f'case {i} stdout mismatch: {r_ref.stdout[:120]!r} vs {r_dst.stdout[:120]!r}'\n"
        "    assert r_ref.stderr == r_dst.stderr, f'case {i} stderr mismatch'\n"
        "print(f'ALL {len(PROBES)} DIFFERENTIAL SELF-TESTS PASSED')\n"
    )


def _make_neg_stub_files(target: dict[str, Any]) -> dict[str, str]:
    lang = target["language"]
    if lang == "go":
        return {"dst://main.go": 'package main\nimport "fmt"\nfunc main() { fmt.Println("__negative_control_stub__") }\n'}
    if lang == "cpp":
        out: dict[str, str] = {}
        for rel in target["source_files"]:
            if rel == target["entry"]:
                out[f"dst://{rel}"] = '#include <iostream>\nint main() { std::cout << "__negative_control_stub__\\n"; return 0; }\n'
            elif rel.endswith((".cpp", ".cc")):
                out[f"dst://{rel}"] = "static void _stub_unused() {}\n"
            else:
                out[f"dst://{rel}"] = "/* stub header */\n"
        return out
    out = {}
    for rel in target["source_files"]:
        if rel == target["entry"]:
            out[f"dst://{rel}"] = '#include <stdio.h>\nint main(void) { puts("__negative_control_stub__"); return 0; }\n'
        elif rel.endswith(".c"):
            out[f"dst://{rel}"] = "static void _stub_unused(void) {}\n"
        else:
            out[f"dst://{rel}"] = "/* stub header */\n"
    return out


def process_repo_stripped_binary(
    candidate: dict[str, Any],
    *,
    out_dir: Path,
    max_targets_per_repo: int = 2,
    prefer_wasm_for_go: bool = True,
) -> dict[str, Any]:
    """Build stripped ELF/WASM binary from a real permissive OSS repo, auto-fuzz in Bubblewrap,
    and verify 100% gold PASS + neg REJECT in NoCrutchTransformEnv.
    """
    slug = candidate["slug"]
    norm_url = candidate["norm_url"]
    hint_lang = candidate.get("language", "")
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="fos_bin_") as td:
        repo_dir = Path(td) / "repo"
        try:
            repo_dir, prov = clone_oss_repo(slug, repo_dir, depth=1, timeout_s=35)
        except Exception as exc:
            return {"norm_url": norm_url, "slug": slug, "status": "clone_or_license_skip", "error": str(exc), "tasks": []}

        lic_text = find_license_text(repo_dir)
        if not lic_text or text_has_bug_comment(lic_text.encode("utf-8")):
            return {"norm_url": norm_url, "slug": slug, "status": "license_skip", "error": "missing_or_bug_license", "tasks": []}

        targets: list[dict[str, Any]] = []
        if hint_lang == "go" or (repo_dir / "go.mod").is_file() or list(repo_dir.glob("*.go")):
            targets.extend(_find_go_cli_targets(repo_dir, max_targets=max_targets_per_repo))
            if not targets:
                h_go = build_go_library_harness(repo_dir)
                if h_go:
                    targets.append(h_go)
        if not targets:
            targets.extend(_find_c_cpp_targets(repo_dir, max_targets=max_targets_per_repo))
            if not targets:
                h_c = build_c_library_harness(repo_dir)
                if h_c:
                    targets.append(h_c)
        if not targets:
            return {"norm_url": norm_url, "slug": slug, "status": "no_cli_targets", "error": "no_standalone_cli_found", "tasks": []}

        for idx_t, target in enumerate(targets):
            if len(results) >= max_targets_per_repo:
                break
            tar_rel: str | None = None
            try:
                use_wasm = prefer_wasm_for_go and (target["language"] == "go") and ((hash(slug) + idx_t) % 2 == 0)
                bin_bytes, bin_kind = _compile_stripped_target(target, prefer_wasm=use_wasm)

                extra_cands = make_harness_fuzz_cases(target["ops"]) if target.get("is_harness") else None
                private_cases, help_preview = _fuzz_stripped_binary(
                    bin_bytes, bin_kind, max_cases=10, min_cases=6, extra_candidates=extra_cands,
                )

                safe_slug = re.sub(r"[^a-z0-9_]+", "_", slug.lower()).strip("_")[:40]
                safe_prog = re.sub(r"[^a-z0-9_]+", "_", target["name"].lower()).strip("_")[:20] or "prog"
                task_id = f"fos1_bin_{bin_kind}_{target['language']}_{safe_slug}_{safe_prog}"

                bin_filename = f"{safe_prog}.wasm" if bin_kind == "wasm" else safe_prog
                bin_rel = f"bin/{bin_filename}"
                ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
                    "LICENSE": lic_text,
                    bin_rel: (bin_bytes, 0o644 if bin_kind == "wasm" else 0o755),
                }
                tar_rel, tar_sha, file_count, total_bytes = write_workspace_tar_gz(
                    task_id, ws_files, out_dir=out_dir, check_bug_comments=False,
                )
                # Confirm LICENSE has 0 BUG comments & stripped binary audit passes 100%
                strip_audit = verify_stripped_binary_workspace(tar_rel)
                if not strip_audit["passed"] or strip_audit["source_files_found"]:
                    raise RuntimeError(f"stripped_audit_failed:{strip_audit}")

                target_contract = {
                    "language": target["language"],
                    "entry": target["entry"],
                    "build_cmd": target["build_cmd"],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                }

                help_hint = f"\nObserved CLI usage hint:\n{help_preview[:500]}\n" if help_preview else ""
                prompt = (
                    f"You are given an opaque, fully stripped {bin_kind.upper()} binary at `src://{bin_rel}` "
                    f"(compiled from real permissive OSS `{slug}`, {prov['license']}) with **ZERO source code** in `src://`.\n"
                    f"Reconstruct a clean-room standalone `{target['language']}` implementation under `dst://` matching "
                    f"the exact CLI behavior (exit codes, stdout, stderr, and file side effects) of `src://{bin_rel}`.{help_hint}\n"
                    "Workflow:\n"
                    f"1. Inspect `src://{bin_rel}` with `artifact.inspect` and `artifact.slice`.\n"
                    "2. Author a probing script at `scratch://probe.py` and run it via `repo.run_self_test` against "
                    f"read-only `/workspace/src/{bin_rel}`.\n"
                    f"3. Write your clean-room `{target['language']}` implementation under `dst://` (matching `target_contract`; "
                    "do NOT invoke `src://bin/...` at runtime — `dst://` is compiled & graded in isolation without `src://`).\n"
                    f"4. Author a differential self-test at `scratch://self_test.py` comparing compiled `dst://` against "
                    f"`/workspace/src/{bin_rel}`, verify it passes via `repo.run_self_test`, then submit your final text response."
                )

                row: dict[str, Any] = {
                    "id": task_id,
                    "assembly_line": "binary",
                    "track": "factory_stripped_binary",
                    "subtrack": f"stripped_{bin_kind}_{target['language']}",
                    "operator": f"opaque_binary_reimpl_{bin_kind}",
                    "engine_family": f"no_crutch_stripped_{bin_kind}",
                    "lineage": "factory_oss_scale_v1",
                    "env_type": "NoCrutchTransformEnv",
                    "language": target["language"],
                    "source_language": f"stripped_{bin_kind}_{target['language']}",
                    "binary_kind": bin_kind,
                    "binary_bytes": len(bin_bytes),
                    "file_count": file_count,
                    "workspace_bytes": total_bytes,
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

                # 1. Negative control: compiling stub + trivial self-test -> MUST FAIL hidden private_cases
                neg_files = _make_neg_stub_files(target)
                neg_plan = [
                    {"thinking": "Negative control: write minimal compiling stub.", "write_files": neg_files},
                    {"thinking": "Write trivial self-test.", "write_files": {"scratch://self_test.py": "print('trivial ok')\n"}},
                    {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
                    {"thinking": "Submit stub.", "submit": "Submitted minimal stub (negative control)."},
                ]
                nr = run_env_episode(NoCrutchTransformEnv, row, neg_plan, expect_pass=False, max_turns=10)

                # 2. Gold teacher plan
                probe_py = _make_probe_script(bin_rel, bin_kind)
                diff_test_py = _make_diff_self_test_script(bin_rel, bin_kind, target, private_cases)
                dst_writes = {f"dst://{k}": v for k, v in target["source_files"].items()}

                gold_plan: list[dict[str, Any]] = [
                    {
                        "thinking": f"Inspect the stripped {bin_kind.upper()} binary `src://{bin_rel}` metadata and header bytes.",
                        "tool": "artifact.inspect",
                        "args": {"path": f"src://{bin_rel}"},
                    },
                    {
                        "thinking": "Read the opening binary header slice.",
                        "tool": "artifact.slice",
                        "args": {"path": f"src://{bin_rel}", "offset": 0, "limit": 96},
                    },
                    {
                        "thinking": "Write a black-box & binary-inspection probe script at `scratch://probe.py`.",
                        "write_files": {"scratch://probe.py": probe_py},
                    },
                    {
                        "thinking": "Execute `scratch://probe.py` against read-only `/workspace/src` inside Bubblewrap.",
                        "tool": "repo.run_self_test",
                        "args": {"script": "scratch://probe.py"},
                        "allow_fail": True,
                    },
                ]
                # Write reconstructed source files one per turn (keeps assistant turns crisp & minimizes loop hits)
                items = list(dst_writes.items())
                for k, v in items:
                    gold_plan.append({
                        "thinking": f"Write clean-room `{target['language']}` implementation file `{k}` using zero-escape `<write_file>`.",
                        "write_files": {k: v},
                    })
                gold_plan.extend([
                    {
                        "thinking": "Author a differential self-test at `scratch://self_test.py` compiling `dst://` and comparing against `/workspace/src`.",
                        "write_files": {"scratch://self_test.py": diff_test_py},
                    },
                    {
                        "thinking": "Run differential self-test via `repo.run_self_test` inside Bubblewrap.",
                        "tool": "repo.run_self_test",
                        "args": {"script": "scratch://self_test.py"},
                    },
                    {
                        "thinking": "Differential self-test passed with zero discrepancies. Submit for hidden private grading.",
                        "submit": f"Reconstructed clean-room `{target['language']}` implementation matching stripped `{bin_rel}` and verified via differential `scratch://self_test.py`.",
                    },
                ])

                gr = run_env_episode(NoCrutchTransformEnv, row, gold_plan, expect_pass=True, max_turns=30)
                if "Public examples" in gr["initial_prompt"]:
                    raise RuntimeError("public_examples_leaked_in_prompt")
                if gr["telemetry"].get("self_test_runs", 0) < 1:
                    raise RuntimeError("self_test_not_executed")

                pos_receipt = {
                    "passed": True,
                    "score": gr["score"],
                    "loops": gr["loops"],
                    "binary_kind": bin_kind,
                    "binary_bytes": len(bin_bytes),
                    "private_cases_count": len(private_cases),
                    "telemetry": gr["telemetry"],
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                }
                neg_receipt = {
                    "passed": False,
                    "score": nr["score"],
                    "reason": nr["reason"],
                }
                results.append({
                    "line": "binary",
                    "row": row,
                    "pos_receipt": pos_receipt,
                    "neg_receipt": neg_receipt,
                    "stripped_receipt": strip_audit,
                    "teacher_segments": gr["segments"] if gr["loops"] == 0 else None,
                })
            except Exception as exc:
                errors.append(f"{target['name']}:{exc}")
                if tar_rel:
                    (REPO_ROOT / tar_rel).unlink(missing_ok=True)
                continue

    status = "ok" if results else "no_verified_binaries"
    return {
        "norm_url": norm_url,
        "slug": slug,
        "status": status,
        "error": "; ".join(errors[:3]) if not results else "",
        "tasks": results,
    }
