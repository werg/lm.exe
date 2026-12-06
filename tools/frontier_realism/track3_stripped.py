"""Track 3: Opaque Stripped Binaries (`opaque_stripped_binaries`, 9 train + 3 dev = 12 tasks).

Compiles real permissive OSS C/C++/Go libraries with `-O2` and `strip --strip-all`
(8 native x86-64 ELF binaries) OR `GOOS=wasip1 GOARCH=wasm go build -ldflags="-s -w"`
+ `wasm-strip` (4 WebAssembly WASI binaries), with **ZERO source code in `src://`**
(ONLY `src://bin/<prog>` + `src://LICENSE`).

Runs in `NoCrutchTransformEnv` (zero public examples in prompt):
  - Agent inspects the opaque binary with `artifact.inspect` and `artifact.slice`,
  - Authors `scratch://probe.py` to run live disassembly/metadata/black-box probing
    (`file`, `readelf`, `strings`, `objdump`, `wasm-objdump`, and live input probing)
    against read-only `/workspace/src/bin/<prog>` inside Bubblewrap,
  - Re-implements the exact semantics cleanly in `dst://main.py`,
  - Differentially verifies `dst://main.py` against `/workspace/src/bin/<prog>` via
    `scratch://self_test.py` + `repo.run_self_test`,
  - Final submission is graded 100% semantically against authoritative outputs recorded
    directly from the real upstream stripped binary on hidden inputs!
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .common import (
    EMPTY_WORLD_SHA256,
    OUT_DIR,
    b64_bytes,
    b64_text,
    ensure_oss_repo,
    find_license_text,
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


def _compile_stripped_elf(
    build_dir: Path,
    driver_name: str,
    driver_src: str,
    compile_cmd: list[str],
    out_bin_name: str,
) -> bytes:
    """Compile C/C++ with -O2 -static and strip with `strip --strip-all`."""
    (build_dir / driver_name).write_text(driver_src, encoding="utf-8")
    out_path = build_dir / out_bin_name
    subprocess.run(compile_cmd, cwd=build_dir, check=True, capture_output=True, text=True, timeout=90)
    subprocess.run(["strip", "--strip-all", str(out_path)], check=True, capture_output=True, text=True, timeout=30)
    # Confirm truly stripped
    f_out = subprocess.check_output(["file", str(out_path)], text=True)
    if "stripped" not in f_out or "not stripped" in f_out:
        raise RuntimeError(f"ELF binary not stripped: {f_out}")
    return out_path.read_bytes()


def _compile_stripped_wasm(
    repo_dir: Path,
    pkg_import_sub: str,
    driver_go: str,
    out_wasm_name: str,
    *,
    single_pkg_rename: str | None = None,
) -> bytes:
    """Compile real upstream Go library + CLI driver to WASI WASM and strip with `wasm-strip`."""
    with tempfile.TemporaryDirectory(prefix="fr1_wasm_") as td:
        work = Path(td)
        if single_pkg_rename:
            # Copy non-test .go files from repo_dir directly into package main (GO111MODULE=off compatible)
            for p in sorted(repo_dir.glob("*.go")):
                if p.name.endswith("_test.go") or "_asm" in p.name or "_arm" in p.name or "_amd64" in p.name:
                    continue
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace(f"package {single_pkg_rename}", "package main", 1)
                # Remove build tags that exclude wasm (e.g., !appengine or asm guards)
                (work / ("up_" + p.name)).write_text(txt, encoding="utf-8")
            (work / "main.go").write_text(driver_go, encoding="utf-8")
            (work / "go.mod").write_text("module wasiprobe\n\ngo 1.22\n", encoding="utf-8")
        else:
            shutil.copytree(repo_dir, work / "lib", ignore=shutil.ignore_patterns(".git", "*_test.go"))
            (work / "main.go").write_text(driver_go, encoding="utf-8")
            req_ver = "v2.0.0" if pkg_import_sub.endswith("/v2") else "v0.0.0"
            (work / "go.mod").write_text(
                f"module wasiprobe\n\ngo 1.22\n\nrequire {pkg_import_sub} {req_ver}\nreplace {pkg_import_sub} => ./lib\n",
                encoding="utf-8",
            )
        out_path = work / out_wasm_name
        env = {
            **os.environ,
            "GOOS": "wasip1",
            "GOARCH": "wasm",
            "CGO_ENABLED": "0",
            "GOPROXY": "off",
            "GOSUMDB": "off",
            "GOTOOLCHAIN": "local",
        }
        proc = subprocess.run(
            ["go", "build", "-ldflags=-s -w", "-o", str(out_path), "."],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"WASM build failed: {proc.stderr[-800:]}")
        subprocess.run(["wasm-strip", str(out_path)], check=True, capture_output=True, text=True, timeout=30)
        return out_path.read_bytes()


def _observe_elf_binary(bin_bytes: bytes, cases_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the ACTUAL stripped x86-64 ELF binary on each case to record authoritative ground-truth outputs."""
    out_cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fr1_elf_obs_") as td:
        bp = Path(td) / "target_bin"
        bp.write_bytes(bin_bytes)
        bp.chmod(0o755)
        for ci in cases_in:
            argv = [str(a) for a in ci.get("argv", [])]
            stdin_b = ci.get("stdin", b"")
            proc = subprocess.run(
                [str(bp), *argv],
                input=stdin_b,
                capture_output=True,
                timeout=10,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Stripped ELF exited {proc.returncode}: {proc.stderr.decode(errors='replace')[:300]}")
            # Validate JSON stdout
            json.loads(proc.stdout.decode("utf-8"))
            out_cases.append({
                "argv": argv,
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(proc.stdout),
                    "stderr": b64_bytes(proc.stderr),
                    "world_sha256": EMPTY_WORLD_SHA256,
                },
            })
    return out_cases


def _observe_wasm_binary(wasm_bytes: bytes, cases_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the ACTUAL wasm-strip'd WASI binary via Node WASI on each case to record authoritative outputs."""
    out_cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fr1_wasm_obs_") as td:
        wp = Path(td) / "target.wasm"
        wp.write_bytes(wasm_bytes)
        rp = Path(td) / "run.mjs"
        rp.write_text(_WASI_RUNNER_JS, encoding="utf-8")
        for ci in cases_in:
            argv = [str(a) for a in ci.get("argv", [])]
            proc = subprocess.run(
                ["node", "--no-warnings", str(rp), str(wp), *argv],
                capture_output=True,
                timeout=15,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Stripped WASM exited {proc.returncode}: {proc.stderr.decode(errors='replace')[:300]}")
            json.loads(proc.stdout.decode("utf-8"))
            out_cases.append({
                "argv": argv,
                "stdin": "",
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(proc.stdout),
                    "stderr": "",
                    "world_sha256": EMPTY_WORLD_SHA256,
                },
            })
    return out_cases


def _build_stripped_task(
    *,
    task_id: str,
    split: str,
    bin_kind: str,  # "elf" or "wasm"
    slug: str,
    source_lang: str,
    bin_name: str,
    bin_bytes: bytes,
    prompt_spec: str,
    probe_script: str,
    self_test_script: str,
    gold_py: str,
    neg_py: str,
    private_cases: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    # STRICT: ZERO source code files anywhere in src:// — ONLY `bin/<bin_name>` and `LICENSE`!
    bin_rel = f"bin/{bin_name}"
    ws_files: dict[str, bytes | str | tuple[bytes | str, int]] = {
        "LICENSE": lic_text,
        bin_rel: (bin_bytes, 0o755 if bin_kind == "elf" else 0o644),
    }
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, ws_files, out_dir=out_dir)

    # Immediate audit: confirm stripped + ZERO source files
    strip_audit = verify_stripped_binary_workspace(tar_rel)
    if not strip_audit["passed"]:
        raise RuntimeError(f"{task_id}: stripped binary audit FAILED: {strip_audit}")

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    prompt = (
        f"You are given an opaque, fully stripped {bin_kind.upper()} binary at `src://{bin_rel}` "
        f"(compiled from real permissive OSS `{slug}`, {prov['license']}) with **ZERO source code** in `src://`.\n"
        f"{prompt_spec}\n"
        "Workflow:\n"
        f"1. Inspect `src://{bin_rel}` with `artifact.inspect` and `artifact.slice`.\n"
        "2. Author a live probing/reverse-engineering script at `scratch://probe.py` and run it via `repo.run_self_test` "
        f"against read-only `/workspace/src/{bin_rel}` (using `file`/`readelf`/`strings`/`objdump` or `wasm-objdump` and black-box probes).\n"
        "3. Write a clean-room standalone Python re-implementation at `dst://main.py` (do NOT invoke `src://bin/...` at runtime — "
        "`dst://` is verified in an isolated container without `src://`).\n"
        "4. Author a differential self-test at `scratch://self_test.py` comparing `dst://main.py` against `/workspace/src/"
        f"{bin_rel}`, verify it passes via `repo.run_self_test`, then submit your final text response."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": f"stripped_{bin_kind}",
        "operator": f"opaque_binary_reimpl_{bin_kind}",
        "engine_family": f"no_crutch_stripped_{bin_kind}",
        "lineage": "frontier_realism_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": "python",
        "source_language": f"stripped_{bin_kind}_{source_lang}",
        "binary_kind": bin_kind,
        "binary_bytes": len(bin_bytes),
        "workspace_bytes": len(bin_bytes) + len(lic_text.encode("utf-8")),
        "workspace_tar_sha256": tar_sha,
        "stripped_audit": strip_audit,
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
            "thinking": f"Inspect the stripped binary `src://{bin_rel}` via `artifact.inspect` to confirm format, magic, and size.",
            "tool": "artifact.inspect",
            "args": {"path": f"src://{bin_rel}"},
        },
        {
            "thinking": "Read the leading binary header bytes via `artifact.slice`.",
            "tool": "artifact.slice",
            "args": {"path": f"src://{bin_rel}", "offset": 0, "length": 128, "encoding": "hex"},
        },
        {
            "thinking": "Write a live binary inspection & black-box probing script at `scratch://probe.py` to examine the stripped binary's sections/strings and exact I/O behavior inside Bubblewrap.",
            "write_files": {"scratch://probe.py": probe_script},
        },
        {
            "thinking": "Run `scratch://probe.py` via `repo.run_self_test` to capture live probe outputs from the stripped binary.",
            "tool": "repo.run_self_test",
            "args": {"script": "scratch://probe.py"},
        },
        {
            "thinking": "Implement the standalone clean-room re-implementation at `dst://main.py` using zero-escape `<write_file>`.",
            "write_files": {"dst://main.py": gold_py},
        },
        {
            "thinking": "Author a differential test harness at `scratch://self_test.py` comparing `dst://main.py` directly against the stripped binary on edge-case inputs.",
            "write_files": {"scratch://self_test.py": self_test_script},
        },
        {
            "thinking": "Execute `scratch://self_test.py` via `repo.run_self_test` to confirm 100% behavioral equivalence with the stripped binary.",
            "tool": "repo.run_self_test",
            "args": {"script": "scratch://self_test.py"},
        },
        {
            "thinking": "Differential self-test against the stripped binary passed 100%. Submit final response for hidden verification.",
            "submit": f"Reverse-engineered stripped {bin_kind.upper()} binary `src://{bin_rel}`, implemented standalone clean-room `dst://main.py`, and verified exact equivalence via `scratch://self_test.py`.",
        },
    ]

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: write broken implementation.",
            "write_files": {"dst://main.py": neg_py},
        },
        {
            "thinking": "Submit broken negative control.",
            "submit": "Negative control submission.",
        },
    ]
    return "no_crutch", row, gold_plan, neg_plan


def _elf_probe_script(bin_name: str, sample_inputs: list[bytes]) -> str:
    samples_repr = [s.decode("utf-8") for s in sample_inputs]
    return (
        "import os, subprocess\n"
        f"bp = os.path.join(os.environ['SRC_DIR'], 'bin', {bin_name!r})\n"
        "for cmd in (['file', bp], ['readelf', '-S', bp]):\n"
        "    p = subprocess.run(cmd, capture_output=True, text=True)\n"
        "    print(cmd[0], p.stdout[:240].replace('\\n', ' | '))\n"
        f"for raw in {samples_repr!r}:\n"
        "    p = subprocess.run([bp], input=raw, text=True, capture_output=True, check=True)\n"
        "    print('PROBE:', raw.strip(), '=>', p.stdout.strip())\n"
    )


def _elf_diff_script(bin_name: str, diff_inputs: list[bytes]) -> str:
    samples_repr = [s.decode("utf-8") for s in diff_inputs]
    return (
        "import json, os, subprocess, sys\n"
        f"bp = os.path.join(os.environ['SRC_DIR'], 'bin', {bin_name!r})\n"
        "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
        f"for raw in {samples_repr!r}:\n"
        "    r_bin = subprocess.run([bp], input=raw, text=True, capture_output=True, check=True)\n"
        "    r_dst = subprocess.run([sys.executable, dst], input=raw, text=True, capture_output=True, check=True)\n"
        "    assert json.loads(r_bin.stdout) == json.loads(r_dst.stdout), f'mismatch: {r_bin.stdout!r} != {r_dst.stdout!r}'\n"
        "print('DIFF_SELF_TEST_OK', len(" + repr(samples_repr) + "))\n"
    )


def _wasm_probe_script(bin_name: str, sample_argvs: list[list[str]]) -> str:
    return (
        "import os, subprocess\n"
        f"wp = os.path.join(os.environ['SRC_DIR'], 'bin', {bin_name!r})\n"
        "p = subprocess.run(['wasm-objdump', '-h', wp], capture_output=True, text=True)\n"
        "print('WASM_SECTIONS:', p.stdout[:320].replace('\\n', ' | '))\n"
        f"runner = {repr(_WASI_RUNNER_JS)}\n"
        "with open('/tmp/wasi_run.mjs', 'w') as fh: fh.write(runner)\n"
        f"for argv in {sample_argvs!r}:\n"
        "    r = subprocess.run(['node', '--no-warnings', '/tmp/wasi_run.mjs', wp, *argv], capture_output=True, text=True, check=True)\n"
        "    print('PROBE:', argv, '=>', r.stdout.strip())\n"
    )


def _wasm_diff_script(bin_name: str, diff_argvs: list[list[str]]) -> str:
    return (
        "import json, os, subprocess, sys\n"
        f"wp = os.path.join(os.environ['SRC_DIR'], 'bin', {bin_name!r})\n"
        "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
        f"runner = {repr(_WASI_RUNNER_JS)}\n"
        "with open('/tmp/wasi_run.mjs', 'w') as fh: fh.write(runner)\n"
        f"for argv in {diff_argvs!r}:\n"
        "    r_w = subprocess.run(['node', '--no-warnings', '/tmp/wasi_run.mjs', wp, *argv], capture_output=True, text=True, check=True)\n"
        "    r_d = subprocess.run([sys.executable, dst, *argv], capture_output=True, text=True, check=True)\n"
        "    assert json.loads(r_w.stdout) == json.loads(r_d.stdout), f'mismatch: {r_w.stdout!r} != {r_d.stdout!r}'\n"
        "print('WASM_DIFF_OK', len(" + repr(diff_argvs) + "))\n"
    )


def build_track3_tasks(*, out_dir: Path = OUT_DIR) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # =====================================================================
    # 1. ELF Train: kokke/tiny-bignum-c (Unlicense, C) — 1024-bit unsigned hex big-int ops
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("kokke/tiny-bignum-c", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <string.h>\n#include \"bn.h\"\n"
            "int main(void) {\n"
            "  char op[16], ha[512], hb[512], out[512];\n"
            "  if (scanf(\"%15s %511s %511s\", op, ha, hb) != 3) return 1;\n"
            "  struct bn a, b, c;\n"
            "  bignum_from_string(&a, ha, (int)strlen(ha));\n"
            "  bignum_from_string(&b, hb, (int)strlen(hb));\n"
            "  bignum_init(&c);\n"
            "  if (strcmp(op, \"add\") == 0) bignum_add(&a, &b, &c);\n"
            "  else if (strcmp(op, \"sub\") == 0) bignum_sub(&a, &b, &c);\n"
            "  else if (strcmp(op, \"mul\") == 0) bignum_mul(&a, &b, &c);\n"
            "  else if (strcmp(op, \"div\") == 0) bignum_div(&a, &b, &c);\n"
            "  else if (strcmp(op, \"mod\") == 0) bignum_mod(&a, &b, &c);\n"
            "  else if (strcmp(op, \"xor\") == 0) bignum_xor(&a, &b, &c);\n"
            "  else return 2;\n"
            "  bignum_to_string(&c, out, sizeof(out));\n"
            "  printf(\"{\\\"op\\\":\\\"%s\\\",\\\"hex\\\":\\\"%s\\\",\\\"cmp\\\":%d}\\n\", op, out, bignum_cmp(&a, &b));\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_bn_") as td:
            bd = Path(td)
            shutil.copy2(d / "bn.c", bd / "bn.c")
            shutil.copy2(d / "bn.h", bd / "bn.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "bn.c", "-o", "bignum_cli"], "bignum_cli")
        cases_in = [
            {"stdin": b"add 0000000000000000000000010000000f 00000000000000000000000000000005\n"},
            {"stdin": b"mul 0000000000000000deadbeef12345678 00000000000000000000000000010001\n"},
            {"stdin": b"div 00000000000000010000000000000000 00000000000000000000000000000007\n"},
            {"stdin": b"mod 00000000ffffffffffffffffffffffff 000000000000000000000000000003e5\n"},
            {"stdin": b"xor 00000000abcdef0123456789fedcba98 000000000f0f0f0f0f0f0f0f0f0f0f0f\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "op, ha, hb = sys.stdin.read().split()\n"
            "a, b = int(ha, 16), int(hb, 16)\n"
            "mask = (1 << 1024) - 1\n"
            "if op == 'add': c = (a + b) & mask\n"
            "elif op == 'sub': c = (a - b) & mask\n"
            "elif op == 'mul': c = (a * b) & mask\n"
            "elif op == 'div': c = a // b\n"
            "elif op == 'mod': c = a % b\n"
            "elif op == 'xor': c = a ^ b\n"
            "else: raise SystemExit(2)\n"
            "cmp_v = 1 if a > b else (-1 if a < b else 0)\n"
            "h = f'{c:x}' if c else ''\n"
            "print(json.dumps({'op': op, 'hex': h, 'cmp': cmp_v}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'op': 'err', 'hex': '0', 'cmp': 0}))\n"
        probes = [b"add 000000000000000a 0000000000000005\n", b"mul 0000000000000010 0000000000000020\n"]
        diffs = [b"add 00000000ffffffff 0000000000000001\n", b"sub 0000000000000100 0000000000000001\n", b"div 0000000000000064 0000000000000007\n", b"mod 0000000000000064 0000000000000007\n", b"xor 00000000a5a5a5a5 000000005a5a5a5a\n"]
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-tiny-bignum",
            split="train",
            bin_kind="elf",
            slug="kokke/tiny-bignum-c",
            source_lang="c",
            bin_name="bignum_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF reads `<op> <hex_a> <hex_b>` on stdin (`op` in `add|sub|mul|div|mod|xor` with 8-hex-digit-padded big-int hex strings) and prints JSON `{\"op\":...,\"hex\":...,\"cmp\":...}`. Probe its exact hex zero-padding and comparison convention and re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("bignum_cli", probes),
            self_test_script=_elf_diff_script("bignum_cli", diffs),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] tiny-bignum-c: {exc}", flush=True)

    # =====================================================================
    # 2. ELF Train: tidwall/hashmap.c (MIT, C) — SipHash-backed KV store binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("tidwall/hashmap.c", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include \"hashmap.h\"\n"
            "typedef struct { char key[64]; long long val; } Entry;\n"
            "static int e_cmp(const void *a, const void *b, void *ud) { (void)ud; return strcmp(((const Entry*)a)->key, ((const Entry*)b)->key); }\n"
            "static uint64_t e_hash(const void *item, uint64_t s0, uint64_t s1) { const Entry *e = item; return hashmap_sip(e->key, strlen(e->key), s0, s1); }\n"
            "static int str_cmp(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }\n"
            "int main(void) {\n"
            "  struct hashmap *m = hashmap_new(sizeof(Entry), 0, 0x1234, 0x5678, e_hash, e_cmp, NULL, NULL);\n"
            "  char cmd[16], k[64]; long long v; long long hits = 0, misses = 0, sum_gets = 0;\n"
            "  while (scanf(\"%15s\", cmd) == 1) {\n"
            "    if (strcmp(cmd, \"SET\") == 0 && scanf(\"%63s %lld\", k, &v) == 2) {\n"
            "      Entry e; memset(&e, 0, sizeof(e)); strncpy(e.key, k, 63); e.val = v; hashmap_set(m, &e);\n"
            "    } else if (strcmp(cmd, \"DEL\") == 0 && scanf(\"%63s\", k) == 1) {\n"
            "      Entry q; memset(&q, 0, sizeof(q)); strncpy(q.key, k, 63); hashmap_delete(m, &q);\n"
            "    } else if (strcmp(cmd, \"GET\") == 0 && scanf(\"%63s\", k) == 1) {\n"
            "      Entry q; memset(&q, 0, sizeof(q)); strncpy(q.key, k, 63);\n"
            "      const Entry *res = hashmap_get(m, &q);\n"
            "      if (res) { hits++; sum_gets += res->val; } else { misses++; }\n"
            "    }\n"
            "  }\n"
            "  size_t n = hashmap_count(m);\n"
            "  const char **keys = calloc(n ? n : 1, sizeof(char*));\n"
            "  size_t iter = 0, idx = 0; void *item;\n"
            "  while (hashmap_iter(m, &iter, &item)) keys[idx++] = ((Entry*)item)->key;\n"
            "  qsort(keys, idx, sizeof(char*), str_cmp);\n"
            "  printf(\"{\\\"count\\\":%zu,\\\"hits\\\":%lld,\\\"misses\\\":%lld,\\\"sum_gets\\\":%lld,\\\"keys\\\":[\", n, hits, misses, sum_gets);\n"
            "  for (size_t i = 0; i < idx; i++) printf(\"%s\\\"%s\\\"\", i ? \",\" : \"\", keys[i]);\n"
            "  printf(\"]}\\n\");\n"
            "  free(keys); hashmap_free(m); return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_hm_") as td:
            bd = Path(td)
            shutil.copy2(d / "hashmap.c", bd / "hashmap.c")
            shutil.copy2(d / "hashmap.h", bd / "hashmap.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "hashmap.c", "-o", "kv_cli"], "kv_cli")
        cases_in = [
            {"stdin": b"SET a 10\nSET b 20\nGET a\nGET c\nDEL a\nGET a\n"},
            {"stdin": b"SET x 5\nSET x 15\nSET y -3\nGET x\nGET y\n"},
            {"stdin": b"DEL missing\nSET k1 100\nSET k2 200\nSET k3 300\nDEL k2\nGET k1\nGET k2\nGET k3\n"},
            {"stdin": b"SET alpha 1\nSET beta 2\nSET gamma 3\nGET alpha\nGET beta\nGET gamma\nDEL alpha\nDEL beta\nDEL gamma\n"},
            {"stdin": b"SET z 999\nSET a -500\nGET z\nGET a\nGET z\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "m = {}; hits = misses = sum_gets = 0\n"
            "for ln in sys.stdin:\n"
            "    p = ln.split()\n"
            "    if not p: continue\n"
            "    if p[0] == 'SET': m[p[1]] = int(p[2])\n"
            "    elif p[0] == 'DEL': m.pop(p[1], None)\n"
            "    elif p[0] == 'GET':\n"
            "        if p[1] in m: hits += 1; sum_gets += m[p[1]]\n"
            "        else: misses += 1\n"
            "print(json.dumps({'count': len(m), 'hits': hits, 'misses': misses, 'sum_gets': sum_gets, 'keys': sorted(m)}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'count': 0, 'hits': 0, 'misses': 0, 'sum_gets': 0, 'keys': []}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-hashmap-kv",
            split="train",
            bin_kind="elf",
            slug="tidwall/hashmap.c",
            source_lang="c",
            bin_name="kv_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF processes `SET <k> <int>`, `DEL <k>`, and `GET <k>` commands on stdin and prints a JSON summary. Probe its exact output schema and semantics and re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("kv_cli", [b"SET a 7\nGET a\nGET b\n"]),
            self_test_script=_elf_diff_script("kv_cli", [b"SET k 1\nSET k 2\nGET k\nDEL k\nGET k\n", b"SET b 10\nSET a 20\nGET a\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] hashmap.c: {exc}", flush=True)

    # =====================================================================
    # 3. ELF Train: rxi/microtar (MIT, C) — POSIX ustar tar archive packer/reader binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("rxi/microtar", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include \"microtar.h\"\n"
            "int main(void) {\n"
            "  mtar_t tar;\n"
            "  const char *path = \"/tmp/mtar_probe.tar\";\n"
            "  if (mtar_open(&tar, path, \"w\") != MTAR_ESUCCESS) return 1;\n"
            "  char name[128], body[512];\n"
            "  while (scanf(\"%127s %511s\", name, body) == 2) {\n"
            "    mtar_write_file_header(&tar, name, (unsigned)strlen(body));\n"
            "    mtar_write_data(&tar, body, (unsigned)strlen(body));\n"
            "  }\n"
            "  mtar_finalize(&tar);\n"
            "  mtar_close(&tar);\n"
            "  FILE *f = fopen(path, \"rb\"); fseek(f, 0, SEEK_END); long sz = ftell(f); fclose(f);\n"
            "  if (mtar_open(&tar, path, \"r\") != MTAR_ESUCCESS) return 2;\n"
            "  mtar_header_t h; int count = 0; unsigned total_payload = 0;\n"
            "  printf(\"{\\\"tar_bytes\\\":%ld,\\\"entries\\\":[\", sz);\n"
            "  while (mtar_read_header(&tar, &h) != MTAR_ENULLRECORD) {\n"
            "    if (count) printf(\",\");\n"
            "    printf(\"{\\\"name\\\":\\\"%s\\\",\\\"size\\\":%u}\", h.name, h.size);\n"
            "    total_payload += h.size; count++;\n"
            "    mtar_next(&tar);\n"
            "  }\n"
            "  mtar_close(&tar); remove(path);\n"
            "  printf(\"],\\\"count\\\":%d,\\\"total_payload\\\":%u}\\n\", count, total_payload);\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_mtar_") as td:
            bd = Path(td)
            shutil.copy2(d / "src/microtar.c", bd / "microtar.c")
            shutil.copy2(d / "src/microtar.h", bd / "microtar.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "microtar.c", "-o", "tar_cli"], "tar_cli")
        cases_in = [
            {"stdin": b"a.txt hello\nb.txt world123\n"},
            {"stdin": b"dir/one.log alpha\ndir/two.log betagamma\nroot.cfg x\n"},
            {"stdin": b"big.dat " + b"A" * 510 + b"\n"},
            {"stdin": b"exact512.dat " + b"B" * 511 + b"\nsmall.txt ok\n"},
            {"stdin": b"only.txt single_entry\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "entries = []\n"
            "tar_bytes = 0\n"
            "total_payload = 0\n"
            "for ln in sys.stdin:\n"
            "    p = ln.split()\n"
            "    if len(p) < 2: continue\n"
            "    name, body = p[0], p[1].encode('utf-8')\n"
            "    sz = len(body)\n"
            "    entries.append({'name': name, 'size': sz})\n"
            "    total_payload += sz\n"
            "    blocks = (sz + 511) // 512\n"
            "    tar_bytes += 512 + blocks * 512\n"
            "tar_bytes += 1024\n"
            "print(json.dumps({'tar_bytes': tar_bytes, 'entries': entries, 'count': len(entries), 'total_payload': total_payload}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'tar_bytes': 0, 'entries': [], 'count': 0, 'total_payload': 0}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-microtar-pack",
            split="train",
            bin_kind="elf",
            slug="rxi/microtar",
            source_lang="c",
            bin_name="tar_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF reads `<name> <token_body>` pairs on stdin, packs them into a POSIX tar archive via microtar, and reports exact `tar_bytes` (including 512-byte header/data block padding and EOF blocks), `entries`, `count`, and `total_payload`. Probe and re-implement it cleanly in `dst://main.py`.",
            probe_script=_elf_probe_script("tar_cli", [b"a.txt hi\n", b"a.txt hi\nb.txt hello\n"]),
            self_test_script=_elf_diff_script("tar_cli", [b"x.txt abc\ny.txt defgh\n", b"long.bin " + b"Z" * 511 + b"\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] microtar: {exc}", flush=True)

    # =====================================================================
    # 4. ELF Train: skeeto/optparse (Unlicense, C) — POSIX/GNU flag parser binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("skeeto/optparse", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
            "#define OPTPARSE_IMPLEMENTATION\n#include \"optparse.h\"\n"
            "int main(void) {\n"
            "  char buf[2048]; size_t n = fread(buf, 1, sizeof(buf)-1, stdin); buf[n] = '\\0';\n"
            "  char *argv[64]; int argc = 1; argv[0] = \"prog\";\n"
            "  char *tok = strtok(buf, \" \\t\\r\\n\");\n"
            "  while (tok && argc < 63) { argv[argc++] = tok; tok = strtok(NULL, \" \\t\\r\\n\"); }\n"
            "  argv[argc] = NULL;\n"
            "  struct optparse_long longopts[] = {\n"
            "    {\"verbose\", 'v', OPTPARSE_NONE},\n"
            "    {\"count\",   'c', OPTPARSE_REQUIRED},\n"
            "    {\"output\",  'o', OPTPARSE_REQUIRED},\n"
            "    {0}\n"
            "  };\n"
            "  struct optparse opts; optparse_init(&opts, argv);\n"
            "  int verbose = 0, count = 0; const char *output = \"\"; int opt; int bad = 0;\n"
            "  while ((opt = optparse_long(&opts, longopts, NULL)) != -1) {\n"
            "    if (opt == 'v') verbose++;\n"
            "    else if (opt == 'c') count = atoi(opts.optarg);\n"
            "    else if (opt == 'o') output = opts.optarg;\n"
            "    else if (opt == '?') bad++;\n"
            "  }\n"
            "  printf(\"{\\\"verbose\\\":%d,\\\"count\\\":%d,\\\"output\\\":\\\"%s\\\",\\\"errors\\\":%d,\\\"pos\\\":[\", verbose, count, output, bad);\n"
            "  int first = 1; char *arg;\n"
            "  while ((arg = optparse_arg(&opts))) { printf(\"%s\\\"%s\\\"\", first ? \"\" : \",\", arg); first = 0; }\n"
            "  printf(\"]}\\n\");\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_opt_") as td:
            bd = Path(td)
            shutil.copy2(d / "optparse.h", bd / "optparse.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "-o", "flags_cli"], "flags_cli")
        cases_in = [
            {"stdin": b"-vv -c 12 --output=out.txt file1 file2\n"},
            {"stdin": b"--verbose --count 5 -o res.bin -- -v --unknown\n"},
            {"stdin": b"pos1 -v pos2 -c42 pos3\n"},
            {"stdin": b"-v -x --output report.json target\n"},
            {"stdin": b"--count=99 --verbose --verbose a b c\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "toks = sys.stdin.read().split()\n"
            "verbose = count = errors = 0\n"
            "output = ''\n"
            "pos = []\n"
            "i = 0\n"
            "end_opts = False\n"
            "while i < len(toks):\n"
            "    t = toks[i]; i += 1\n"
            "    if end_opts or not t.startswith('-') or t == '-':\n"
            "        pos.append(t); continue\n"
            "    if t == '--':\n"
            "        end_opts = True; continue\n"
            "    if t.startswith('--'):\n"
            "        body = t[2:]\n"
            "        if '=' in body:\n"
            "            k, val = body.split('=', 1)\n"
            "            has_eq = True\n"
            "        else:\n"
            "            k, val, has_eq = body, None, False\n"
            "        if k == 'verbose' and not has_eq: verbose += 1\n"
            "        elif k == 'count':\n"
            "            if not has_eq:\n"
            "                if i < len(toks): val = toks[i]; i += 1\n"
            "                else: errors += 1; continue\n"
            "            count = int(val)\n"
            "        elif k == 'output':\n"
            "            if not has_eq:\n"
            "                if i < len(toks): val = toks[i]; i += 1\n"
            "                else: errors += 1; continue\n"
            "            output = val\n"
            "        else:\n"
            "            errors += 1\n"
            "    else:\n"
            "        j = 1\n"
            "        while j < len(t):\n"
            "            ch = t[j]; j += 1\n"
            "            if ch == 'v': verbose += 1\n"
            "            elif ch in ('c', 'o'):\n"
            "                if j < len(t):\n"
            "                    val = t[j:]; j = len(t)\n"
            "                elif i < len(toks):\n"
            "                    val = toks[i]; i += 1\n"
            "                else:\n"
            "                    errors += 1; break\n"
            "                if ch == 'c': count = int(val)\n"
            "                else: output = val\n"
            "            else:\n"
            "                errors += 1\n"
            "print(json.dumps({'verbose': verbose, 'count': count, 'output': output, 'errors': errors, 'pos': pos}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'verbose': 0, 'count': 0, 'output': '', 'errors': 0, 'pos': []}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-optparse-flags",
            split="train",
            bin_kind="elf",
            slug="skeeto/optparse",
            source_lang="c",
            bin_name="flags_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF parses whitespace-separated POSIX/GNU CLI tokens from stdin (supporting short clusters, `--long=val`, `--` end-of-options, permuted positional args, and unknown-flag error counting) and outputs JSON. Probe its exact flags and semantics and re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("flags_cli", [b"-vv -c 3 --output=a.txt x y\n", b"-x -- -v\n"]),
            self_test_script=_elf_diff_script("flags_cli", [b"-v --verbose -c7 -o hi.txt p1 p2\n", b"a -v b -- -c 1\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] optparse: {exc}", flush=True)

    # =====================================================================
    # 5. ELF Train: ebiggers/libdeflate (MIT, C) — CRC32 + Adler32 + deflate roundtrip binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("ebiggers/libdeflate", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n"
            "#include \"libdeflate.h\"\n"
            "int main(void) {\n"
            "  uint8_t buf[65536]; size_t n = fread(buf, 1, sizeof(buf), stdin);\n"
            "  uint32_t crc = libdeflate_crc32(0, buf, n);\n"
            "  uint32_t adl = libdeflate_adler32(1, buf, n);\n"
            "  struct libdeflate_compressor *c = libdeflate_alloc_compressor(6);\n"
            "  uint8_t comp[70000], dec[65536];\n"
            "  size_t csz = libdeflate_zlib_compress(c, buf, n, comp, sizeof(comp));\n"
            "  struct libdeflate_decompressor *dc = libdeflate_alloc_decompressor();\n"
            "  size_t out_n = 0;\n"
            "  int rc = libdeflate_zlib_decompress(dc, comp, csz, dec, sizeof(dec), &out_n);\n"
            "  int ok = (rc == LIBDEFLATE_SUCCESS && out_n == n && memcmp(buf, dec, n) == 0);\n"
            "  printf(\"{\\\"len\\\":%zu,\\\"crc32\\\":\\\"%08x\\\",\\\"adler32\\\":\\\"%08x\\\",\\\"roundtrip_ok\\\":%s}\\n\", n, crc, adl, ok ? \"true\" : \"false\");\n"
            "  libdeflate_free_compressor(c); libdeflate_free_decompressor(dc);\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_ldef_") as td:
            bd = Path(td)
            subprocess.run(
                ["cmake", "-S", str(d), "-B", str(bd / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLIBDEFLATE_BUILD_SHARED_LIB=OFF", "-DLIBDEFLATE_BUILD_GZIP=OFF"],
                check=True, capture_output=True, timeout=60,
            )
            subprocess.run(["cmake", "--build", str(bd / "build"), "--target", "libdeflate_static", "-j4"], check=True, capture_output=True, timeout=60)
            bin_b = _compile_stripped_elf(
                bd,
                "cli.c",
                driver_c,
                ["gcc", "-O2", "-static", f"-I{d}", "cli.c", str(bd / "build/libdeflate.a"), "-o", "deflate_cli"],
                "deflate_cli",
            )
        cases_in = [
            {"stdin": b"hello stripped libdeflate world!\n"},
            {"stdin": b""},
            {"stdin": b"ABCD" * 250},
            {"stdin": bytes(range(256))},
            {"stdin": b"The quick brown fox jumps over the lazy dog 0123456789"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys, zlib\n"
            "raw = sys.stdin.buffer.read()\n"
            "crc = zlib.crc32(raw) & 0xffffffff\n"
            "adl = zlib.adler32(raw) & 0xffffffff\n"
            "comp = zlib.compress(raw, 6)\n"
            "ok = zlib.decompress(comp) == raw\n"
            "print(json.dumps({'len': len(raw), 'crc32': f'{crc:08x}', 'adler32': f'{adl:08x}', 'roundtrip_ok': ok}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.buffer.read()\nprint(json.dumps({'len': 0, 'crc32': '00000000', 'adler32': '00000000', 'roundtrip_ok': False}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-libdeflate-crc-adler",
            split="train",
            bin_kind="elf",
            slug="ebiggers/libdeflate",
            source_lang="c",
            bin_name="deflate_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF reads arbitrary bytes from stdin, computes two standard 32-bit checksums plus a zlib round-trip check, and prints JSON. Probe its outputs on known inputs to identify both checksums and exact hex formatting, then re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("deflate_cli", [b"hello", b""]),
            self_test_script=_elf_diff_script("deflate_cli", [b"123456789", b"abc" * 50, b""]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] libdeflate: {exc}", flush=True)

    # =====================================================================
    # 6. ELF Train: lvandeve/lodepng (Zlib, C++) — PNG encode/decode pixel checksum binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("lvandeve/lodepng", depth=1)
        driver_cpp = (
            "#include <cstdio>\n#include <cstdint>\n#include <vector>\n#include \"lodepng.h\"\n"
            "int main() {\n"
            "  unsigned w = 0, h = 0, seed = 0;\n"
            "  if (std::scanf(\"%u %u %u\", &w, &h, &seed) != 3) return 1;\n"
            "  std::vector<unsigned char> img(w * h * 4);\n"
            "  for (unsigned y = 0; y < h; y++) {\n"
            "    for (unsigned x = 0; x < w; x++) {\n"
            "      size_t p = (y * w + x) * 4;\n"
            "      img[p+0] = (unsigned char)((x * 17 + y * 31 + seed) & 255);\n"
            "      img[p+1] = (unsigned char)((x * 23 + y * 13 + seed * 3) & 255);\n"
            "      img[p+2] = (unsigned char)((x * 7 + y * 41 + seed * 5) & 255);\n"
            "      img[p+3] = 255;\n"
            "    }\n"
            "  }\n"
            "  std::vector<unsigned char> png;\n"
            "  if (lodepng::encode(png, img, w, h) != 0) return 2;\n"
            "  std::vector<unsigned char> dec; unsigned dw = 0, dh = 0;\n"
            "  if (lodepng::decode(dec, dw, dh, png) != 0) return 3;\n"
            "  uint64_t rsum = 0, gsum = 0, bsum = 0;\n"
            "  for (size_t i = 0; i < dec.size(); i += 4) { rsum += dec[i]; gsum += dec[i+1]; bsum += dec[i+2]; }\n"
            "  bool eq = (dw == w && dh == h && dec == img);\n"
            "  std::printf(\"{\\\"w\\\":%u,\\\"h\\\":%u,\\\"rsum\\\":%llu,\\\"gsum\\\":%llu,\\\"bsum\\\":%llu,\\\"png_magic\\\":\\\"%02x%02x%02x%02x\\\",\\\"roundtrip\\\":%s}\\n\",\n"
            "    dw, dh, (unsigned long long)rsum, (unsigned long long)gsum, (unsigned long long)bsum,\n"
            "    png[0], png[1], png[2], png[3], eq ? \"true\" : \"false\");\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_lpng_") as td:
            bd = Path(td)
            shutil.copy2(d / "lodepng.cpp", bd / "lodepng.cpp")
            shutil.copy2(d / "lodepng.h", bd / "lodepng.h")
            bin_b = _compile_stripped_elf(bd, "cli.cpp", driver_cpp, ["g++", "-O2", "-static", "cli.cpp", "lodepng.cpp", "-o", "png_cli"], "png_cli")
        cases_in = [
            {"stdin": b"4 3 7\n"},
            {"stdin": b"8 8 42\n"},
            {"stdin": b"1 1 0\n"},
            {"stdin": b"16 5 99\n"},
            {"stdin": b"7 9 255\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "w, h, seed = map(int, sys.stdin.read().split())\n"
            "rsum = gsum = bsum = 0\n"
            "for y in range(h):\n"
            "    for x in range(w):\n"
            "        rsum += (x * 17 + y * 31 + seed) & 255\n"
            "        gsum += (x * 23 + y * 13 + seed * 3) & 255\n"
            "        bsum += (x * 7 + y * 41 + seed * 5) & 255\n"
            "print(json.dumps({'w': w, 'h': h, 'rsum': rsum, 'gsum': gsum, 'bsum': bsum, 'png_magic': '89504e47', 'roundtrip': True}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'w': 0, 'h': 0, 'rsum': 0, 'gsum': 0, 'bsum': 0, 'png_magic': '00000000', 'roundtrip': False}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-elf-lodepng-rgba",
            split="train",
            bin_kind="elf",
            slug="lvandeve/lodepng",
            source_lang="cpp",
            bin_name="png_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF reads `<w> <h> <seed>` on stdin, synthesizes an RGBA image using a deterministic linear pixel formula, encodes & decodes it via LodePNG, and prints JSON `{w, h, rsum, gsum, bsum, png_magic, roundtrip}`. Probe small grids (e.g., 1x1, 2x1, 1x2) and/or disassemble the loop to recover the exact RGB multipliers mod 256, then re-implement in `dst://main.py`.",
            probe_script=_elf_probe_script("png_cli", [b"1 1 0\n", b"1 1 1\n", b"2 1 0\n", b"1 2 0\n"]),
            self_test_script=_elf_diff_script("png_cli", [b"3 4 5\n", b"5 2 19\n", b"10 10 123\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] lodepng: {exc}", flush=True)

    # =====================================================================
    # 7. ELF Dev (held-out repo!): attractivechaos/klib (MIT, C) — khash word-frequency ranker
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("attractivechaos/klib", depth=1)
        driver_c = (
            "#include <ctype.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include \"khash.h\"\n"
            "KHASH_MAP_INIT_STR(wf, int)\n"
            "typedef struct { const char *w; int c; } Pair;\n"
            "static int pcmp(const void *a, const void *b) {\n"
            "  const Pair *x = a, *y = b;\n"
            "  if (x->c != y->c) return y->c - x->c;\n"
            "  return strcmp(x->w, y->w);\n"
            "}\n"
            "int main(void) {\n"
            "  khash_t(wf) *h = kh_init(wf);\n"
            "  char tok[128]; int total = 0;\n"
            "  while (scanf(\"%127s\", tok) == 1) {\n"
            "    for (char *p = tok; *p; p++) *p = (char)tolower((unsigned char)*p);\n"
            "    int absent; khint_t k = kh_put(wf, h, tok, &absent);\n"
            "    if (absent) { kh_key(h, k) = strdup(tok); kh_val(h, k) = 1; }\n"
            "    else { kh_val(h, k)++; }\n"
            "    total++;\n"
            "  }\n"
            "  int uniq = (int)kh_size(h);\n"
            "  Pair *arr = calloc(uniq ? uniq : 1, sizeof(Pair));\n"
            "  int idx = 0;\n"
            "  for (khint_t k = kh_begin(h); k != kh_end(h); ++k) if (kh_exist(h, k)) { arr[idx].w = kh_key(h, k); arr[idx].c = kh_val(h, k); idx++; }\n"
            "  qsort(arr, idx, sizeof(Pair), pcmp);\n"
            "  int top = idx < 3 ? idx : 3;\n"
            "  printf(\"{\\\"total\\\":%d,\\\"unique\\\":%d,\\\"top3\\\":[\", total, uniq);\n"
            "  for (int i = 0; i < top; i++) printf(\"%s[\\\"%s\\\",%d]\", i ? \",\" : \"\", arr[i].w, arr[i].c);\n"
            "  printf(\"]}\\n\");\n"
            "  return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_klib_") as td:
            bd = Path(td)
            shutil.copy2(d / "khash.h", bd / "khash.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "-o", "wordfreq_cli"], "wordfreq_cli")
        cases_in = [
            {"stdin": b"Alpha beta ALPHA gamma beta alpha\n"},
            {"stdin": b"z y x z y z a b c\n"},
            {"stdin": b"one two three four\n"},
            {"stdin": b"Go go GO rust RUST c\n"},
            {"stdin": b"same same same\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import collections, json, sys\n"
            "toks = [t.lower() for t in sys.stdin.read().split()]\n"
            "cnt = collections.Counter(toks)\n"
            "top3 = [[w, c] for w, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]\n"
            "print(json.dumps({'total': len(toks), 'unique': len(cnt), 'top3': top3}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'total': 0, 'unique': 0, 'top3': []}))\n"
        dev.append(_build_stripped_task(
            task_id="fr1-t3-dev-elf-klib-khash",
            split="dev",
            bin_kind="elf",
            slug="attractivechaos/klib",
            source_lang="c",
            bin_name="wordfreq_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF reads whitespace-separated tokens from stdin, counts case-insensitive frequencies via khash, and prints JSON `{total, unique, top3}` with deterministic tie-breaking. Probe and re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("wordfreq_cli", [b"B a B c A\n"]),
            self_test_script=_elf_diff_script("wordfreq_cli", [b"x y x z y x w\n", b"a b c d\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] klib: {exc}", flush=True)

    # =====================================================================
    # 8. ELF Dev (held-out repo!): tidwall/btree.c (MIT, C) — ordered B-tree range scan binary
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("tidwall/btree.c", depth=1)
        driver_c = (
            "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include \"btree.h\"\n"
            "static int icmp(const void *a, const void *b, void *ud) { (void)ud; int x = *(const int*)a, y = *(const int*)b; return (x > y) - (x < y); }\n"
            "typedef struct { int hi; int first; } Ctx;\n"
            "static bool scan_cb(const void *item, void *ud) {\n"
            "  int v = *(const int*)item; Ctx *c = ud;\n"
            "  if (v > c->hi) return false;\n"
            "  printf(\"%s%d\", c->first ? \"\" : \",\", v); c->first = 0; return true;\n"
            "}\n"
            "int main(void) {\n"
            "  struct btree *tr = btree_new(sizeof(int), 0, icmp, NULL);\n"
            "  char op[16]; int x, lo = 0, hi = 0;\n"
            "  while (scanf(\"%15s\", op) == 1) {\n"
            "    if (strcmp(op, \"ADD\") == 0 && scanf(\"%d\", &x) == 1) btree_set(tr, &x);\n"
            "    else if (strcmp(op, \"DEL\") == 0 && scanf(\"%d\", &x) == 1) btree_delete(tr, &x);\n"
            "    else if (strcmp(op, \"RANGE\") == 0 && scanf(\"%d %d\", &lo, &hi) == 2) break;\n"
            "  }\n"
            "  const int *mn = btree_min(tr), *mx = btree_max(tr);\n"
            "  printf(\"{\\\"count\\\":%zu,\\\"min\\\":\", btree_count(tr));\n"
            "  if (mn) printf(\"%d\", *mn); else printf(\"null\");\n"
            "  printf(\",\\\"max\\\":\");\n"
            "  if (mx) printf(\"%d\", *mx); else printf(\"null\");\n"
            "  printf(\",\\\"range\\\":[\");\n"
            "  Ctx ctx = {hi, 1}; btree_ascend(tr, &lo, scan_cb, &ctx);\n"
            "  printf(\"]}\\n\");\n"
            "  btree_free(tr); return 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="fr1_bt_") as td:
            bd = Path(td)
            shutil.copy2(d / "btree.c", bd / "btree.c")
            shutil.copy2(d / "btree.h", bd / "btree.h")
            bin_b = _compile_stripped_elf(bd, "cli.c", driver_c, ["gcc", "-O2", "-static", "cli.c", "btree.c", "-o", "btree_cli"], "btree_cli")
        cases_in = [
            {"stdin": b"ADD 50\nADD 10\nADD 30\nADD 20\nDEL 30\nRANGE 10 40\n"},
            {"stdin": b"ADD -5\nADD 0\nADD 5\nADD 5\nADD 100\nRANGE -10 5\n"},
            {"stdin": b"ADD 1\nDEL 1\nRANGE 0 10\n"},
            {"stdin": b"ADD 42\nADD 7\nADD 19\nADD 88\nADD 3\nDEL 7\nRANGE 5 80\n"},
            {"stdin": b"ADD 100\nADD 200\nADD 300\nRANGE 150 250\n"},
        ]
        priv = _observe_elf_binary(bin_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "s = set(); lo = hi = 0\n"
            "for ln in sys.stdin:\n"
            "    p = ln.split()\n"
            "    if not p: continue\n"
            "    if p[0] == 'ADD': s.add(int(p[1]))\n"
            "    elif p[0] == 'DEL': s.discard(int(p[1]))\n"
            "    elif p[0] == 'RANGE': lo, hi = int(p[1]), int(p[2]); break\n"
            "ordered = sorted(s)\n"
            "rng = [v for v in ordered if lo <= v <= hi]\n"
            "print(json.dumps({'count': len(ordered), 'min': ordered[0] if ordered else None, 'max': ordered[-1] if ordered else None, 'range': rng}))\n"
        )
        neg_py = "import json, sys\nsys.stdin.read()\nprint(json.dumps({'count': 0, 'min': None, 'max': None, 'range': []}))\n"
        dev.append(_build_stripped_task(
            task_id="fr1-t3-dev-elf-btree-range",
            split="dev",
            bin_kind="elf",
            slug="tidwall/btree.c",
            source_lang="c",
            bin_name="btree_cli",
            bin_bytes=bin_b,
            prompt_spec="The stripped ELF maintains an ordered integer set via `ADD <int>`, `DEL <int>`, and terminates on `RANGE <lo> <hi>` printing JSON `{count, min, max, range}` (inclusive ascending range). Probe and re-implement it in `dst://main.py`.",
            probe_script=_elf_probe_script("btree_cli", [b"ADD 3\nADD 1\nADD 2\nRANGE 1 2\n"]),
            self_test_script=_elf_diff_script("btree_cli", [b"ADD 9\nADD 4\nADD 4\nDEL 9\nRANGE 0 10\n", b"RANGE 0 5\n"]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] btree.c: {exc}", flush=True)

    # =====================================================================
    # 9. WASM Train: dchest/siphash (CC0-1.0, Go -> wasm-strip) — SipHash-2-4
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("dchest/siphash", depth=1)
        driver_go = (
            "package main\n\n"
            "import (\n\t\"encoding/binary\"\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n\t\"github.com/dchest/siphash\"\n)\n\n"
            "func main() {\n"
            "\tif len(os.Args) < 3 { os.Exit(1) }\n"
            "\tk, _ := hex.DecodeString(os.Args[1])\n"
            "\tmsg, _ := hex.DecodeString(os.Args[2])\n"
            "\tk0 := binary.LittleEndian.Uint64(k[0:8])\n"
            "\tk1 := binary.LittleEndian.Uint64(k[8:16])\n"
            "\th64 := siphash.Hash(k0, k1, msg)\n"
            "\th128a, h128b := siphash.Hash128(k0, k1, msg)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\n"
            "\t\t\"h64\": fmt.Sprintf(\"%016x\", h64),\n"
            "\t\t\"h128\": fmt.Sprintf(\"%016x%016x\", h128a, h128b),\n"
            "\t\t\"len\": len(msg),\n"
            "\t})\n"
            "}\n"
        )
        wasm_b = _compile_stripped_wasm(d, "github.com/dchest/siphash", driver_go, "siphash.wasm")
        cases_in = [
            {"argv": ["000102030405060708090a0b0c0d0e0f", ""]},
            {"argv": ["000102030405060708090a0b0c0d0e0f", "000102030405060708090a0b0c0d0e"]},
            {"argv": ["0f0e0d0c0b0a09080706050403020100", "68656c6c6f207761736d"]},
            {"argv": ["deadbeefcafebabe0123456789abcdef", "6162636465666768696a6b6c6d6e6f70"]},
            {"argv": ["00000000000000000000000000000000", "ff"]},
        ]
        priv = _observe_wasm_binary(wasm_b, cases_in)
        gold_py = (
            "import json, struct, sys\n"
            "MASK = 0xffffffffffffffff\n"
            "def rotl(x, b): return ((x << b) | (x >> (64 - b))) & MASK\n"
            "def sipround(v0, v1, v2, v3):\n"
            "    v0 = (v0 + v1) & MASK; v1 = rotl(v1, 13) ^ v0; v0 = rotl(v0, 32)\n"
            "    v2 = (v2 + v3) & MASK; v3 = rotl(v3, 16) ^ v2\n"
            "    v0 = (v0 + v3) & MASK; v3 = rotl(v3, 21) ^ v0\n"
            "    v2 = (v2 + v1) & MASK; v1 = rotl(v1, 17) ^ v2; v2 = rotl(v2, 32)\n"
            "    return v0, v1, v2, v3\n"
            "def siphash_core(k0, k1, msg, out128=False):\n"
            "    v0 = k0 ^ 0x736f6d6570736575\n"
            "    v1 = k1 ^ 0x646f72616e646f6d\n"
            "    v2 = k0 ^ 0x6c7967656e657261\n"
            "    v3 = k1 ^ 0x7465646279746573\n"
            "    if out128: v1 ^= 0xee\n"
            "    n = len(msg); nb = n // 8\n"
            "    for i in range(nb):\n"
            "        m = struct.unpack_from('<Q', msg, i * 8)[0]\n"
            "        v3 ^= m\n"
            "        v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "        v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "        v0 ^= m\n"
            "    b = (n & 0xff) << 56\n"
            "    rem = msg[nb * 8:]\n"
            "    for idx, byte in enumerate(rem): b |= byte << (8 * idx)\n"
            "    v3 ^= b\n"
            "    v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "    v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "    v0 ^= b\n"
            "    v2 ^= 0xee if out128 else 0xff\n"
            "    for _ in range(4): v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "    h1 = v0 ^ v1 ^ v2 ^ v3\n"
            "    if not out128: return h1\n"
            "    v1 ^= 0xdd\n"
            "    for _ in range(4): v0, v1, v2, v3 = sipround(v0, v1, v2, v3)\n"
            "    h2 = v0 ^ v1 ^ v2 ^ v3\n"
            "    return h1, h2\n"
            "k = bytes.fromhex(sys.argv[1]); msg = bytes.fromhex(sys.argv[2])\n"
            "k0, k1 = struct.unpack('<QQ', k)\n"
            "h64 = siphash_core(k0, k1, msg, False)\n"
            "a, b = siphash_core(k0, k1, msg, True)\n"
            "print(json.dumps({'h64': f'{h64:016x}', 'h128': f'{a:016x}{b:016x}', 'len': len(msg)}))\n"
        )
        neg_py = "import json\nprint(json.dumps({'h64': '0'*16, 'h128': '0'*32, 'len': 0}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-wasm-siphash24",
            split="train",
            bin_kind="wasm",
            slug="dchest/siphash",
            source_lang="go",
            bin_name="siphash.wasm",
            bin_bytes=wasm_b,
            prompt_spec="The stripped WASI WASM binary accepts two CLI args `<16-byte-hex-key> <hex-msg>` and prints JSON `{h64, h128, len}` computing SipHash-2-4 (64-bit and 128-bit). Probe it via `wasm-objdump` and Node WASI, then re-implement SipHash-2-4 in standalone `dst://main.py`.",
            probe_script=_wasm_probe_script("siphash.wasm", [["000102030405060708090a0b0c0d0e0f", ""], ["000102030405060708090a0b0c0d0e0f", "00"]]),
            self_test_script=_wasm_diff_script("siphash.wasm", [["000102030405060708090a0b0c0d0e0f", "0001020304050607"], ["0102030405060708090a0b0c0d0e0f10", "616263"]]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] siphash wasm: {exc}", flush=True)

    # =====================================================================
    # 10. WASM Train: spaolacci/murmur3 (BSD-3-Clause, Go -> wasm-strip) — MurmurHash3-32/128
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("spaolacci/murmur3", depth=1)
        driver_go = (
            "package main\n\n"
            "import (\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n\t\"strconv\"\n)\n\n"
            "func main() {\n"
            "\tif len(os.Args) < 3 { os.Exit(1) }\n"
            "\tseed64, _ := strconv.ParseUint(os.Args[1], 10, 32)\n"
            "\tseed := uint32(seed64)\n"
            "\tmsg, _ := hex.DecodeString(os.Args[2])\n"
            "\th32 := Sum32WithSeed(msg, seed)\n"
            "\th1, h2 := Sum128WithSeed(msg, seed)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\n"
            "\t\t\"h32\": fmt.Sprintf(\"%08x\", h32),\n"
            "\t\t\"h128\": fmt.Sprintf(\"%016x%016x\", h1, h2),\n"
            "\t\t\"len\": len(msg),\n"
            "\t})\n"
            "}\n"
        )
        wasm_b = _compile_stripped_wasm(d, "github.com/spaolacci/murmur3", driver_go, "murmur3.wasm", single_pkg_rename="murmur3")
        cases_in = [
            {"argv": ["0", ""]},
            {"argv": ["42", "68656c6c6f20776f726c64"]},
            {"argv": ["1337", "000102030405060708090a0b0c0d0e0f101112"]},
            {"argv": ["99999", "61"]},
            {"argv": ["1", "74686520717569636b2062726f776e20666f78"]},
        ]
        priv = _observe_wasm_binary(wasm_b, cases_in)
        gold_py = (
            "import json, struct, sys\n"
            "M32 = 0xffffffff; M64 = 0xffffffffffffffff\n"
            "def rotl32(x, r): return ((x << r) | (x >> (32 - r))) & M32\n"
            "def rotl64(x, r): return ((x << r) | (x >> (64 - r))) & M64\n"
            "def mm3_32(data, seed):\n"
            "    h1 = seed & M32; c1 = 0xcc9e2d51; c2 = 0x1b873593\n"
            "    n = len(data); nb = n // 4\n"
            "    for i in range(nb):\n"
            "        k1 = struct.unpack_from('<I', data, i * 4)[0]\n"
            "        k1 = (k1 * c1) & M32; k1 = rotl32(k1, 15); k1 = (k1 * c2) & M32\n"
            "        h1 ^= k1; h1 = rotl32(h1, 13); h1 = (h1 * 5 + 0xe6546b64) & M32\n"
            "    tail = data[nb * 4:]; k1 = 0\n"
            "    if len(tail) >= 3: k1 ^= tail[2] << 16\n"
            "    if len(tail) >= 2: k1 ^= tail[1] << 8\n"
            "    if len(tail) >= 1:\n"
            "        k1 ^= tail[0]; k1 = (k1 * c1) & M32; k1 = rotl32(k1, 15); k1 = (k1 * c2) & M32; h1 ^= k1\n"
            "    h1 ^= n; h1 ^= h1 >> 16; h1 = (h1 * 0x85ebca6b) & M32; h1 ^= h1 >> 13; h1 = (h1 * 0xc2b2ae35) & M32; h1 ^= h1 >> 16\n"
            "    return h1\n"
            "def fmix64(k):\n"
            "    k ^= k >> 33; k = (k * 0xff51afd7ed558ccd) & M64\n"
            "    k ^= k >> 33; k = (k * 0xc4ceb9fe1a85ec53) & M64\n"
            "    return k ^ (k >> 33)\n"
            "def mm3_128(data, seed):\n"
            "    h1 = h2 = seed & M64; c1 = 0x87c37b91114253d5; c2 = 0x4cf5ad432745937f\n"
            "    n = len(data); nb = n // 16\n"
            "    for i in range(nb):\n"
            "        k1, k2 = struct.unpack_from('<QQ', data, i * 16)\n"
            "        k1 = (k1 * c1) & M64; k1 = rotl64(k1, 31); k1 = (k1 * c2) & M64; h1 ^= k1\n"
            "        h1 = rotl64(h1, 27); h1 = (h1 + h2) & M64; h1 = (h1 * 5 + 0x52dce729) & M64\n"
            "        k2 = (k2 * c2) & M64; k2 = rotl64(k2, 33); k2 = (k2 * c1) & M64; h2 ^= k2\n"
            "        h2 = rotl64(h2, 31); h2 = (h2 + h1) & M64; h2 = (h2 * 5 + 0x38495ab5) & M64\n"
            "    tail = data[nb * 16:]; k1 = k2 = 0; r = len(tail)\n"
            "    for idx in range(min(r, 8)): k1 |= tail[idx] << (8 * idx)\n"
            "    for idx in range(8, r): k2 |= tail[idx] << (8 * (idx - 8))\n"
            "    if r > 8:\n"
            "        k2 = (k2 * c2) & M64; k2 = rotl64(k2, 33); k2 = (k2 * c1) & M64; h2 ^= k2\n"
            "    if r > 0:\n"
            "        k1 = (k1 * c1) & M64; k1 = rotl64(k1, 31); k1 = (k1 * c2) & M64; h1 ^= k1\n"
            "    h1 ^= n; h2 ^= n; h1 = (h1 + h2) & M64; h2 = (h2 + h1) & M64\n"
            "    h1 = fmix64(h1); h2 = fmix64(h2)\n"
            "    h1 = (h1 + h2) & M64; h2 = (h2 + h1) & M64\n"
            "    return h1, h2\n"
            "seed = int(sys.argv[1]); msg = bytes.fromhex(sys.argv[2])\n"
            "h32 = mm3_32(msg, seed); a, b = mm3_128(msg, seed)\n"
            "print(json.dumps({'h32': f'{h32:08x}', 'h128': f'{a:016x}{b:016x}', 'len': len(msg)}))\n"
        )
        neg_py = "import json\nprint(json.dumps({'h32': '0'*8, 'h128': '0'*32, 'len': 0}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-wasm-murmur3",
            split="train",
            bin_kind="wasm",
            slug="spaolacci/murmur3",
            source_lang="go",
            bin_name="murmur3.wasm",
            bin_bytes=wasm_b,
            prompt_spec="The stripped WASI WASM binary accepts `<uint32-seed> <hex-msg>` as CLI args and prints JSON `{h32, h128, len}` computing MurmurHash3 (x86_32 and x64_128). Probe it via `wasm-objdump` and Node WASI, then re-implement it cleanly in `dst://main.py`.",
            probe_script=_wasm_probe_script("murmur3.wasm", [["0", ""], ["0", "616263"]]),
            self_test_script=_wasm_diff_script("murmur3.wasm", [["0", "68656c6c6f"], ["7", "000102030405060708090a0b0c0d0e0f10"]]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] murmur3 wasm: {exc}", flush=True)

    # =====================================================================
    # 11. WASM Train: cespare/xxhash (MIT, Go -> wasm-strip) — XXH64
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("cespare/xxhash", depth=1)
        driver_go = (
            "package main\n\n"
            "import (\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n\t\"github.com/cespare/xxhash/v2\"\n)\n\n"
            "func main() {\n"
            "\tif len(os.Args) < 2 { os.Exit(1) }\n"
            "\tmsg, _ := hex.DecodeString(os.Args[1])\n"
            "\th := xxhash.Sum64(msg)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"xxh64\": fmt.Sprintf(\"%016x\", h), \"len\": len(msg)})\n"
            "}\n"
        )
        wasm_b = _compile_stripped_wasm(d, "github.com/cespare/xxhash/v2", driver_go, "xxhash.wasm")
        cases_in = [
            {"argv": [""]},
            {"argv": ["68656c6c6f"]},
            {"argv": ["000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122"]},
            {"argv": ["41" * 64]},
            {"argv": ["666f6f626172"]},
        ]
        priv = _observe_wasm_binary(wasm_b, cases_in)
        gold_py = (
            "import json, struct, sys\n"
            "M = 0xffffffffffffffff\n"
            "P1 = 11400714785074694791; P2 = 14029467366897019727; P3 = 1609587929392839161\n"
            "P4 = 9650029242287828579;  P5 = 2870177450012600261\n"
            "def rotl(x, r): return ((x << r) | (x >> (64 - r))) & M\n"
            "def rnd(acc, inp): return (rotl((acc + inp * P2) & M, 31) * P1) & M\n"
            "def mrg(acc, val): return (((acc ^ rnd(0, val)) * P1) + P4) & M\n"
            "def xxh64(b):\n"
            "    n = len(b); p = 0\n"
            "    if n >= 32:\n"
            "        v1 = (P1 + P2) & M; v2 = P2; v3 = 0; v4 = (-P1) & M\n"
            "        while p <= n - 32:\n"
            "            k1, k2, k3, k4 = struct.unpack_from('<QQQQ', b, p)\n"
            "            v1 = rnd(v1, k1); v2 = rnd(v2, k2); v3 = rnd(v3, k3); v4 = rnd(v4, k4); p += 32\n"
            "        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M\n"
            "        h = mrg(h, v1); h = mrg(h, v2); h = mrg(h, v3); h = mrg(h, v4)\n"
            "    else:\n"
            "        h = P5\n"
            "    h = (h + n) & M\n"
            "    while p + 8 <= n:\n"
            "        k1 = struct.unpack_from('<Q', b, p)[0]\n"
            "        h = ((rotl(h ^ rnd(0, k1), 27) * P1) + P4) & M; p += 8\n"
            "    if p + 4 <= n:\n"
            "        k1 = struct.unpack_from('<I', b, p)[0]\n"
            "        h = ((rotl(h ^ ((k1 * P1) & M), 23) * P2) + P3) & M; p += 4\n"
            "    while p < n:\n"
            "        h = (rotl(h ^ ((b[p] * P5) & M), 11) * P1) & M; p += 1\n"
            "    h ^= h >> 33; h = (h * P2) & M; h ^= h >> 29; h = (h * P3) & M; h ^= h >> 32\n"
            "    return h\n"
            "msg = bytes.fromhex(sys.argv[1])\n"
            "print(json.dumps({'xxh64': f'{xxh64(msg):016x}', 'len': len(msg)}))\n"
        )
        neg_py = "import json\nprint(json.dumps({'xxh64': '0'*16, 'len': 0}))\n"
        train.append(_build_stripped_task(
            task_id="fr1-t3-wasm-xxhash64",
            split="train",
            bin_kind="wasm",
            slug="cespare/xxhash",
            source_lang="go",
            bin_name="xxhash.wasm",
            bin_bytes=wasm_b,
            prompt_spec="The stripped WASI WASM binary accepts `<hex-msg>` as CLI arg and prints JSON `{xxh64, len}` computing XXH64 (seed 0). Probe it via `wasm-objdump` and Node WASI, then re-implement XXH64 cleanly in `dst://main.py`.",
            probe_script=_wasm_probe_script("xxhash.wasm", [[""], ["616263"]]),
            self_test_script=_wasm_diff_script("xxhash.wasm", [["68656c6c6f"], ["61" * 40]]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] xxhash wasm: {exc}", flush=True)

    # =====================================================================
    # 12. WASM Dev (held-out repo!): golang/snappy (BSD-3-Clause, Go -> wasm-strip) — Snappy decoder
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("golang/snappy", depth=1)
        driver_go = (
            "package main\n\n"
            "import (\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/golang/snappy\"\n)\n\n"
            "func main() {\n"
            "\tif len(os.Args) < 2 { os.Exit(1) }\n"
            "\tcomp, _ := hex.DecodeString(os.Args[1])\n"
            "\tdec, err := snappy.Decode(nil, comp)\n"
            "\tif err != nil {\n"
            "\t\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": false, \"hex\": \"\", \"len\": 0})\n"
            "\t\treturn\n"
            "\t}\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": true, \"hex\": hex.EncodeToString(dec), \"len\": len(dec)})\n"
            "}\n"
        )
        wasm_b = _compile_stripped_wasm(d, "github.com/golang/snappy", driver_go, "snappy.wasm")
        # Construct valid Snappy block-compressed hex vectors (literal + copy-1 + copy-2 + corrupt)
        # Valid Snappy payloads:
        # 1. b"hello" -> varint(5)=05, literal len=5 ((5-1)<<2=10), "hello"=68656c6c6f -> "051068656c6c6f"
        # 2. b"abababab" -> varint(8)=08, lit len=2 ((1<<2)=04) "ab"=6162, copy-1 len=6 off=2 (((6-4)<<2)|1=09, 02) -> "080461620902"
        # 3. empty -> "00"
        # 4. b"xyzxyzxyzxyz" -> varint(12)=0c, lit len=3 (08) "xyz"=78797a, copy-1 len=9 off=3 (((9-4)<<2)|1=15, 03) -> "0c0878797a1503"
        # 5. invalid truncated -> "ff"
        cases_in = [
            {"argv": ["051068656c6c6f"]},
            {"argv": ["080461620902"]},
            {"argv": ["00"]},
            {"argv": ["0c0878797a1503"]},
            {"argv": ["ff"]},
        ]
        priv = _observe_wasm_binary(wasm_b, cases_in)
        gold_py = (
            "import json, sys\n"
            "def snappy_decode(src):\n"
            "    n = len(src); i = 0; dlen = 0; shift = 0\n"
            "    while True:\n"
            "        if i >= n: raise ValueError('eof')\n"
            "        b = src[i]; i += 1\n"
            "        dlen |= (b & 0x7f) << shift\n"
            "        if not (b & 0x80): break\n"
            "        shift += 7\n"
            "        if shift > 35: raise ValueError('varint')\n"
            "    out = bytearray()\n"
            "    while i < n:\n"
            "        tag = src[i]; i += 1; t = tag & 3\n"
            "        if t == 0:\n"
            "            ll = (tag >> 2) + 1\n"
            "            if ll > 60:\n"
            "                extra = ll - 60\n"
            "                if i + extra > n: raise ValueError('litlen')\n"
            "                ll = int.from_bytes(src[i:i+extra], 'little') + 1; i += extra\n"
            "            if i + ll > n: raise ValueError('lit')\n"
            "            out.extend(src[i:i+ll]); i += ll\n"
            "        else:\n"
            "            if t == 1:\n"
            "                if i >= n: raise ValueError('c1')\n"
            "                length = ((tag >> 2) & 7) + 4\n"
            "                offset = ((tag & 0xe0) << 3) | src[i]; i += 1\n"
            "            elif t == 2:\n"
            "                if i + 2 > n: raise ValueError('c2')\n"
            "                length = (tag >> 2) + 1\n"
            "                offset = int.from_bytes(src[i:i+2], 'little'); i += 2\n"
            "            else:\n"
            "                if i + 4 > n: raise ValueError('c4')\n"
            "                length = (tag >> 2) + 1\n"
            "                offset = int.from_bytes(src[i:i+4], 'little'); i += 4\n"
            "            if offset == 0 or offset > len(out): raise ValueError('off')\n"
            "            for _ in range(length): out.append(out[-offset])\n"
            "    if len(out) != dlen: raise ValueError('len')\n"
            "    return bytes(out)\n"
            "try:\n"
            "    dec = snappy_decode(bytes.fromhex(sys.argv[1]))\n"
            "    print(json.dumps({'ok': True, 'hex': dec.hex(), 'len': len(dec)}))\n"
            "except Exception:\n"
            "    print(json.dumps({'ok': False, 'hex': '', 'len': 0}))\n"
        )
        neg_py = "import json\nprint(json.dumps({'ok': False, 'hex': 'bad', 'len': -1}))\n"
        dev.append(_build_stripped_task(
            task_id="fr1-t3-dev-wasm-snappy",
            split="dev",
            bin_kind="wasm",
            slug="golang/snappy",
            source_lang="go",
            bin_name="snappy.wasm",
            bin_bytes=wasm_b,
            prompt_spec="The stripped WASI WASM binary accepts `<hex-snappy-block>` as CLI arg, decodes Snappy block format, and prints JSON `{ok, hex, len}` (returning `ok: false` on invalid input). Probe it via `wasm-objdump` and Node WASI, then re-implement Snappy block decoding in standalone `dst://main.py`.",
            probe_script=_wasm_probe_script("snappy.wasm", [["051068656c6c6f"], ["080461620902"], ["ff"]]),
            self_test_script=_wasm_diff_script("snappy.wasm", [["00"], ["051068656c6c6f"], ["080461620902"], ["ff"]]),
            gold_py=gold_py,
            neg_py=neg_py,
            private_cases=priv,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 3 WARN] snappy wasm: {exc}", flush=True)

    return train, dev
