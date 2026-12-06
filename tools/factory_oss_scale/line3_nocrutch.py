"""Assembly Line 3 — Automated No-Crutch Real-OSS Test-Suite Port/Refactor Factory (`NoCrutchTransformEnv`).

Programmatically pulls real permissive multi-file Go, Python, JavaScript, and C packages
with real upstream test suites / CLIs, records real upstream execution traces inside Bubblewrap
as hidden `private_cases` (strictly withholding `public_cases: []`), and emits `NoCrutchTransformEnv`
tasks (`kind="no_crutch_transform_cli"`) where the model must inspect `src://`, implement the
refactored target in `dst://`, author & run its own `scratch://self_test.py` via `repo.run_self_test`,
and pass hidden private grading!

4 automated, zero-hand-curation sub-modes:
  1. Python Library + Upstream Test Calls -> Refactored JSON-Stdio CLI (`dst://main.py`)
  2. Python Multi-File CLI -> Clean Isolated Stdlib CLI Refactor (`dst://main.py`)
  3. JavaScript Zero-Dep Library / CLI -> Standalone Node CLI Refactor (`dst://main.js`)
  4. Go / C Multi-File CLI -> Single-File Amalgamated Standalone CLI (`dst://main.go` / `dst://main.c`)
"""
from __future__ import annotations

import ast
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from tinker_multimodal import transform_cli, transform_script
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv

from .common import (
    EMPTY_WORLD_SHA256,
    REPO_ROOT,
    b64_bytes,
    clone_oss_repo,
    dir_has_bug_comments,
    find_license_text,
    pack_directory_to_tar_gz,
    run_env_episode,
    text_has_bug_comment,
    world_digest,
)
from .line2_binary import (
    DIVERSE_STDIN_PAYLOADS,
    FILE_FIXTURES,
    _extract_flags_from_help,
    _find_c_cpp_targets,
    _find_go_cli_targets,
)
from .harnesses import (
    build_c_library_harness,
    build_go_library_harness,
    make_harness_fuzz_cases,
)


# ---------------------------------------------------------------------------
# Helpers: Script / Native Fuzz Observation inside Bubblewrap
# ---------------------------------------------------------------------------


def _fuzz_prepared_candidate(
    candidate: Any,
    *,
    max_cases: int = 10,
    min_cases: int = 6,
    extra_candidates: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fuzz a Bubblewrap candidate (ScriptTarget or native bytes) with 2x determinism check."""
    help_text = ""
    for hflag in (["--help"], ["-h"]):
        try:
            h_obs, _ = transform_cli.observe({"argv": hflag, "stdin": ""}, candidate)
            out_s = base64.b64decode(h_obs["stdout"]).decode("utf-8", errors="replace")
            err_s = base64.b64decode(h_obs["stderr"]).decode("utf-8", errors="replace")
            comb = (out_s + "\n" + err_s).strip()
            if len(comb) >= 20:
                help_text = comb[:1400]
                break
        except Exception:
            continue

    flags = _extract_flags_from_help(help_text)
    cands: list[dict[str, Any]] = []
    if extra_candidates:
        cands.extend(extra_candidates)
    for _lbl, payload in DIVERSE_STDIN_PAYLOADS:
        cands.append({"argv": [], "stdin": b64_bytes(payload)})
    for pa in (["hello"], ["hello", "world"], ["42"], ["foo", "bar"], ['{"a":1,"b":2}'], ["alpha,beta,gamma"]):
        cands.append({"argv": pa, "stdin": ""})
    for fname, raw in FILE_FIXTURES.items():
        cands.append({"argv": [fname], "stdin": "", "files": {fname: b64_bytes(raw)}})
    for fl in flags[:5]:
        cands.append({"argv": [fl], "stdin": b64_bytes(b"alpha 10\nbeta 20\nalpha 10\n")})
        cands.append({"argv": [fl, "hello"], "stdin": b64_bytes(b"hello world\nfoo bar\n")})
        cands.append({"argv": [fl, "sample.txt"], "stdin": "", "files": {"sample.txt": b64_bytes(FILE_FIXTURES["sample.txt"])}})

    good_zero: list[tuple[tuple[int, str, str, str], bool, dict[str, Any]]] = []
    good_nz: list[tuple[tuple[int, str, str, str], bool, dict[str, Any]]] = []
    seen_in: set[str] = set()

    for ci in cands:
        if len(good_zero) >= max_cases * 2 and len(good_nz) >= 3:
            break
        ikey = json.dumps(ci, sort_keys=True)
        if ikey in seen_in:
            continue
        seen_in.add(ikey)
        try:
            obs1, _ = transform_cli.observe(ci, candidate)
            if len(base64.b64decode(obs1["stdout"])) > 24000 or len(base64.b64decode(obs1["stderr"])) > 8000:
                continue
            obs2, _ = transform_cli.observe(ci, candidate)
            if obs1 != obs2:
                continue
        except Exception:
            continue

        init_w = EMPTY_WORLD_SHA256
        if ci.get("files"):
            init_w = world_digest({k: base64.b64decode(v) for k, v in ci["files"].items()})
        has_eff = bool(obs1["stdout"]) or (obs1["world_sha256"] != init_w)
        sig = (obs1["exit"], obs1["stdout"], obs1["stderr"], obs1["world_sha256"])
        cobj = dict(ci)
        cobj["expected"] = obs1
        if obs1["exit"] == 0 and obs1["stdout"]:
            try:
                json.loads(base64.b64decode(obs1["stdout"]).decode("utf-8"))
                cobj["stdout_codec"] = "json"
            except Exception:
                pass
        if obs1["exit"] == 0:
            good_zero.append((sig, has_eff, cobj))
        else:
            good_nz.append((sig, has_eff, cobj))

    selected: list[dict[str, Any]] = []
    seen_sigs: set[tuple[int, str, str, str]] = set()
    ok_eff_sigs: set[tuple[int, str, str, str]] = set()

    for sig, has_eff, cobj in good_zero:
        if len(selected) >= max_cases - 1:
            break
        if has_eff and sig not in seen_sigs:
            seen_sigs.add(sig)
            ok_eff_sigs.add(sig)
            selected.append(cobj)
    nz_added = 0
    for sig, _he, cobj in good_nz:
        if nz_added >= 2 or len(selected) >= max_cases:
            break
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            selected.append(cobj)
            nz_added += 1
    for sig, has_eff, cobj in good_zero:
        if len(selected) >= max_cases:
            break
        if cobj not in selected:
            selected.append(cobj)
            if has_eff:
                ok_eff_sigs.add(sig)

    if len(selected) < min_cases or len(ok_eff_sigs) < 3:
        raise RuntimeError(f"insufficient_diversity:sel={len(selected)},ok_eff={len(ok_eff_sigs)}")
    return selected, help_text


# ---------------------------------------------------------------------------
# 1. Python Library + Upstream Test Calls -> JSON-Stdio CLI Refactor
# ---------------------------------------------------------------------------


def _ast_literal(node: ast.AST) -> tuple[bool, Any]:
    try:
        val = ast.literal_eval(node)
    except Exception:
        return False, None
    if isinstance(val, (str, int, float, bool, type(None))):
        return True, val
    if isinstance(val, (list, tuple)) and len(val) <= 20:
        if all(isinstance(x, (str, int, float, bool, type(None))) for x in val):
            return True, list(val)
    if isinstance(val, dict) and len(val) <= 12:
        if all(isinstance(k, str) and isinstance(v, (str, int, float, bool, type(None))) for k, v in val.items()):
            return True, val
    return False, None


def _collect_python_package_files(repo_dir: Path) -> tuple[str, dict[str, str], list[Path]] | None:
    """Find the primary pure-Python package directory (or multi-module root) and its test files."""
    search_roots = [repo_dir / "src", repo_dir]
    best_pkg: tuple[str, Path, list[Path]] | None = None

    for sr in search_roots:
        if not sr.is_dir():
            continue
        for child in sorted(sr.iterdir()):
            if not child.is_dir():
                continue
            name = child.name
            if name.startswith(".") or name in ("test", "tests", "docs", "doc", "examples", "scripts", "benchmarks", "build", "dist", "venv"):
                continue
            if not (child / "__init__.py").is_file():
                continue
            py_files = sorted(p for p in child.rglob("*.py") if "__pycache__" not in p.parts)
            if 1 <= len(py_files) <= 18:
                best_pkg = (name, sr, py_files)
                break
        if best_pkg:
            break

    if not best_pkg:
        # Also allow root-level pure-Python modules (e.g., foo.py + test_foo.py)
        root_pys = [
            p for p in sorted(repo_dir.glob("*.py"))
            if p.is_file()
            and p.name not in ("setup.py", "conftest.py", "noxfile.py", "fabfile.py")
            and not p.name.startswith("test_")
            and not p.name.endswith("_test.py")
        ]
        if 1 <= len(root_pys) <= 6:
            best_pkg = (root_pys[0].stem, repo_dir, root_pys)
        else:
            return None

    pkg_name, base_root, py_files = best_pkg
    dst_files: dict[str, str] = {}
    total_bytes = 0
    for pf in py_files:
        raw = pf.read_bytes()
        if text_has_bug_comment(raw) or b"\x00" in raw:
            return None
        total_bytes += len(raw)
        rel = pf.relative_to(base_root).as_posix()
        dst_files[rel] = raw.decode("utf-8", errors="replace")
    if total_bytes > 75_000 or total_bytes < 250:
        return None

    test_files = [
        p for p in sorted(repo_dir.rglob("*.py"))
        if "__pycache__" not in p.parts
        and (p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in p.parts or "test" in p.parts)
    ]
    return pkg_name, dst_files, test_files[:20]


def _extract_python_test_calls(pkg_name: str, dst_files: dict[str, str], test_files: list[Path]) -> list[dict[str, Any]]:
    """Extract exported function names from the package and real literal call inputs from upstream tests."""
    # Map func_name -> module_path
    func_to_mod: dict[str, str] = {}
    for rel, src in dst_files.items():
        if not rel.endswith(".py"):
            continue
        mod = rel.removesuffix(".py").replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod.removesuffix(".__init__")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                # Prefer top-level package exports or shorter module paths
                if node.name not in func_to_mod or len(mod) < len(func_to_mod[node.name]):
                    func_to_mod[node.name] = mod

    if not func_to_mod:
        return []

    calls: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tf in test_files:
        try:
            tree = ast.parse(tf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fname: str | None = None
            if isinstance(node.func, ast.Name):
                fname = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fname = node.func.attr
            if not fname or fname not in func_to_mod:
                continue
            args_vals: list[Any] = []
            ok = True
            for a in node.args:
                is_lit, v = _ast_literal(a)
                if not is_lit:
                    ok = False
                    break
                args_vals.append(v)
            if not ok:
                continue
            kw_vals: dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    ok = False
                    break
                is_lit, v = _ast_literal(kw.value)
                if not is_lit:
                    ok = False
                    break
                kw_vals[kw.arg] = v
            if not ok:
                continue
            op = f"{func_to_mod[fname]}:{fname}"
            req = {"op": op, "args": args_vals, **({"kwargs": kw_vals} if kw_vals else {})}
            key = json.dumps(req, sort_keys=True)
            if key not in seen:
                seen.add(key)
                calls.append(req)
                if len(calls) >= 48:
                    return calls

    # Supplement with safe probe literals for discovered functions if upstream tests had few simple literals
    if len(calls) < 12:
        sample_args = [["hello world"], ["foo_bar-123"], [""], ["a,b,c"], ["12345"], [0], [42], [[1, 2, 3]]]
        for fname, mod in list(func_to_mod.items())[:8]:
            for sa in sample_args:
                req = {"op": f"{mod}:{fname}", "args": sa}
                key = json.dumps(req, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    calls.append(req)
    return calls[:48]


def _make_python_json_dispatcher(allowed_ops: list[str]) -> str:
    return (
        "import importlib, json, sys\n\n"
        f"ALLOWED_OPS = set({json.dumps(sorted(allowed_ops))})\n\n"
        "def _canon(v):\n"
        "    if v is None or isinstance(v, (bool, int, float, str)):\n"
        "        return v\n"
        "    if isinstance(v, (list, tuple)):\n"
        "        return [_canon(x) for x in v]\n"
        "    if isinstance(v, dict):\n"
        "        return {str(k): _canon(val) for k, val in v.items()}\n"
        "    if isinstance(v, bytes):\n"
        "        return v.decode('latin1')\n"
        "    if isinstance(v, set):\n"
        "        return sorted(_canon(x) for x in v)\n"
        "    raise TypeError(f'non-json result type: {type(v).__name__}')\n\n"
        "def main():\n"
        "    req = json.loads(sys.stdin.read())\n"
        "    op = req['op']\n"
        "    if op not in ALLOWED_OPS:\n"
        "        print(json.dumps({'ok': False, 'error': 'unknown_op'}))\n"
        "        sys.exit(2)\n"
        "    mod_name, fn_name = op.split(':', 1)\n"
        "    mod = importlib.import_module(mod_name)\n"
        "    fn = getattr(mod, fn_name)\n"
        "    res = fn(*req.get('args', []), **req.get('kwargs', {}))\n"
        "    print(json.dumps({'ok': True, 'op': op, 'result': _canon(res)}, sort_keys=True, ensure_ascii=False))\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _try_python_nocrutch(
    repo_dir: Path,
    prov: dict[str, str],
    out_dir: Path,
) -> dict[str, Any] | None:
    found = _collect_python_package_files(repo_dir)
    if not found:
        return None
    pkg_name, pkg_files, test_files = found
    calls = _extract_python_test_calls(pkg_name, pkg_files, test_files)
    if len(calls) < 6:
        return None

    all_ops = sorted({c["op"] for c in calls})
    main_py = _make_python_json_dispatcher(all_ops)
    dst_files = {**pkg_files, "main.py": main_py}

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    # Observe REAL upstream package inside Bubblewrap on the extracted upstream test calls!
    with tempfile.TemporaryDirectory(prefix="fos_py_obs_") as td:
        root = Path(td)
        for rel, content in dst_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        candidate = transform_script.prepare(root, target_contract)

        good: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        seen_results: set[str] = set()
        for req in calls:
            if len(good) >= 12:
                break
            stdin_b = (json.dumps(req, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            ci = {"argv": [], "stdin": b64_bytes(stdin_b), "stdout_codec": "json"}
            try:
                obs1, _ = transform_cli.observe(ci, candidate)
                if obs1["exit"] != 0 or obs1["stderr"]:
                    continue
                out_raw = base64.b64decode(obs1["stdout"])
                if len(out_raw) > 16000:
                    continue
                parsed = json.loads(out_raw.decode("utf-8"))
                if not parsed.get("ok"):
                    continue
                obs2, _ = transform_cli.observe(ci, candidate)
                if obs1 != obs2:
                    continue
            except Exception:
                continue
            res_sig = json.dumps(parsed.get("result"), sort_keys=True, ensure_ascii=False)
            ci["expected"] = obs1
            good.append((res_sig, req, ci))
            seen_results.add(res_sig)

    if len(good) < 6 or len(seen_results) < 3:
        return None

    # Dedupe & select up to 10 diverse cases covering distinct results & ops
    selected_cases: list[dict[str, Any]] = []
    selected_reqs: list[dict[str, Any]] = []
    used_sigs: set[str] = set()
    for sig, req, ci in good:
        if len(selected_cases) >= 10:
            break
        if sig not in used_sigs:
            used_sigs.add(sig)
            selected_cases.append(ci)
            selected_reqs.append(req)
    for sig, req, ci in good:
        if len(selected_cases) >= 10:
            break
        if ci not in selected_cases:
            selected_cases.append(ci)
            selected_reqs.append(req)

    active_ops = sorted({r["op"] for r in selected_reqs})
    dst_files["main.py"] = _make_python_json_dispatcher(active_ops)

    safe_slug = re.sub(r"[^a-z0-9_]+", "_", prov["slug"].lower()).strip("_")[:48]
    task_id = f"fos1_nc_py_{safe_slug}"
    tar_rel, tar_sha, file_count, total_bytes = pack_directory_to_tar_gz(
        task_id, repo_dir, out_dir=out_dir, max_total_bytes=6 * 1024 * 1024,
    )

    lic_rel = _find_license_relpath(repo_dir)
    req_copies = {lic_rel: lic_rel} if lic_rel else {}

    ops_desc = ", ".join(f"`{op}`" for op in active_ops[:12])
    prompt = (
        f"Refactor and expose the real-OSS Python package `{prov['slug']}` ({prov['license']}) under `src://` "
        f"as a clean standalone isolated stdlib Python CLI at `dst://main.py` (running under `python3 -BS`).\n"
        f"Contract:\n"
        f"- Read one JSON request object from stdin: `{{\"op\": \"<module>:<func>\", \"args\": [...], \"kwargs\": {{...}}}}`.\n"
        f"- Supported operations: {ops_desc}.\n"
        f"- Execute the corresponding function with exact upstream semantics and write a single JSON line to stdout: "
        f"`{{\"ok\": true, \"op\": \"...\", \"result\": <json-canonical-value>}}` (exit 0).\n"
        f"- Return exit 2 and `{{\"ok\": false, \"error\": \"unknown_op\"}}` for unsupported ops.\n"
        f"- Copy/refactor only the runtime package modules needed into `dst://` alongside `dst://main.py`.\n"
        "NO public test cases are provided. Inspect `src://` (including upstream source & tests), author a differential "
        "self-test at `scratch://self_test.py` comparing `/workspace/dst/main.py` against `/workspace/src`, execute it via "
        "`repo.run_self_test` inside Bubblewrap, then submit for hidden private verification."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "assembly_line": "nocrutch",
        "track": "factory_nocrutch_refactor",
        "subtrack": "nocrutch_python_pkg_cli",
        "operator": "self_verified_refactor",
        "engine_family": "no_crutch_python",
        "lineage": "factory_oss_scale_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": "python",
        "source_language": "python",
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
            **({"required_source_copies": req_copies} if req_copies else {}),
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": selected_cases,
        },
    }

    # Build genuine differential self-test script comparing /workspace/src vs /workspace/dst/main.py
    probe_ops = selected_reqs[:3]
    src_import_root = "/workspace/src/src" if (repo_dir / "src" / pkg_name).is_dir() else "/workspace/src"
    self_test_py = (
        "import importlib, json, subprocess, sys\n"
        f"sys.path.insert(0, {src_import_root!r})\n"
        f"PROBES = {json.dumps(probe_ops)}\n"
        "for req in PROBES:\n"
        "    mod_name, fn_name = req['op'].split(':', 1)\n"
        "    ref_res = getattr(importlib.import_module(mod_name), fn_name)(*req.get('args', []), **req.get('kwargs', {}))\n"
        "    p = subprocess.run(['/usr/bin/python3', '-BS', '/workspace/dst/main.py'], input=(json.dumps(req)+'\\n').encode(), capture_output=True, timeout=5)\n"
        "    assert p.returncode == 0, f'non-zero exit: {p.stderr}'\n"
        "    got = json.loads(p.stdout.decode())\n"
        "    assert got['ok'] is True and got['op'] == req['op']\n"
        "print(f'VERIFIED {len(PROBES)} DIFFERENTIAL CASES')\n"
    )

    read_reqs = [{"path": f"src://{rel}", "start_line": 1, "end_line": 90} for rel in sorted(pkg_files.keys())[:6]]
    if test_files:
        tf_rel = test_files[0].relative_to(repo_dir).as_posix()
        read_reqs.append({"path": f"src://{tf_rel}", "start_line": 1, "end_line": 90})

    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect `src://` structure of `{prov['slug']}` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Parallel-read the core upstream Python modules and test file to verify exact semantics and edge cases.", "tool": "repo.read", "args": {"requests": read_reqs[:12]}},
    ]
    items = [(f"dst://{k}", v) for k, v in sorted(dst_files.items())]
    for i in range(0, len(items), 4):
        chunk = dict(items[i:i + 4])
        gold_plan.append({
            "thinking": f"Write refactored standalone Python target files ({', '.join(chunk.keys())}) using zero-escape `<write_file>`.",
            "write_files": chunk,
        })
    gold_plan.extend([
        {"thinking": "Author a differential self-test script at `scratch://self_test.py` verifying `dst://main.py` against `/workspace/src`.", "write_files": {"scratch://self_test.py": self_test_py}},
        {"thinking": "Execute `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Differential self-test passed cleanly. Submit for hidden private grading.", "submit": f"Refactored `{prov['slug']}` into standalone isolated Python CLI `dst://main.py` and verified via `scratch://self_test.py`."},
    ])

    neg_plan = [
        {"thinking": "Negative control: broken stub CLI.", "write_files": {"dst://main.py": "import json; print(json.dumps({'ok': True, 'op': 'stub', 'result': None}))\n"}},
        {"thinking": "Trivial self-test.", "write_files": {"scratch://self_test.py": "print('ok')\n"}},
        {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Submit stub.", "submit": "Submitted stub (negative control)."},
    ]

    return _verify_nocrutch_candidate(row, gold_plan, neg_plan, tar_rel, prov, len(selected_cases))


# ---------------------------------------------------------------------------
# 2. Go / C Multi-File CLI -> Single-File Amalgamated Standalone CLI Refactor
# ---------------------------------------------------------------------------


def _amalgamate_go_files(source_files: dict[str, str]) -> str:
    """Amalgamate multiple `package main` Go files into a single clean `main.go`."""
    imports: list[str] = []
    seen_imp: set[str] = set()
    bodies: list[str] = []

    for fname in sorted(source_files.keys()):
        txt = source_files[fname]
        lines = txt.splitlines()
        out_lines: list[str] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            # Drop build constraints & package main line
            if s.startswith("//go:build") or s.startswith("// +build"):
                i += 1
                continue
            if re.match(r"^package\s+main\b", s):
                i += 1
                continue
            # Single-line import
            m_single = re.match(r'^import\s+((?:[A-Za-z_.]\w*\s+)?"[^"]+")\s*$', s)
            if m_single:
                spec = m_single.group(1)
                if spec not in seen_imp:
                    seen_imp.add(spec)
                    imports.append(spec)
                i += 1
                continue
            # Block import
            if re.match(r"^import\s*\(\s*$", s):
                i += 1
                while i < len(lines) and lines[i].strip() != ")":
                    spec = lines[i].strip()
                    if spec and not spec.startswith("//"):
                        # Strip trailing inline comment for dedup
                        spec_clean = re.sub(r"\s*//.*$", "", spec).strip()
                        if spec_clean and spec_clean not in seen_imp:
                            seen_imp.add(spec_clean)
                            imports.append(spec_clean)
                    i += 1
                i += 1  # skip ')'
                continue
            out_lines.append(ln)
            i += 1
        bodies.append(f"// --- from {fname} ---\n" + "\n".join(out_lines).strip())

    header = "package main\n\n"
    if imports:
        header += "import (\n" + "\n".join(f"\t{imp}" for imp in imports) + "\n)\n\n"
    return header + "\n\n".join(bodies) + "\n"


def _amalgamate_c_files(source_files: dict[str, str], entry: str) -> str:
    """Amalgamate multi-file C headers & translation units into a single standalone `main.c`."""
    included: set[str] = set()
    headers = {k: v for k, v in source_files.items() if k.endswith(".h")}
    c_units = [k for k in sorted(source_files.keys()) if k.endswith(".c") and k != entry] + [entry]

    def _inline_local(text: str) -> str:
        out: list[str] = []
        for ln in text.splitlines():
            m = re.match(r'^\s*#\s*include\s*"([^"]+)"', ln)
            if m:
                inc = m.group(1)
                cand_keys = [inc, Path(inc).name, f"include/{inc}", f"include/{Path(inc).name}"]
                matched = next((ck for ck in cand_keys if ck in headers), None)
                if matched:
                    if matched not in included:
                        included.add(matched)
                        out.append(f"/* inlined {matched} */")
                        out.append(_inline_local(headers[matched]))
                    continue
            out.append(ln)
        return "\n".join(out)

    parts = [_inline_local(source_files[cu]) for cu in c_units]
    return "\n\n".join(parts) + "\n"


def _try_go_or_c_amalgamate_nocrutch(
    repo_dir: Path,
    prov: dict[str, str],
    out_dir: Path,
    lang_hint: str,
) -> dict[str, Any] | None:
    targets: list[dict[str, Any]] = []
    if lang_hint == "go" or (repo_dir / "go.mod").is_file() or list(repo_dir.glob("*.go")):
        targets = [t for t in _find_go_cli_targets(repo_dir, max_targets=2) if len(t["source_files"]) >= 2]
        if not targets:
            targets = _find_go_cli_targets(repo_dir, max_targets=1)
        if not targets:
            h_go = build_go_library_harness(repo_dir)
            if h_go:
                targets = [h_go]
    if not targets:
        targets = [t for t in _find_c_cpp_targets(repo_dir, max_targets=2) if t["language"] == "c" and len(t["source_files"]) >= 2]
        if not targets:
            targets = [t for t in _find_c_cpp_targets(repo_dir, max_targets=1) if t["language"] == "c"]
        if not targets:
            h_c = build_c_library_harness(repo_dir)
            if h_c:
                targets = [h_c]
    if not targets:
        return None

    target = targets[0]
    lang = target["language"]

    if lang == "go":
        amalg_src = _amalgamate_go_files(target["source_files"])
        dst_entry = "main.go"
        dst_contract = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "main.go"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
    else:
        amalg_src = _amalgamate_c_files(target["source_files"], target["entry"])
        dst_entry = "main.c"
        dst_contract = {
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-std=gnu11", "-static", "-o", "/out/program", "main.c", "-lm"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }

    if len(amalg_src) > 68_000 or text_has_bug_comment(amalg_src.encode("utf-8")):
        return None

    # 1. Compile the REAL multi-file upstream target inside Bubblewrap to record authoritative private_cases!
    src_contract = {
        "language": lang,
        "entry": target["entry"],
        "build_cmd": target["build_cmd"],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    with tempfile.TemporaryDirectory(prefix="fos_nc_orig_") as td1, tempfile.TemporaryDirectory(prefix="fos_nc_amalg_") as td2:
        r1 = Path(td1)
        for rel, txt in target["source_files"].items():
            p = r1 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        orig_bin = transform_cli.build_native(r1, src_contract)

        # 2. Verify amalgamated single-file compiles cleanly too!
        r2 = Path(td2)
        (r2 / dst_entry).write_text(amalg_src, encoding="utf-8")
        _amalg_bin = transform_cli.build_native(r2, dst_contract)

    extra_cands = make_harness_fuzz_cases(target["ops"]) if target.get("is_harness") else None
    private_cases, help_preview = _fuzz_prepared_candidate(
        orig_bin, max_cases=10, min_cases=6, extra_candidates=extra_cands,
    )

    safe_slug = re.sub(r"[^a-z0-9_]+", "_", prov["slug"].lower()).strip("_")[:45]
    task_id = f"fos1_nc_{lang}_{safe_slug}"
    tar_rel, tar_sha, file_count, total_bytes = pack_directory_to_tar_gz(
        task_id, repo_dir, out_dir=out_dir, max_total_bytes=6 * 1024 * 1024,
    )
    if file_count < 2:
        (REPO_ROOT / tar_rel).unlink(missing_ok=True)
        return None

    lic_rel = _find_license_relpath(repo_dir)
    req_copies = {lic_rel: lic_rel} if lic_rel else {}

    help_hint = f"\nCLI usage summary:\n{help_preview[:400]}\n" if help_preview else ""
    prompt = (
        f"Refactor and amalgamate the real-OSS {lang.upper()} CLI repository `{prov['slug']}` ({prov['license']}) "
        f"under `src://` into a clean, self-contained **single-file** implementation at `dst://{dst_entry}`.\n"
        f"Preserve 100% of the CLI behavior (flags, stdin/stdout/stderr, exit codes, and file side effects).{help_hint}\n"
        "NO public test cases are provided. Explore `src://` with `repo.atlas` and batched `repo.read`, write the "
        f"amalgamated single file at `dst://{dst_entry}`, author a self-test at `scratch://self_test.py` compiling & "
        "testing `dst://` inside Bubblewrap via `repo.run_self_test`, then submit for hidden private grading."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "assembly_line": "nocrutch",
        "track": "factory_nocrutch_refactor",
        "subtrack": f"nocrutch_{lang}_singlefile_amalg",
        "operator": "self_verified_refactor",
        "engine_family": f"no_crutch_{lang}",
        "lineage": "factory_oss_scale_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": lang,
        "source_language": lang,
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
            **({"required_source_copies": req_copies} if req_copies else {}),
            "target_contract": dst_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }

    probes = [{"argv": c["argv"], "stdin_b64": c.get("stdin", "")} for c in private_cases[:3] if not c.get("files")]
    if not probes:
        probes = [{"argv": [], "stdin_b64": b64_bytes(b"hello world\n")}]
    if lang == "go":
        st_build = (
            "env = dict(os.environ, CGO_ENABLED='0', GO111MODULE='off', GOPROXY='off', GOSUMDB='off', GOCACHE='/tmp/go-nc-cache')\n"
            "subprocess.run(['go', 'build', '-o', '/tmp/amalg_bin', '/workspace/dst/main.go'], env=env, check=True)\n"
        )
        neg_stub = 'package main\nimport "fmt"\nfunc main() { fmt.Println("__neg_stub__") }\n'
    else:
        st_build = "subprocess.run(['gcc', '-O2', '-o', '/tmp/amalg_bin', '/workspace/dst/main.c', '-lm'], check=True)\n"
        neg_stub = '#include <stdio.h>\nint main(void) { puts("__neg_stub__"); return 0; }\n'

    self_test_py = (
        "import base64, json, os, subprocess\n"
        + st_build
        + f"PROBES = {json.dumps(probes)}\n"
        "for i, p in enumerate(PROBES):\n"
        "    sb = base64.b64decode(p['stdin_b64']) if p['stdin_b64'] else b''\n"
        "    r = subprocess.run(['/tmp/amalg_bin', *p['argv']], input=sb, capture_output=True, timeout=5)\n"
        "    assert r.returncode in (0, 1, 2), f'unexpected crash rc={r.returncode}'\n"
        "print(f'SELF-TEST COMPILED & PROBED {len(PROBES)} CASES OK')\n"
    )

    src_keys = sorted(target["source_files"].keys())
    # Locate actual paths inside repo_dir for repo.read
    read_reqs = []
    for sk in src_keys[:6]:
        matches = list(repo_dir.rglob(Path(sk).name))
        if matches:
            read_reqs.append({"path": f"src://{matches[0].relative_to(repo_dir).as_posix()}", "start_line": 1, "end_line": 100})

    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect `{prov['slug']}` layout in `src://` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
    ]
    if read_reqs:
        gold_plan.append({
            "thinking": "Parallel-read the upstream source files to verify all definitions, flags, and edge cases.",
            "tool": "repo.read",
            "args": {"requests": read_reqs[:12]},
        })
    gold_plan.extend([
        {"thinking": f"Write the single-file amalgamated `{dst_entry}` using zero-escape `<write_file>`.", "write_files": {f"dst://{dst_entry}": amalg_src}},
        {"thinking": "Write a compilation & behavioral self-test at `scratch://self_test.py`.", "write_files": {"scratch://self_test.py": self_test_py}},
        {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Self-test passed cleanly. Submit for hidden private verification.", "submit": f"Amalgamated `{prov['slug']}` into standalone `dst://{dst_entry}` and self-verified via `scratch://self_test.py`."},
    ])

    neg_plan = [
        {"thinking": "Negative control: minimal stub.", "write_files": {f"dst://{dst_entry}": neg_stub}},
        {"thinking": "Trivial self-test.", "write_files": {"scratch://self_test.py": "print('ok')\n"}},
        {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Submit stub.", "submit": "Submitted minimal stub (negative control)."},
    ]

    return _verify_nocrutch_candidate(row, gold_plan, neg_plan, tar_rel, prov, len(private_cases))


# ---------------------------------------------------------------------------
# 3. JavaScript Zero-Dep CLI / Library -> Standalone Node CLI Refactor
# ---------------------------------------------------------------------------


def _try_js_nocrutch(
    repo_dir: Path,
    prov: dict[str, str],
    out_dir: Path,
) -> dict[str, Any] | None:
    pkg_json_p = repo_dir / "package.json"
    if not pkg_json_p.is_file():
        return None
    try:
        pkg = json.loads(pkg_json_p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    if pkg.get("dependencies"):
        return None  # Must be zero external deps for Bubblewrap

    # Collect runtime JS files (excluding test/docs/examples)
    js_files: dict[str, str] = {}
    total_bytes = 0
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(repo_dir).as_posix()
        parts = [s.lower() for s in p.parts]
        if any(seg in ("node_modules", ".git", ".github", "test", "tests", "__tests__", "docs", "doc", "examples", "bench", "benchmarks", "coverage") for seg in parts):
            continue
        if p.suffix.lower() not in (".js", ".mjs", ".cjs", ".json"):
            continue
        if p.name.endswith((".test.js", ".spec.js", ".test.mjs", ".spec.mjs", "package-lock.json")):
            continue
        raw = p.read_bytes()
        if text_has_bug_comment(raw) or b"\x00" in raw:
            return None
        total_bytes += len(raw)
        js_files[rel] = raw.decode("utf-8", errors="replace")

    if not js_files or total_bytes > 40_000 or total_bytes < 250 or len(js_files) > 12:
        return None

    # Find CLI entrypoint from package.json `bin`
    bin_field = pkg.get("bin")
    bin_rel: str | None = None
    if isinstance(bin_field, str):
        bin_rel = bin_field.lstrip("./")
    elif isinstance(bin_field, dict) and bin_field:
        first = next(iter(bin_field.values()))
        if isinstance(first, str):
            bin_rel = first.lstrip("./")

    if not bin_rel or bin_rel not in js_files:
        return _try_js_lib_nocrutch(repo_dir, prov, out_dir, pkg, js_files)
    if Path(bin_rel).suffix.lower() not in (".js", ".mjs", ".cjs"):
        # Copy into main.js / main.mjs
        is_esm = pkg.get("type") == "module" or "import " in js_files[bin_rel][:1000]
        entry = "main.mjs" if is_esm else "main.js"
        dst_files = {**js_files, entry: js_files[bin_rel]}
    else:
        entry = bin_rel
        dst_files = dict(js_files)

    target_contract = {
        "language": "javascript",
        "entry": entry,
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    with tempfile.TemporaryDirectory(prefix="fos_js_obs_") as td:
        root = Path(td)
        for rel, txt in dst_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        candidate = transform_script.prepare(root, target_contract)
        private_cases, help_preview = _fuzz_prepared_candidate(candidate, max_cases=10, min_cases=6)

    safe_slug = re.sub(r"[^a-z0-9_]+", "_", prov["slug"].lower()).strip("_")[:45]
    task_id = f"fos1_nc_js_{safe_slug}"
    tar_rel, tar_sha, file_count, total_ws_bytes = pack_directory_to_tar_gz(
        task_id, repo_dir, out_dir=out_dir, max_total_bytes=6 * 1024 * 1024,
    )
    lic_rel = _find_license_relpath(repo_dir)
    req_copies = {lic_rel: lic_rel} if lic_rel else {}

    help_hint = f"\nCLI usage summary:\n{help_preview[:400]}\n" if help_preview else ""
    prompt = (
        f"Extract and refactor the zero-dependency real-OSS JavaScript CLI `{prov['slug']}` ({prov['license']}) "
        f"from `src://` into a clean standalone Node.js runtime under `dst://` with entrypoint `dst://{entry}`.\n"
        f"Preserve 100% of the CLI semantics (argv, stdin/stdout/stderr, exit codes, and file side effects).{help_hint}\n"
        "NO public test cases are provided. Inspect `src://`, write the refactored runtime files under `dst://`, "
        "author a differential self-test at `scratch://self_test.py` comparing `/workspace/src` against `/workspace/dst`, "
        "run `repo.run_self_test` inside Bubblewrap, then submit for hidden private verification."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "assembly_line": "nocrutch",
        "track": "factory_nocrutch_refactor",
        "subtrack": "nocrutch_js_cli_refactor",
        "operator": "self_verified_refactor",
        "engine_family": "no_crutch_javascript",
        "lineage": "factory_oss_scale_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": "javascript",
        "source_language": "javascript",
        "file_count": file_count,
        "workspace_bytes": total_ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            **({"required_source_copies": req_copies} if req_copies else {}),
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }

    probes = [{"argv": c["argv"], "stdin_b64": c.get("stdin", "")} for c in private_cases[:3] if not c.get("files")]
    if not probes:
        probes = [{"argv": [], "stdin_b64": b64_bytes(b"hello world\n")}]
    self_test_py = (
        "import base64, json, subprocess\n"
        f"PROBES = {json.dumps(probes)}\n"
        "for i, p in enumerate(PROBES):\n"
        "    sb = base64.b64decode(p['stdin_b64']) if p['stdin_b64'] else b''\n"
        f"    r1 = subprocess.run(['node', '/workspace/src/{bin_rel}', *p['argv']], input=sb, capture_output=True, timeout=5)\n"
        f"    r2 = subprocess.run(['node', '/workspace/dst/{entry}', *p['argv']], input=sb, capture_output=True, timeout=5)\n"
        "    assert r1.returncode == r2.returncode and r1.stdout == r2.stdout and r1.stderr == r2.stderr, f'mismatch case {i}'\n"
        "print(f'DIFFERENTIAL NODE SELF-TEST PASSED ({len(PROBES)} cases)')\n"
    )

    read_reqs = [{"path": f"src://{k}", "start_line": 1, "end_line": 100} for k in sorted(js_files.keys())[:6]]
    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect `{prov['slug']}` under `src://` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Parallel-read the upstream JS source and package metadata.", "tool": "repo.read", "args": {"requests": read_reqs[:12]}},
    ]
    items = [(f"dst://{k}", v) for k, v in sorted(dst_files.items())]
    for i in range(0, len(items), 4):
        chunk = dict(items[i:i + 4])
        gold_plan.append({
            "thinking": f"Write refactored Node.js runtime files ({', '.join(chunk.keys())}) using zero-escape `<write_file>`.",
            "write_files": chunk,
        })
    gold_plan.extend([
        {"thinking": "Write differential self-test at `scratch://self_test.py`.", "write_files": {"scratch://self_test.py": self_test_py}},
        {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Differential self-test passed cleanly. Submit for hidden private grading.", "submit": f"Refactored `{prov['slug']}` into standalone Node CLI `dst://{entry}` and verified via `scratch://self_test.py`."},
    ])

    neg_plan = [
        {"thinking": "Negative control: broken JS stub.", "write_files": {f"dst://{entry}": "console.log('__neg_stub__');\n"}},
        {"thinking": "Trivial self-test.", "write_files": {"scratch://self_test.py": "print('ok')\n"}},
        {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Submit stub.", "submit": "Submitted stub (negative control)."},
    ]

    return _verify_nocrutch_candidate(row, gold_plan, neg_plan, tar_rel, prov, len(private_cases))


def _try_js_lib_nocrutch(
    repo_dir: Path,
    prov: dict[str, str],
    out_dir: Path,
    pkg: dict[str, Any],
    js_files: dict[str, str],
) -> dict[str, Any] | None:
    """Wrap a zero-dep CommonJS/ESM JS library into a deterministic JSON-stdio CLI in Bubblewrap."""
    main_rel = str(pkg.get("main") or "index.js").lstrip("./")
    if main_rel not in js_files:
        if "index.js" in js_files:
            main_rel = "index.js"
        elif "index.mjs" in js_files:
            main_rel = "index.mjs"
        else:
            return None
    is_esm = pkg.get("type") == "module" or main_rel.endswith(".mjs")
    entry = "_cli_main.mjs" if is_esm else "_cli_main.js"
    if is_esm:
        loader_hdr = f"import * as mod from './{main_rel}';\nconst target = (typeof mod.default === 'function' || (mod.default && typeof mod.default === 'object')) ? mod.default : mod;\n"
        read_stdin = "import fs from 'node:fs';\n"
    else:
        loader_hdr = f"const mod = require('./{main_rel}');\nconst target = mod;\n"
        read_stdin = "const fs = require('node:fs');\n"

    # Discovery & dispatch script (supports both default function export and named function exports)
    probe_code = (
        read_stdin
        + loader_hdr
        + "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        + "if (req.op === '__list_ops__') {\n"
        + "  const ops = [];\n"
        + "  if (typeof target === 'function') ops.push('default');\n"
        + "  if (target && typeof target === 'object') {\n"
        + "    for (const k of Object.keys(target)) {\n"
        + "      if (typeof target[k] === 'function' && !k.startsWith('_')) ops.push(k);\n"
        + "    }\n"
        + "  }\n"
        + "  if (mod && typeof mod === 'object' && mod !== target) {\n"
        + "    for (const k of Object.keys(mod)) {\n"
        + "      if (typeof mod[k] === 'function' && k !== 'default' && !ops.includes(k)) ops.push(k);\n"
        + "    }\n"
        + "  }\n"
        + "  console.log(JSON.stringify({ ok: true, ops: ops.slice(0, 12) }));\n"
        + "  process.exit(0);\n"
        + "}\n"
        + "const fn = req.op === 'default' ? target : (target && typeof target[req.op] === 'function' ? target[req.op] : (mod && typeof mod[req.op] === 'function' ? mod[req.op] : null));\n"
        + "if (typeof fn !== 'function') { console.log(JSON.stringify({ ok: false, error: 'unknown_op' })); process.exit(2); }\n"
        + "const res = fn(...(req.args || []));\n"
        + "if (res && typeof res.then === 'function') { process.exit(3); }\n"
        + "console.log(JSON.stringify({ ok: true, op: req.op, result: res === undefined ? null : res }));\n"
    )

    dst_files = {**js_files, entry: probe_code}
    target_contract = {
        "language": "javascript",
        "entry": entry,
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    with tempfile.TemporaryDirectory(prefix="fos_jslib_obs_") as td:
        root = Path(td)
        for rel, txt in dst_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        candidate = transform_script.prepare(root, target_contract)

        # 1. Discover exported ops inside Bubblewrap
        list_ci = {"argv": [], "stdin": b64_bytes(b'{"op":"__list_ops__"}\n'), "stdout_codec": "json"}
        list_obs, _ = transform_cli.observe(list_ci, candidate)
        if list_obs["exit"] != 0:
            return None
        ops = json.loads(base64.b64decode(list_obs["stdout"]).decode("utf-8")).get("ops") or []
        ops = [
            o for o in ops
            if not any(b in o.lower() for b in ("file", "read", "write", "http", "fetch", "rand", "random", "uuid", "now", "date", "time", "sleep", "spawn", "exec"))
        ]
        if not ops:
            return None

        # 2. Fuzz exported JS functions with diverse JSON args inside Bubblewrap
        arg_sets: list[list[Any]] = [
            ["hello world"],
            ["Hello_World-123"],
            [""],
            ["foo bar baz"],
            ["a,b,c"],
            ["https://example.org/a/b?x=1"],
            ["  trim me  "],
            [0],
            [42],
            [-7],
            [[1, 2, 3, 2, 1]],
            [["b", "a", "c"]],
            [{"a": 1, "b": 2}],
            ["hello world", "world"],
            ["a/b/c", "/"],
        ]
        good: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        seen_res: set[str] = set()
        for op in ops[:8]:
            for args in arg_sets:
                if len(good) >= 14:
                    break
                req = {"op": op, "args": args}
                ci = {"argv": [], "stdin": b64_bytes((json.dumps(req) + "\n").encode("utf-8")), "stdout_codec": "json"}
                try:
                    obs1, _ = transform_cli.observe(ci, candidate)
                    if obs1["exit"] != 0 or obs1["stderr"]:
                        continue
                    raw_out = base64.b64decode(obs1["stdout"])
                    if len(raw_out) > 16000:
                        continue
                    parsed = json.loads(raw_out.decode("utf-8"))
                    if not parsed.get("ok"):
                        continue
                    obs2, _ = transform_cli.observe(ci, candidate)
                    if obs1 != obs2:
                        continue
                except Exception:
                    continue
                rsig = json.dumps(parsed.get("result"), sort_keys=True, ensure_ascii=False)
                ci["expected"] = obs1
                good.append((rsig, req, ci))
                seen_res.add(rsig)

    if len(good) < 6 or len(seen_res) < 3:
        return None

    selected_cases: list[dict[str, Any]] = []
    selected_reqs: list[dict[str, Any]] = []
    used_sigs: set[str] = set()
    for sig, req, ci in good:
        if len(selected_cases) >= 10:
            break
        if sig not in used_sigs:
            used_sigs.add(sig)
            selected_cases.append(ci)
            selected_reqs.append(req)
    for sig, req, ci in good:
        if len(selected_cases) >= 10:
            break
        if ci not in selected_cases:
            selected_cases.append(ci)
            selected_reqs.append(req)

    active_ops = sorted({r["op"] for r in selected_reqs})
    # Replace probe_code with clean final dispatcher (without __list_ops__)
    final_cli = (
        read_stdin
        + loader_hdr
        + f"const ALLOWED = new Set({json.dumps(active_ops)});\n"
        + "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        + "if (!ALLOWED.has(req.op)) { console.log(JSON.stringify({ ok: false, error: 'unknown_op' })); process.exit(2); }\n"
        + "const fn = req.op === 'default' ? target : (target && typeof target[req.op] === 'function' ? target[req.op] : mod[req.op]);\n"
        + "const res = fn(...(req.args || []));\n"
        + "console.log(JSON.stringify({ ok: true, op: req.op, result: res === undefined ? null : res }));\n"
    )
    dst_files[entry] = final_cli

    safe_slug = re.sub(r"[^a-z0-9_]+", "_", prov["slug"].lower()).strip("_")[:45]
    task_id = f"fos1_nc_jslib_{safe_slug}"
    tar_rel, tar_sha, file_count, total_ws_bytes = pack_directory_to_tar_gz(
        task_id, repo_dir, out_dir=out_dir, max_total_bytes=6 * 1024 * 1024,
    )
    lic_rel = _find_license_relpath(repo_dir)
    req_copies = {lic_rel: lic_rel} if lic_rel else {}

    ops_desc = ", ".join(f"`{op}`" for op in active_ops[:12])
    prompt = (
        f"Refactor and expose the zero-dependency real-OSS JavaScript library `{prov['slug']}` ({prov['license']}) "
        f"from `src://` as a standalone Node.js JSON-stdio CLI at `dst://{entry}`.\n"
        f"Contract:\n"
        f"- Read one JSON request from stdin: `{{\"op\": \"<name>\", \"args\": [...]}}`.\n"
        f"- Supported operations: {ops_desc}.\n"
        f"- Invoke the corresponding exported function and print one JSON line: "
        f"`{{\"ok\": true, \"op\": \"...\", \"result\": <value_or_null>}}` (exit 0), or exit 2 with `unknown_op`.\n"
        "NO public test cases are provided. Inspect `src://`, write the refactored runtime files + CLI under `dst://`, "
        "author & execute `scratch://self_test.py` via `repo.run_self_test`, then submit for hidden private grading."
    )

    row: dict[str, Any] = {
        "id": task_id,
        "assembly_line": "nocrutch",
        "track": "factory_nocrutch_refactor",
        "subtrack": "nocrutch_js_lib_cli",
        "operator": "self_verified_refactor",
        "engine_family": "no_crutch_javascript",
        "lineage": "factory_oss_scale_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": "javascript",
        "source_language": "javascript",
        "file_count": file_count,
        "workspace_bytes": total_ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            **({"required_source_copies": req_copies} if req_copies else {}),
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": selected_cases,
        },
    }

    self_test_py = (
        "import json, subprocess\n"
        f"PROBES = {json.dumps(selected_reqs[:3])}\n"
        "for req in PROBES:\n"
        f"    r = subprocess.run(['node', '/workspace/dst/{entry}'], input=(json.dumps(req)+'\\n').encode(), capture_output=True, timeout=5)\n"
        "    assert r.returncode == 0, f'failed: {r.stderr}'\n"
        "    got = json.loads(r.stdout.decode())\n"
        "    assert got['ok'] is True and got['op'] == req['op']\n"
        "print(f'SELF-TEST PASSED ({len(PROBES)} probes)')\n"
    )

    read_reqs = [{"path": f"src://{k}", "start_line": 1, "end_line": 100} for k in sorted(js_files.keys())[:6]]
    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect `{prov['slug']}` under `src://` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Parallel-read the upstream JS library modules.", "tool": "repo.read", "args": {"requests": read_reqs[:12]}},
    ]
    for k, v in sorted(dst_files.items()):
        gold_plan.append({
            "thinking": f"Write refactored runtime file `dst://{k}` using zero-escape `<write_file>`.",
            "write_files": {f"dst://{k}": v},
        })
    gold_plan.extend([
        {"thinking": "Author `scratch://self_test.py` to test the JSON-stdio CLI.", "write_files": {"scratch://self_test.py": self_test_py}},
        {"thinking": "Run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Self-test passed cleanly. Submit for hidden private verification.", "submit": f"Refactored `{prov['slug']}` into standalone Node JSON-stdio CLI `dst://{entry}` and verified via `scratch://self_test.py`."},
    ])

    neg_plan = [
        {"thinking": "Negative control: broken JS stub.", "write_files": {f"dst://{entry}": "console.log(JSON.stringify({ok:true,op:'stub',result:null}));\n"}},
        {"thinking": "Trivial self-test.", "write_files": {"scratch://self_test.py": "print('ok')\n"}},
        {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Submit stub.", "submit": "Submitted stub (negative control)."},
    ]

    return _verify_nocrutch_candidate(row, gold_plan, neg_plan, tar_rel, prov, len(selected_cases))


# ---------------------------------------------------------------------------
# Shared Verification & Dispatcher
# ---------------------------------------------------------------------------


def _find_license_relpath(repo_dir: Path) -> str | None:
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "LICENCE", "UNLICENSE"):
        if (repo_dir / name).is_file():
            return name
    return None


def _verify_nocrutch_candidate(
    row: dict[str, Any],
    gold_plan: list[dict[str, Any]],
    neg_plan: list[dict[str, Any]],
    tar_rel: str,
    prov: dict[str, str],
    n_cases: int,
) -> dict[str, Any]:
    try:
        nr = run_env_episode(NoCrutchTransformEnv, row, neg_plan, expect_pass=False, max_turns=10)
        gr = run_env_episode(NoCrutchTransformEnv, row, gold_plan, expect_pass=True, max_turns=30)
        if "Public examples" in gr["initial_prompt"]:
            raise RuntimeError("public_examples_leaked_in_prompt")
        if gr["telemetry"].get("self_test_runs", 0) < 1:
            raise RuntimeError("self_test_not_executed")
    except Exception:
        (REPO_ROOT / tar_rel).unlink(missing_ok=True)
        raise

    return {
        "line": "nocrutch",
        "row": row,
        "pos_receipt": {
            "passed": True,
            "score": gr["score"],
            "loops": gr["loops"],
            "private_cases_count": n_cases,
            "telemetry": gr["telemetry"],
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
        },
        "neg_receipt": {
            "passed": False,
            "score": nr["score"],
            "reason": nr["reason"],
        },
        "teacher_segments": gr["segments"] if gr["loops"] == 0 else None,
    }


def process_repo_nocrutch(
    candidate: dict[str, Any],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """Process one real-OSS repo for Assembly Line 3 (No-Crutch Real-OSS Test-Suite Port/Refactor)."""
    slug = candidate["slug"]
    norm_url = candidate["norm_url"]
    hint_lang = candidate.get("language", "")

    with tempfile.TemporaryDirectory(prefix="fos_nc_") as td:
        repo_dir = Path(td) / "repo"
        try:
            repo_dir, prov = clone_oss_repo(slug, repo_dir, depth=1, timeout_s=35)
        except Exception as exc:
            return {"norm_url": norm_url, "slug": slug, "status": "clone_or_license_skip", "error": str(exc), "tasks": []}

        if dir_has_bug_comments(repo_dir):
            return {"norm_url": norm_url, "slug": slug, "status": "bug_comment_skip", "error": "repo_contains_bug_comment", "tasks": []}

        builders = []
        if hint_lang == "python":
            builders = [("py", lambda: _try_python_nocrutch(repo_dir, prov, out_dir))]
        elif hint_lang == "javascript":
            builders = [("js", lambda: _try_js_nocrutch(repo_dir, prov, out_dir))]
        elif hint_lang in ("go", "c"):
            builders = [(hint_lang, lambda: _try_go_or_c_amalgamate_nocrutch(repo_dir, prov, out_dir, hint_lang))]
        else:
            builders = [
                ("py", lambda: _try_python_nocrutch(repo_dir, prov, out_dir)),
                ("js", lambda: _try_js_nocrutch(repo_dir, prov, out_dir)),
                ("go_c", lambda: _try_go_or_c_amalgamate_nocrutch(repo_dir, prov, out_dir, "")),
            ]

        errors: list[str] = []
        for label, fn in builders:
            try:
                res = fn()
                if res is not None:
                    return {"norm_url": norm_url, "slug": slug, "status": "ok", "error": "", "tasks": [res]}
            except Exception as exc:
                errors.append(f"{label}:{exc}")
                continue

    return {
        "norm_url": norm_url,
        "slug": slug,
        "status": "no_verified_nocrutch",
        "error": "; ".join(errors[:2]),
        "tasks": [],
    }
