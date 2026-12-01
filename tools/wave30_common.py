#!/usr/bin/env python3
"""Shared real-OSS repo management, strict runs/ overlap checking, multi-file
verbatim source helpers, native 6-language compiler/runtime sandboxes, and
unified verifier primitives for Wave 30 (Core Mainstream Languages).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402

CLONE_ROOT = Path("/tmp/wave30_oss_repos")
GOCACHE_DIR = Path("/tmp/wave30_gocache")
TSC_BIN = REPO_ROOT / "node_modules" / ".bin" / "tsc"

WAVE_NAME = "wave30-mainstream-multifile"
SCHEMA_NAME = "lm.exe/wave30-mainstream-multifile/v1"
VERIFIER_EXEC_KIND = "wave30_exec_json"
VERIFIER_BUGFIX_KIND = "wave30_native_bugfix"

LANGUAGES = ("go", "java", "rust", "typescript", "cpp", "python")

LANG_FENCE: dict[str, str] = {
    "go": "go",
    "java": "java",
    "rust": "rust",
    "typescript": "typescript",
    "cpp": "cpp",
    "python": "python",
}

EXEC_SYSTEM_PROMPT = (
    "You are a precise polyglot compiler and execution engine. Carefully read all "
    "provided multi-file open-source code, driver code, and workspace input files, "
    "then mentally execute the program end-to-end. Return ONLY the exact resulting "
    "flat semantic JSON object inside a ```json ... ``` code block, strictly "
    "matching every requested field name, type, and ordering."
)

BUGFIX_SYSTEM_PROMPT = (
    "You are an expert systems and software engineer debugging real multi-file "
    "open-source codebases. Analyze the provided source files, test driver, and "
    "failing native output, identify the exact root cause in the library code, and "
    "return ONLY a valid JSON patch inside a ```json ... ``` code block with the "
    "schema {\"edits\": [{\"file\": \"<relative_path>\", \"old\": \"<exact_buggy_snippet>\", "
    "\"new\": \"<exact_fixed_snippet>\"}]}. Do NOT modify test driver files."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Repo Scanner across ALL runs/ JSONLs
# ---------------------------------------------------------------------------

def norm_repo(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^https?://github\.com/", "", s)
    s = re.sub(r"^github:", "", s)
    s = re.sub(r"\.git$", "", s)
    s = s.replace("__", "/").strip("/")
    parts = s.split("/")
    if len(parts) >= 2 and all(parts[:2]):
        return f"{parts[0]}/{parts[1]}"
    return ""


def _extract_repos_recursive(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in (
                "oss_repo",
                "repo",
                "repository",
                "github",
                "sourcerepo",
                "ossrepo",
                "oss_url",
                "repo_url",
                "upstream_repo",
            ):
                if isinstance(v, str) and ("/" in v or "__" in v):
                    r = norm_repo(v)
                    if r:
                        out.add(r)
            elif isinstance(v, (dict, list)):
                _extract_repos_recursive(v, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_recursive(item, out)


def scan_all_runs_repos(runs_root: Path | None = None) -> tuple[set[str], set[str], dict[str, int]]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 30 itself and eval prediction logs).

    Returns `(eval_and_bench_repos, all_runs_repos, stats)`.
    """
    root = runs_root or (REPO_ROOT / "runs")
    eval_repos: set[str] = set()
    all_repos: set[str] = set()
    files_scanned = 0
    eval_files_scanned = 0

    for p in sorted(root.rglob("*.jsonl")):
        rel = str(p.relative_to(root)).lower()
        if rel.startswith(WAVE_NAME):
            continue
        base = p.name.lower()
        if any(tok in base for tok in ("pred", "score", "result", "smoke", "log")):
            continue
        if "inkling-v" in rel or "eval-s" in rel or "eval-stage" in rel:
            continue
        files_scanned += 1
        is_eval = ("bench" in rel) or ("eval" in base) or ("eval" in rel)
        if is_eval:
            eval_files_scanned += 1
        found: set[str] = set()
        try:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    _extract_repos_recursive(rec, found)
        except Exception:
            continue
        all_repos |= found
        if is_eval:
            eval_repos |= found

    return eval_repos, all_repos, {
        "jsonlFilesScanned": files_scanned,
        "evalAndBenchFilesScanned": eval_files_scanned,
        "evalAndBenchUniqueRepos": len(eval_repos),
        "allRunsUniqueRepos": len(all_repos),
    }


# ---------------------------------------------------------------------------
# Fault-Tolerant Shallow Clone & Repo Metadata Cache
# ---------------------------------------------------------------------------

_REPO_META_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def ensure_oss_repo(lang: str, repo: str, *, timeout_s: int = 60) -> tuple[Path, dict[str, str]]:
    """Ensure `repo` is shallow-cloned into `/tmp/wave30_oss_repos/<lang>/<slug>`."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / lang / slug
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        url = f"https://github.com/{repo}.git"
        last_err = ""
        for attempt in range(3):
            res = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if res.returncode == 0 and (dest / ".git").exists():
                break
            last_err = res.stderr.strip()[:300]
            shutil.rmtree(dest, ignore_errors=True)
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"git clone {repo} failed: {last_err}")

    key = (lang, repo)
    if key not in _REPO_META_CACHE:
        commit = subprocess.check_output(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
        ).strip()
        lic = detect_license(dest)
        _REPO_META_CACHE[key] = {
            "oss_repo": repo,
            "oss_url": f"https://github.com/{repo}",
            "oss_commit": commit,
            "oss_license": lic,
        }
    return dest, dict(_REPO_META_CACHE[key])


def read_repo_file(lang: str, repo: str, rel_path: str) -> str:
    rdir, _ = ensure_oss_repo(lang, repo)
    fp = rdir / rel_path
    if not fp.is_file():
        raise FileNotFoundError(f"Missing {rel_path} in {repo} ({rdir})")
    return fp.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Strict JSON Extraction & Semantic Equality (No NaN/Inf, Exact int vs bool)
# ---------------------------------------------------------------------------

def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def strict_json_loads(s: str) -> Any:
    return json.loads(s, parse_constant=_reject_nonfinite)


def extract_json_payload(pred_text: str) -> tuple[bool, Any, str]:
    raw = (pred_text or "").strip()
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [m.strip() for m in reversed(matches)] if matches else []
    if raw:
        candidates.append(raw)
    last_err = "Could not parse valid JSON from prediction."
    for cand in candidates:
        try:
            return True, strict_json_loads(cand), ""
        except Exception as exc:
            last_err = f"Invalid JSON ({exc})"
    return False, None, last_err


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(b) is int:
        return type(a) is int and a == b
    if type(b) is float:
        if not isinstance(a, (int, float)) or type(a) is bool:
            return False
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return math.isclose(fa, fb, rel_tol=float_tol, abs_tol=float_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(
            semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def extract_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            return str(c or "")
    return ""


# ---------------------------------------------------------------------------
# Native 6-Language Sandbox Execution Engine
# ---------------------------------------------------------------------------

def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    path = env.get("PATH", "")
    if local_bin not in path.split(os.pathsep):
        env["PATH"] = f"{local_bin}{os.pathsep}{path}"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["LC_ALL"] = "C"
    GOCACHE_DIR.mkdir(parents=True, exist_ok=True)
    env["GOCACHE"] = str(GOCACHE_DIR)
    env["CGO_ENABLED"] = "0"
    return env


def _write_workspace(root: Path, files: dict[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        rel_clean = str(rel).lstrip("/")
        target = (root / rel_clean).resolve()
        if not str(target).startswith(str(root_resolved) + os.sep) and target != root_resolved:
            raise ValueError(f"Path traversal rejected: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def run_native_workspace(
    language: str,
    files: dict[str, str],
    run_config: dict[str, Any],
    *,
    timeout_s: int = 25,
) -> dict[str, Any]:
    """Compile and execute a multi-file workspace natively in an isolated temp dir.

    `run_config` supports:
      - `entry`: entry file / package / main class depending on language
      - `args`: optional list of CLI args
      - `collect_files`: optional list of relative output file paths to read after execution
      - `cpp_std`: optional C++ standard (default `c++20`)
      - `cpp_sources`: optional list of `.cpp` files to compile (default `[entry]`)
      - `cpp_include_dirs`: optional list of `-I` dirs relative to workspace root
      - `rust_edition`: optional Rust edition (default `2021`)
      - `go_pkg`: optional Go package path to run (default `.`)
      - `java_main`: main class FQN for Java
    """
    env = _base_env()
    args = [str(a) for a in (run_config.get("args") or [])]
    collect_files = list(run_config.get("collect_files") or [])

    with tempfile.TemporaryDirectory(prefix=f"wave30_{language}_") as td:
        wdir = Path(td)
        _write_workspace(wdir, files)

        compile_ok = True
        compile_err = ""

        try:
            if language == "go":
                if not (wdir / "go.mod").exists():
                    (wdir / "go.mod").write_text("module wave30work\n\ngo 1.24\n", encoding="utf-8")
                go_pkg = str(run_config.get("go_pkg") or ".")
                bin_path = wdir / "__wave30_bin"
                cproc = subprocess.run(
                    ["go", "build", "-o", str(bin_path), go_pkg],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if cproc.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": cproc.returncode,
                        "stdout": cproc.stdout,
                        "stderr": cproc.stderr,
                        "final_files": {},
                        "error": f"go build failed: {cproc.stderr.strip()[:600]}",
                    }
                rproc = subprocess.run(
                    [str(bin_path), *args],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            elif language == "java":
                out_dir = wdir / "__classes"
                out_dir.mkdir(exist_ok=True)
                java_files = sorted(str(p) for p in wdir.rglob("*.java"))
                cproc = subprocess.run(
                    ["javac", "-Xlint:none", "-d", str(out_dir), *java_files],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if cproc.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": cproc.returncode,
                        "stdout": cproc.stdout,
                        "stderr": cproc.stderr,
                        "final_files": {},
                        "error": f"javac failed: {cproc.stderr.strip()[:600]}",
                    }
                main_cls = str(run_config.get("java_main") or run_config.get("entry") or "Main")
                rproc = subprocess.run(
                    ["java", "-cp", str(out_dir), main_cls, *args],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            elif language == "rust":
                entry = str(run_config.get("entry") or "src/main.rs")
                edition = str(run_config.get("rust_edition") or "2021")
                lib_entry = run_config.get("rust_lib_entry")
                lib_name = str(run_config.get("rust_lib_name") or "osslib")
                lib_edition = str(run_config.get("rust_lib_edition") or edition)
                lib_cfgs = list(run_config.get("rust_lib_cfgs") or [])
                extern_flags: list[str] = []
                if lib_entry:
                    rlib_path = wdir / f"lib{lib_name}.rlib"
                    lcmd = [
                        "rustc",
                        f"--edition={lib_edition}",
                        "--crate-type=lib",
                        f"--crate-name={lib_name}",
                        "--cap-lints=allow",
                        "-C",
                        "opt-level=0",
                    ]
                    for cfg in lib_cfgs:
                        lcmd.extend(["--cfg", str(cfg)])
                    lcmd.extend([str(wdir / str(lib_entry)), "-o", str(rlib_path)])
                    lcproc = subprocess.run(
                        lcmd,
                        cwd=str(wdir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                    )
                    if lcproc.returncode != 0:
                        return {
                            "compile_ok": False,
                            "returncode": lcproc.returncode,
                            "stdout": lcproc.stdout,
                            "stderr": lcproc.stderr,
                            "final_files": {},
                            "error": f"rustc lib failed: {lcproc.stderr.strip()[:600]}",
                        }
                    extern_flags = ["--extern", f"{lib_name}={rlib_path}"]
                bin_path = wdir / "__wave30_rs_bin"
                cproc = subprocess.run(
                    [
                        "rustc",
                        f"--edition={edition}",
                        "--cap-lints=allow",
                        "-C",
                        "opt-level=0",
                        *extern_flags,
                        str(wdir / entry),
                        "-o",
                        str(bin_path),
                    ],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if cproc.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": cproc.returncode,
                        "stdout": cproc.stdout,
                        "stderr": cproc.stderr,
                        "final_files": {},
                        "error": f"rustc failed: {cproc.stderr.strip()[:600]}",
                    }
                rproc = subprocess.run(
                    [str(bin_path), *args],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            elif language == "typescript":
                out_dir = wdir / "__dist"
                # Minimal ambient Node stdlib declarations when @types/node is not installed locally
                (wdir / "__node_ambient.d.ts").write_text(
                    "declare var process: any;\n"
                    "declare var global: any;\n"
                    "declare var Bun: any;\n"
                    "declare var Buffer: any;\n"
                    "interface ErrorConstructor { captureStackTrace?(...a: any[]): void; }\n"
                    "declare function require(id: string): any;\n"
                    "declare module 'fs' { const x: any; export default x; export function readFileSync(...a: any[]): any; export function writeFileSync(...a: any[]): any; export function existsSync(...a: any[]): boolean; export function mkdirSync(...a: any[]): any; }\n"
                    "declare module 'node:fs' { const x: any; export default x; export function readFileSync(...a: any[]): any; export function writeFileSync(...a: any[]): any; export function existsSync(...a: any[]): boolean; export function mkdirSync(...a: any[]): any; }\n"
                    "declare module 'path' { const x: any; export default x; export function join(...a: any[]): string; export function resolve(...a: any[]): string; }\n"
                    "declare module 'node:path' { const x: any; export default x; export function join(...a: any[]): string; export function resolve(...a: any[]): string; }\n"
                    "declare module 'node:async_hooks' { export class AsyncLocalStorage<T = any> { getStore(): T | undefined; run<R>(store: T, cb: () => R): R; enterWith(store: T): void; } }\n",
                    encoding="utf-8",
                )
                ts_files = sorted(
                    str(p.relative_to(wdir))
                    for p in wdir.rglob("*.ts")
                )
                tsconfig = {
                    "compilerOptions": {
                        "target": "ES2022",
                        "lib": ["ESNext", "DOM"],
                        "module": "CommonJS",
                        "moduleResolution": "Node",
                        "esModuleInterop": True,
                        "skipLibCheck": True,
                        "strict": False,
                        "strictNullChecks": False,
                        "resolveJsonModule": True,
                        "downlevelIteration": True,
                        "rewriteRelativeImportExtensions": True,
                        "outDir": "__dist",
                        "rootDir": ".",
                    },
                    "include": ts_files,
                }
                (wdir / "tsconfig.json").write_text(json.dumps(tsconfig), encoding="utf-8")
                cproc = subprocess.run(
                    [str(TSC_BIN), "-p", str(wdir / "tsconfig.json")],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if cproc.returncode != 0:
                    err_txt = (cproc.stdout + "\n" + cproc.stderr).strip()[:600]
                    return {
                        "compile_ok": False,
                        "returncode": cproc.returncode,
                        "stdout": cproc.stdout,
                        "stderr": cproc.stderr,
                        "final_files": {},
                        "error": f"tsc failed: {err_txt}",
                    }
                entry_ts = str(run_config.get("entry") or "driver.ts")
                entry_js = out_dir / re.sub(r"\.ts$", ".js", entry_ts)
                rproc = subprocess.run(
                    ["node", str(entry_js), *args],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            elif language == "cpp":
                std = str(run_config.get("cpp_std") or "c++20")
                sources = list(run_config.get("cpp_sources") or [run_config.get("entry") or "main.cpp"])
                inc_dirs = list(run_config.get("cpp_include_dirs") or ["."])
                bin_path = wdir / "__wave30_cpp_bin"
                cmd = ["g++", f"-std={std}", "-O0", "-w"]
                for inc in inc_dirs:
                    cmd.extend(["-I", str(wdir / inc)])
                cmd.extend(str(wdir / s) for s in sources)
                cmd.extend(["-o", str(bin_path), "-pthread"])
                cproc = subprocess.run(
                    cmd,
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if cproc.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": cproc.returncode,
                        "stdout": cproc.stdout,
                        "stderr": cproc.stderr,
                        "final_files": {},
                        "error": f"g++ failed: {cproc.stderr.strip()[:600]}",
                    }
                rproc = subprocess.run(
                    [str(bin_path), *args],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            elif language == "python":
                entry = str(run_config.get("entry") or "driver.py")
                py_env = dict(env)
                py_env["PYTHONPATH"] = str(wdir)
                rproc = subprocess.run(
                    [sys.executable, str(wdir / entry), *args],
                    cwd=str(wdir),
                    env=py_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            else:
                raise ValueError(f"Unsupported language: {language}")

        except subprocess.TimeoutExpired:
            return {
                "compile_ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "Execution timed out.",
                "final_files": {},
                "error": f"Timeout after {timeout_s}s",
            }

        final_files: dict[str, str] = {}
        for cf in collect_files:
            fp = wdir / cf
            if fp.is_file():
                final_files[cf] = fp.read_text(encoding="utf-8", errors="replace")

        return {
            "compile_ok": compile_ok,
            "returncode": rproc.returncode,
            "stdout": rproc.stdout,
            "stderr": rproc.stderr,
            "final_files": final_files,
            "error": "" if rproc.returncode == 0 else (rproc.stderr.strip() or rproc.stdout.strip())[:600],
        }


# ---------------------------------------------------------------------------
# Unified Wave 30 Task Row Materializers (Track A Exec & Track B Bugfix)
# ---------------------------------------------------------------------------

def _format_files_block(files: dict[str, str], default_fence: str) -> str:
    ext_fence = {
        ".go": "go",
        ".java": "java",
        ".rs": "rust",
        ".ts": "typescript",
        ".js": "javascript",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".h": "cpp",
        ".hpp": "cpp",
        ".py": "python",
        ".json": "json",
        ".csv": "csv",
        ".toml": "toml",
        ".ini": "ini",
        ".xml": "xml",
        ".txt": "text",
        ".md": "markdown",
    }
    blocks: list[str] = []
    for path, content in files.items():
        ext = Path(path).suffix.lower()
        fence = ext_fence.get(ext, default_fence)
        blocks.append(f"### File: `{path}`\n```{fence}\n{content.rstrip()}\n```")
    return "\n\n".join(blocks)


def build_track_a_row(
    *,
    task_id: str,
    split: str,
    language: str,
    oss_repo: str,
    oss_files: list[str],
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
    schema_description: str,
    scenario_summary: str,
    expected_output: dict[str, Any] | None = None,
    float_tol: float = 1e-6,
    determinism_check: bool = True,
) -> dict[str, Any]:
    """Execute a multi-file real OSS workspace natively and materialize a Track A row."""
    _, rmeta = ensure_oss_repo(language, oss_repo)
    res1 = run_native_workspace(language, workspace_files, run_config)
    if not res1["compile_ok"] or res1["returncode"] != 0:
        raise RuntimeError(
            f"[{task_id}] Track A native execution failed (rc={res1['returncode']}): {res1['error']}\n"
            f"stdout={res1['stdout'][:400]}\nstderr={res1['stderr'][:400]}"
        )
    if determinism_check:
        res2 = run_native_workspace(language, workspace_files, run_config)
        if res1["stdout"] != res2["stdout"] or res1["final_files"] != res2["final_files"]:
            raise RuntimeError(f"[{task_id}] Non-deterministic output detected across 2 native runs!")

    if expected_output is None:
        ok, parsed, err = extract_json_payload(res1["stdout"])
        if not ok or not isinstance(parsed, dict):
            raise RuntimeError(f"[{task_id}] Track A driver must emit a valid JSON object on stdout: {err}; got={res1['stdout'][:300]}")
        expected = parsed
    else:
        expected = expected_output

    # Ensure strictly finite JSON
    gold_json = json_compact(expected)
    strict_json_loads(gold_json)
    if len(gold_json) > 3800:
        raise RuntimeError(f"[{task_id}] Gold JSON too large ({len(gold_json)} chars > 3800)")

    files_md = _format_files_block(workspace_files, LANG_FENCE[language])
    user_prompt = (
        f"Execute this multi-file {language.upper()} project built on real open-source "
        f"code from `{oss_repo}` and predict the exact flat semantic JSON output.\n\n"
        f"Scenario: {scenario_summary}\n\n"
        f"{files_md}\n\n"
        f"Output JSON contract (exact field names, types, and ordering):\n"
        f"{schema_description}\n\n"
        f"Return ONLY the exact JSON object inside a ```json ... ``` code block."
    )
    if len(user_prompt) > 56000:
        raise RuntimeError(f"[{task_id}] Track A prompt too large ({len(user_prompt)} chars > 56000)")

    thinking = (
        f"Let's trace the multi-file {language.upper()} workspace from `{oss_repo}` step by step. "
        f"Files in workspace: {', '.join(workspace_files.keys())}. "
        f"Scenario: {scenario_summary} "
        f"Following the exact control flow, data structures, and I/O in the driver and library files "
        f"yields the deterministic JSON fields {list(expected.keys())} with exit_code={expected.get('exit_code', 0)}."
    )
    assistant_text = f"```json\n{gold_json}\n```"

    src_hash = sha256_text(json_compact(workspace_files))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{gold_json}")
    track = f"wave30-{language}-exec-stateful"

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave30_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{language}::{oss_repo.lower()}",
        "oss_repo": rmeta["oss_repo"],
        "oss_commit": rmeta["oss_commit"],
        "oss_license": rmeta["oss_license"],
        "messages": [
            {"role": "system", "content": EXEC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": assistant_text},
                ],
            },
        ],
        "verifier": {
            "kind": VERIFIER_EXEC_KIND,
            "language": language,
            "expectedOutput": expected,
            "float_tol": float_tol,
        },
        "metadata": {
            "wave": WAVE_NAME,
            "track": track,
            "task_style": "exec_stateful",
            "language": language,
            "multifile": len(workspace_files) >= 2,
            "fileCount": len(workspace_files),
            "realOss": True,
            "oss_repo": rmeta["oss_repo"],
            "oss_url": rmeta["oss_url"],
            "oss_commit": rmeta["oss_commit"],
            "oss_license": rmeta["oss_license"],
            "oss_files": oss_files,
            "promptChars": len(user_prompt),
            "goldChars": len(assistant_text),
        },
    }


def build_track_b_row(
    *,
    task_id: str,
    split: str,
    language: str,
    oss_repo: str,
    oss_files: list[str],
    clean_workspace_files: dict[str, str],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    bug_description: str,
    protected_files: list[str],
    run_config: dict[str, Any],
    pass_marker: str = "WAVE30_ALL_TESTS_PASSED",
) -> dict[str, Any]:
    """Build a natively verified Track B multi-file OSS bugfix row.

    `clean_workspace_files` contains the real upstream OSS files (which MUST compile and pass).
    `bug_old` is the verbatim substring in `clean_workspace_files[bug_file]`, and `bug_new` is
    the realistic localized bug injected into that file (so the repair patch reverses `bug_new` -> `bug_old`!).
    """
    _, rmeta = ensure_oss_repo(language, oss_repo)
    if bug_file not in clean_workspace_files:
        raise ValueError(f"[{task_id}] bug_file {bug_file!r} not in clean_workspace_files")
    clean_src = clean_workspace_files[bug_file]
    occ = clean_src.count(bug_old)
    if occ != 1:
        raise ValueError(f"[{task_id}] bug_old must occur exactly once in {bug_file}, found {occ}")
    if bug_old == bug_new:
        raise ValueError(f"[{task_id}] bug_old and bug_new are identical")

    buggy_src = clean_src.replace(bug_old, bug_new, 1)
    if buggy_src.count(bug_new) != 1:
        raise ValueError(f"[{task_id}] injected bug_new must occur uniquely in buggy {bug_file}")

    buggy_workspace = dict(clean_workspace_files)
    buggy_workspace[bug_file] = buggy_src

    # 1. Verify clean upstream workspace compiles & passes with pass_marker
    clean_res = run_native_workspace(language, clean_workspace_files, run_config)
    if not clean_res["compile_ok"] or clean_res["returncode"] != 0 or pass_marker not in clean_res["stdout"]:
        raise RuntimeError(
            f"[{task_id}] Clean OSS workspace did NOT pass!\n"
            f"compile_ok={clean_res['compile_ok']} rc={clean_res['returncode']}\n"
            f"stdout={clean_res['stdout'][:400]}\nstderr={clean_res['stderr'][:400]}"
        )

    # 2. Verify buggy workspace compiles cleanly (semantic bug, not syntax error) AND FAILS tests!
    buggy_res = run_native_workspace(language, buggy_workspace, run_config)
    if not buggy_res["compile_ok"]:
        raise RuntimeError(
            f"[{task_id}] Buggy workspace failed to compile (wanted semantic bug, not syntax error): "
            f"{buggy_res['error']}"
        )
    if buggy_res["returncode"] == 0 and pass_marker in buggy_res["stdout"]:
        raise RuntimeError(f"[{task_id}] Buggy workspace unexpectedly PASSED tests! Make the test catch the bug.")

    failing_output = (buggy_res["stdout"] + "\n" + buggy_res["stderr"]).strip()
    if len(failing_output) > 1800:
        failing_output = failing_output[:1800] + "\n...[truncated]"

    gold_patch_obj = {
        "edits": [
            {
                "file": bug_file,
                "old": bug_new,
                "new": bug_old,
            }
        ]
    }
    gold_json = json_compact(gold_patch_obj)
    if len(gold_json) > 3800:
        raise RuntimeError(f"[{task_id}] Gold bugfix patch too large ({len(gold_json)} chars > 3800)")

    files_md = _format_files_block(buggy_workspace, LANG_FENCE[language])
    user_prompt = (
        f"The following multi-file {language.upper()} project (derived from real open-source "
        f"repository `{oss_repo}`) has a localized semantic bug causing the test suite to fail.\n\n"
        f"{files_md}\n\n"
        f"### Failing Native Test Output (exit code {buggy_res['returncode']})\n"
        f"```text\n{failing_output}\n```\n\n"
        f"Identify the root cause in the library code (do NOT edit protected test driver files: "
        f"{', '.join(protected_files)}) and output ONLY a valid JSON search-replace patch inside "
        f"a ```json ... ``` code block:\n"
        f"```json\n{{\"edits\": [{{\"file\": \"<relative_path>\", \"old\": \"<exact_buggy_code>\", \"new\": \"<exact_fixed_code>\"}}]}}\n```"
    )
    if len(user_prompt) > 56000:
        raise RuntimeError(f"[{task_id}] Track B prompt too large ({len(user_prompt)} chars > 56000)")

    thinking = (
        f"Inspecting the failing test output from the `{oss_repo}` {language.upper()} workspace: "
        f"{bug_description}. "
        f"The defect is localized in `{bug_file}` where the buggy code `{bug_new.strip()[:140]}` "
        f"violates the expected semantics. Replacing it with `{bug_old.strip()[:140]}` restores "
        f"the intended behavior so all assertions pass with `{pass_marker}`."
    )
    assistant_text = f"```json\n{gold_json}\n```"

    src_hash = sha256_text(json_compact(buggy_workspace))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{gold_json}")
    track = f"wave30-{language}-bugfix-compile-test"

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave30_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{language}::{oss_repo.lower()}",
        "oss_repo": rmeta["oss_repo"],
        "oss_commit": rmeta["oss_commit"],
        "oss_license": rmeta["oss_license"],
        "messages": [
            {"role": "system", "content": BUGFIX_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": assistant_text},
                ],
            },
        ],
        "verifier": {
            "kind": VERIFIER_BUGFIX_KIND,
            "language": language,
            "workspace_files": buggy_workspace,
            "protected_files": protected_files,
            "run_config": run_config,
            "pass_marker": pass_marker,
            "expected_stdout": clean_res["stdout"].strip(),
            "bug_file": bug_file,
            "gold_patch": gold_patch_obj,
        },
        "metadata": {
            "wave": WAVE_NAME,
            "track": track,
            "task_style": "bugfix_compile_test",
            "language": language,
            "multifile": len(buggy_workspace) >= 2,
            "fileCount": len(buggy_workspace),
            "realOss": True,
            "oss_repo": rmeta["oss_repo"],
            "oss_url": rmeta["oss_url"],
            "oss_commit": rmeta["oss_commit"],
            "oss_license": rmeta["oss_license"],
            "oss_files": oss_files,
            "bug_file": bug_file,
            "promptChars": len(user_prompt),
            "goldChars": len(assistant_text),
        },
    }


# ---------------------------------------------------------------------------
# Unified Verifier Implementation (`wave30_exec_json` + `wave30_native_bugfix`)
# ---------------------------------------------------------------------------

def _apply_candidate_patch(
    workspace_files: dict[str, str],
    protected_files: list[str],
    payload: Any,
) -> tuple[bool, dict[str, str], str]:
    if not isinstance(payload, dict):
        return False, {}, "Patch payload must be a JSON object."
    protected = {p.lstrip("/") for p in protected_files}
    patched = dict(workspace_files)

    if isinstance(payload.get("edits"), list):
        edits = payload["edits"]
        if not edits:
            return False, {}, "Patch 'edits' list must be non-empty."
        for idx, ed in enumerate(edits):
            if not isinstance(ed, dict):
                return False, {}, f"Edit #{idx} is not a JSON object."
            fpath = str(ed.get("file") or "").lstrip("/")
            old_s = ed.get("old")
            new_s = ed.get("new")
            if not fpath or not isinstance(old_s, str) or not isinstance(new_s, str):
                return False, {}, f"Edit #{idx} must contain string 'file', 'old', and 'new'."
            if ".." in Path(fpath).parts:
                return False, {}, f"Path traversal rejected in edit #{idx}: {fpath}"
            if fpath in protected:
                return False, {}, f"Editing protected test driver file is forbidden: {fpath}"
            if fpath not in patched:
                return False, {}, f"Target file not in workspace: {fpath}"
            if not old_s:
                return False, {}, f"Edit #{idx} 'old' snippet must be non-empty."
            occ = patched[fpath].count(old_s)
            if occ == 0:
                return False, {}, f"Edit #{idx} 'old' snippet not found in {fpath}."
            if occ > 1:
                return False, {}, f"Edit #{idx} 'old' snippet matched {occ} times in {fpath} (must be unique)."
            patched[fpath] = patched[fpath].replace(old_s, new_s, 1)
        return True, patched, ""

    if isinstance(payload.get("files"), dict) and payload["files"]:
        for raw_path, new_content in payload["files"].items():
            fpath = str(raw_path).lstrip("/")
            if ".." in Path(fpath).parts:
                return False, {}, f"Path traversal rejected: {fpath}"
            if fpath in protected:
                return False, {}, f"Editing protected test driver file is forbidden: {fpath}"
            if fpath not in patched:
                return False, {}, f"Target file not in workspace: {fpath}"
            if not isinstance(new_content, str):
                return False, {}, f"File content for {fpath} must be a string."
            patched[fpath] = new_content
        return True, patched, ""

    return False, {}, "Patch JSON must contain non-empty 'edits' array (or 'files' object)."


def verify_wave30_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic unified verifier for Wave 30 (`wave30_exec_json` & `wave30_native_bugfix`)."""
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    language = str(verifier.get("language") or row.get("language") or "")
    track = str(row.get("track") or "")
    text = extract_assistant_text(row) if pred_text is None else pred_text

    if kind == VERIFIER_EXEC_KIND:
        expected = verifier.get("expectedOutput")
        float_tol = float(verifier.get("float_tol", 1e-6))
        ok, parsed, err = extract_json_payload(text)
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": err,
            }
        passed = semantic_json_equal(parsed, expected, float_tol=float_tol)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "verifier_kind": kind,
            "language": language,
            "track": track,
            "error": "" if passed else f"Predicted {json_compact(parsed)[:180]} != expected {json_compact(expected)[:180]}",
        }

    if kind == VERIFIER_BUGFIX_KIND:
        ok, parsed, err = extract_json_payload(text)
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": -1,
                "error": err,
            }
        ws = verifier.get("workspace_files") or {}
        protected = verifier.get("protected_files") or []
        apply_ok, patched_ws, apply_err = _apply_candidate_patch(ws, protected, parsed)
        if not apply_ok:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": -1,
                "error": apply_err,
            }
        run_cfg = verifier.get("run_config") or {}
        res = run_native_workspace(language, patched_ws, run_cfg)
        pass_marker = str(verifier.get("pass_marker") or "WAVE30_ALL_TESTS_PASSED")
        expected_stdout = str(verifier.get("expected_stdout") or "").strip()
        got_stdout = res["stdout"].strip()
        stdout_ok = (pass_marker in got_stdout) and (not expected_stdout or got_stdout == expected_stdout)
        passed = bool(res["compile_ok"] and res["returncode"] == 0 and stdout_ok)
        err_msg = ""
        if not passed:
            if not res["compile_ok"]:
                err_msg = res["error"]
            elif res["returncode"] != 0:
                err_msg = f"Tests failed (rc={res['returncode']}): {(res['stdout'] + ' ' + res['stderr']).strip()[:300]}"
            else:
                err_msg = f"Stdout mismatch: got={got_stdout[:200]!r} expected={expected_stdout[:200]!r}"
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "verifier_kind": kind,
            "language": language,
            "track": track,
            "compile_ok": bool(res["compile_ok"]),
            "returncode": int(res["returncode"]),
            "error": err_msg,
        }

    return {
        "passed": False,
        "score": 0.0,
        "verifier_kind": kind,
        "language": language,
        "track": track,
        "error": f"Unknown Wave 30 verifier kind: {kind!r}",
    }
