#!/usr/bin/env python3
"""Wave 30B: Real-OSS Multi-File Ruby & PHP Execution and Bugfix Wave.

Builds and audits:
  - `runs/wave30b-ruby-php-oss/train.jsonl` (100 rows: 50 Ruby, 50 PHP)
  - `runs/wave30b-ruby-php-oss/eval.jsonl`  (20 rows:  10 Ruby, 10 PHP)
  - `runs/wave30b-ruby-php-oss/audit.json`

Two natively-verified tracks per language (`ruby 3.4.x`, `php 8.5.x`):
  - Track A (`wave30b-{ruby,php}-exec-stateful`, verifier kind `wave30b_exec_json`):
    Verbatim real multi-file OSS Ruby/PHP source + stateful driver script + initial
    workspace files -> exact flat semantic JSON execution output (`exit_code`,
    `stdout`, `return_value`, `final_files`).
  - Track B (`wave30b-{ruby,php}-bugfix-test`, verifier kind `wave30b_native_bugfix`):
    Verbatim real multi-file OSS Ruby/PHP source with a localized realistic semantic
    bug + failing native test output -> crisp JSON search-replace patch (or full
    repaired file fallback) verified live by executing native `ruby` or `php` with
    the authoritative test driver under strict timeout isolation.

Unified deterministic verifier entrypoint:
  `verify_wave30b_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402

WAVE_NAME = "wave30b-ruby-php-oss"
SCHEMA_NAME = "lm.exe/wave30b-ruby-php-oss/v1"
CLONE_CACHE_ROOT = Path("/tmp/wave30b_oss_repos")
OUT_DIR = _REPO_ROOT / "runs" / WAVE_NAME
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

VERIFIER_KIND_EXEC = "wave30b_exec_json"
VERIFIER_KIND_BUGFIX = "wave30b_native_bugfix"

MAX_PROMPT_TOKENS_BUDGET = 12000
MAX_GOLD_CHARS_BUDGET = 4000
DEFAULT_TIMEOUT_S = 12.0

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)


# ---------------------------------------------------------------------------
# Native Runtime Discovery (`ruby`, `php`)
# ---------------------------------------------------------------------------

def resolve_ruby_bin() -> str:
    local = Path.home() / ".local" / "bin" / "ruby"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which("ruby")
    if found:
        return found
    raise RuntimeError("Native ruby binary not found ($HOME/.local/bin/ruby or PATH).")


def resolve_php_bin() -> str:
    local = Path.home() / ".local" / "bin" / "php"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which("php")
    if found:
        return found
    raise RuntimeError("Native php binary not found ($HOME/.local/bin/php or PATH).")


def get_runtime_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, fn in (("ruby", resolve_ruby_bin), ("php", resolve_php_bin)):
        bin_path = fn()
        proc = subprocess.run([bin_path, "--version"], capture_output=True, text=True, timeout=10, check=False)
        first_line = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""
        out[name] = first_line
        out[f"{name}_bin"] = bin_path
    return out


# ---------------------------------------------------------------------------
# Strict JSON Parsing & Semantic Equality (Exact int vs bool, Reject NaN/Inf)
# ---------------------------------------------------------------------------

def _reject_json_constant(const: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {const}")


def strict_json_loads(text: str) -> Any:
    """Parse strict RFC 8259 JSON, rejecting NaN, Infinity, and -Infinity."""
    val = json.loads(text, parse_constant=_reject_json_constant)
    if has_non_finite_float(val):
        raise ValueError("Non-finite float encountered in JSON payload.")
    return val


def has_non_finite_float(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, float):
        return not math.isfinite(val)
    if isinstance(val, list):
        return any(has_non_finite_float(x) for x in val)
    if isinstance(val, dict):
        return any(has_non_finite_float(v) for v in val.values())
    return False


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """Exact semantic JSON comparison:
    - Exact bool vs int distinction (`True != 1`, `False != 0`)
    - Exact integer equality (`int == int`, never float-approximated)
    - Strict rejection of `NaN`, `Infinity`, `-Infinity`
    - Exact list length & ordering; exact dict key set & recursive values
    """
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa = float(a)
        fb = float(b)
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


def strip_thinking_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def extract_strict_json_payload(pred_text: str) -> tuple[bool, Any, str]:
    raw = strip_thinking_tags(pred_text)
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [m.strip() for m in reversed(matches)] if matches else []
    if raw:
        candidates.append(raw)
    last_err = "Could not parse valid JSON from prediction."
    for cand in candidates:
        if not cand:
            continue
        try:
            return True, strict_json_loads(cand), ""
        except Exception as exc:
            last_err = f"Invalid strict JSON: {exc}"
            continue
    return False, None, last_err


def _extract_code_fence(pred_text: str, language: str) -> str | None:
    raw = strip_thinking_tags(pred_text)
    aliases = ("ruby", "rb") if language == "ruby" else ("php",)
    pat = re.compile(r"```(?:" + "|".join(aliases) + r")\s*\n(.*?)```", re.S | re.I)
    matches = pat.findall(raw)
    if matches:
        return matches[-1]
    return None


# ---------------------------------------------------------------------------
# Real OSS Repo Manager & Exhaustive `runs/` Overlap Scanner
# ---------------------------------------------------------------------------

_COMMIT_CACHE: dict[str, str] = {}
_LICENSE_CACHE: dict[str, str] = {}


def scan_all_existing_runs_repos(*, exclude_wave_dir: str = WAVE_NAME) -> tuple[set[str], int]:
    """Scan EVERY `*.jsonl` under `runs/` (excluding our own output dir) for OSS repos."""
    repos: set[str] = set()
    files_scanned = 0
    runs_dir = _REPO_ROOT / "runs"
    if not runs_dir.is_dir():
        return repos, 0

    for p in sorted(runs_dir.rglob("*.jsonl")):
        try:
            rel = p.relative_to(runs_dir)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] == exclude_wave_dir:
            continue
        base = p.name.lower()
        if any(tok in base for tok in ("pred", "score", "result")):
            continue
        files_scanned += 1
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        r = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(r, dict):
                        continue
                    m = r.get("metadata") or {}
                    t = r.get("task") or {}
                    tm = t.get("metadata") if isinstance(t, dict) else {}
                    for src in (m, tm, r, t):
                        if not isinstance(src, dict):
                            continue
                        for k in ("oss_repo", "repo", "sourceRepo", "ossRepo", "oss_url"):
                            v = src.get(k)
                            if isinstance(v, str):
                                vc = v.strip().lower()
                                if vc.startswith("https://github.com/"):
                                    vc = vc[len("https://github.com/"):].rstrip("/")
                                    if vc.endswith(".git"):
                                        vc = vc[:-4]
                                if "/" in vc and len(vc.split("/")) == 2:
                                    repos.add(vc)
        except Exception:
            continue
    return repos, files_scanned


def ensure_oss_repo(
    lang: str,
    repo: str,
    *,
    forbidden_repos: set[str] | None = None,
    timeout_s: int = 60,
) -> tuple[Path, dict[str, str]]:
    """Ensure a real OSS GitHub repo is shallow-cloned in `/tmp/wave30b_oss_repos/<lang>/<slug>`."""
    low = repo.strip().lower()
    if forbidden_repos and low in forbidden_repos:
        raise RuntimeError(f"Wave 30B REPO OVERLAP violation: {repo} already exists under runs/!")

    slug = repo.replace("/", "__")
    dest = CLONE_CACHE_ROOT / lang / slug
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        url = f"https://github.com/{repo}.git"
        last_err = ""
        for attempt in range(3):
            cmd = ["git", "clone", "--depth", "1", "--quiet", url, str(dest)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
                if proc.returncode == 0:
                    break
                last_err = proc.stderr.strip()[:300]
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {timeout_s}s"
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"git clone {repo} failed after 3 attempts: {last_err}")

    key = str(dest)
    if key not in _COMMIT_CACHE:
        cp = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        _COMMIT_CACHE[key] = cp.stdout.strip()
    if key not in _LICENSE_CACHE:
        lic = detect_license(dest)
        if lic == "OSS":
            # Check Ruby-style BSDL/COPYING if detect_license returned generic OSS
            for fname in ("BSDL", "COPYING", "LICENSE", "LICENSE.txt", "LICENSE.md"):
                fp = dest / fname
                if fp.is_file():
                    txt = fp.read_text(encoding="utf-8", errors="ignore").lower()
                    if "2-clause" in txt or "two-clause" in txt or "redistributions of source code" in txt:
                        lic = "BSD-2-Clause"
                        break
                    if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
                        lic = "MIT"
                        break
                    if "apache license" in txt:
                        lic = "Apache-2.0"
                        break
        _LICENSE_CACHE[key] = lic

    return dest, {
        "oss_repo": repo,
        "oss_url": f"https://github.com/{repo}",
        "oss_commit": _COMMIT_CACHE[key],
        "oss_license": _LICENSE_CACHE[key],
    }


def read_verbatim_oss_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    """Read complete verbatim real OSS files (zero mid-line truncation)."""
    out: dict[str, str] = {}
    for rel in rel_paths:
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing OSS file {rel} in {repo_dir}")
        out[rel] = p.read_text(encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Isolated Native Subprocess Execution (`ruby` / `php`)
# ---------------------------------------------------------------------------

def _run_isolated_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> tuple[int, str, str, bool]:
    """Run command in its own process session and kill the whole process group on timeout."""
    run_env = os.environ.copy()
    run_env["LC_ALL"] = "C.UTF-8"
    run_env["LANG"] = "C.UTF-8"
    run_env["TZ"] = "UTC"
    if env:
        run_env.update(env)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return int(proc.returncode), stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except Exception:
            stdout, stderr = "", ""
        return -9, stdout, stderr, True


def _write_workspace_files(root: Path, files: dict[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe workspace relative path: {rel!r}")
        dest = (root / rel).resolve()
        if not str(dest).startswith(str(root_resolved) + os.sep):
            raise ValueError(f"Workspace path escape blocked: {rel!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Track A Native Execution Runner (`wave30b_exec_json`)
# ---------------------------------------------------------------------------

def execute_track_a_native(
    *,
    language: str,
    oss_files: dict[str, str],
    initial_work_files: dict[str, str],
    driver_path: str,
    driver_source: str,
    watched_final_files: list[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Execute a Track A multi-file Ruby/PHP stateful script natively and capture exact semantic JSON."""
    with tempfile.TemporaryDirectory(prefix=f"w30b_exec_{language}_") as td:
        root = Path(td)
        _write_workspace_files(root, oss_files)
        _write_workspace_files(root, initial_work_files)
        _write_workspace_files(root, {driver_path: driver_source})

        ret_file = root / "__wave30b_return.json"
        if language == "ruby":
            harness_path = root / "__wave30b_harness.rb"
            harness_code = (
                "require 'json'\n"
                f"require_relative {json.dumps(driver_path)}\n"
                "res = run_task('work')\n"
                f"File.write({json.dumps(str(ret_file))}, JSON.generate(res))\n"
            )
            harness_path.write_text(harness_code, encoding="utf-8")
            cmd = [resolve_ruby_bin(), "-I", str(root / "lib"), str(harness_path)]
        elif language == "php":
            harness_path = root / "__wave30b_harness.php"
            harness_code = (
                "<?php\n"
                "declare(strict_types=1);\n"
                f"require_once __DIR__ . '/' . {json.dumps(driver_path)};\n"
                "$__res = run_task('work');\n"
                f"file_put_contents({json.dumps(str(ret_file))}, json_encode($__res, JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES));\n"
            )
            harness_path.write_text(harness_code, encoding="utf-8")
            cmd = [resolve_php_bin(), "-d", "display_errors=stderr", str(harness_path)]
        else:
            raise ValueError(f"Unsupported language: {language}")

        rc, stdout, stderr, timed_out = _run_isolated_cmd(cmd, cwd=root, timeout_s=timeout_s)
        if timed_out:
            raise RuntimeError(f"Track A native execution timed out after {timeout_s}s")
        if rc != 0:
            raise RuntimeError(f"Track A native execution failed (rc={rc}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
        if stderr.strip():
            raise RuntimeError(f"Track A emitted unexpected stderr:\n{stderr}")
        if not ret_file.is_file():
            raise RuntimeError("Track A harness did not produce return_value JSON file")

        return_value = strict_json_loads(ret_file.read_text(encoding="utf-8"))

        final_files: dict[str, str] = {}
        for wf in watched_final_files:
            fp = root / wf
            if not fp.is_file():
                raise RuntimeError(f"Track A expected final file {wf!r} was not created!")
            final_files[wf] = fp.read_text(encoding="utf-8")

        return {
            "exit_code": int(rc),
            "stdout": stdout,
            "return_value": return_value,
            "final_files": final_files,
        }


# ---------------------------------------------------------------------------
# Track B Native Bugfix Runner (`wave30b_native_bugfix`)
# ---------------------------------------------------------------------------

def run_track_b_workspace(
    *,
    language: str,
    files: dict[str, str],
    initial_work_files: dict[str, str],
    test_driver_path: str,
    test_driver_source: str,
    pass_marker: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run a Track B test driver in a clean isolated temp directory with immutable test driver."""
    with tempfile.TemporaryDirectory(prefix=f"w30b_bugfix_{language}_") as td:
        root = Path(td)
        _write_workspace_files(root, files)
        _write_workspace_files(root, initial_work_files)
        # Always write authoritative test driver LAST so patches can never tamper with it!
        _write_workspace_files(root, {test_driver_path: test_driver_source})

        if language == "ruby":
            cmd = [resolve_ruby_bin(), "-I", str(root / "lib"), str(root / test_driver_path)]
        elif language == "php":
            cmd = [resolve_php_bin(), "-d", "display_errors=stderr", str(root / test_driver_path)]
        else:
            raise ValueError(f"Unsupported language: {language}")

        rc, stdout, stderr, timed_out = _run_isolated_cmd(cmd, cwd=root, timeout_s=timeout_s)
        if timed_out:
            return {
                "passed": False,
                "exit_code": rc,
                "stdout": stdout[-1200:],
                "stderr": stderr[-1200:],
                "timed_out": True,
                "error": f"timeout: exceeded {timeout_s}s",
            }
        has_marker = pass_marker in stdout
        # Reject any PHP fatal/parse error or Ruby syntax/uncaught error even if marker somehow appeared
        passed = (rc == 0) and has_marker
        err = ""
        if not passed:
            combined = (stderr.strip() or stdout.strip())[-600:]
            err = f"Native test failed (exit_code={rc}, marker_present={has_marker}): {combined}"
        return {
            "passed": passed,
            "exit_code": rc,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": False,
            "error": err,
        }


# ---------------------------------------------------------------------------
# Unified Verifier (`verify_wave30b_prediction`)
# ---------------------------------------------------------------------------

def _apply_bugfix_prediction(
    *,
    pred_text: str,
    language: str,
    target_file: str,
    editable_files: list[str],
    buggy_files: dict[str, str],
    test_driver_path: str,
) -> tuple[bool, dict[str, str], str]:
    editable_set = set(editable_files)
    # 1) Try strict JSON patch format first
    raw = strip_thinking_tags(pred_text)
    json_matches = _JSON_FENCE_RE.findall(raw)
    has_json_candidate = bool(json_matches) or raw.startswith("{")
    if has_json_candidate:
        ok, parsed, perr = extract_strict_json_payload(pred_text)
        if not ok:
            return False, {}, perr
        if not isinstance(parsed, dict):
            return False, {}, "Patch JSON must be an object with 'file' and 'edits'."

        default_file = parsed.get("file")
        edits = parsed.get("edits")
        if edits is None:
            edits = parsed.get("patches")
        if not isinstance(edits, list) or not edits:
            return False, {}, "Patch JSON must include a non-empty 'edits' array."

        patched = dict(buggy_files)
        changed_any = False
        for idx, ed in enumerate(edits):
            if not isinstance(ed, dict):
                return False, {}, f"Edit #{idx} must be a JSON object."
            fpath = ed.get("file", default_file)
            if not isinstance(fpath, str) or not fpath.strip():
                return False, {}, f"Edit #{idx} missing 'file' path."
            fpath = fpath.strip()
            if fpath == test_driver_path or fpath.startswith("/") or ".." in Path(fpath).parts:
                return False, {}, f"Forbidden or unsafe file path in edit #{idx}: {fpath!r}"
            if fpath not in editable_set or fpath not in patched:
                return False, {}, f"File {fpath!r} is not in editable_files."
            old = ed.get("old")
            new = ed.get("new")
            if not isinstance(old, str) or not isinstance(new, str):
                return False, {}, f"Edit #{idx} must have string 'old' and 'new' fields."
            if not old:
                return False, {}, f"Edit #{idx} has empty 'old' string."
            if old == new:
                return False, {}, f"Edit #{idx} is a no-op ('old' == 'new')."
            cur = patched[fpath]
            cnt = cur.count(old)
            if cnt == 0:
                return False, {}, f"Edit #{idx} 'old' substring not found in {fpath!r}."
            if cnt > 1:
                return False, {}, f"Edit #{idx} 'old' substring matched {cnt} times in {fpath!r}; provide more context."
            patched[fpath] = cur.replace(old, new, 1)
            changed_any = True
        if not changed_any:
            return False, {}, "No edits were applied."
        return True, patched, ""

    # 2) Fallback: full-file fenced Ruby/PHP code block for target_file
    code_block = _extract_code_fence(pred_text, language)
    if code_block is not None:
        if target_file not in editable_set or target_file not in buggy_files:
            return False, {}, f"Target file {target_file!r} is not editable."
        if code_block.strip() == buggy_files[target_file].strip():
            return False, {}, "Full-file replacement is identical to buggy file."
        patched = dict(buggy_files)
        patched[target_file] = code_block
        return True, patched, ""

    return False, {}, "Could not extract a valid JSON search-replace patch or repaired source code block."


def verify_wave30b_prediction(
    row: dict[str, Any],
    pred_text: str | None = None,
    *,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Unified deterministic verifier for Wave 30B (`wave30b_exec_json` & `wave30b_native_bugfix`)."""
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    language = str(verifier.get("language") or row.get("language") or "")
    text = extract_assistant_text(row) if pred_text is None else pred_text

    if kind == VERIFIER_KIND_EXEC:
        expected = verifier.get("expected_output")
        if expected is None and isinstance(row.get("task"), dict):
            expected = row["task"].get("expectedOutput")
        ok, parsed, parse_err = extract_strict_json_payload(text)
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": VERIFIER_KIND_EXEC,
                "language": language,
                "error": parse_err,
            }
        passed = semantic_json_equal(parsed, expected)
        err = "" if passed else (
            f"Predicted JSON {json_compact(parsed)[:180]} != expected {json_compact(expected)[:180]}"
        )
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "verifier_kind": VERIFIER_KIND_EXEC,
            "language": language,
            "error": err,
        }

    if kind == VERIFIER_KIND_BUGFIX:
        target_file = str(verifier.get("target_file") or "")
        editable_files = list(verifier.get("editable_files") or [])
        buggy_files = dict(verifier.get("buggy_files") or {})
        initial_work_files = dict(verifier.get("initial_work_files") or {})
        test_driver_path = str(verifier.get("test_driver_path") or "")
        test_driver_source = str(verifier.get("test_driver_source") or "")
        pass_marker = str(verifier.get("pass_marker") or "")
        eff_timeout = float(timeout_s if timeout_s is not None else verifier.get("timeout_s", DEFAULT_TIMEOUT_S))

        ok, patched_files, patch_err = _apply_bugfix_prediction(
            pred_text=text,
            language=language,
            target_file=target_file,
            editable_files=editable_files,
            buggy_files=buggy_files,
            test_driver_path=test_driver_path,
        )
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": VERIFIER_KIND_BUGFIX,
                "language": language,
                "exit_code": None,
                "error": patch_err,
            }

        run_res = run_track_b_workspace(
            language=language,
            files=patched_files,
            initial_work_files=initial_work_files,
            test_driver_path=test_driver_path,
            test_driver_source=test_driver_source,
            pass_marker=pass_marker,
            timeout_s=eff_timeout,
        )
        return {
            "passed": bool(run_res["passed"]),
            "score": 1.0 if run_res["passed"] else 0.0,
            "verifier_kind": VERIFIER_KIND_BUGFIX,
            "language": language,
            "exit_code": run_res["exit_code"],
            "timed_out": run_res["timed_out"],
            "error": run_res["error"],
        }

    return {
        "passed": False,
        "score": 0.0,
        "verifier_kind": kind,
        "language": language,
        "error": f"Unknown Wave 30B verifier kind: {kind!r}",
    }


# ---------------------------------------------------------------------------
# Prompt, Thinking Trace, and Row Builders
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_EXEC = (
    "You are a precise polyglot runtime execution engine for real multi-file Ruby and PHP "
    "open-source codebases. Carefully trace all loaded source files, initial workspace files, "
    "stateful filesystem reads/writes, stdout output, and return values. "
    "Respond with ONLY the exact flat semantic JSON object inside a ```json ... ``` block."
)

SYSTEM_PROMPT_BUGFIX = (
    "You are a senior polyglot systems engineer repairing localized semantic bugs in real "
    "multi-file Ruby and PHP open-source libraries. Analyze the verbatim library source files, "
    "the native test suite, and the observed failing test output to identify the exact root cause. "
    "Respond with ONLY a valid JSON search-replace patch inside a ```json ... ``` block "
    "matching the schema {\"file\": \"<relative_path>\", \"edits\": [{\"old\": \"...\", \"new\": \"...\"}]}."
)


def _format_files_section(files: dict[str, str], fence_lang: str) -> str:
    blocks: list[str] = []
    for path, content in files.items():
        blocks.append(f"### File: `{path}`\n```{fence_lang}\n{content.rstrip()}\n```")
    return "\n\n".join(blocks)


def _format_work_files_section(work_files: dict[str, str]) -> str:
    if not work_files:
        return "(none)"
    blocks: list[str] = []
    for path, content in sorted(work_files.items()):
        blocks.append(f"### Workspace file: `{path}`\n```text\n{content.rstrip()}\n```")
    return "\n\n".join(blocks)


def _build_track_a_row(
    spec: dict[str, Any],
    repo_dir: Path,
    repo_meta: dict[str, str],
) -> dict[str, Any]:
    lang = spec["language"]
    fence = "ruby" if lang == "ruby" else "php"
    oss_files = read_verbatim_oss_files(repo_dir, spec["oss_files"])
    if len(oss_files) < 2:
        raise ValueError(f"Task {spec['id']} must include >= 2 real OSS files, got {len(oss_files)}")

    init_work = dict(spec.get("initial_work_files") or {})
    driver_path = spec["driver_path"]
    driver_source = spec["driver_source"]
    watched = list(spec["watched_final_files"])

    expected_output = execute_track_a_native(
        language=lang,
        oss_files=oss_files,
        initial_work_files=init_work,
        driver_path=driver_path,
        driver_source=driver_source,
        watched_final_files=watched,
    )

    gold_json_str = json.dumps(expected_output, indent=2, ensure_ascii=False)
    if len(gold_json_str) >= MAX_GOLD_CHARS_BUDGET:
        gold_json_str = json_compact(expected_output)
    if len(gold_json_str) >= MAX_GOLD_CHARS_BUDGET:
        raise ValueError(f"Task {spec['id']} gold JSON too long ({len(gold_json_str)} chars >= {MAX_GOLD_CHARS_BUDGET})")

    watched_list_str = ", ".join(f"`{w}`" for w in watched)
    user_prompt = (
        f"Mentally execute the following real multi-file {lang.upper()} open-source library "
        f"(`{repo_meta['oss_repo']}`) together with the stateful driver script `{driver_path}` "
        f"starting from the initial workspace files below.\n\n"
        f"## Real OSS Source Files\n\n"
        f"{_format_files_section(oss_files, fence)}\n\n"
        f"## Initial Workspace Files\n\n"
        f"{_format_work_files_section(init_work)}\n\n"
        f"## Stateful Driver Script (`{driver_path}`)\n\n"
        f"```{fence}\n{driver_source.rstrip()}\n```\n\n"
        f"## Required Output Contract\n"
        f"Return ONLY a valid JSON object inside a ```json ... ``` code block with these exact 4 top-level keys:\n"
        f"1. `\"exit_code\"` (integer): process exit status (`0`).\n"
        f"2. `\"stdout\"` (string): exact UTF-8 standard output emitted when executing `run_task(\"work\")` (including trailing newline if any).\n"
        f"3. `\"return_value\"` ({spec['return_schema_desc']}): exact JSON value returned by `run_task(\"work\")`.\n"
        f"4. `\"final_files\"` (object): exact UTF-8 string contents of the watched output file(s) [{watched_list_str}] after `run_task(\"work\")` finishes.\n"
        f"Preserve exact integer vs boolean types, exact array ordering, and do not emit `NaN` or `Infinity`."
    )

    thinking = (
        f"Let's trace the real multi-file {lang.upper()} library `{repo_meta['oss_repo']}` "
        f"({', '.join(spec['oss_files'])}) executed by `{driver_path}`.\n"
        f"1. Initial workspace files loaded: {sorted(init_work.keys())}.\n"
        f"2. {spec['trace_summary']}\n"
        f"3. Process exits with code {expected_output['exit_code']}; stdout has "
        f"{len(expected_output['stdout'])} chars; watched final_files keys are {sorted(expected_output['final_files'].keys())}.\n"
        f"4. Double-checking key names (`exit_code`, `stdout`, `return_value`, `final_files`), exact types, and ordering."
    )
    gold_text = f"```json\n{gold_json_str}\n```"

    src_hash = sha256_text("\n".join(f"{k}\n{v}" for k, v in sorted(oss_files.items())))
    task_hash = sha256_text(f"{spec['id']}::{src_hash}::{driver_source}")
    track = f"wave30b-{lang}-exec-stateful"
    family = f"{lang}__{repo_meta['oss_repo'].replace('/', '__').lower()}"

    return {
        "schema": SCHEMA_NAME,
        "id": spec["id"],
        "wave": WAVE_NAME,
        "split": spec["split"],
        "language": lang,
        "track": track,
        "family": family,
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{lang}::{repo_meta['oss_repo'].lower()}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_EXEC},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": gold_text},
                ],
            },
        ],
        "verifier": {
            "kind": VERIFIER_KIND_EXEC,
            "language": lang,
            "expected_output": expected_output,
        },
        "task": {
            "id": spec["id"],
            "language": lang,
            "track": track,
            "driverPath": driver_path,
            "watchedFinalFiles": watched,
            "expectedOutput": expected_output,
        },
        "metadata": {
            **repo_meta,
            "oss_files": list(spec["oss_files"]),
            "num_oss_files": len(oss_files),
            "language": lang,
            "track": track,
            "wave": WAVE_NAME,
            "split": spec["split"],
            "prompt_chars": len(user_prompt),
            "gold_chars": len(gold_text),
        },
    }


def _build_track_b_row(
    spec: dict[str, Any],
    repo_dir: Path,
    repo_meta: dict[str, str],
) -> dict[str, Any]:
    lang = spec["language"]
    fence = "ruby" if lang == "ruby" else "php"
    clean_files = read_verbatim_oss_files(repo_dir, spec["oss_files"])
    if len(clean_files) < 2:
        raise ValueError(f"Task {spec['id']} must include >= 2 real OSS files, got {len(clean_files)}")

    target_file = spec["target_file"]
    if target_file not in clean_files:
        raise KeyError(f"Target file {target_file!r} not in oss_files for {spec['id']}")

    orig_text = clean_files[target_file]
    orig_snippet = spec["orig_snippet"]
    buggy_snippet = spec["buggy_snippet"]
    cnt = orig_text.count(orig_snippet)
    if cnt != 1:
        raise ValueError(
            f"Task {spec['id']}: orig_snippet matched {cnt} times (must be 1) in {target_file}:\n{orig_snippet}"
        )
    if orig_snippet == buggy_snippet:
        raise ValueError(f"Task {spec['id']}: orig_snippet == buggy_snippet!")

    buggy_files = dict(clean_files)
    buggy_files[target_file] = orig_text.replace(orig_snippet, buggy_snippet, 1)
    if buggy_files[target_file].count(buggy_snippet) != 1:
        raise ValueError(
            f"Task {spec['id']}: buggy_snippet does not occur uniquely in mutated {target_file}!"
        )

    init_work = dict(spec.get("initial_work_files") or {})
    test_driver_path = spec["test_driver_path"]
    test_driver_source = spec["test_driver_source"]
    pass_marker = f"WAVE30B_TEST_PASS:{spec['id']}"
    if pass_marker not in test_driver_source:
        raise ValueError(f"Task {spec['id']}: test_driver_source must emit pass_marker {pass_marker!r}")

    # 1. Verify unmodified real OSS code PASSES the native test suite!
    clean_run = run_track_b_workspace(
        language=lang,
        files=clean_files,
        initial_work_files=init_work,
        test_driver_path=test_driver_path,
        test_driver_source=test_driver_source,
        pass_marker=pass_marker,
    )
    if not clean_run["passed"]:
        raise RuntimeError(
            f"Task {spec['id']}: unmodified OSS code FAILED native test!\n{clean_run['error']}"
        )

    # 2. Verify buggy code FAILS the native test suite!
    buggy_run = run_track_b_workspace(
        language=lang,
        files=buggy_files,
        initial_work_files=init_work,
        test_driver_path=test_driver_path,
        test_driver_source=test_driver_source,
        pass_marker=pass_marker,
    )
    if buggy_run["passed"]:
        raise RuntimeError(
            f"Task {spec['id']}: buggy code unexpectedly PASSED native test! Bug must trigger test failure."
        )

    failing_output = (
        f"Exit code: {buggy_run['exit_code']}\n"
        + (f"STDOUT:\n{buggy_run['stdout'].strip()}\n" if buggy_run["stdout"].strip() else "")
        + (f"STDERR:\n{buggy_run['stderr'].strip()}\n" if buggy_run["stderr"].strip() else "")
    ).strip()
    if len(failing_output) > 1500:
        failing_output = failing_output[:1500] + "\n..."

    gold_patch = {
        "file": target_file,
        "edits": [
            {
                "old": buggy_snippet,
                "new": orig_snippet,
            }
        ],
    }
    gold_json_str = json.dumps(gold_patch, indent=2, ensure_ascii=False)
    gold_text = f"```json\n{gold_json_str}\n```"
    if len(gold_text) >= MAX_GOLD_CHARS_BUDGET:
        raise ValueError(f"Task {spec['id']} gold patch too long ({len(gold_text)} chars >= {MAX_GOLD_CHARS_BUDGET})")

    user_prompt = (
        f"A localized semantic bug was introduced into the real multi-file {lang.upper()} "
        f"open-source library `{repo_meta['oss_repo']}`. Diagnose the bug from the source files "
        f"and the failing native test output below, and repair the library so the test suite passes.\n\n"
        f"## Library Source Files (Current Buggy State)\n\n"
        f"{_format_files_section(buggy_files, fence)}\n\n"
        + (
            f"## Initial Workspace Files\n\n{_format_work_files_section(init_work)}\n\n"
            if init_work
            else ""
        )
        + f"## Native Test Suite (`{test_driver_path}` — Read-Only, Do Not Edit)\n\n"
        f"```{fence}\n{test_driver_source.rstrip()}\n```\n\n"
        f"## Observed Failing Native Test Output\n\n"
        f"```text\n{failing_output}\n```\n\n"
        f"## Required Output Contract\n"
        f"Return ONLY a valid JSON object inside a ```json ... ``` code block specifying the minimal "
        f"exact search-replace repair to the buggy library file:\n"
        f"```json\n"
        f'{{"file": "<relative_path_to_buggy_library_file>", "edits": [{{"old": "<exact verbatim substring from buggy file>", "new": "<repaired substring>"}}]}}\n'
        f"```\n"
        f"Each `old` substring must match verbatim and uniquely in the target file. Do not attempt to edit `{test_driver_path}`."
    )

    thinking = (
        f"Analyzing failing native {lang.upper()} test output for `{repo_meta['oss_repo']}`.\n"
        f"Root cause in `{target_file}`: {spec['bug_explanation']}\n"
        f"Replacing the buggy lines with the exact corrected logic restores expected behavior "
        f"and satisfies all assertions in `{test_driver_path}`."
    )

    src_hash = sha256_text("\n".join(f"{k}\n{v}" for k, v in sorted(buggy_files.items())))
    task_hash = sha256_text(f"{spec['id']}::{src_hash}::{test_driver_source}")
    track = f"wave30b-{lang}-bugfix-test"
    family = f"{lang}__{repo_meta['oss_repo'].replace('/', '__').lower()}"

    return {
        "schema": SCHEMA_NAME,
        "id": spec["id"],
        "wave": WAVE_NAME,
        "split": spec["split"],
        "language": lang,
        "track": track,
        "family": family,
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{lang}::{repo_meta['oss_repo'].lower()}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_BUGFIX},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": gold_text},
                ],
            },
        ],
        "verifier": {
            "kind": VERIFIER_KIND_BUGFIX,
            "language": lang,
            "target_file": target_file,
            "editable_files": list(spec["oss_files"]),
            "buggy_files": buggy_files,
            "initial_work_files": init_work,
            "test_driver_path": test_driver_path,
            "test_driver_source": test_driver_source,
            "pass_marker": pass_marker,
            "timeout_s": DEFAULT_TIMEOUT_S,
        },
        "task": {
            "id": spec["id"],
            "language": lang,
            "track": track,
            "targetFile": target_file,
            "testDriverPath": test_driver_path,
            "passMarker": pass_marker,
        },
        "metadata": {
            **repo_meta,
            "oss_files": list(spec["oss_files"]),
            "num_oss_files": len(buggy_files),
            "target_file": target_file,
            "language": lang,
            "track": track,
            "wave": WAVE_NAME,
            "split": spec["split"],
            "prompt_chars": len(user_prompt),
            "gold_chars": len(gold_text),
        },
    }


# ---------------------------------------------------------------------------
# Verification, Negative Rejection & Leak Audits
# ---------------------------------------------------------------------------

def _corrupt_exec_output(expected: dict[str, Any]) -> dict[str, Any]:
    bad = json.loads(json.dumps(expected))
    bad["exit_code"] = 1 if bad.get("exit_code") == 0 else 0
    bad["stdout"] = str(bad.get("stdout", "")) + "CORRUPTED"
    return bad


def run_verification_audit(rows: list[dict[str, Any]], label: str, *, workers: int = 8) -> dict[str, Any]:
    gold_passed = 0
    neg_rejected = 0
    nan_rejected = 0
    malformed_rejected = 0
    failures: list[dict[str, Any]] = []
    by_track: dict[str, dict[str, int]] = {}

    def _audit_one(r: dict[str, Any]) -> tuple[str, str, bool, bool, bool, bool, list[dict[str, Any]]]:
        tid = str(r["id"])
        tr = str(r["track"])
        kind = str((r.get("verifier") or {}).get("kind") or "")
        local_fails: list[dict[str, Any]] = []

        # 1. Gold check
        gr = verify_wave30b_prediction(r)
        g_ok = bool(gr["passed"]) and gr["score"] == 1.0
        if not g_ok:
            local_fails.append({"id": tid, "check": "gold_failed", "detail": gr})

        # 2. Negative/buggy check
        if kind == VERIFIER_KIND_EXEC:
            bad = _corrupt_exec_output(r["verifier"]["expected_output"])
            nr = verify_wave30b_prediction(r, f"```json\n{json_compact(bad)}\n```")
            n_ok = (not nr["passed"]) and nr["score"] == 0.0
            if not n_ok:
                local_fails.append({"id": tid, "check": "corrupt_exec_not_rejected", "detail": nr})
            # 3. NaN/Infinity check
            nan_pred = '```json\n{"exit_code": 0, "stdout": "", "return_value": NaN, "final_files": {}}\n```'
            nanr = verify_wave30b_prediction(r, nan_pred)
            nan_ok = (not nanr["passed"]) and nanr["score"] == 0.0
            if not nan_ok:
                local_fails.append({"id": tid, "check": "nan_not_rejected", "detail": nanr})
        else:
            # Unpatched buggy workspace MUST fail!
            v = r["verifier"]
            br = run_track_b_workspace(
                language=v["language"],
                files=v["buggy_files"],
                initial_work_files=v["initial_work_files"],
                test_driver_path=v["test_driver_path"],
                test_driver_source=v["test_driver_source"],
                pass_marker=v["pass_marker"],
                timeout_s=float(v.get("timeout_s", DEFAULT_TIMEOUT_S)),
            )
            # Also verify no-op patch is rejected by verify_wave30b_prediction
            noop_pred = json.dumps({"file": v["target_file"], "edits": [{"old": "x", "new": "x"}]})
            nr = verify_wave30b_prediction(r, f"```json\n{noop_pred}\n```")
            n_ok = (not br["passed"]) and (not nr["passed"])
            if not n_ok:
                local_fails.append({"id": tid, "check": "buggy_or_noop_not_rejected", "buggy": br, "noop": nr})
            # NaN in patch JSON must be rejected
            nan_pred = '```json\n{"file": "x", "edits": [{"old": NaN, "new": "y"}]}\n```'
            nanr = verify_wave30b_prediction(r, nan_pred)
            nan_ok = (not nanr["passed"]) and nanr["score"] == 0.0
            if not nan_ok:
                local_fails.append({"id": tid, "check": "nan_patch_not_rejected", "detail": nanr})

        # 4. Malformed prose negative check
        mr = verify_wave30b_prediction(r, "I think the code works fine without any JSON output.")
        m_ok = (not mr["passed"]) and mr["score"] == 0.0
        if not m_ok:
            local_fails.append({"id": tid, "check": "malformed_not_rejected", "detail": mr})

        return tid, tr, g_ok, n_ok, nan_ok, m_ok, local_fails

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for tid, tr, g_ok, n_ok, nan_ok, m_ok, lf in ex.map(_audit_one, rows):
            bt = by_track.setdefault(tr, {"total": 0, "goldPassed": 0, "negRejected": 0})
            bt["total"] += 1
            if g_ok:
                gold_passed += 1
                bt["goldPassed"] += 1
            if n_ok:
                neg_rejected += 1
                bt["negRejected"] += 1
            if nan_ok:
                nan_rejected += 1
            if m_ok:
                malformed_rejected += 1
            failures.extend(lf)

    n = len(rows)
    return {
        "label": label,
        "total": n,
        "goldPassed": gold_passed,
        "negRejected": neg_rejected,
        "nanRejected": nan_rejected,
        "malformedRejected": malformed_rejected,
        "byTrack": dict(sorted(by_track.items())),
        "allPassed": (
            gold_passed == n
            and neg_rejected == n
            and nan_rejected == n
            and malformed_rejected == n
            and len(failures) == 0
        ),
        "failures": failures[:20],
    }


def run_overlap_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_runs_repos: set[str],
    runs_files_scanned: int,
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_runs = sorted(tr["oss_repo"] & existing_runs_repos)
    eval_vs_runs = sorted(ev["oss_repo"] & existing_runs_repos)
    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_runs)
        + len(eval_vs_runs)
    )
    return {
        "clean": total_leaks == 0,
        "totalLeaks": total_leaks,
        "runsJsonlFilesScanned": runs_files_scanned,
        "existingRunsReposChecked": len(existing_runs_repos),
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsAllOtherRuns": train_vs_runs,
        "evalVsAllOtherRuns": eval_vs_runs,
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def build_all_rows(*, existing_runs_repos: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    import wave30b_php_specs as php_specs
    import wave30b_ruby_specs as ruby_specs

    all_specs = list(ruby_specs.get_ruby_specs()) + list(php_specs.get_php_specs())

    # Pre-clone every distinct (language, oss_repo) with clean per-repo fault tolerance
    distinct_repos = sorted({(s["language"], s["oss_repo"]) for s in all_specs})
    repo_info: dict[tuple[str, str], tuple[Path, dict[str, str]]] = {}
    clone_errors: list[dict[str, str]] = []

    print(f"[wave30b] Ensuring {len(distinct_repos)} real OSS repos in {CLONE_CACHE_ROOT}...", file=sys.stderr, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        fut_map = {
            ex.submit(ensure_oss_repo, lang, repo, forbidden_repos=existing_runs_repos): (lang, repo)
            for lang, repo in distinct_repos
        }
        for fut in concurrent.futures.as_completed(fut_map):
            lang, repo = fut_map[fut]
            try:
                repo_info[(lang, repo)] = fut.result()
            except Exception as exc:
                clone_errors.append({"language": lang, "repo": repo, "error": str(exc)})
                print(f"[wave30b] WARN repo {lang}/{repo}: {exc}", file=sys.stderr, flush=True)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    build_errors: list[dict[str, str]] = list(clone_errors)

    def _build_one(spec: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
        key = (spec["language"], spec["oss_repo"])
        if key not in repo_info:
            return None, {"id": spec["id"], "error": f"Repo unavailable: {key}"}
        rdir, rmeta = repo_info[key]
        try:
            if spec["kind"] == VERIFIER_KIND_EXEC:
                row = _build_track_a_row(spec, rdir, rmeta)
            elif spec["kind"] == VERIFIER_KIND_BUGFIX:
                row = _build_track_b_row(spec, rdir, rmeta)
            else:
                raise ValueError(f"Unknown spec kind: {spec['kind']}")
            return row, None
        except Exception as exc:
            return None, {"id": spec["id"], "repo": spec["oss_repo"], "error": str(exc)}

    print(f"[wave30b] Building & natively verifying {len(all_specs)} real-OSS Ruby/PHP tasks...", file=sys.stderr, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for row, err in ex.map(_build_one, all_specs):
            if err is not None:
                build_errors.append(err)
                print(f"[wave30b] ERROR {err['id']}: {err['error']}", file=sys.stderr, flush=True)
                continue
            assert row is not None
            if row["split"] == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)

    return train_rows, eval_rows, build_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run full audit on existing JSONLs")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    runtimes = get_runtime_versions()
    print(f"[wave30b] Native runtimes: ruby={runtimes['ruby']} | php={runtimes['php']}", file=sys.stderr, flush=True)

    existing_runs_repos, runs_files_scanned = scan_all_existing_runs_repos()
    print(
        f"[wave30b] Scanned {runs_files_scanned} existing JSONLs under runs/ ({len(existing_runs_repos)} unique OSS repos)",
        file=sys.stderr,
        flush=True,
    )

    build_errors: list[dict[str, str]] = []
    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        train_rows, eval_rows, build_errors = build_all_rows(existing_runs_repos=existing_runs_repos)
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave30b] Auditing gold + negative + NaN + malformed checks (train={len(train_rows)}, eval={len(eval_rows)})...", file=sys.stderr, flush=True)
    train_ver = run_verification_audit(train_rows, "train")
    eval_ver = run_verification_audit(eval_rows, "eval")
    overlap_audit = run_overlap_audit(train_rows, eval_rows, existing_runs_repos, runs_files_scanned)

    all_rows = train_rows + eval_rows
    max_gold_chars = max((len(extract_assistant_text(r)) for r in all_rows), default=0)
    gold_len_ok = max_gold_chars < MAX_GOLD_CHARS_BUDGET
    commits_ok = all(bool((r.get("metadata") or {}).get("oss_commit")) for r in all_rows)
    multifile_ok = all(int((r.get("metadata") or {}).get("num_oss_files", 0)) >= 2 for r in all_rows)

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in all_rows)

    print("[wave30b] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)
    tr_max_tok = int(tml_dry_run.get("splits", {}).get("train", {}).get("max_tokens", 0))
    ev_max_tok = int(tml_dry_run.get("splits", {}).get("eval", {}).get("max_tokens", 0))
    token_budget_ok = (tr_max_tok <= MAX_PROMPT_TOKENS_BUDGET) and (ev_max_tok <= MAX_PROMPT_TOKENS_BUDGET)

    train_by_lang = dict(sorted(Counter(r["language"] for r in train_rows).items()))
    eval_by_lang = dict(sorted(Counter(r["language"] for r in eval_rows).items()))
    train_by_track = dict(sorted(Counter(r["track"] for r in train_rows).items()))
    eval_by_track = dict(sorted(Counter(r["track"] for r in eval_rows).items()))

    passed = bool(
        len(build_errors) == 0
        and len(train_rows) == 100
        and len(eval_rows) == 20
        and train_by_lang == {"php": 50, "ruby": 50}
        and eval_by_lang == {"php": 10, "ruby": 10}
        and train_ver["allPassed"]
        and eval_ver["allPassed"]
        and overlap_audit["clean"]
        and thinking_ok
        and commits_ok
        and multifile_ok
        and gold_len_ok
        and tml_dry_run.get("passed", False)
        and token_budget_ok
    )

    audit = {
        "schema": "wave30b-ruby-php-oss-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "runtimes": runtimes,
        "counts": {
            "trainTotal": len(train_rows),
            "trainByLanguage": train_by_lang,
            "trainByTrack": train_by_track,
            "trainByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByLanguage": eval_by_lang,
            "evalByTrack": eval_by_track,
            "evalByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in eval_rows).items())),
        },
        "buildErrors": build_errors,
        "structuredThinkingAllRows": thinking_ok,
        "ossCommitsRecordedAllRows": commits_ok,
        "multiFileAllRows": multifile_ok,
        "maxGoldChars": max_gold_chars,
        "goldLengthBudgetOk": gold_len_ok,
        "maxRowTokens": {"train": tr_max_tok, "eval": ev_max_tok, "budget": MAX_PROMPT_TOKENS_BUDGET},
        "tokenBudgetOk": token_budget_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
