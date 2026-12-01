#!/usr/bin/env python3
"""Wave 31: Paradigm-Diverse Real-OSS Wave (SWI-Prolog, Forth, OCaml, Erlang).

Harvests 100% real permissive-licensed (MIT/BSD/Apache/ISC/Unlicense) OSS
repositories across SWI-Prolog (`swipl`), OCaml (`ocaml`), Erlang
(`erlc`+`escript`), and Forth (`gforth`), with strict train/eval repo
disjointness and zero overlap against all existing `runs/` datasets.

Two natively verified tracks per language (including real filesystem I/O):
  - Track A (`wave31-{lang}-exec-stateful`, verifier `wave31_exec_json`):
    Verbatim real OSS source + initial workspace files + exact invocation ->
    predict exact flat semantic JSON (strict int vs bool, strict NaN/Inf reject).
  - Track B (`wave31-{lang}-bugfix-test`, verifier `wave31_native_bugfix`):
    Real OSS module with a localized semantic bug + failing native test output ->
    repaired code inside a fenced block verified LIVE by the native runtime in
    an isolated temp workspace with timeout isolation.

Outputs:
  - runs/wave31-prolog-forth-ocaml-erlang/train.jsonl
  - runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl
  - runs/wave31-prolog-forth-ocaml-erlang/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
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

CLONE_ROOT = Path("/tmp/wave31_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / "wave31-prolog-forth-ocaml-erlang"

WAVE_NAME = "wave31-prolog-forth-ocaml-erlang"
SCHEMA_NAME = "lm.exe/wave31-prolog-forth-ocaml-erlang/v1"
VERIFIER_EXEC_KIND = "wave31_exec_json"
VERIFIER_BUGFIX_KIND = "wave31_native_bugfix"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS = 12000
MAX_GOLD_CHARS = 4000

LANGUAGES = ("prolog", "ocaml", "erlang", "forth")

LANG_DISPLAY = {
    "prolog": "SWI-Prolog",
    "ocaml": "OCaml",
    "erlang": "Erlang",
    "forth": "Forth (Gforth)",
}

LANG_FENCE = {
    "prolog": "prolog",
    "ocaml": "ocaml",
    "erlang": "erlang",
    "forth": "forth",
}

EXEC_SYSTEM_PROMPT = (
    "You are a precise polyglot runtime and execution engine for SWI-Prolog, "
    "OCaml, Erlang, and Forth. Read all provided verbatim open-source modules, "
    "workspace input files, and the exact driver invocation carefully, trace "
    "execution (including unification/backtracking, stack effects, pattern "
    "matching, and filesystem side effects), and return ONLY the exact flat "
    "semantic JSON object inside a ```json ... ``` code block matching every "
    "requested key, type, and ordering."
)

BUGFIX_SYSTEM_PROMPT = (
    "You are an expert language engineer debugging real open-source modules in "
    "SWI-Prolog, OCaml, Erlang, and Forth. Analyze the buggy source module, "
    "supporting files, test driver, and failing native test output, identify "
    "the localized semantic defect, and return ONLY the complete repaired "
    "source code for the target module inside a single fenced code block "
    "(e.g., ```prolog ... ```, ```ocaml ... ```, ```erlang ... ```, or "
    "```forth ... ```)."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S | re.I)
_CODE_FENCE_RE = re.compile(r"(?m)^(`{3,})([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)\n\1[ \t]*(?=\n|$)", re.S)


def _fence_ticks(content: str) -> str:
    return "````" if "```" in content else "```"


# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------

def json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
    ]
    cur = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    env["PATH"] = os.pathsep.join(merged)
    env["OMP_NUM_THREADS"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def detect_permissive_license(repo_dir: Path) -> str:
    """Detect exact permissive OSS license (rejecting GPL/LGPL)."""
    for name in (
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "license.txt",
        "COPYING",
        "COPYING.md",
        "README.md",
        "README",
        "pack.pl",
    ):
        p = repo_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:2500]
        low = txt.lower()
        if "gnu general public" in low or "lesser general public" in low or "gplv" in low:
            return "GPL/LGPL"
        if "apache license" in low:
            return "Apache-2.0"
        if "unlicense" in low or "public domain" in low or "cc0" in low:
            return "Unlicense"
        if (
            "isc license" in low
            or "permission to use, copy, modify, and/or distribute" in low
            or "permission to use, copy, modify, and distribute this software" in low
        ):
            return "ISC"
        if (
            "mit license" in low
            or "permission is hereby granted, free of charge" in low
            or "license(mit)" in low
        ):
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name" in low or "third" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "bsd" in low:
            return "BSD"
        if "mit" in low:
            return "MIT"
    return "UNKNOWN"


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


def scan_all_runs_repos(
    runs_root: Path | None = None,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 31 itself and eval logs)."""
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
# Fault-Tolerant Shallow Clone & Verbatim Repo Reader
# ---------------------------------------------------------------------------

_REPO_META_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def ensure_oss_repo(
    lang: str, repo: str, *, timeout_s: int = 60
) -> tuple[Path, dict[str, str]]:
    """Shallow-clone `repo` into `/tmp/wave31_oss_repos/<lang>/<slug>`."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / lang / slug
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = _base_env()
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
                env=env,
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
            env=env,
        ).strip()
        lic = detect_permissive_license(dest)
        if lic == "GPL/LGPL":
            raise RuntimeError(f"Refusing non-permissive repo {repo}: license={lic}")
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


def extract_code_block(pred_text: str, language: str) -> tuple[bool, str, str]:
    """Extract repaired module source from a fenced code block."""
    raw = (pred_text or "").strip()
    if not raw:
        return False, "", "Empty prediction."
    matches = _CODE_FENCE_RE.findall(raw)
    if not matches:
        return False, "", "No fenced code block found in prediction."
    lang_aliases = {
        "prolog": {"prolog", "swipl", "pl", ""},
        "ocaml": {"ocaml", "ml", ""},
        "erlang": {"erlang", "erl", ""},
        "forth": {"forth", "gforth", "fth", "fs", ""},
    }.get(language, {language, ""})

    # Prefer the last matching language-tagged fence, else last non-json fence
    for _ticks, tag, body in reversed(matches):
        t = tag.strip().lower()
        if t in lang_aliases and body.strip():
            return True, body, ""
    for _ticks, tag, body in reversed(matches):
        if tag.strip().lower() != "json" and body.strip():
            return True, body, ""
    return False, "", "Fenced code block was empty."


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """Strict semantic JSON equality: bool != int, finite numbers only, exact keys & order."""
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
    if type(a) is float:
        # b is not float/int/bool -> mismatch
        return False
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
# Native 4-Language Sandbox Execution Engine
# ---------------------------------------------------------------------------

def _write_workspace(tmpdir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        clean_rel = rel.lstrip("/")
        if ".." in Path(clean_rel).parts:
            raise ValueError(f"Unsafe workspace path: {rel}")
        fp = tmpdir / clean_rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def _read_watch_files(tmpdir: Path, watch_files: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for rel in watch_files:
        clean_rel = rel.lstrip("/")
        fp = tmpdir / clean_rel
        if fp.is_file():
            out[clean_rel] = fp.read_text(encoding="utf-8", errors="replace")
        else:
            out[clean_rel] = None
    return out


def run_native_workspace(
    language: str,
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute a multi-file workspace natively in an isolated temp directory."""
    timeout_s = int(run_config.get("timeout_s", 15))
    watch_files = list(run_config.get("watch_files") or [])
    env = _base_env()

    with tempfile.TemporaryDirectory(prefix=f"wave31_{language}_") as td_str:
        td = Path(td_str)
        _write_workspace(td, workspace_files)

        if language == "prolog":
            entry = str(run_config["entry"])
            goal = str(run_config.get("goal", "main"))
            cmd = [
                "swipl",
                "-q",
                "-f",
                "none",
                "-s",
                entry,
                "-g",
                f"({goal} -> halt(0) ; halt(1))",
                "-t",
                "halt(1)",
            ]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=td_str,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "compile_ok": True,
                    "returncode": 124,
                    "stdout": "",
                    "stderr": "TimeoutExpired",
                    "final_files": _read_watch_files(td, watch_files),
                    "error": f"swipl timed out after {timeout_s}s",
                }
            load_err = (
                "ERROR:" in res.stderr
                and (
                    "Syntax error" in res.stderr
                    or "source_sink" in res.stderr
                    or "No permission" in res.stderr
                    or "Undefined procedure" in res.stderr
                )
                and res.returncode != 0
                and not res.stdout.strip()
            )
            return {
                "compile_ok": not load_err,
                "returncode": int(res.returncode),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "final_files": _read_watch_files(td, watch_files),
                "error": res.stderr.strip()[:400] if load_err else "",
            }

        if language == "ocaml":
            entry = str(run_config["entry"])
            mode = str(run_config.get("mode", "ocaml"))
            if mode == "ocamlc":
                sources = list(run_config["compile_sources"])
                extra_libs = list(run_config.get("libs") or [])
                c_cmd = ["ocamlc", "-w", "-a", *extra_libs, *sources, "-o", "wave31_bin"]
                try:
                    cres = subprocess.run(
                        c_cmd,
                        cwd=td_str,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "compile_ok": False,
                        "returncode": 124,
                        "stdout": "",
                        "stderr": "Compile timeout",
                        "final_files": _read_watch_files(td, watch_files),
                        "error": f"ocamlc timed out after {timeout_s}s",
                    }
                if cres.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": int(cres.returncode),
                        "stdout": cres.stdout,
                        "stderr": cres.stderr,
                        "final_files": _read_watch_files(td, watch_files),
                        "error": f"ocamlc error: {(cres.stderr or cres.stdout).strip()[:400]}",
                    }
                cmd = [str(td / "wave31_bin")]
            else:
                cmd = ["ocaml", "-w", "-a", entry]

            try:
                res = subprocess.run(
                    cmd,
                    cwd=td_str,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "compile_ok": True,
                    "returncode": 124,
                    "stdout": "",
                    "stderr": "TimeoutExpired",
                    "final_files": _read_watch_files(td, watch_files),
                    "error": f"ocaml timed out after {timeout_s}s",
                }
            # In `ocaml` script mode, rc == 125 or "Error:" in stderr before stdout indicates compile/type error
            comp_err = (
                mode != "ocamlc"
                and res.returncode != 0
                and ("Error:" in res.stderr or res.returncode == 125)
                and "Exception:" not in res.stderr
            )
            return {
                "compile_ok": not comp_err,
                "returncode": int(res.returncode),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "final_files": _read_watch_files(td, watch_files),
                "error": (res.stderr or res.stdout).strip()[:400] if comp_err else "",
            }

        if language == "erlang":
            compile_erls = list(run_config.get("compile_erls") or [])
            include_dirs = list(run_config.get("include_dirs") or ["."])
            if compile_erls:
                inc_args: list[str] = []
                for idir in include_dirs:
                    inc_args.extend(["-I", idir])
                c_cmd = ["erlc", "-o", ".", *inc_args, *compile_erls]
                try:
                    cres = subprocess.run(
                        c_cmd,
                        cwd=td_str,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "compile_ok": False,
                        "returncode": 124,
                        "stdout": "",
                        "stderr": "Compile timeout",
                        "final_files": _read_watch_files(td, watch_files),
                        "error": f"erlc timed out after {timeout_s}s",
                    }
                if cres.returncode != 0:
                    return {
                        "compile_ok": False,
                        "returncode": int(cres.returncode),
                        "stdout": cres.stdout,
                        "stderr": cres.stderr,
                        "final_files": _read_watch_files(td, watch_files),
                        "error": f"erlc error: {(cres.stdout + ' ' + cres.stderr).strip()[:400]}",
                    }

            entry = str(run_config["entry"])
            cmd = ["escript", entry]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=td_str,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "compile_ok": True,
                    "returncode": 124,
                    "stdout": "",
                    "stderr": "TimeoutExpired",
                    "final_files": _read_watch_files(td, watch_files),
                    "error": f"escript timed out after {timeout_s}s",
                }
            return {
                "compile_ok": True,
                "returncode": int(res.returncode),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "final_files": _read_watch_files(td, watch_files),
                "error": "",
            }

        if language == "forth":
            entry = str(run_config["entry"])
            cmd = ["gforth", entry]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=td_str,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "compile_ok": True,
                    "returncode": 124,
                    "stdout": "",
                    "stderr": "TimeoutExpired",
                    "final_files": _read_watch_files(td, watch_files),
                    "error": f"gforth timed out after {timeout_s}s",
                }
            parse_err = (
                res.returncode != 0
                and ("Undefined word" in res.stderr or "syntax" in res.stderr.lower())
                and not res.stdout.strip()
            )
            return {
                "compile_ok": not parse_err,
                "returncode": int(res.returncode),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "final_files": _read_watch_files(td, watch_files),
                "error": res.stderr.strip()[:400] if parse_err else "",
            }

        raise ValueError(f"Unsupported Wave 31 language: {language!r}")


# ---------------------------------------------------------------------------
# Prompt Formatting & Row Builders (Track A + Track B)
# ---------------------------------------------------------------------------

def _fence_for_path(path: str, default_fence: str) -> str:
    suf = Path(path).suffix.lower()
    return {
        ".pl": "prolog",
        ".pro": "prolog",
        ".ml": "ocaml",
        ".mli": "ocaml",
        ".erl": "erlang",
        ".hrl": "erlang",
        ".escript": "erlang",
        ".fs": "forth",
        ".fth": "forth",
        ".4th": "forth",
        ".json": "json",
        ".csv": "csv",
        ".txt": "text",
        ".md": "markdown",
        ".html": "html",
        ".log": "text",
        ".ini": "ini",
        ".conf": "text",
    }.get(suf, default_fence)


def _format_files_block(
    files: dict[str, str], default_fence: str, *, heading: str = "### Workspace Files"
) -> str:
    parts = [heading]
    for path, content in files.items():
        fence = _fence_for_path(path, default_fence)
        body = content.rstrip("\n")
        ticks = _fence_ticks(body)
        parts.append(f"\n#### `{path}`\n{ticks}{fence}\n{body}\n{ticks}")
    return "\n".join(parts)


def _format_invocation(language: str, run_config: dict[str, Any]) -> str:
    if language == "prolog":
        entry = run_config["entry"]
        goal = run_config.get("goal", "main")
        return f"swipl -q -f none -s {entry} -g \"({goal} -> halt(0) ; halt(1))\" -t \"halt(1)\""
    if language == "ocaml":
        if run_config.get("mode") == "ocamlc":
            srcs = " ".join(run_config["compile_sources"])
            libs = " ".join(run_config.get("libs") or [])
            return f"ocamlc -w -a {libs} {srcs} -o wave31_bin && ./wave31_bin".replace("  ", " ")
        return f"ocaml -w -a {run_config['entry']}"
    if language == "erlang":
        erls = " ".join(run_config.get("compile_erls") or [])
        entry = run_config["entry"]
        if erls:
            return f"erlc -o . {erls} && escript {entry}"
        return f"escript {entry}"
    if language == "forth":
        return f"gforth {run_config['entry']}"
    return ""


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
    output_extractor: Any,
    summary_note: str,
    initial_input_files: list[str] | None = None,
    float_tol: float = 1e-6,
) -> dict[str, Any]:
    """Build a natively verified Track A stateful execution row (`wave31_exec_json`)."""
    _, rmeta = ensure_oss_repo(language, oss_repo)
    res = run_native_workspace(language, workspace_files, run_config)
    if not res["compile_ok"]:
        raise RuntimeError(
            f"[{task_id}] Track A compile/load failed: {res['error']}\n"
            f"stderr={res['stderr'][:400]}"
        )
    expected = output_extractor(res)
    # Validate strict JSON roundtrip (rejects NaN/Infinity at build time!)
    gold_json = json_compact(expected)
    strict_json_loads(gold_json)
    if len(gold_json) > MAX_GOLD_CHARS - 20:
        raise RuntimeError(
            f"[{task_id}] Track A gold JSON too large ({len(gold_json)} chars)"
        )

    init_set = set(initial_input_files or [])
    code_files = {k: v for k, v in workspace_files.items() if k not in init_set}
    input_files = {k: v for k, v in workspace_files.items() if k in init_set}

    sections = [
        f"Execute the following {LANG_DISPLAY[language]} program derived verbatim from "
        f"real open-source repository `{oss_repo}` (license: {rmeta['oss_license']}).\n\n"
        f"{_format_files_block(code_files, LANG_FENCE[language], heading='### Source Files')}"
    ]
    if input_files:
        sections.append(
            _format_files_block(
                input_files, "text", heading="### Initial Workspace Input Files"
            )
        )
    sections.append(
        f"### Exact Invocation\n```bash\n{_format_invocation(language, run_config)}\n```"
    )
    sections.append(
        f"### Required Output JSON Schema\n{schema_description}\n\n"
        "Return ONLY the exact JSON object inside a ```json ... ``` code block."
    )
    user_prompt = "\n\n".join(sections)
    if len(user_prompt) > 44000:
        raise RuntimeError(
            f"[{task_id}] Track A prompt too large ({len(user_prompt)} chars > 44000)"
        )

    thinking = (
        f"Tracing `{oss_repo}` ({LANG_DISPLAY[language]}) execution: {summary_note} "
        f"Running `{_format_invocation(language, run_config)}` produces exit_code={res['returncode']} "
        f"and exact semantic JSON `{gold_json[:260]}`."
    )
    assistant_text = f"```json\n{gold_json}\n```"
    if len(assistant_text) > MAX_GOLD_CHARS:
        raise RuntimeError(f"[{task_id}] Track A assistant_text > {MAX_GOLD_CHARS}")

    src_hash = sha256_text(json_compact(workspace_files))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{gold_json}")
    track = f"wave31-{language}-exec-stateful"
    has_file_io = bool(input_files or (run_config.get("watch_files") or []))

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave31_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{language}::{oss_repo.lower()}",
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
            "file_io": has_file_io,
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
    run_config: dict[str, Any],
    pass_marker: str = "WAVE31_PASS",
    initial_input_files: list[str] | None = None,
) -> dict[str, Any]:
    """Build a natively verified Track B bugfix row (`wave31_native_bugfix`).

    `clean_workspace_files[bug_file]` is the verbatim real OSS module (<= 3,700 chars).
    `bug_old` is the verbatim clean substring; `bug_new` is the localized semantic bug
    injected into `bug_file`. Verifies LIVE that clean passes and buggy FAILS.
    """
    _, rmeta = ensure_oss_repo(language, oss_repo)
    if bug_file not in clean_workspace_files:
        raise ValueError(f"[{task_id}] bug_file {bug_file!r} missing from workspace")
    clean_src = clean_workspace_files[bug_file]
    if len(clean_src) > 3900:
        raise RuntimeError(
            f"[{task_id}] Clean bug_file {bug_file} is {len(clean_src)} chars (> 3900)"
        )
    occ = clean_src.count(bug_old)
    if occ != 1:
        raise ValueError(
            f"[{task_id}] bug_old must occur uniquely in {bug_file}, found {occ}"
        )
    if bug_old == bug_new:
        raise ValueError(f"[{task_id}] bug_old == bug_new")

    buggy_src = clean_src.replace(bug_old, bug_new, 1)
    buggy_workspace = dict(clean_workspace_files)
    buggy_workspace[bug_file] = buggy_src

    # 1. Verify clean upstream OSS passes native test suite
    clean_res = run_native_workspace(language, clean_workspace_files, run_config)
    if (
        not clean_res["compile_ok"]
        or clean_res["returncode"] != 0
        or pass_marker not in clean_res["stdout"]
    ):
        raise RuntimeError(
            f"[{task_id}] Clean OSS workspace failed!\n"
            f"compile_ok={clean_res['compile_ok']} rc={clean_res['returncode']}\n"
            f"stdout={clean_res['stdout'][:400]}\nstderr={clean_res['stderr'][:400]}"
        )

    # 2. Verify buggy workspace compiles/loads cleanly AND FAILS native test suite
    buggy_res = run_native_workspace(language, buggy_workspace, run_config)
    if not buggy_res["compile_ok"]:
        raise RuntimeError(
            f"[{task_id}] Buggy workspace failed to compile/load (want semantic bug): "
            f"{buggy_res['error']}"
        )
    if buggy_res["returncode"] == 0 and pass_marker in buggy_res["stdout"]:
        raise RuntimeError(
            f"[{task_id}] Buggy workspace unexpectedly PASSED tests!"
        )

    failing_output = (buggy_res["stdout"] + "\n" + buggy_res["stderr"]).strip()
    if len(failing_output) > 1600:
        failing_output = failing_output[:1600] + "\n...[truncated]"

    fence = LANG_FENCE[language]
    clean_body = clean_src.rstrip("\n")
    ticks = _fence_ticks(clean_body)
    assistant_text = f"{ticks}{fence}\n{clean_body}\n{ticks}"
    if len(assistant_text) > MAX_GOLD_CHARS:
        raise RuntimeError(
            f"[{task_id}] Track B gold answer too large ({len(assistant_text)} > {MAX_GOLD_CHARS})"
        )

    init_set = set(initial_input_files or [])
    code_files = {k: v for k, v in buggy_workspace.items() if k not in init_set}
    input_files = {k: v for k, v in buggy_workspace.items() if k in init_set}

    sections = [
        f"The following {LANG_DISPLAY[language]} module `{bug_file}` (from real open-source "
        f"repository `{oss_repo}`, license: {rmeta['oss_license']}) has a localized semantic "
        f"bug that causes the native test suite to fail.\n\n"
        f"{_format_files_block(code_files, fence, heading='### Workspace Files')}"
    ]
    if input_files:
        sections.append(
            _format_files_block(
                input_files, "text", heading="### Initial Workspace Input Files"
            )
        )
    sections.append(
        f"### Failing Native Test Command & Output (exit code {buggy_res['returncode']})\n"
        f"Command: `{_format_invocation(language, run_config)}`\n"
        f"```text\n{failing_output or '(no output; non-zero exit)'}\n```"
    )
    sections.append(
        f"Repair the semantic defect in `{bug_file}` so that all native tests pass "
        f"(printing `{pass_marker}` and exiting with code 0). "
        f"Return ONLY the complete repaired source code of `{bug_file}` inside a "
        f"```{fence} ... ``` code block."
    )
    user_prompt = "\n\n".join(sections)
    if len(user_prompt) > 44000:
        raise RuntimeError(
            f"[{task_id}] Track B prompt too large ({len(user_prompt)} chars > 44000)"
        )

    thinking = (
        f"Examining the failing native {LANG_DISPLAY[language]} test output for `{oss_repo}` "
        f"(`{bug_file}`): {bug_description}. "
        f"Replacing the defective expression `{bug_new.strip()[:140]}` with "
        f"`{bug_old.strip()[:140]}` restores the intended semantics and passes with `{pass_marker}`."
    )

    src_hash = sha256_text(json_compact(buggy_workspace))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{sha256_text(clean_src)}")
    track = f"wave31-{language}-bugfix-test"
    has_file_io = bool(input_files or (run_config.get("watch_files") or []))

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave31_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{language}::{oss_repo.lower()}",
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
            "bug_file": bug_file,
            "workspace_files": buggy_workspace,
            "run_config": run_config,
            "pass_marker": pass_marker,
            "expected_stdout": clean_res["stdout"].strip(),
            "expected_final_files": clean_res["final_files"],
        },
        "metadata": {
            "wave": WAVE_NAME,
            "track": track,
            "task_style": "bugfix_test",
            "language": language,
            "file_io": has_file_io,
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
# Unified Verifier (`verify_wave31_prediction`)
# ---------------------------------------------------------------------------

def verify_wave31_prediction(
    row: dict[str, Any], pred_text: str | None = None
) -> dict[str, Any]:
    """Verify a Wave 31 prediction (`wave31_exec_json` or `wave31_native_bugfix`)."""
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
            "error": (
                ""
                if passed
                else f"Predicted {json_compact(parsed)[:180]} != expected {json_compact(expected)[:180]}"
            ),
        }

    if kind == VERIFIER_BUGFIX_KIND:
        ok, repaired_code, err = extract_code_block(text, language)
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
        ws = dict(verifier.get("workspace_files") or {})
        bug_file = str(verifier.get("bug_file") or "")
        if not bug_file or bug_file not in ws:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": -1,
                "error": f"Invalid bug_file in verifier spec: {bug_file!r}",
            }
        # Only replace `bug_file`; test drivers & input files remain untouched!
        ws[bug_file] = repaired_code
        run_cfg = verifier.get("run_config") or {}
        res = run_native_workspace(language, ws, run_cfg)
        pass_marker = str(verifier.get("pass_marker") or "WAVE31_PASS")
        expected_stdout = str(verifier.get("expected_stdout") or "").strip()
        expected_files = verifier.get("expected_final_files") or {}
        got_stdout = res["stdout"].strip()
        stdout_ok = (pass_marker in got_stdout) and (
            not expected_stdout or got_stdout == expected_stdout
        )
        files_ok = (not expected_files) or (res["final_files"] == expected_files)
        passed = bool(
            res["compile_ok"] and res["returncode"] == 0 and stdout_ok and files_ok
        )
        err_msg = ""
        if not passed:
            if not res["compile_ok"]:
                err_msg = res["error"] or res["stderr"].strip()[:300]
            elif res["returncode"] != 0:
                err_msg = f"Tests failed (rc={res['returncode']}): {(res['stdout'] + ' ' + res['stderr']).strip()[:300]}"
            elif not stdout_ok:
                err_msg = f"Stdout mismatch: got={got_stdout[:180]!r} expected={expected_stdout[:180]!r}"
            else:
                err_msg = f"Final workspace files mismatch: got={res['final_files']!r}"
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
        "error": f"Unknown Wave 31 verifier kind: {kind!r}",
    }


# ---------------------------------------------------------------------------
# Audit, Negative Rejection, Overlap Check, & TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------

def _make_negative_prediction(row: dict[str, Any]) -> str:
    v = row["verifier"]
    if v["kind"] == VERIFIER_EXEC_KIND:
        exp = v["expectedOutput"]
        if isinstance(exp, dict):
            corrupted = dict(exp)
            corrupted["__wave31_wrong__"] = True
            for k, val in list(corrupted.items()):
                if type(val) is int:
                    corrupted[k] = val + 1
                    break
                if type(val) is bool:
                    corrupted[k] = not val
                    break
                if isinstance(val, str):
                    corrupted[k] = val + "_WRONG"
                    break
            return f"```json\n{json_compact(corrupted)}\n```"
        return '```json\n{"wrong": true}\n```'
    # Track B: return the original unmodified buggy code inside the fence
    bug_file = v["bug_file"]
    buggy_code = v["workspace_files"][bug_file].rstrip("\n")
    fence = LANG_FENCE.get(row["language"], "")
    ticks = _fence_ticks(buggy_code)
    return f"{ticks}{fence}\n{buggy_code}\n{ticks}"


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K tokenization dry-run via .venv-tinker/bin/python."""
    venv_py = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    code = r"""
import json, pathlib, sys
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
max_prompt_toks = int(sys.argv[4])
model = sys.argv[5]

tokenizer = get_tokenizer(model)
rname = model_info.get_recommended_renderer_name(model)
renderer = get_renderer(rname, tokenizer)
train_on_what = TrainOnWhat.CUSTOMIZED

out = {"model": model, "renderer": rname, "max_ctx": max_ctx, "max_prompt_tokens": max_prompt_toks, "splits": {}}
all_ok = True
overall_max = 0
overall_max_prompt = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    prompt_lengths = []
    failed = []
    for r in rows:
        rid = str(r.get("id"))
        try:
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in (r.get("messages") or [])
            ]
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.5)
            if not rendered:
                raise ValueError("empty rendered examples")
            row_max = 0
            row_prompt_toks = 0
            for mi, weights in rendered:
                n_tok = int(mi.length)
                n_train = int((weights > 0).sum().item())
                n_prompt = n_tok - n_train
                row_max = max(row_max, n_tok)
                row_prompt_toks = max(row_prompt_toks, n_prompt)
                if n_tok > max_ctx:
                    raise ValueError(f"token length {n_tok} > {max_ctx}")
                if n_prompt > max_prompt_toks:
                    raise ValueError(f"prompt tokens {n_prompt} > {max_prompt_toks}")
                if n_train <= 0:
                    raise ValueError("zero trainable tokens")
                _ = datum_from_model_input_weights(mi, weights, max_length=None)
            lengths.append(row_max)
            prompt_lengths.append(row_prompt_toks)
            overall_max = max(overall_max, row_max)
            overall_max_prompt = max(overall_max_prompt, row_prompt_toks)
        except Exception as exc:
            failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or not rows:
        all_ok = False
    ls = sorted(lengths)
    pls = sorted(prompt_lengths)
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "max_prompt_tokens": pls[-1] if pls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
out["overall_max_prompt_tokens"] = overall_max_prompt
out["passed"] = all_ok
print(json.dumps(out))
"""
    env = _base_env()
    res = subprocess.run(
        [
            py_exe,
            "-c",
            code,
            str(train_path),
            str(eval_path),
            str(max_ctx),
            str(max_prompt_tokens),
            model,
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"TmlV0Renderer dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    return json.loads(res.stdout.strip().splitlines()[-1])


def _balance_train_cap(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Deterministically cap a language's train rows while preserving all repos, file_io, and Track A/B balance."""
    if len(rows) <= cap:
        return rows
    # Keep all bugfix rows up to half+2, all file_io rows, and round-robin across repos for remaining exec rows
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_repo.setdefault(r["metadata"]["oss_repo"], []).append(r)
    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Priority 1: ensure every repo has at least 1 Track A and 1 Track B (if present)
    for repo in sorted(by_repo):
        for style in ("exec_stateful", "bugfix_test"):
            for r in by_repo[repo]:
                if r["metadata"]["task_style"] == style and r["id"] not in seen_ids:
                    chosen.append(r)
                    seen_ids.add(r["id"])
                    break
    # Priority 2: keep all file_io rows
    for r in rows:
        if r["metadata"].get("file_io") and r["id"] not in seen_ids and len(chosen) < cap:
            chosen.append(r)
            seen_ids.add(r["id"])
    # Priority 3: alternate bugfix_test and exec_stateful until cap
    rem_b = [r for r in rows if r["metadata"]["task_style"] == "bugfix_test" and r["id"] not in seen_ids]
    rem_a = [r for r in rows if r["metadata"]["task_style"] == "exec_stateful" and r["id"] not in seen_ids]
    bi = ai = 0
    while len(chosen) < cap and (bi < len(rem_b) or ai < len(rem_a)):
        if bi < len(rem_b) and len(chosen) < cap:
            chosen.append(rem_b[bi])
            seen_ids.add(rem_b[bi]["id"])
            bi += 1
        if ai < len(rem_a) and len(chosen) < cap:
            chosen.append(rem_a[ai])
            seen_ids.add(rem_a[ai]["id"])
            ai += 1
    # Preserve original deterministic order
    return [r for r in rows if r["id"] in seen_ids]


def collect_all_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect rows across all 4 language spec modules with clean fault tolerance."""
    from wave31_specs_prolog import build_prolog_rows
    from wave31_specs_ocaml import build_ocaml_rows
    from wave31_specs_erlang import build_erlang_rows
    from wave31_specs_forth import build_forth_rows

    train_caps = {
        "prolog": 56,
        "ocaml": 44,
        "erlang": 42,
        "forth": 36,
    }
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for lang, builder in (
        ("prolog", build_prolog_rows),
        ("ocaml", build_ocaml_rows),
        ("erlang", build_erlang_rows),
        ("forth", build_forth_rows),
    ):
        print(f"[wave31] Building {lang} rows...", flush=True)
        try:
            tr, ev, errs = builder()
            tr = _balance_train_cap(tr, train_caps[lang])
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave31]   {lang}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
            for e in errs:
                print(f"[wave31]     WARN {e['task_id']}: {e['error'][:200]}", flush=True)
        except Exception as exc:
            errors.append({"task_id": f"{lang}_builder", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave31]   ERROR {lang} builder failed cleanly: {exc}", flush=True)

    return train_rows, eval_rows, errors


def build_and_audit(*, skip_dry_run: bool = False) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, eval_rows, build_errors = collect_all_rows()

    # Check ID uniqueness
    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # Strict repo overlap check
    eval_runs_repos, all_runs_repos, scan_stats = scan_all_runs_repos()
    train_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in train_rows}
    eval_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in eval_rows}
    w31_all_repos = train_repos | eval_repos

    internal_overlap = sorted(train_repos & eval_repos)
    ext_eval_overlap = sorted(w31_all_repos & eval_runs_repos)
    ext_all_overlap = sorted(w31_all_repos & all_runs_repos)

    # 100% live gold verification + 100% negative rejection verification
    gold_pass = 0
    gold_fail: list[dict[str, Any]] = []
    neg_reject = 0
    neg_leak: list[dict[str, Any]] = []

    print(
        f"[wave31] Auditing {len(all_rows)} rows (100% gold replay + 100% negative rejection)...",
        flush=True,
    )
    for row in all_rows:
        g_res = verify_wave31_prediction(row)
        if g_res["passed"]:
            gold_pass += 1
        else:
            gold_fail.append({"id": row["id"], "error": g_res.get("error", "")})

        neg_pred = _make_negative_prediction(row)
        n_res = verify_wave31_prediction(row, neg_pred)
        if not n_res["passed"]:
            neg_reject += 1
        else:
            neg_leak.append({"id": row["id"], "error": "Negative prediction unexpectedly passed!"})

    # Write JSONLs
    train_path = OUT_DIR / "train.jsonl"
    eval_path = OUT_DIR / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as fh:
        for r in eval_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # TmlV0Renderer 65K dry-run
    if skip_dry_run:
        dry_run: dict[str, Any] = {"passed": True, "skipped": True}
    else:
        print("[wave31] Running TmlV0Renderer 65K tokenization dry-run...", flush=True)
        dry_run = run_tml_v0_dry_run(train_path, eval_path)

    # Breakdown stats
    by_lang_split: dict[str, dict[str, int]] = {}
    by_track_split: dict[str, dict[str, int]] = {}
    file_io_counts: dict[str, int] = Counter()
    licenses: dict[str, int] = Counter()
    max_gold_chars = 0
    max_prompt_chars = 0

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            lang = r["language"]
            trk = r["track"]
            by_lang_split.setdefault(lang, {"train": 0, "eval": 0})[split_name] += 1
            by_track_split.setdefault(trk, {"train": 0, "eval": 0})[split_name] += 1
            if r["metadata"].get("file_io"):
                file_io_counts[lang] += 1
            licenses[r["metadata"].get("oss_license", "UNKNOWN")] += 1
            max_gold_chars = max(max_gold_chars, int(r["metadata"].get("goldChars", 0)))
            max_prompt_chars = max(max_prompt_chars, int(r["metadata"].get("promptChars", 0)))

    passed = (
        len(train_rows) > 0
        and len(eval_rows) > 0
        and gold_pass == len(all_rows)
        and neg_reject == len(all_rows)
        and not internal_overlap
        and not ext_eval_overlap
        and not ext_all_overlap
        and max_gold_chars <= MAX_GOLD_CHARS
        and bool(dry_run.get("passed"))
    )

    audit = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "passed": passed,
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "by_language": by_lang_split,
            "by_track": by_track_split,
            "file_io_rows_by_language": dict(file_io_counts),
        },
        "repos": {
            "train_count": len(train_repos),
            "eval_count": len(eval_repos),
            "train_repos": sorted(train_repos),
            "eval_repos": sorted(eval_repos),
            "licenses": dict(licenses),
        },
        "overlap": {
            "runs_scan": scan_stats,
            "train_eval_internal_overlap": internal_overlap,
            "external_eval_bench_overlap": ext_eval_overlap,
            "external_all_runs_overlap": ext_all_overlap,
            "zero_leaks": not (internal_overlap or ext_eval_overlap or ext_all_overlap),
        },
        "verification": {
            "gold_passed": gold_pass,
            "gold_total": len(all_rows),
            "gold_pass_rate": round(gold_pass / max(1, len(all_rows)), 4),
            "gold_failures": gold_fail[:10],
            "negative_rejected": neg_reject,
            "negative_total": len(all_rows),
            "negative_rejection_rate": round(neg_reject / max(1, len(all_rows)), 4),
            "negative_leaks": neg_leak[:10],
        },
        "limits": {
            "max_prompt_chars": max_prompt_chars,
            "max_gold_chars": max_gold_chars,
            "max_gold_chars_limit": MAX_GOLD_CHARS,
            "max_prompt_tokens_limit": MAX_PROMPT_TOKENS,
        },
        "tml_v0_dry_run": dry_run,
        "skipped_build_errors": build_errors,
    }

    audit_path = OUT_DIR / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[wave31] DONE passed={passed} | train={len(train_rows)} eval={len(eval_rows)} | "
        f"gold={gold_pass}/{len(all_rows)} neg={neg_reject}/{len(all_rows)} | "
        f"leaks={len(internal_overlap)+len(ext_all_overlap)} | "
        f"dry_run={dry_run.get('passed')} max_tok={dry_run.get('overall_max_tokens')}",
        flush=True,
    )
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & audit Wave 31 (Prolog, OCaml, Erlang, Forth).")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer dry-run.")
    args = ap.parse_args()
    audit = build_and_audit(skip_dry_run=args.skip_dry_run)
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
