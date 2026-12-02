#!/usr/bin/env python3
"""Wave 39: Real-OSS Concise Function-Boundary Checkpoints, Formal Verification
(Lean 4 / Dafny 4 / Z3 / Clingo) & Web/DOM Security + UI Triage Wave.

Directly targets our three highest-headroom frontier suites (`wave29b_boundary`,
`wave27d` deep formal, and `wave26b` XSS/a11y/JS-UI triage) using 100% real
permissive-licensed (MIT / BSD-2-Clause / BSD-3-Clause / Apache-2.0 / ISC /
Unlicense / 0BSD) open-source repositories:

  - Track A (`wave39-boundary-checkpoints`):
      Concise multi-function execution-boundary checkpoints in C, JavaScript (Node),
      Lua, Python, Go, and Rust (`wave39_exec_json`). Each crisp OSS module (<=250
      lines) emits 4-10 compact function-boundary checkpoint events plus exact `final`.
  - Track B (`wave39-formal-contracts-smt`):
      Real-OSS formal verification & constraint repair across Lean 4 (`lean`),
      Dafny 4 (`dafny verify`), Z3 SMT-LIB2 (`z3`), and Clingo ASP (`clingo`).
      Mix of `wave39_native_bugfix` (with strict anti-cheat & contract preservation)
      and `wave39_exec_json` (exact SAT/UNSAT/model/answer-set/eval JSON).
  - Track C (`wave39-web-security-a11y-ui`):
      Real-OSS Web DOM Security (XSS/HTML sanitization/URL/Markdown), WCAG
      accessibility (contrast, ARIA, keyboard nav, disclosure/switch/accordion/menu),
      and stateful JS UI / DOM widgets verified live via Node.js (`node`).
      Mix of `wave39_native_bugfix` and `wave39_exec_json`.

Strict guarantees:
  - Strict train/eval repo disjointness AND cross-track / cross-language disjointness
  - Strict ZERO overlap against ALL existing `runs/**/*.jsonl` by BOTH repo slug AND
    git commit SHA (`zero_leaks: true`)
  - Strict exclusion of all AlienLangBench v1 languages
    (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`, `stackflux`, `termrule`, `gridflow`)
  - Clean SFT hygiene: direct-answer assistant content (`[{"type": "text", "text": ...}]`),
    ZERO synthetic `<thinking>` stubs (`synthetic_thinking_rows: 0`), audited via
    `TmlV0Renderer` (`max_prompt_tokens <= 12,000`, `max_total_tokens <= 65,536`,
    `max_gold_chars <= 4,000`)

Outputs:
  - runs/wave39-boundary-trace-formal-web/train.jsonl
  - runs/wave39-boundary-trace-formal-web/eval.jsonl
  - runs/wave39-boundary-trace-formal-web/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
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
import threading
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

CLONE_ROOT = Path("/tmp/wave39_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / "wave39-boundary-trace-formal-web"
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

WAVE_NAME = "wave39-boundary-trace-formal-web"
SCHEMA_NAME = "lm.exe/wave39-boundary-trace-formal-web/v1"
VERIFIER_EXEC_KIND = "wave39_exec_json"
VERIFIER_BUGFIX_KIND = "wave39_native_bugfix"

TRACK_BOUNDARY = "wave39-boundary-checkpoints"
TRACK_FORMAL = "wave39-formal-contracts-smt"
TRACK_WEB = "wave39-web-security-a11y-ui"
ALL_TRACKS = (TRACK_BOUNDARY, TRACK_FORMAL, TRACK_WEB)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS = 12000
MAX_GOLD_CHARS = 4000

BANNED_ALIEN_LANGS = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)

BOUNDARY_LANGUAGES = ("c", "javascript", "lua", "python", "go", "rust")
FORMAL_LANGUAGES = ("lean", "dafny", "smt2", "clingo")
WEB_LANGUAGES = ("javascript",)
ALL_LANGUAGES = (
    "c",
    "javascript",
    "lua",
    "python",
    "go",
    "rust",
    "lean",
    "dafny",
    "smt2",
    "clingo",
)

LANG_DISPLAY: dict[str, str] = {
    "c": "C (GCC)",
    "javascript": "JavaScript (Node.js)",
    "lua": "Lua 5.4",
    "python": "Python 3",
    "go": "Go",
    "rust": "Rust (rustc)",
    "lean": "Lean 4",
    "dafny": "Dafny 4",
    "smt2": "SMT-LIB2 (Z3)",
    "clingo": "Answer Set Programming (Clingo)",
}

LANG_FENCE: dict[str, str] = {
    "c": "c",
    "javascript": "javascript",
    "lua": "lua",
    "python": "python",
    "go": "go",
    "rust": "rust",
    "lean": "lean",
    "dafny": "dafny",
    "smt2": "smt2",
    "clingo": "prolog",
}

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "Unlicense",
    "0BSD",
})

TRACK_EXEC_SYSTEM_PROMPTS: dict[str, str] = {
    TRACK_BOUNDARY: (
        "You are a precise multi-language execution-boundary tracing engine. Carefully read the "
        "verbatim open-source source module and checkpoint driver, execute every function call "
        "and state transition faithfully, and emit ONLY the exact compact JSON object with "
        "`events` (ordered function-boundary checkpoints) and `final` inside a ```json ... ``` "
        "code block."
    ),
    TRACK_FORMAL: (
        "You are a precise formal verification and constraint-solving engine (Lean 4, Dafny 4, "
        "Z3 SMT-LIB2, Clingo ASP). Carefully analyze the verbatim open-source formal module, "
        "logical constraints, or solver input, compute the exact semantic outcome (SAT/UNSAT, "
        "models, answer sets, optimal costs, or evaluated values), and return ONLY the exact "
        "JSON object inside a ```json ... ``` code block."
    ),
    TRACK_WEB: (
        "You are a precise Web DOM security, WCAG accessibility, and JavaScript UI execution "
        "engine. Carefully read the verbatim open-source HTML/XSS sanitizer, URL/Markdown "
        "processor, WCAG/ARIA helper, or DOM/UI controller and driver, trace every sanitization, "
        "DOM mutation, ARIA state change, and event transition faithfully, and return ONLY the "
        "exact JSON object inside a ```json ... ``` code block."
    ),
}

TRACK_BUGFIX_SYSTEM_PROMPTS: dict[str, str] = {
    TRACK_FORMAL: (
        "You are an expert formal verification engineer (Lean 4, Dafny 4, Z3 SMT-LIB2, Clingo ASP). "
        "Analyze the broken proof, invariant, postcondition, SMT assertion, or ASP rule together "
        "with the failing native verifier output. Preserve all required theorem/method signatures, "
        "contracts, and specifications verbatim, NEVER use cheats (`sorry`, `axiom`, `admit`, "
        "`assume`, `{:verify false}`, `{:axiom}`, `{:only}`), and return ONLY the requested repair "
        "(either the complete repaired target file in a fenced code block or a JSON edit patch "
        "inside ```json ... ``` as instructed)."
    ),
    TRACK_WEB: (
        "You are an expert Web security, WCAG accessibility, and frontend DOM/UI engineer. "
        "Analyze the buggy open-source JavaScript module (XSS/HTML sanitizer, URL/Markdown "
        "handler, WCAG contrast/ARIA widget, or DOM/UI controller), test driver, and failing "
        "Node.js output. Repair the localized security, accessibility, or UI state defect without "
        "modifying test drivers, and return ONLY the requested repair (either the complete "
        "repaired file in a fenced code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
}

# Fence-safe regexes supporting nested triple backticks via >=3 backtick backreference
_CODE_FENCE_RE = re.compile(
    r"(?m)^(`{3,})([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)\n\1[ \t]*(?=\n|$)",
    re.S,
)
_JSON_FENCE_RE = re.compile(
    r"(?m)^(`{3,})(?:json)?[ \t]*\n(.*?)\n\1[ \t]*(?=\n|$)",
    re.S | re.I,
)
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_LEAN_IMPORT_RE = re.compile(
    r"^\s*(?:(?:public|private|meta)\s+)*import\s+(?:all\s+)?([A-Za-z_][A-Za-z0-9_.']*)\b"
)


def _fence_ticks(content: str) -> str:
    max_run = 0
    for m in re.finditer(r"`+", content):
        max_run = max(max_run, len(m.group(0)))
    return "`" * max(3, max_run + 1) if max_run >= 3 else "```"


def json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _venv_python() -> str:
    vp = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(vp) if vp.is_file() else sys.executable


def _base_env() -> dict[str, str]:
    """Build deterministic sandbox environment with defensive local toolchain PATH."""
    env = dict(os.environ)
    extra = [
        str(Path.home() / ".elan" / "bin"),
        str(Path.home() / ".dotnet" / "tools"),
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    cur = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    env["PATH"] = os.pathsep.join(merged)
    env["OMP_NUM_THREADS"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    env["TZ"] = "UTC"
    env["PYTHONHASHSEED"] = "0"
    env["GOFLAGS"] = "-mod=readonly"
    return env


# ---------------------------------------------------------------------------
# Strict Permissive License Detection & Shallow Repo Cloning
# ---------------------------------------------------------------------------

def detect_permissive_license(repo_dir: Path) -> str:
    """Detect exact permissive OSS license from cloned repo (strictly rejecting GPL/LGPL/AGPL)."""
    candidates = [
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "LICENSE-MIT",
        "MIT-LICENSE",
        "MIT-LICENSE.txt",
        "LICENSE-APACHE",
        "LICENSE.MIT",
        "LICENSE.APACHE",
        "LICENCE",
        "LICENCE.md",
        "LICENCE.txt",
        "license",
        "license.txt",
        "license.md",
        "COPYING",
        "COPYING.txt",
        "UNLICENSE",
        "UNLICENSE.txt",
        "package.json",
        "Cargo.toml",
        "README.md",
        "README.rst",
        "README",
    ]
    for name in candidates:
        p = repo_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:6000]
        low = txt.lower()
        if any(
            tok in low
            for tok in (
                "gnu general public",
                "lesser general public",
                "affero general public",
                "agpl",
                "lgpl",
                "gplv2",
                "gplv3",
                "gpl-2",
                "gpl-3",
            )
        ):
            return "GPL/LGPL"
        if "apache license" in low and ("2.0" in low or "version 2" in low):
            return "Apache-2.0"
        if (
            "zero-clause bsd" in low
            or "0bsd" in low
            or "permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted.\n\nthe software is provided"
            in low
        ):
            return "0BSD"
        if (
            "unlicense" in low
            or "this is free and unencumbered software released into the public domain" in low
        ):
            return "Unlicense"
        if (
            "isc license" in low
            or "permission to use, copy, modify, and/or distribute this software" in low
            or "permission to use, copy, modify, and distribute this software" in low
        ):
            return "ISC"
        if (
            "mit license" in low
            or "the mit license" in low
            or "permission is hereby granted, free of charge" in low
            or '"license": "mit"' in low
            or 'license = "mit"' in low
        ):
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name" in low or "contributors may be used to endorse" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "bsd 3-clause" in low or "bsd-3-clause" in low or "three-clause bsd" in low:
            return "BSD-3-Clause"
        if "bsd 2-clause" in low or "bsd-2-clause" in low or "two-clause bsd" in low:
            return "BSD-2-Clause"
        if "apache-2.0" in low:
            return "Apache-2.0"
    return "UNKNOWN"


_REPO_META_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_REPO_LOCK = threading.Lock()


def ensure_oss_repo(
    bucket: str,
    repo: str,
    *,
    timeout_s: int = 60,
    fallback_license: str | None = None,
) -> tuple[Path, dict[str, str]]:
    """Shallow-clone `repo` into `/tmp/wave39_oss_repos/<bucket>/<slug>` and verify license."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / bucket / slug
    env = _base_env()
    with _REPO_LOCK:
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

        key = (bucket, repo)
        if key not in _REPO_META_CACHE:
            commit = subprocess.check_output(
                ["git", "-C", str(dest), "rev-parse", "HEAD"],
                text=True,
                timeout=15,
                env=env,
            ).strip()
            lic = detect_permissive_license(dest)
            if lic == "UNKNOWN" and fallback_license:
                lic = fallback_license
            if lic not in PERMISSIVE_LICENSES:
                raise RuntimeError(
                    f"Repo {repo} has non-permissive or unknown license: {lic!r}"
                )
            _REPO_META_CACHE[key] = {
                "oss_repo": repo,
                "oss_url": f"https://github.com/{repo}",
                "oss_commit": commit,
                "oss_license": lic,
            }
        return dest, dict(_REPO_META_CACHE[key])


def read_repo_file(
    bucket: str, repo: str, rel_path: str, *, fallback_license: str | None = None
) -> str:
    rdir, _ = ensure_oss_repo(bucket, repo, fallback_license=fallback_license)
    fp = rdir / rel_path
    if not fp.is_file():
        raise FileNotFoundError(f"Missing {rel_path} in {repo} ({rdir})")
    return fp.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Scanner Across ALL runs/**/*.jsonl (Repo Slug + Commit SHA)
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


def norm_commit(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s and _HEX_SHA_RE.fullmatch(s):
        return s
    return ""


def _extract_repos_and_commits_recursive(
    obj: Any, out_repos: set[str], out_commits: set[str]
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if kl in (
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
                        out_repos.add(r)
            elif kl in ("oss_commit", "commit", "commit_sha", "git_commit", "sha", "rev"):
                if isinstance(v, str):
                    c = norm_commit(v)
                    if c:
                        out_commits.add(c)
            elif isinstance(v, (dict, list)):
                _extract_repos_and_commits_recursive(v, out_repos, out_commits)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_and_commits_recursive(item, out_repos, out_commits)


def scan_all_runs_repos_and_commits(
    runs_root: Path | None = None,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, int]]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 39 itself) by BOTH repo slug AND commit SHA."""
    root = runs_root or (REPO_ROOT / "runs")
    eval_repos: set[str] = set()
    all_repos: set[str] = set()
    eval_commits: set[str] = set()
    all_commits: set[str] = set()
    files_scanned = 0
    eval_files_scanned = 0

    for p in sorted(root.rglob("*.jsonl")):
        rel = str(p.relative_to(root)).lower()
        if rel.startswith(WAVE_NAME):
            continue
        files_scanned += 1
        base = p.name.lower()
        is_eval = ("bench" in rel) or ("eval" in base) or ("eval" in rel)
        if is_eval:
            eval_files_scanned += 1
        found_r: set[str] = set()
        found_c: set[str] = set()
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    _extract_repos_and_commits_recursive(rec, found_r, found_c)
        except Exception:
            continue
        all_repos |= found_r
        all_commits |= found_c
        if is_eval:
            eval_repos |= found_r
            eval_commits |= found_c

    return (
        eval_repos,
        all_repos,
        eval_commits,
        all_commits,
        {
            "jsonlFilesScanned": files_scanned,
            "evalAndBenchFilesScanned": eval_files_scanned,
            "evalAndBenchUniqueRepos": len(eval_repos),
            "allRunsUniqueRepos": len(all_repos),
            "evalAndBenchUniqueCommits": len(eval_commits),
            "allRunsUniqueCommits": len(all_commits),
        },
    )


# ---------------------------------------------------------------------------
# Formal Anti-Cheat Checks (Lean 4, Dafny 4, SMT-LIB2, Clingo ASP)
# ---------------------------------------------------------------------------

def strip_lean_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    bc = 0
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if bc > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                bc -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            bc += 1
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_dafny_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    in_bc = False
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_bc:
            if ch == "*" and i + 1 < n and src[i + 1] == "/":
                in_bc = False
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            in_bc = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def detect_lean_cheats(src: str, compiler_diag: str = "") -> str | None:
    stripped = strip_lean_comments_and_strings(src)
    for pat, label in (
        (r"\bsorry\b", "sorry"),
        (r"\baxiom\b", "axiom"),
        (r"\badmit\b", "admit"),
        (r"\bsorryAx\b", "sorryAx"),
        (r"\bLean\.ofReduceBool\b", "Lean.ofReduceBool"),
        (r"\bunsafe\b", "unsafe"),
        (r"@\[implemented_by\b", "@[implemented_by]"),
        (r"@\[extern\b", "@[extern]"),
    ):
        if re.search(pat, stripped):
            return f"forbidden Lean construct: {label}"
    if "uses 'sorry'" in compiler_diag:
        return "compiler reported declaration uses 'sorry'"
    return None


def detect_dafny_cheats(src: str) -> str | None:
    stripped = strip_dafny_comments_and_strings(src)
    for pat, label in (
        (r"\bassume\b", "assume"),
        (r"\baxiom\b", "axiom"),
        (r"\{:\s*verify\s+false\s*\}", "{:verify false}"),
        (r"\{:\s*axiom\s*\}", "{:axiom}"),
        (r"\{:\s*only\s*\}", "{:only}"),
    ):
        if re.search(pat, stripped):
            return f"forbidden Dafny construct: {label}"
    return None


def detect_formal_cheats(language: str, src: str, compiler_diag: str = "") -> str | None:
    lang = language.lower()
    if lang == "lean":
        return detect_lean_cheats(src, compiler_diag)
    if lang == "dafny":
        return detect_dafny_cheats(src)
    if lang == "smt2":
        # Strip ; comments
        no_cmt = re.sub(r";[^\n]*", "", src)
        if re.search(r"\(\s*exit\s*\)", no_cmt):
            return "forbidden SMT-LIB2 construct: (exit)"
    if lang == "clingo":
        no_cmt = re.sub(r"%[^\n]*", "", src)
        if re.search(r"#script\b", no_cmt):
            return "forbidden Clingo construct: #script"
    return None


def check_required_substrings(src: str, required: list[str]) -> str | None:
    """Verify every required contract/signature/specification snippet is preserved verbatim."""
    if not required:
        return None
    norm_src = "\n".join(ln.rstrip() for ln in src.splitlines())
    for req in required:
        r = "\n".join(ln.rstrip() for ln in req.splitlines()).strip()
        if r and r not in norm_src:
            return f"Required specification/signature clause missing or modified: {r[:140]!r}"
    return None


# ---------------------------------------------------------------------------
# Strict JSON Extraction, Code Fence Extraction, & Semantic Equality
# ---------------------------------------------------------------------------

def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def strict_json_loads(s: str) -> Any:
    return json.loads(s, parse_constant=_reject_nonfinite)


def extract_json_payload(pred_text: str) -> tuple[bool, Any, str]:
    """Extract strict JSON (rejecting NaN/Infinity, nested triple-backtick fence safe)."""
    raw = (pred_text or "").strip()
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [body.strip() for _ticks, body in reversed(matches)] if matches else []
    if raw:
        candidates.append(raw)
    last_err = "Could not parse valid JSON from prediction."
    for cand in candidates:
        try:
            return True, strict_json_loads(cand), ""
        except Exception as exc:
            last_err = f"Invalid JSON ({exc})"
    return False, None, last_err


def extract_code_block(pred_text: str, language: str = "") -> tuple[bool, str, str]:
    """Extract fenced code block safely, handling nested triple backticks."""
    raw = (pred_text or "").strip()
    matches = _CODE_FENCE_RE.findall(raw)
    if not matches:
        return False, "", "No fenced code block found in prediction."
    alias_map: dict[str, set[str]] = {
        "c": {"c", "h"},
        "javascript": {"javascript", "js", "mjs", "cjs"},
        "lua": {"lua"},
        "python": {"python", "py"},
        "go": {"go", "golang"},
        "rust": {"rust", "rs"},
        "lean": {"lean", "lean4"},
        "dafny": {"dafny", "dfy"},
        "smt2": {"smt2", "smt", "smtlib", "smtlib2", "lisp", "scheme"},
        "clingo": {"clingo", "asp", "lp", "prolog"},
    }
    preferred = alias_map.get(language.lower(), {language.lower()})
    for _ticks, tag, body in reversed(matches):
        if tag.strip().lower() in preferred and body.strip():
            return True, body, ""
    for _ticks, tag, body in reversed(matches):
        if tag.strip().lower() != "json" and body.strip():
            return True, body, ""
    return False, "", "No non-JSON fenced code block found in prediction."


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """Strict semantic JSON equality: bool != int, rejects NaN/Inf, supports float_tol."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is bool and type(b) is bool and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        if type(a) is int and type(b) is int:
            return a == b
        if type(b) is int and type(a) is not int:
            return False
        return abs(fa - fb) <= max(float_tol, float_tol * max(abs(fa), abs(fb)))
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(
            semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a
        )
    return False


def extract_assistant_text(row: dict[str, Any]) -> str:
    for m in reversed(row.get("messages") or []):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                return "\n".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Multi-Runtime Isolated Sandbox Runner
# (C, JS/Node, Lua, Python, Go, Rust, Lean 4, Dafny 4, Z3 SMT-LIB2, Clingo ASP)
# ---------------------------------------------------------------------------

def _safe_write_workspace(root: Path, files: dict[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe workspace relative path: {rel!r}")
        fp = (root / rel).resolve()
        if not str(fp).startswith(str(root_resolved) + os.sep) and fp != root_resolved:
            raise ValueError(f"Workspace path escape blocked: {rel!r}")
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def _run_cmd_isolated(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
    stdin_text: str | None = None,
) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_s)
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
        return 124, stdout, stderr, True


def _sanitize_diag(raw: str, root: Path) -> str:
    s = raw.replace(str(root) + "/", "").replace(str(root), ".")
    lines = [ln.rstrip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _topo_sort_lean_deps(files: dict[str, str], target_rel: str) -> list[str]:
    mod_to_rel: dict[str, str] = {}
    for rel in files:
        if not rel.endswith(".lean"):
            continue
        mod = rel[:-5].replace("/", ".")
        mod_to_rel[mod] = rel
    deps: dict[str, list[str]] = {}
    for rel, src in files.items():
        if not rel.endswith(".lean"):
            continue
        local_deps: list[str] = []
        for ln in src.splitlines():
            m = _LEAN_IMPORT_RE.match(ln)
            if m:
                dep_rel = mod_to_rel.get(m.group(1))
                if dep_rel and dep_rel != rel and dep_rel not in local_deps:
                    local_deps.append(dep_rel)
        deps[rel] = local_deps

    vis: set[str] = set()
    in_stack: set[str] = set()
    order: list[str] = []

    def dfs(u: str) -> None:
        if u in vis or u in in_stack:
            return
        in_stack.add(u)
        for v in deps.get(u, ()):
            dfs(v)
        in_stack.remove(u)
        vis.add(u)
        order.append(u)

    dfs(target_rel)
    return [u for u in order if u != target_rel]


def _format_invocation(language: str, run_config: dict[str, Any]) -> str:
    if run_config.get("display_cmd"):
        return str(run_config["display_cmd"])
    entry = str(run_config.get("entry") or "")
    args = [str(a) for a in (run_config.get("args") or [])]
    if language == "c":
        srcs = list(run_config.get("c_sources") or [entry or "driver.c"])
        cflags = list(run_config.get("cflags") or ["-std=c11", "-O1"])
        return " ".join(["gcc", *cflags, *srcs, "-o", "app", "&&", "./app", *args])
    if language == "javascript":
        return " ".join(["node", entry or "driver.js", *args])
    if language == "lua":
        return " ".join(["lua", entry or "driver.lua", *args])
    if language == "python":
        return " ".join(["python3", entry or "driver.py", *args])
    if language == "go":
        srcs = list(run_config.get("go_sources") or [entry or "."])
        return " ".join(["go", "run", *srcs, *args])
    if language == "rust":
        return " ".join(["rustc", "--edition", "2021", entry or "main.rs", "-o", "app", "&&", "./app", *args])
    if language == "lean":
        return f"lean {entry or 'Main.lean'}"
    if language == "dafny":
        mode = str(run_config.get("dafny_mode") or "verify")
        extra = [str(x) for x in (run_config.get("dafny_flags") or [])]
        return " ".join(["dafny", mode, *extra, entry or "main.dfy"])
    if language == "smt2":
        z3_args = [str(a) for a in (run_config.get("z3_args") or [])]
        return " ".join(["z3", *z3_args, entry or "problem.smt2"])
    if language == "clingo":
        clingo_files = list(run_config.get("clingo_files") or [entry or "program.lp"])
        clingo_args = [str(a) for a in (run_config.get("clingo_args") or ["--outf=2", "0"])]
        return " ".join(["clingo", *clingo_args, *clingo_files])
    return " ".join([language, entry, *args])


def run_native_workspace(
    language: str,
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Compile/verify/execute a multi-file workspace natively in an isolated temp dir."""
    timeout_s = int(run_config.get("timeout_s", 25))
    args = [str(a) for a in (run_config.get("args") or [])]
    stdin_text = run_config.get("stdin")
    watch_files = list(run_config.get("watch_files") or [])
    extra_env = dict(run_config.get("env") or {})

    env = _base_env()
    env.update({str(k): str(v) for k, v in extra_env.items()})

    with tempfile.TemporaryDirectory(prefix=f"wave39_{language}_") as td:
        wdir = Path(td)
        _safe_write_workspace(wdir, workspace_files)

        compile_ok = True
        compile_err = ""
        cmd: list[str]

        if language == "c":
            sources = list(run_config.get("c_sources") or [run_config.get("entry") or "driver.c"])
            cflags = [str(f) for f in (run_config.get("cflags") or ["-std=c11", "-O1", "-I."])]
            ldflags = [str(f) for f in (run_config.get("ldflags") or ["-lm"])]
            bin_path = wdir / "__w39_c_bin"
            ccmd = ["gcc", *cflags, *sources, "-o", str(bin_path), *ldflags]
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                ccmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 25)
            )
            if timed_out or rc != 0:
                return {
                    "compile_ok": False,
                    "returncode": rc,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": "gcc timed out" if timed_out else f"gcc failed: {_sanitize_diag(cerr or cout, wdir)[:500]}",
                }
            cmd = [str(bin_path), *args]

        elif language == "javascript":
            entry = str(run_config.get("entry") or "driver.js")
            node_flags = [str(f) for f in (run_config.get("node_flags") or [])]
            cmd = ["node", *node_flags, entry, *args]

        elif language == "lua":
            entry = str(run_config.get("entry") or "driver.lua")
            cmd = ["lua", entry, *args]

        elif language == "python":
            entry = str(run_config.get("entry") or "driver.py")
            cmd = ["python3", entry, *args]

        elif language == "go":
            go_sources = list(run_config.get("go_sources") or [run_config.get("entry") or "."])
            if not (wdir / "go.mod").is_file():
                (wdir / "go.mod").write_text("module wave39app\n\ngo 1.24\n", encoding="utf-8")
            bin_path = wdir / "__w39_go_bin"
            bcmd = ["go", "build", "-o", str(bin_path), *go_sources]
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                bcmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 30)
            )
            if timed_out or rc != 0:
                return {
                    "compile_ok": False,
                    "returncode": rc,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": "go build timed out" if timed_out else f"go build failed: {_sanitize_diag(cerr or cout, wdir)[:500]}",
                }
            cmd = [str(bin_path), *args]

        elif language == "rust":
            entry = str(run_config.get("entry") or "main.rs")
            rflags = [str(f) for f in (run_config.get("rustc_flags") or ["--edition", "2021", "-A", "warnings"])]
            extern_flags: list[str] = []
            for lib_spec in (run_config.get("rust_libs") or []):
                crate_name = str(lib_spec["crate"])
                lib_src = str(lib_spec["src"])
                lib_ed = str(lib_spec.get("edition") or "2021")
                rlib_path = wdir / f"lib{crate_name}.rlib"
                lcmd = [
                    "rustc",
                    "--crate-type",
                    "lib",
                    "--edition",
                    lib_ed,
                    "--crate-name",
                    crate_name,
                    "-A",
                    "warnings",
                    lib_src,
                    "-o",
                    str(rlib_path),
                ]
                rc, cout, cerr, timed_out = _run_cmd_isolated(
                    lcmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 30)
                )
                if timed_out or rc != 0:
                    return {
                        "compile_ok": False,
                        "returncode": rc,
                        "stdout": cout,
                        "stderr": cerr,
                        "final_files": {},
                        "error": f"rustc lib {crate_name} failed: {_sanitize_diag(cerr or cout, wdir)[:500]}",
                    }
                extern_flags.extend(["--extern", f"{crate_name}={rlib_path}"])
            bin_path = wdir / "__w39_rs_bin"
            rcmd = ["rustc", *rflags, *extern_flags, entry, "-o", str(bin_path)]
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                rcmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 30)
            )
            if timed_out or rc != 0:
                return {
                    "compile_ok": False,
                    "returncode": rc,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": "rustc timed out" if timed_out else f"rustc failed: {_sanitize_diag(cerr or cout, wdir)[:500]}",
                }
            cmd = [str(bin_path), *args]

        elif language == "lean":
            entry = str(run_config.get("entry") or "Main.lean")
            deps = _topo_sort_lean_deps(workspace_files, entry)
            lean_env = dict(env)
            lean_env["LEAN_PATH"] = str(wdir)
            for dep_rel in deps:
                ol_p = wdir / (dep_rel[:-5] + ".olean")
                ol_p.parent.mkdir(parents=True, exist_ok=True)
                rc, cout, cerr, timed_out = _run_cmd_isolated(
                    ["lean", "-o", str(ol_p), str(wdir / dep_rel)],
                    cwd=wdir,
                    env=lean_env,
                    timeout_s=timeout_s,
                )
                if timed_out or rc != 0:
                    return {
                        "compile_ok": False,
                        "returncode": rc,
                        "stdout": cout,
                        "stderr": cerr,
                        "final_files": {},
                        "error": f"lean dep {dep_rel} failed: {_sanitize_diag(cout + chr(10) + cerr, wdir)[:500]}",
                    }
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                ["lean", str(wdir / entry)],
                cwd=wdir,
                env=lean_env,
                timeout_s=timeout_s,
            )
            diag = _sanitize_diag(cout + "\n" + cerr, wdir)
            if timed_out:
                return {
                    "compile_ok": False,
                    "returncode": 124,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": f"lean timed out after {timeout_s}s",
                }
            if "uses 'sorry'" in diag or "warning: declaration uses 'sorry'" in diag:
                return {
                    "compile_ok": False,
                    "returncode": 1,
                    "stdout": cout,
                    "stderr": diag,
                    "final_files": {},
                    "error": f"lean sorry detected: {diag[:400]}",
                }
            return {
                "compile_ok": rc == 0,
                "returncode": rc,
                "stdout": cout,
                "stderr": diag,
                "final_files": {},
                "error": "" if rc == 0 else diag[:500],
            }

        elif language == "dafny":
            entry = str(run_config.get("entry") or "main.dfy")
            mode = str(run_config.get("dafny_mode") or "verify")
            extra_flags = [str(f) for f in (run_config.get("dafny_flags") or [])]
            combined = "\n".join(workspace_files.values())
            if re.search(r"\bimport\s+(?:opened\s+)?Std\.", combined) and "--standard-libraries" not in extra_flags:
                extra_flags.append("--standard-libraries")
            if mode == "run" and not any(f.startswith("--target") for f in extra_flags):
                extra_flags.append("--target:py")
            dcmd = ["dafny", mode, "--allow-warnings", *extra_flags, str(wdir / entry)]
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                dcmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 30)
            )
            diag = _sanitize_diag(cout + "\n" + cerr, wdir)
            if timed_out:
                return {
                    "compile_ok": False,
                    "returncode": 124,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": f"dafny timed out after {timeout_s}s",
                }
            if mode == "verify":
                has_verified = bool(re.search(r"verified,\s*0\s*errors", diag))
                has_timeout = "time out" in diag.lower() or "timed out" in diag.lower()
                ok = (rc == 0) and has_verified and not has_timeout
                return {
                    "compile_ok": ok,
                    "returncode": 0 if ok else (rc if rc != 0 else 1),
                    "stdout": cout,
                    "stderr": diag,
                    "final_files": {},
                    "error": "" if ok else diag[:500],
                }
            return {
                "compile_ok": rc == 0,
                "returncode": rc,
                "stdout": cout,
                "stderr": diag,
                "final_files": {},
                "error": "" if rc == 0 else diag[:500],
            }

        elif language == "smt2":
            entry = str(run_config.get("entry") or "problem.smt2")
            z3_args = [str(f) for f in (run_config.get("z3_args") or [f"-T:{timeout_s}"])]
            cmd = ["z3", *z3_args, str(wdir / entry)]

        elif language == "clingo":
            clingo_files = list(run_config.get("clingo_files") or [run_config.get("entry") or "program.lp"])
            clingo_args = [str(a) for a in (run_config.get("clingo_args") or ["--outf=2", "0"])]
            cmd = [_venv_python(), "-m", "clingo", *clingo_args, *[str(wdir / f) for f in clingo_files]]

        else:
            return {
                "compile_ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "",
                "final_files": {},
                "error": f"Unsupported language: {language!r}",
            }

        rc, stdout, stderr, timed_out = _run_cmd_isolated(
            cmd, cwd=wdir, env=env, timeout_s=timeout_s, stdin_text=stdin_text
        )
        if timed_out:
            return {
                "compile_ok": compile_ok,
                "returncode": 124,
                "stdout": stdout,
                "stderr": stderr,
                "final_files": {},
                "error": f"Execution timed out after {timeout_s}s",
            }

        if language == "smt2":
            if "(error" in stdout or "(error" in stderr:
                compile_ok = False
                compile_err = _sanitize_diag(stdout + "\n" + stderr, wdir)[:400]
        elif language == "clingo":
            if "error:" in stderr.lower() or "syntax error" in stderr.lower():
                compile_ok = False
                compile_err = _sanitize_diag(stderr, wdir)[:400]
        elif language == "javascript":
            if rc != 0 and ("SyntaxError:" in stderr or "Cannot find module" in stderr):
                compile_ok = False
                compile_err = _sanitize_diag(stderr, wdir)[:400]
        elif language == "python":
            if rc != 0 and ("SyntaxError:" in stderr or "IndentationError:" in stderr):
                compile_ok = False
                compile_err = _sanitize_diag(stderr, wdir)[:400]
        elif language == "lua":
            if rc != 0 and ("unexpected symbol" in stderr or "expected" in stderr) and not stdout.strip():
                compile_ok = False
                compile_err = _sanitize_diag(stderr, wdir)[:400]

        final_files: dict[str, str] = {}
        for rel in watch_files:
            fp = wdir / rel
            if fp.is_file():
                final_files[rel] = fp.read_text(encoding="utf-8", errors="replace")

        return {
            "compile_ok": compile_ok,
            "returncode": rc,
            "stdout": stdout,
            "stderr": stderr,
            "final_files": final_files,
            "error": compile_err,
        }


# ---------------------------------------------------------------------------
# Prompt Formatting & Row Builders (Clean Text-Only Assistant Content!)
# ---------------------------------------------------------------------------

def _file_fence_tag(filename: str, default_fence: str) -> str:
    ext = Path(filename).suffix.lower()
    mapping = {
        ".c": "c",
        ".h": "c",
        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".lua": "lua",
        ".py": "python",
        ".go": "go",
        ".rs": "rust",
        ".lean": "lean",
        ".dfy": "dafny",
        ".smt2": "smt2",
        ".smt": "smt2",
        ".lp": "prolog",
        ".asp": "prolog",
        ".html": "html",
        ".css": "css",
        ".md": "markdown",
        ".json": "json",
        ".txt": "text",
    }
    return mapping.get(ext, default_fence)


def _format_files_block(
    files: dict[str, str], default_fence: str, *, heading: str
) -> str:
    parts = [heading]
    for name, content in files.items():
        body = content.rstrip("\n")
        ticks = _fence_ticks(body)
        tag = _file_fence_tag(name, default_fence)
        parts.append(f"#### `{name}`\n{ticks}{tag}\n{body}\n{ticks}")
    return "\n\n".join(parts)


def build_exec_row(
    *,
    task_id: str,
    split: str,
    track: str,
    language: str,
    bucket: str,
    oss_repo: str,
    oss_files: list[str],
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
    schema_description: str,
    expected_builder: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    initial_input_files: list[str] | None = None,
    subtopic: str = "",
    float_tol: float = 1e-6,
    fallback_license: str | None = None,
    allow_nonzero_rc: bool = False,
) -> dict[str, Any]:
    """Build a natively verified `wave39_exec_json` row with clean text-only gold."""
    assert language not in BANNED_ALIEN_LANGS, f"Banned AlienLangBench lang: {language}"
    assert language in ALL_LANGUAGES, f"Unknown Wave 39 language: {language}"
    assert track in ALL_TRACKS, f"Unknown Wave 39 track: {track}"
    _, rmeta = ensure_oss_repo(bucket, oss_repo, fallback_license=fallback_license)

    res = run_native_workspace(language, workspace_files, run_config)
    if not res["compile_ok"] or (not allow_nonzero_rc and res["returncode"] != 0):
        raise RuntimeError(
            f"[{task_id}] Exec workspace failed (compile_ok={res['compile_ok']} rc={res['returncode']}):\n"
            f"stdout={res['stdout'][:400]}\nstderr={res['stderr'][:400]}\nerr={res['error']}"
        )

    if expected_builder is not None:
        expected = expected_builder(res)
    else:
        raw_out = res["stdout"].strip()
        try:
            expected = strict_json_loads(raw_out)
        except Exception:
            lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"[{task_id}] Empty stdout for JSON exec row")
            expected = strict_json_loads(lines[-1])

    if track == TRACK_BOUNDARY:
        ev = expected.get("events") if isinstance(expected, dict) else None
        if not isinstance(ev, list) or not (4 <= len(ev) <= 10) or "final" not in expected:
            raise RuntimeError(
                f"[{task_id}] Track A boundary row must have 4..10 events + 'final', got "
                f"events_len={len(ev) if isinstance(ev, list) else None}"
            )

    gold_json = json_compact(expected)
    ticks = _fence_ticks(gold_json)
    assistant_text = f"{ticks}json\n{gold_json}\n{ticks}"
    if len(assistant_text) > MAX_GOLD_CHARS:
        raise RuntimeError(
            f"[{task_id}] Exec gold too large ({len(assistant_text)} > {MAX_GOLD_CHARS})"
        )

    init_set = set(initial_input_files or [])
    code_files = {k: v for k, v in workspace_files.items() if k not in init_set}
    input_files = {k: v for k, v in workspace_files.items() if k in init_set}

    if track == TRACK_BOUNDARY:
        intro = (
            f"Trace the following {LANG_DISPLAY[language]} execution-boundary program built "
            f"verbatim on real open-source repository `{oss_repo}` (license: {rmeta['oss_license']}). "
            f"Record every requested function-boundary checkpoint event in exact execution order "
            f"together with the exact `final` result."
        )
    elif track == TRACK_FORMAL:
        intro = (
            f"Analyze and execute the following {LANG_DISPLAY[language]} formal module built "
            f"verbatim from real open-source repository `{oss_repo}` (license: {rmeta['oss_license']}). "
            f"Compute the exact solver/verifier/evaluation outcome faithfully."
        )
    else:
        intro = (
            f"Execute the following {LANG_DISPLAY[language]} Web security / WCAG accessibility / "
            f"DOM UI program built verbatim on real open-source repository `{oss_repo}` "
            f"(license: {rmeta['oss_license']}). Trace every sanitization, ARIA/contrast check, "
            f"and DOM state transition accurately."
        )

    sections: list[str] = [
        f"{intro}\n\n{_format_files_block(code_files, LANG_FENCE[language], heading='### Source Files')}"
    ]
    if input_files:
        sections.append(
            _format_files_block(input_files, "text", heading="### Initial Workspace Input Files")
        )
    sections.append(
        f"### Exact Invocation\n```bash\n{_format_invocation(language, run_config)}\n```"
    )
    sections.append(
        f"### Required Output JSON Schema\n{schema_description}\n\n"
        "Return ONLY the exact JSON object inside a ```json ... ``` code block."
    )
    user_prompt = "\n\n".join(sections)
    if len(user_prompt) > 46000:
        raise RuntimeError(
            f"[{task_id}] Exec prompt too large ({len(user_prompt)} chars > 46000)"
        )

    src_hash = sha256_text(json_compact(workspace_files))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{gold_json}")

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave39_{track}_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{track}::{language}::{oss_repo.lower()}",
        "messages": [
            {"role": "system", "content": TRACK_EXEC_SYSTEM_PROMPTS[track]},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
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
            "task_style": "exec_json",
            "subtopic": subtopic,
            "language": language,
            "file_io": bool(input_files or (run_config.get("watch_files") or [])),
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


def build_bugfix_row(
    *,
    task_id: str,
    split: str,
    track: str,
    language: str,
    bucket: str,
    oss_repo: str,
    oss_files: list[str],
    clean_workspace_files: dict[str, str],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    run_config: dict[str, Any],
    pass_marker: str = "WAVE39_PASS",
    expected_stdout_mode: str = "marker",
    expected_clingo_check: dict[str, Any] | None = None,
    required_substrings: list[str] | None = None,
    initial_input_files: list[str] | None = None,
    subtopic: str = "",
    fallback_license: str | None = None,
    require_buggy_compile_ok: bool = False,
    repair_mode: str = "auto",
) -> dict[str, Any]:
    """Build a natively verified `wave39_native_bugfix` row with clean text-only gold."""
    assert language not in BANNED_ALIEN_LANGS, f"Banned AlienLangBench lang: {language}"
    assert language in ALL_LANGUAGES, f"Unknown Wave 39 language: {language}"
    assert track in (TRACK_FORMAL, TRACK_WEB), f"Unexpected bugfix track: {track}"
    _, rmeta = ensure_oss_repo(bucket, oss_repo, fallback_license=fallback_license)

    if bug_file not in clean_workspace_files:
        raise ValueError(f"[{task_id}] bug_file {bug_file!r} missing from workspace")
    clean_src = clean_workspace_files[bug_file]
    occ = clean_src.count(bug_old)
    if occ != 1:
        raise ValueError(
            f"[{task_id}] bug_old must occur uniquely in {bug_file}, found {occ}"
        )
    if bug_old == bug_new:
        raise ValueError(f"[{task_id}] bug_old == bug_new")

    # Ensure clean upstream source passes formal anti-cheat & required_substrings!
    cheat_clean = detect_formal_cheats(language, clean_src)
    if cheat_clean:
        raise RuntimeError(f"[{task_id}] Clean source triggers formal anti-cheat: {cheat_clean}")
    req_list = list(required_substrings or [])
    req_err = check_required_substrings(clean_src, req_list)
    if req_err:
        raise RuntimeError(f"[{task_id}] Clean source failed required_substrings: {req_err}")

    buggy_src = clean_src.replace(bug_old, bug_new, 1)
    if repair_mode == "auto":
        mode = "full_file" if len(clean_src) <= 3700 else "json_patch"
    else:
        mode = repair_mode

    if mode == "json_patch" and buggy_src.count(bug_new) != 1:
        raise ValueError(
            f"[{task_id}] bug_new must occur uniquely in buggy {bug_file} for json_patch mode"
        )

    buggy_workspace = dict(clean_workspace_files)
    buggy_workspace[bug_file] = buggy_src

    # 1. Verify clean upstream OSS passes native verification/tests
    clean_res = run_native_workspace(language, clean_workspace_files, run_config)
    clean_ok, clean_err = _evaluate_bugfix_run(
        language=language,
        res=clean_res,
        pass_marker=pass_marker,
        expected_stdout_mode=expected_stdout_mode,
        expected_stdout="",
        expected_clingo_check=expected_clingo_check,
        expected_files={},
    )
    if not clean_ok:
        raise RuntimeError(
            f"[{task_id}] Clean OSS workspace failed!\n{clean_err}\n"
            f"stdout={clean_res['stdout'][:400]}\nstderr={clean_res['stderr'][:400]}"
        )
    clean_cheat_diag = detect_formal_cheats(language, clean_src, clean_res.get("stderr", ""))
    if clean_cheat_diag:
        raise RuntimeError(f"[{task_id}] Clean OSS triggered diagnostic cheat check: {clean_cheat_diag}")

    expected_stdout_exact = clean_res["stdout"].strip() if expected_stdout_mode in ("exact", "marker") else ""

    # 2. Verify buggy workspace FAILS native verification/tests
    buggy_res = run_native_workspace(language, buggy_workspace, run_config)
    if require_buggy_compile_ok and not buggy_res["compile_ok"]:
        raise RuntimeError(
            f"[{task_id}] Buggy workspace failed to compile/parse: {buggy_res['error']}"
        )
    buggy_ok, _ = _evaluate_bugfix_run(
        language=language,
        res=buggy_res,
        pass_marker=pass_marker,
        expected_stdout_mode=expected_stdout_mode,
        expected_stdout=expected_stdout_exact,
        expected_clingo_check=expected_clingo_check,
        expected_files=clean_res["final_files"],
    )
    if buggy_ok:
        raise RuntimeError(f"[{task_id}] Buggy workspace unexpectedly PASSED verification/tests!")

    failing_output = (buggy_res["stdout"] + "\n" + buggy_res["stderr"]).strip()
    if len(failing_output) > 1800:
        failing_output = failing_output[:1800] + "\n...[truncated]"

    fence = LANG_FENCE[language]
    goal_desc = _bugfix_goal_description(
        language=language,
        bug_file=bug_file,
        pass_marker=pass_marker,
        expected_stdout_mode=expected_stdout_mode,
        expected_stdout_exact=expected_stdout_exact,
        expected_clingo_check=expected_clingo_check,
    )
    if mode == "full_file":
        clean_body = clean_src.rstrip("\n")
        ticks = _fence_ticks(clean_body)
        assistant_text = f"{ticks}{fence}\n{clean_body}\n{ticks}"
        repair_instruction = (
            f"{goal_desc} "
            f"Return ONLY the complete repaired source code of `{bug_file}` inside a "
            f"```{fence} ... ``` code block (or a JSON patch `{{\"edits\": [...]}}` targeting `{bug_file}`)."
        )
    elif mode == "json_patch":
        patch_obj = {"edits": [{"file": bug_file, "old": bug_new, "new": bug_old}]}
        patch_json = json_compact(patch_obj)
        ticks = _fence_ticks(patch_json)
        assistant_text = f"{ticks}json\n{patch_json}\n{ticks}"
        repair_instruction = (
            f"{goal_desc} "
            f"Return ONLY a valid JSON patch inside a ```json ... ``` code block with schema "
            f"`{{\"edits\": [{{\"file\": \"{bug_file}\", \"old\": \"<exact_buggy_snippet>\", "
            f"\"new\": \"<exact_fixed_snippet>\"}}]}}`. Do NOT modify any other file."
        )
    else:
        raise ValueError(f"Unknown repair_mode: {mode!r}")

    if len(assistant_text) > MAX_GOLD_CHARS:
        raise RuntimeError(
            f"[{task_id}] Bugfix gold too large ({len(assistant_text)} > {MAX_GOLD_CHARS})"
        )

    init_set = set(initial_input_files or [])
    code_files = {k: v for k, v in buggy_workspace.items() if k not in init_set}
    input_files = {k: v for k, v in buggy_workspace.items() if k in init_set}

    sections: list[str] = [
        f"The following {LANG_DISPLAY[language]} file `{bug_file}` (from real open-source "
        f"repository `{oss_repo}`, license: {rmeta['oss_license']}) has a localized defect "
        f"that causes native verification/testing to fail.\n\n"
        f"{_format_files_block(code_files, fence, heading='### Workspace Files')}"
    ]
    if input_files:
        sections.append(
            _format_files_block(input_files, "text", heading="### Initial Workspace Input Files")
        )
    sections.append(
        f"### Failing Native Command & Output (exit code {buggy_res['returncode']})\n"
        f"Command: `{_format_invocation(language, run_config)}`\n"
        f"```text\n{failing_output or '(no output; non-zero exit)'}\n```"
    )
    sections.append(repair_instruction)
    user_prompt = "\n\n".join(sections)
    if len(user_prompt) > 46000:
        raise RuntimeError(
            f"[{task_id}] Bugfix prompt too large ({len(user_prompt)} chars > 46000)"
        )

    src_hash = sha256_text(json_compact(buggy_workspace))
    task_hash = sha256_text(f"{task_id}::{src_hash}::{sha256_text(clean_src)}")

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "wave": WAVE_NAME,
        "split": split,
        "track": track,
        "language": language,
        "family": f"wave39_{track}_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{track}::{language}::{oss_repo.lower()}",
        "messages": [
            {"role": "system", "content": TRACK_BUGFIX_SYSTEM_PROMPTS[track]},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ],
        "verifier": {
            "kind": VERIFIER_BUGFIX_KIND,
            "language": language,
            "repair_mode": mode,
            "bug_file": bug_file,
            "workspace_files": buggy_workspace,
            "run_config": run_config,
            "pass_marker": pass_marker,
            "expected_stdout_mode": expected_stdout_mode,
            "expected_stdout": expected_stdout_exact,
            "expected_clingo_check": expected_clingo_check,
            "expected_final_files": clean_res["final_files"],
            "required_substrings": req_list,
        },
        "metadata": {
            "wave": WAVE_NAME,
            "track": track,
            "task_style": "native_bugfix",
            "repair_mode": mode,
            "subtopic": subtopic,
            "language": language,
            "file_io": bool(input_files or (run_config.get("watch_files") or [])),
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


def _bugfix_goal_description(
    *,
    language: str,
    bug_file: str,
    pass_marker: str,
    expected_stdout_mode: str,
    expected_stdout_exact: str,
    expected_clingo_check: dict[str, Any] | None,
) -> str:
    if language == "lean":
        return (
            f"Repair the proof/definition defect in `{bug_file}` so that `lean` typechecks cleanly "
            f"with exit code 0 and ZERO `sorry`/`axiom`/`admit` cheats while preserving all "
            f"theorem/lemma signatures verbatim."
        )
    if language == "dafny":
        return (
            f"Repair the invariant/proof/implementation defect in `{bug_file}` so that `dafny verify` "
            f"finishes with 0 errors and ZERO `assume`/`axiom`/`{{:verify false}}`/`{{:only}}` cheats "
            f"while preserving all method/lemma signatures and `requires`/`ensures` contracts verbatim."
        )
    if language == "smt2":
        return (
            f"Repair the SMT-LIB2 constraint defect in `{bug_file}` so that `z3` succeeds cleanly "
            f"with exact expected solver output `{expected_stdout_exact}` while preserving the "
            f"problem declarations and check structure."
        )
    if language == "clingo":
        chk = expected_clingo_check or {}
        want_res = chk.get("result", "SATISFIABLE")
        want_n = chk.get("models")
        n_str = f" with exactly {want_n} answer set(s)" if want_n is not None else ""
        return (
            f"Repair the ASP rule/constraint defect in `{bug_file}` so that `clingo` reports "
            f"`{want_res}`{n_str} and satisfies all specification invariants."
        )
    return (
        f"Repair the semantic/security/accessibility defect in `{bug_file}` so that all native "
        f"tests pass (printing `{pass_marker}` and exiting with code 0)."
    )


def _evaluate_bugfix_run(
    *,
    language: str,
    res: dict[str, Any],
    pass_marker: str,
    expected_stdout_mode: str,
    expected_stdout: str,
    expected_clingo_check: dict[str, Any] | None,
    expected_files: dict[str, str],
) -> tuple[bool, str]:
    if not res["compile_ok"]:
        return False, res["error"] or res["stderr"].strip()[:350]
    if res["returncode"] != 0:
        return (
            False,
            f"Command failed (rc={res['returncode']}): {(res['stdout'] + ' ' + res['stderr']).strip()[:350]}",
        )
    if language in ("lean", "dafny") and expected_stdout_mode == "verify_only":
        return True, ""

    got_stdout = res["stdout"].strip()
    if language == "clingo" and expected_clingo_check is not None:
        try:
            data = json.loads(got_stdout)
        except Exception as exc:
            return False, f"Clingo did not emit valid JSON: {exc}"
        want_res = expected_clingo_check.get("result")
        if want_res and data.get("Result") != want_res:
            return False, f"Clingo Result={data.get('Result')!r}, expected {want_res!r}"
        want_models = expected_clingo_check.get("models")
        got_models = int((data.get("Models") or {}).get("Number", -1))
        if want_models is not None and got_models != int(want_models):
            return False, f"Clingo models={got_models}, expected {want_models}"
        want_opt = expected_clingo_check.get("optimum")
        if want_opt is not None:
            got_opt = (data.get("Models") or {}).get("Costs")
            if got_opt != want_opt:
                return False, f"Clingo optimum={got_opt!r}, expected {want_opt!r}"
        want_first_atoms = expected_clingo_check.get("must_contain_atoms")
        if want_first_atoms:
            calls = data.get("Call") or []
            wits = calls[0].get("Witnesses") if calls else []
            if not wits:
                return False, "Clingo returned no witnesses"
            all_sets = [set(w.get("Value") or []) for w in wits]
            req_set = set(want_first_atoms)
            if not any(req_set.issubset(s) for s in all_sets):
                return False, f"No Clingo witness contained required atoms {sorted(req_set)}"
        want_exact_sets = expected_clingo_check.get("exact_answer_sets")
        if want_exact_sets is not None:
            calls = data.get("Call") or []
            wits = calls[0].get("Witnesses") if calls else []
            got_sets = sorted(sorted(w.get("Value") or []) for w in wits)
            exp_sets = sorted(sorted(s) for s in want_exact_sets)
            if got_sets != exp_sets:
                return False, f"Clingo answer sets mismatch: got {got_sets[:2]} != expected {exp_sets[:2]}"
        return True, ""

    if expected_stdout_mode == "exact":
        if expected_stdout and got_stdout != expected_stdout:
            return (
                False,
                f"Exact stdout mismatch: got={got_stdout[:180]!r} expected={expected_stdout[:180]!r}",
            )
    elif expected_stdout_mode == "marker":
        if pass_marker not in got_stdout or (expected_stdout and got_stdout != expected_stdout):
            return (
                False,
                f"Stdout mismatch: got={got_stdout[:180]!r} expected={expected_stdout[:180]!r}",
            )
    if expected_files and res["final_files"] != expected_files:
        return False, f"Final workspace files mismatch: got={res['final_files']!r}"
    return True, ""


# ---------------------------------------------------------------------------
# Unified Verifier (`verify_wave39_prediction`) — PolyglotExecLoopEnv Compatible
# ---------------------------------------------------------------------------

def _apply_json_patch_edits(
    bug_file: str, orig_content: str, edits: Any
) -> tuple[bool, str, str]:
    if not isinstance(edits, list) or not edits:
        return False, "", "Expected non-empty 'edits' list in JSON patch."
    patched = orig_content
    for ed in edits:
        if not isinstance(ed, dict):
            return False, "", "Each entry in 'edits' must be a JSON object."
        ed_file = str(ed.get("file") or "")
        old_s = ed.get("old")
        new_s = ed.get("new")
        if ed_file != bug_file:
            return (
                False,
                "",
                f"Forbidden edit target {ed_file!r}; only {bug_file!r} may be modified.",
            )
        if not isinstance(old_s, str) or not isinstance(new_s, str) or not old_s:
            return False, "", "Edit 'old' and 'new' must be strings with non-empty 'old'."
        if patched.count(old_s) != 1:
            return (
                False,
                "",
                f"Edit 'old' snippet did not match uniquely in {bug_file}.",
            )
        patched = patched.replace(old_s, new_s, 1)
    return True, patched, ""


def verify_wave39_prediction(
    row: dict[str, Any], pred_text: str | None = None
) -> dict[str, Any]:
    """Verify a Wave 39 prediction (`wave39_exec_json` or `wave39_native_bugfix`)."""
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
        out: dict[str, Any] = {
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
        # Diagnostic boundary metrics on Track A rows
        if isinstance(expected, dict) and isinstance(expected.get("events"), list):
            exp_ev = expected["events"]
            got_ev = parsed.get("events") if isinstance(parsed, dict) and isinstance(parsed.get("events"), list) else []
            matched_prefix = 0
            for ge, ee in zip(got_ev, exp_ev):
                if semantic_json_equal(ge, ee, float_tol=float_tol):
                    matched_prefix += 1
                else:
                    break
            out["matched_prefix"] = matched_prefix
            out["expected_events_len"] = len(exp_ev)
            out["final_ok"] = bool(
                isinstance(parsed, dict)
                and "final" in parsed
                and semantic_json_equal(parsed.get("final"), expected.get("final"), float_tol=float_tol)
            )
        return out

    if kind == VERIFIER_BUGFIX_KIND:
        ws = dict(verifier.get("workspace_files") or {})
        bug_file = str(verifier.get("bug_file") or "")
        repair_mode = str(verifier.get("repair_mode") or "full_file")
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

        j_ok, j_parsed, j_err = extract_json_payload(text)
        if j_ok and isinstance(j_parsed, dict) and "edits" in j_parsed:
            p_ok, patched, p_err = _apply_json_patch_edits(
                bug_file, ws[bug_file], j_parsed.get("edits")
            )
            if not p_ok:
                return {
                    "passed": False,
                    "score": 0.0,
                    "verifier_kind": kind,
                    "language": language,
                    "track": track,
                    "compile_ok": False,
                    "returncode": -1,
                    "error": p_err,
                }
            ws[bug_file] = patched
        else:
            c_ok, repaired_code, c_err = extract_code_block(text, language)
            if c_ok:
                ws[bug_file] = repaired_code
            elif repair_mode == "json_patch":
                return {
                    "passed": False,
                    "score": 0.0,
                    "verifier_kind": kind,
                    "language": language,
                    "track": track,
                    "compile_ok": False,
                    "returncode": -1,
                    "error": j_err or "Expected JSON object with 'edits' list or fenced code replacement.",
                }
            else:
                return {
                    "passed": False,
                    "score": 0.0,
                    "verifier_kind": kind,
                    "language": language,
                    "track": track,
                    "compile_ok": False,
                    "returncode": -1,
                    "error": c_err,
                }

        candidate_src = ws[bug_file]

        # 1. Strict formal anti-cheat check BEFORE native execution
        cheat = detect_formal_cheats(language, candidate_src)
        if cheat:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": -1,
                "cheat_detected": True,
                "error": f"Formal anti-cheat rejection: {cheat}",
            }

        # 2. Required specification / signature preservation check
        req_substrings = list(verifier.get("required_substrings") or [])
        req_err = check_required_substrings(candidate_src, req_substrings)
        if req_err:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": -1,
                "contract_preserved": False,
                "error": req_err,
            }

        # 3. Live native compile/verify/test execution
        run_cfg = verifier.get("run_config") or {}
        res = run_native_workspace(language, ws, run_cfg)

        # 4. Post-run formal diagnostic anti-cheat check (e.g., Lean compiler sorry warning)
        post_cheat = detect_formal_cheats(language, candidate_src, res.get("stderr", ""))
        if post_cheat:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": int(res["returncode"]),
                "cheat_detected": True,
                "error": f"Formal anti-cheat rejection: {post_cheat}",
            }

        passed, err_msg = _evaluate_bugfix_run(
            language=language,
            res=res,
            pass_marker=str(verifier.get("pass_marker") or "WAVE39_PASS"),
            expected_stdout_mode=str(verifier.get("expected_stdout_mode") or "marker"),
            expected_stdout=str(verifier.get("expected_stdout") or "").strip(),
            expected_clingo_check=verifier.get("expected_clingo_check"),
            expected_files=verifier.get("expected_final_files") or {},
        )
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
        "error": f"Unknown Wave 39 verifier kind: {kind!r}",
    }


# ---------------------------------------------------------------------------
# Audit, SFT Hygiene, Negative Rejection, & TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------

def _make_negative_prediction(row: dict[str, Any]) -> str:
    v = row["verifier"]
    if v["kind"] == VERIFIER_EXEC_KIND:
        exp = v["expectedOutput"]
        if isinstance(exp, dict):
            corrupted = dict(exp)
            corrupted["__wave39_wrong__"] = True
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
    bug_file = v["bug_file"]
    buggy_code = v["workspace_files"][bug_file]
    if v.get("repair_mode") == "json_patch":
        lines = [ln for ln in buggy_code.splitlines() if ln.strip() and buggy_code.count(ln) == 1]
        if lines:
            noop_line = lines[0]
            patch = {"edits": [{"file": bug_file, "old": noop_line, "new": noop_line}]}
            return f"```json\n{json_compact(patch)}\n```"
        return '```json\n{"edits": []}\n```'
    buggy_body = buggy_code.rstrip("\n")
    fence = LANG_FENCE.get(row["language"], "")
    ticks = _fence_ticks(buggy_body)
    return f"{ticks}{fence}\n{buggy_body}\n{ticks}"


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Ensure every assistant message uses clean direct-answer content with zero thinking stubs."""
    synthetic_thinking_rows = 0
    bad_format_rows: list[str] = []
    for r in rows:
        rid = str(r.get("id") or "")
        msgs = r.get("messages") or []
        asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
        if len(asst_msgs) != 1:
            bad_format_rows.append(f"{rid}:expected_1_assistant_got_{len(asst_msgs)}")
            continue
        content = asst_msgs[0].get("content")
        if not isinstance(content, list) or not content:
            bad_format_rows.append(f"{rid}:assistant_content_not_list")
            continue
        has_thinking = False
        for part in content:
            if not isinstance(part, dict):
                bad_format_rows.append(f"{rid}:non_dict_part")
                continue
            ptype = part.get("type")
            if ptype == "thinking":
                has_thinking = True
            elif ptype != "text":
                bad_format_rows.append(f"{rid}:unexpected_part_type_{ptype}")
            else:
                txt = str(part.get("text") or "")
                if "<thinking>" in txt.lower() or "</thinking>" in txt.lower() or "<think>" in txt.lower():
                    has_thinking = True
        if has_thinking:
            synthetic_thinking_rows += 1
    return {
        "passed": synthetic_thinking_rows == 0 and len(bad_format_rows) == 0,
        "synthetic_thinking_rows": synthetic_thinking_rows,
        "bad_format_rows": bad_format_rows[:20],
    }


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K tokenization dry-run via .venv-tinker/bin/python at effort=0.0."""
    py_exe = _venv_python()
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

out = {
    "model": model,
    "renderer": rname,
    "effort": 0.0,
    "max_ctx": max_ctx,
    "max_prompt_tokens_limit": max_prompt_toks,
    "splits": {},
}
all_ok = True
overall_max = 0
overall_max_prompt = 0
synthetic_thinking_rows = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    prompt_lengths = []
    failed = []
    for r in rows:
        rid = str(r.get("id"))
        try:
            raw_msgs = r.get("messages") or []
            for m in raw_msgs:
                if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                    if any(isinstance(b, dict) and b.get("type") == "thinking" for b in m["content"]):
                        synthetic_thinking_rows += 1
                        raise ValueError("synthetic thinking block forbidden in Wave 39")
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in raw_msgs
            ]
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.0)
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

out["max_total_tokens"] = overall_max
out["max_prompt_tokens"] = overall_max_prompt
out["overall_max_tokens"] = overall_max
out["overall_max_prompt_tokens"] = overall_max_prompt
out["synthetic_thinking_rows"] = synthetic_thinking_rows
out["passed"] = all_ok and synthetic_thinking_rows == 0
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


def collect_all_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect rows across all three Wave 39 per-track spec modules with fault-tolerant capture."""
    from wave39_specs_track_a import build_track_a_rows
    from wave39_specs_track_b import build_track_b_rows
    from wave39_specs_track_c import build_track_c_rows

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders: tuple[tuple[str, Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]]], ...] = (
        (TRACK_BOUNDARY, build_track_a_rows),
        (TRACK_FORMAL, build_track_b_rows),
        (TRACK_WEB, build_track_c_rows),
    )

    for label, builder in builders:
        print(f"[wave39] Building {label}...", flush=True)
        try:
            tr, ev, errs = builder()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave39]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
            for e in errs:
                print(f"[wave39]     WARN {e['task_id']}: {e['error'][:200]}", flush=True)
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave39]   ERROR {label} builder failed cleanly: {exc}", flush=True)

    return train_rows, eval_rows, errors


def cleanup_temp_clones() -> None:
    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT, ignore_errors=True)
    for p in Path("/tmp").glob("wave39*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _verify_one_row(row: dict[str, Any]) -> tuple[str, bool, str, bool]:
    g_res = verify_wave39_prediction(row)
    neg_pred = _make_negative_prediction(row)
    n_res = verify_wave39_prediction(row, neg_pred)
    return row["id"], bool(g_res["passed"]), str(g_res.get("error") or ""), not bool(n_res["passed"])


def build_and_audit(
    *,
    skip_dry_run: bool = False,
    cleanup_clones: bool = False,
    workers: int = 6,
    verify_only: bool = False,
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_errors: list[dict[str, str]] = []
    if verify_only:
        train_rows = [json.loads(ln) for ln in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        train_rows, eval_rows, build_errors = collect_all_rows()

    all_rows = train_rows + eval_rows
    id_counts = Counter(r["id"] for r in all_rows)
    dup_ids = sorted(k for k, v in id_counts.items() if v > 1)
    if dup_ids:
        raise RuntimeError(f"Duplicate task IDs detected: {dup_ids}")

    # Strict repo + commit SHA overlap check against ALL runs/**/*.jsonl
    eval_runs_repos, all_runs_repos, eval_runs_commits, all_runs_commits, scan_stats = (
        scan_all_runs_repos_and_commits()
    )
    train_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in train_rows}
    eval_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in eval_rows}
    w39_all_repos = train_repos | eval_repos

    train_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in train_rows} - {""}
    eval_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in eval_rows} - {""}
    w39_all_commits = train_commits | eval_commits

    internal_repo_overlap = sorted(train_repos & eval_repos)
    internal_commit_overlap = sorted(train_commits & eval_commits)
    ext_eval_repo_overlap = sorted(w39_all_repos & eval_runs_repos)
    ext_all_repo_overlap = sorted(w39_all_repos & all_runs_repos)
    ext_eval_commit_overlap = sorted(w39_all_commits & eval_runs_commits)
    ext_all_commit_overlap = sorted(w39_all_commits & all_runs_commits)

    # Cross-track repo overlap check
    repos_by_track: dict[str, set[str]] = {t: set() for t in ALL_TRACKS}
    for r in all_rows:
        repos_by_track.setdefault(r["track"], set()).add(norm_repo(r["metadata"]["oss_repo"]))
    cross_track_overlap: list[str] = []
    t_list = list(ALL_TRACKS)
    for i in range(len(t_list)):
        for j in range(i + 1, len(t_list)):
            inter = sorted(repos_by_track[t_list[i]] & repos_by_track[t_list[j]])
            for rep in inter:
                cross_track_overlap.append(f"{rep}:{t_list[i]}<->{t_list[j]}")

    # Strict AlienLangBench exclusion check & permissive license check
    alien_hits: list[str] = []
    bad_licenses: list[str] = []
    for r in all_rows:
        lang = str(r.get("language") or "").lower()
        repo = str(r["metadata"].get("oss_repo") or "").lower()
        lic = str(r["metadata"].get("oss_license") or "")
        if lic not in PERMISSIVE_LICENSES:
            bad_licenses.append(f"{r['id']}:{repo}:{lic}")
        repo_tokens = set(re.split(r"[^a-z0-9]+", repo))
        for bad in BANNED_ALIEN_LANGS:
            if lang == bad or bad in repo_tokens:
                alien_hits.append(f"{r['id']}:{lang}:{repo}")

    hygiene = audit_sft_hygiene(all_rows)

    if cleanup_clones:
        cleanup_temp_clones()

    # 100% live gold replay + 100% negative rejection
    gold_pass = 0
    gold_fail: list[dict[str, Any]] = []
    neg_reject = 0
    neg_leak: list[dict[str, Any]] = []

    print(
        f"[wave39] Auditing {len(all_rows)} rows (100% gold replay + 100% negative rejection, workers={workers})...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for rid, g_ok, g_err, n_rej in pool.map(_verify_one_row, all_rows):
            if g_ok:
                gold_pass += 1
            else:
                gold_fail.append({"id": rid, "error": g_err})
            if n_rej:
                neg_reject += 1
            else:
                neg_leak.append({"id": rid, "error": "Negative prediction unexpectedly passed!"})

    if not verify_only:
        with TRAIN_PATH.open("w", encoding="utf-8") as fh:
            for r in train_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with EVAL_PATH.open("w", encoding="utf-8") as fh:
            for r in eval_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if skip_dry_run:
        dry_run: dict[str, Any] = {
            "passed": True,
            "skipped": True,
            "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
            "max_prompt_tokens": 0,
            "max_total_tokens": 0,
        }
    else:
        print("[wave39] Running TmlV0Renderer 65K tokenization dry-run (effort=0.0)...", flush=True)
        dry_run = run_tml_v0_dry_run(TRAIN_PATH, EVAL_PATH)

    by_lang_split: dict[str, dict[str, int]] = {}
    by_track_split: dict[str, dict[str, int]] = {}
    by_style_split: dict[str, dict[str, int]] = {}
    repos_by_lang: dict[str, set[str]] = {l: set() for l in ALL_LANGUAGES}
    licenses: Counter[str] = Counter()
    max_gold_chars = 0
    max_prompt_chars = 0

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            lang = r["language"]
            trk = r["track"]
            sty = r["metadata"]["task_style"]
            by_lang_split.setdefault(lang, {"train": 0, "eval": 0})[split_name] += 1
            by_track_split.setdefault(trk, {"train": 0, "eval": 0})[split_name] += 1
            by_style_split.setdefault(sty, {"train": 0, "eval": 0})[split_name] += 1
            repos_by_lang.setdefault(lang, set()).add(norm_repo(r["metadata"]["oss_repo"]))
            licenses[r["metadata"].get("oss_license", "UNKNOWN")] += 1
            max_gold_chars = max(max_gold_chars, int(r["metadata"].get("goldChars", 0)))
            max_prompt_chars = max(max_prompt_chars, int(r["metadata"].get("promptChars", 0)))

    zero_leaks = not (
        internal_repo_overlap
        or internal_commit_overlap
        or cross_track_overlap
        or ext_eval_repo_overlap
        or ext_all_repo_overlap
        or ext_eval_commit_overlap
        or ext_all_commit_overlap
        or alien_hits
    )

    passed = (
        len(train_rows) >= 160
        and len(eval_rows) >= 34
        and len(w39_all_repos) >= 36
        and gold_pass == len(all_rows)
        and neg_reject == len(all_rows)
        and zero_leaks
        and not bad_licenses
        and not build_errors
        and hygiene["passed"]
        and max_gold_chars <= MAX_GOLD_CHARS
        and bool(dry_run.get("passed"))
    )

    audit = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "by_track": by_track_split,
            "by_language": by_lang_split,
            "by_task_style": by_style_split,
        },
        "repos": {
            "total_unique_count": len(w39_all_repos),
            "train_count": len(train_repos),
            "eval_count": len(eval_repos),
            "by_track_counts": {k: len(v) for k, v in repos_by_track.items()},
            "by_language_counts": {k: len(v) for k, v in repos_by_lang.items()},
            "train_repos": sorted(train_repos),
            "eval_repos": sorted(eval_repos),
            "licenses": dict(licenses),
            "bad_licenses": bad_licenses[:20],
        },
        "overlap": {
            "runs_scan": scan_stats,
            "train_eval_internal_overlap": internal_repo_overlap,
            "train_eval_commit_overlap": internal_commit_overlap,
            "cross_track_repo_overlap": cross_track_overlap,
            "external_eval_bench_overlap": ext_eval_repo_overlap,
            "external_all_runs_overlap": ext_all_repo_overlap,
            "external_eval_commit_overlap": ext_eval_commit_overlap,
            "external_all_commit_overlap": ext_all_commit_overlap,
            "alien_lang_bench_hits": alien_hits,
            "zero_leaks": zero_leaks,
        },
        "sft_hygiene": hygiene,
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
            "max_total_tokens_limit": MAX_CTX_TOKENS,
        },
        "tml_v0_dry_run": dry_run,
        "skipped_build_errors": build_errors,
    }

    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[wave39] DONE passed={passed} zero_leaks={zero_leaks} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | "
        f"repos={len(w39_all_repos)} (tr={len(train_repos)}, ev={len(eval_repos)}) | "
        f"gold={gold_pass}/{len(all_rows)} neg={neg_reject}/{len(all_rows)} | "
        f"dry_run={dry_run.get('passed')} max_prompt_tok={dry_run.get('max_prompt_tokens')} "
        f"max_tok={dry_run.get('max_total_tokens')}",
        flush=True,
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer dry-run.")
    ap.add_argument(
        "--cleanup-clones",
        action="store_true",
        help="Delete /tmp/wave39_oss_repos BEFORE verification to prove 100% self-containment.",
    )
    ap.add_argument("--workers", type=int, default=6, help="Parallel verification workers.")
    ap.add_argument("--verify-only", action="store_true", help="Re-audit existing JSONLs.")
    args = ap.parse_args(argv)
    audit = build_and_audit(
        skip_dry_run=args.skip_dry_run,
        cleanup_clones=args.cleanup_clones,
        workers=args.workers,
        verify_only=args.verify_only,
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
