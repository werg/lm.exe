#!/usr/bin/env python3
"""Wave 38: Real-OSS Deep Logic, Functional, Stack, Hardware RTL & Query Wave.

Targets the highest-headroom paradigms with 100% real permissive-licensed
(MIT / BSD-2-Clause / BSD-3-Clause / Apache-2.0 / ISC / Unlicense / 0BSD)
open-source repositories across:
  - SWI-Prolog (`prolog`, `swipl`) — EXTRA RICH (DCGs, CLP(FD), unification/meta-interpreters,
    graph/search/planning, CSV/JSON/text file I/O)
  - Forth (`forth`, `gforth`) — stack manipulation, loops, fixed-point/number formatting,
    dictionaries/defining words, file I/O
  - OCaml (`ocaml`, `ocaml`/`ocamlc`) — stateful & algorithmic execution + native bugfix
  - Erlang (`erlang`, `erlc`/`escript`) — bit-syntax/binary parsing, processes/messages, ETS/file I/O
  - Verilog RTL (`verilog`, `iverilog` + `vvp`) — synthesizable FSMs, FIFOs, CRC, UART/SPI/I2C,
    arbiters, ALUs, counters (cycle-exact exec JSON + native bugfix)
  - jq (`jq`, `jq`) — recursive tree walks, reduce/foreach, schema/JSON-patch/CIDR/graph transforms
  - Haskell (`haskell`, `runghc`) — functional parsers, evaluators, type/graph algorithms

Strict guarantees:
  - Strict train/eval repo disjointness AND cross-language repo disjointness
  - Strict ZERO overlap against ALL existing `runs/**/*.jsonl` by BOTH repo slug AND git commit SHA
  - Strict exclusion of all AlienLangBench v1 languages
    (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`, `stackflux`, `termrule`, `gridflow`)
  - Clean SFT hygiene: direct-answer assistant content (`[{"type": "text", "text": ...}]`),
    ZERO synthetic `<thinking>` stubs (`synthetic_thinking_rows: 0`),
    audited via `TmlV0Renderer` (`max_prompt_tokens <= 12,000`, `max_total_tokens <= 65,536`,
    `max_gold_chars <= 4,000`)

Verifier kinds:
  - `wave38_exec_json`: exact flat semantic JSON (strict bool vs int, strict NaN/Infinity
    rejection, nested triple-backtick fence safety)
  - `wave38_native_bugfix`: live native compile/run/test verification supporting both
    full-file fenced replacement and `{"edits": [...]}` JSON patches restricted strictly
    to `bug_file` (compatible with `PolyglotExecLoopEnv`)

Outputs:
  - runs/wave38-prolog-functional-rtl-jq/train.jsonl
  - runs/wave38-prolog-functional-rtl-jq/eval.jsonl
  - runs/wave38-prolog-functional-rtl-jq/audit.json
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

CLONE_ROOT = Path("/tmp/wave38_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / "wave38-prolog-functional-rtl-jq"
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

WAVE_NAME = "wave38-prolog-functional-rtl-jq"
SCHEMA_NAME = "lm.exe/wave38-prolog-functional-rtl-jq/v1"
VERIFIER_EXEC_KIND = "wave38_exec_json"
VERIFIER_BUGFIX_KIND = "wave38_native_bugfix"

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

CORE_LANGUAGES = (
    "prolog",
    "forth",
    "ocaml",
    "erlang",
    "verilog",
    "jq",
)

ALL_LANGUAGES = (
    "prolog",
    "forth",
    "ocaml",
    "erlang",
    "verilog",
    "jq",
    "haskell",
)

LANG_TRACK: dict[str, str] = {
    "prolog": "wave38-prolog-logic",
    "forth": "wave38-forth-stack",
    "ocaml": "wave38-ocaml-functional",
    "erlang": "wave38-erlang-concurrent",
    "verilog": "wave38-verilog-rtl",
    "jq": "wave38-jq-transforms",
    "haskell": "wave38-haskell-functional",
}

ALL_TRACKS = tuple(LANG_TRACK[lang] for lang in ALL_LANGUAGES)

LANG_DISPLAY: dict[str, str] = {
    "prolog": "SWI-Prolog",
    "forth": "Forth (Gforth)",
    "ocaml": "OCaml",
    "erlang": "Erlang/OTP",
    "verilog": "Verilog RTL (Icarus Verilog)",
    "jq": "jq",
    "haskell": "Haskell (GHC / runghc)",
}

LANG_FENCE: dict[str, str] = {
    "prolog": "prolog",
    "forth": "forth",
    "ocaml": "ocaml",
    "erlang": "erlang",
    "verilog": "verilog",
    "jq": "jq",
    "haskell": "haskell",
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

LANG_EXEC_SYSTEM_PROMPTS: dict[str, str] = {
    "prolog": (
        "You are a precise SWI-Prolog execution engine. Carefully read all provided verbatim "
        "open-source Prolog modules (DCGs, CLP(FD) constraint models, unification/meta-interpreters, "
        "graph/search planners, and file I/O predicates), workspace input files, and the exact "
        "goal invocation. Trace unification, backtracking, constraint propagation, cuts, and "
        "file I/O side effects accurately, and return ONLY the exact flat semantic JSON object "
        "inside a ```json ... ``` code block matching every requested key, type, and ordering."
    ),
    "forth": (
        "You are a precise ANS Forth / Gforth stack-machine execution engine. Carefully read all "
        "provided verbatim open-source Forth source files, workspace input files, and the exact "
        "Gforth invocation. Trace data-stack and return-stack transitions, DO/LOOP bounds, "
        "CREATE/DOES> defining words, memory/buffer mutations, fixed-point formatting, and file "
        "I/O accurately, and return ONLY the exact flat semantic JSON object inside a ```json ... ``` "
        "code block matching every requested key, type, and ordering."
    ),
    "ocaml": (
        "You are a precise OCaml execution engine. Carefully read all provided verbatim open-source "
        "OCaml modules, workspace input files, and the exact driver invocation. Trace algebraic data "
        "types, pattern matching, closures, mutable refs/arrays/hashtables, exceptions, and file I/O "
        "accurately, and return ONLY the exact flat semantic JSON object inside a ```json ... ``` "
        "code block matching every requested key, type, and ordering."
    ),
    "erlang": (
        "You are a precise Erlang/OTP execution engine. Carefully read all provided verbatim "
        "open-source Erlang modules, workspace input files, and the exact escript invocation. "
        "Trace binary bit-syntax matching, process message passing, ETS tables, tail recursion, "
        "and file I/O accurately, and return ONLY the exact flat semantic JSON object inside a "
        "```json ... ``` code block matching every requested key, type, and ordering."
    ),
    "verilog": (
        "You are a precise cycle-accurate Verilog RTL simulation engine (Icarus Verilog / vvp). "
        "Carefully read all provided verbatim open-source synthesizable Verilog modules and the "
        "testbench stimulus. Trace every clock edge, synchronous/asynchronous reset, blocking vs "
        "non-blocking assignment, FSM transition, FIFO/CRC/ALU/UART/SPI/I2C/arbiter state update, "
        "and bit-width truncation accurately, and return ONLY the exact flat semantic JSON object "
        "inside a ```json ... ``` code block matching every requested key, type, and ordering."
    ),
    "jq": (
        "You are a precise jq query and JSON-transformation execution engine. Carefully read all "
        "provided verbatim open-source jq library modules, driver filter, and input JSON documents. "
        "Trace generator streams, pipe composition, recursive walks, reduce/foreach accumulators, "
        "path updates, and error handling accurately, and return ONLY the exact flat semantic JSON "
        "object inside a ```json ... ``` code block matching every requested key, type, and ordering."
    ),
    "haskell": (
        "You are a precise Haskell execution engine. Carefully read all provided verbatim open-source "
        "Haskell modules, workspace input files, and the exact driver invocation. Trace pure "
        "functional evaluation, pattern matching, monadic/applicative combinators, and file I/O "
        "accurately, and return ONLY the exact flat semantic JSON object inside a ```json ... ``` "
        "code block matching every requested key, type, and ordering."
    ),
}

LANG_BUGFIX_SYSTEM_PROMPTS: dict[str, str] = {
    "prolog": (
        "You are an expert SWI-Prolog engineer debugging real open-source Prolog modules. Analyze "
        "the buggy source file, supporting modules, test driver, and failing native `swipl` output. "
        "Identify the localized unification, DCG, CLP(FD), cut/backtracking, arithmetic, or I/O "
        "defect and return ONLY the requested repair (either the complete repaired module inside a "
        "single ```prolog ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "forth": (
        "You are an expert ANS Forth / Gforth engineer debugging real open-source Forth libraries. "
        "Analyze the buggy source file, supporting files, test driver, and failing native `gforth` "
        "output. Identify the localized stack-effect, loop-bound, memory-offset, defining-word, or "
        "formatting defect and return ONLY the requested repair (either the complete repaired module "
        "inside a single ```forth ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "ocaml": (
        "You are an expert OCaml engineer debugging real open-source OCaml modules. Analyze the "
        "buggy source file, supporting modules, test driver, and failing native `ocamlc`/`ocaml` "
        "output. Identify the localized pattern-matching, state-mutation, recursion, or edge-case "
        "defect and return ONLY the requested repair (either the complete repaired module inside a "
        "single ```ocaml ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "erlang": (
        "You are an expert Erlang/OTP engineer debugging real open-source Erlang modules. Analyze "
        "the buggy source file, supporting modules, test driver, and failing native `erlc`/`escript` "
        "output. Identify the localized bit-syntax, pattern-matching, message-protocol, ETS, or "
        "recursion defect and return ONLY the requested repair (either the complete repaired module "
        "inside a single ```erlang ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "verilog": (
        "You are an expert digital hardware and Verilog RTL engineer debugging real open-source "
        "synthesizable Verilog modules. Analyze the buggy RTL module, supporting files, testbench, "
        "and failing native `iverilog`/`vvp` simulation output. Identify the localized FSM, FIFO "
        "pointer/flag, CRC polynomial/shift, UART/SPI/I2C timing, arbiter priority, ALU, or reset "
        "defect and return ONLY the requested repair (either the complete repaired module inside a "
        "single ```verilog ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "jq": (
        "You are an expert jq engineer debugging real open-source jq library modules. Analyze the "
        "buggy `.jq` module, test driver, input JSON, and failing native `jq` output. Identify the "
        "localized recursion, reduce/foreach state, path/pointer escaping, patch operation, or "
        "edge-case defect and return ONLY the requested repair (either the complete repaired module "
        "inside a single ```jq ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
    ),
    "haskell": (
        "You are an expert Haskell engineer debugging real open-source Haskell modules. Analyze "
        "the buggy source file, supporting modules, test driver, and failing native `runghc` "
        "output. Identify the localized recursion, pattern-matching, combinator, or edge-case "
        "defect and return ONLY the requested repair (either the complete repaired module inside a "
        "single ```haskell ... ``` code block or a JSON edit patch inside ```json ... ``` as instructed)."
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
_VVP_FINISH_LINE_RE = re.compile(r"^.*:\d+:\s+\$finish called at .*$")


def _fence_ticks(content: str) -> str:
    max_run = 0
    for m in re.finditer(r"`+", content):
        max_run = max(max_run, len(m.group(0)))
    return "`" * max(3, max_run + 1) if max_run >= 3 else "```"


def json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _base_env() -> dict[str, str]:
    """Build deterministic sandbox environment with defensive local toolchain PATH."""
    env = dict(os.environ)
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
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
        "pack.pl",
        "README.md",
        "README.rst",
        "README",
    ]
    for name in candidates:
        p = repo_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:5000]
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
            or "license(mit)" in low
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
        if '"license": "mit"' in low or ("mit" in low and "license" in low):
            return "MIT"
    return "UNKNOWN"


_REPO_META_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_REPO_LOCK = threading.Lock()


def ensure_oss_repo(
    lang: str,
    repo: str,
    *,
    timeout_s: int = 60,
    fallback_license: str | None = None,
) -> tuple[Path, dict[str, str]]:
    """Shallow-clone `repo` into `/tmp/wave38_oss_repos/<lang>/<slug>` and verify license."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / lang / slug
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

        key = (lang, repo)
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
    lang: str, repo: str, rel_path: str, *, fallback_license: str | None = None
) -> str:
    rdir, _ = ensure_oss_repo(lang, repo, fallback_license=fallback_license)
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
    """Scan EVERY JSONL under `runs/` (excluding Wave 38 itself) by BOTH repo slug AND commit SHA."""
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
        "prolog": {"prolog", "swipl", "pl", "pro"},
        "forth": {"forth", "gforth", "fs", "fth", "4th"},
        "ocaml": {"ocaml", "ml", "mli"},
        "erlang": {"erlang", "erl", "hrl"},
        "verilog": {"verilog", "systemverilog", "sv", "v", "vh", "hdl"},
        "jq": {"jq"},
        "haskell": {"haskell", "hs"},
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
# (SWI-Prolog, Gforth, OCaml, Erlang, Icarus Verilog/vvp, jq, Haskell)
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


def _clean_vvp_stdout(raw: str) -> str:
    lines = [
        ln for ln in raw.splitlines()
        if not _VVP_FINISH_LINE_RE.match(ln.strip())
    ]
    return "\n".join(lines).strip()


def _format_invocation(language: str, run_config: dict[str, Any]) -> str:
    if run_config.get("display_cmd"):
        return str(run_config["display_cmd"])
    entry = str(run_config.get("entry") or "")
    args = [str(a) for a in (run_config.get("args") or [])]
    if language == "prolog":
        goal = str(run_config.get("goal") or "main")
        return f"swipl -q -f none -s {entry or 'driver.pl'} -g \"({goal} -> halt(0) ; halt(1))\" -t \"halt(1)\""
    if language == "forth":
        gargs = [str(a) for a in (run_config.get("gforth_args") or [])]
        return " ".join(["gforth", *gargs, entry or "driver.fs", *args])
    if language == "ocaml":
        mode = str(run_config.get("ocaml_mode") or "ocamlc")
        if mode == "ocamlc":
            srcs = list(run_config.get("compile_sources") or [entry or "driver.ml"])
            libs = list(run_config.get("libs") or [])
            return " ".join(["ocamlc", "-w", "-a", *libs, *srcs, "-o", "bin", "&&", "./bin", *args])
        return " ".join(["ocaml", "-w", "-a", entry or "driver.ml", *args])
    if language == "erlang":
        erls = list(run_config.get("compile_erls") or [])
        prefix = f"erlc {' '.join(erls)} && " if erls else ""
        return f"{prefix}escript {entry or 'driver.escript'}"
    if language == "verilog":
        std = str(run_config.get("iverilog_std") or "2012")
        srcs = list(run_config.get("verilog_sources") or [entry or "tb.v"])
        flags = list(run_config.get("iverilog_flags") or [])
        return " ".join(["iverilog", f"-g{std}", *flags, "-o", "sim.vvp", *srcs, "&&", "vvp", "sim.vvp"])
    if language == "jq":
        lib_dirs = list(run_config.get("jq_lib_dirs") or ["."])
        jq_flags = list(run_config.get("jq_flags") or ["-c"])
        inp = str(run_config.get("input_file") or "")
        parts = ["jq"]
        for d in lib_dirs:
            parts.extend(["-L", d])
        parts.extend(jq_flags)
        if run_config.get("jq_expr"):
            parts.append(repr(str(run_config["jq_expr"])))
        else:
            parts.extend(["-f", entry or "driver.jq"])
        if inp:
            parts.append(inp)
        elif "-n" not in jq_flags and "--null-input" not in jq_flags:
            parts.append("< stdin")
        return " ".join(parts)
    if language == "haskell":
        inc_dirs = list(run_config.get("include_dirs") or ["."])
        inc_str = " ".join(f"-i{d}" for d in inc_dirs)
        return " ".join(["runghc", inc_str, entry or "Main.hs", *args]).strip()
    return " ".join([language, entry, *args])


def run_native_workspace(
    language: str,
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Compile and execute a multi-file workspace natively in an isolated temp dir."""
    timeout_s = int(run_config.get("timeout_s", 20))
    args = [str(a) for a in (run_config.get("args") or [])]
    stdin_text = run_config.get("stdin")
    watch_files = list(run_config.get("watch_files") or [])
    extra_env = dict(run_config.get("env") or {})

    env = _base_env()
    env.update({str(k): str(v) for k, v in extra_env.items()})

    with tempfile.TemporaryDirectory(prefix=f"wave38_{language}_") as td:
        wdir = Path(td)
        _safe_write_workspace(wdir, workspace_files)

        compile_ok = True
        compile_err = ""
        cmd: list[str]

        if language == "prolog":
            entry = str(run_config.get("entry") or "driver.pl")
            goal = str(run_config.get("goal") or "main")
            extra_flags = [str(f) for f in (run_config.get("swipl_flags") or [])]
            cmd = [
                "swipl",
                "-q",
                "-f",
                "none",
                *extra_flags,
                "-s",
                entry,
                "-g",
                f"({goal} -> halt(0) ; halt(1))",
                "-t",
                "halt(1)",
            ]
            if args:
                cmd.extend(["--", *args])

        elif language == "forth":
            entry = str(run_config.get("entry") or "driver.fs")
            gforth_args = [str(a) for a in (run_config.get("gforth_args") or [])]
            cmd = ["gforth", *gforth_args, entry, *args]

        elif language == "ocaml":
            entry = str(run_config.get("entry") or "driver.ml")
            mode = str(run_config.get("ocaml_mode") or "ocamlc")
            if mode == "ocamlc":
                sources = list(run_config.get("compile_sources") or [entry])
                libs = list(run_config.get("libs") or [])
                inc_dirs = list(run_config.get("include_dirs") or [])
                inc_flags: list[str] = []
                for idir in inc_dirs:
                    inc_flags.extend(["-I", idir])
                bin_path = wdir / "__wave38_ml_bin"
                ccmd = ["ocamlc", "-w", "-a", *inc_flags, *libs, *sources, "-o", str(bin_path)]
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
                        "error": (
                            "ocamlc timed out"
                            if timed_out
                            else f"ocamlc failed: {(cerr or cout).strip()[:500]}"
                        ),
                    }
                cmd = [str(bin_path), *args]
            else:
                cmd = ["ocaml", "-w", "-a", entry, *args]

        elif language == "erlang":
            compile_erls = list(run_config.get("compile_erls") or [])
            include_dirs = list(run_config.get("include_dirs") or ["."])
            ebin_dir = str(run_config.get("ebin_dir") or ".")
            if compile_erls:
                (wdir / ebin_dir).mkdir(parents=True, exist_ok=True)
                inc_args: list[str] = []
                for idir in include_dirs:
                    inc_args.extend(["-I", idir])
                c_cmd = ["erlc", "-o", ebin_dir, *inc_args, *compile_erls]
                rc, cout, cerr, timed_out = _run_cmd_isolated(
                    c_cmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 25)
                )
                if timed_out or rc != 0:
                    return {
                        "compile_ok": False,
                        "returncode": rc,
                        "stdout": cout,
                        "stderr": cerr,
                        "final_files": {},
                        "error": (
                            "erlc timed out"
                            if timed_out
                            else f"erlc failed: {(cout + ' ' + cerr).strip()[:500]}"
                        ),
                    }
            entry = str(run_config.get("entry") or "driver.escript")
            cmd = ["escript", entry, *args]

        elif language == "verilog":
            std = str(run_config.get("iverilog_std") or "2012")
            sources = list(run_config.get("verilog_sources") or [run_config.get("entry") or "tb.v"])
            inc_dirs = list(run_config.get("include_dirs") or ["."])
            extra_flags = [str(f) for f in (run_config.get("iverilog_flags") or [])]
            vvp_path = wdir / "__wave38_sim.vvp"
            icmd = ["iverilog", f"-g{std}"]
            for idir in inc_dirs:
                icmd.extend(["-I", str(wdir / idir)])
            icmd.extend(extra_flags)
            icmd.extend(["-o", str(vvp_path)])
            icmd.extend(str(wdir / s) for s in sources)
            rc, cout, cerr, timed_out = _run_cmd_isolated(
                icmd, cwd=wdir, env=env, timeout_s=max(timeout_s, 20)
            )
            if timed_out or rc != 0:
                return {
                    "compile_ok": False,
                    "returncode": rc,
                    "stdout": cout,
                    "stderr": cerr,
                    "final_files": {},
                    "error": (
                        "iverilog timed out"
                        if timed_out
                        else f"iverilog failed: {(cerr or cout).strip()[:500]}"
                    ),
                }
            cmd = ["vvp", str(vvp_path), *args]

        elif language == "jq":
            lib_dirs = list(run_config.get("jq_lib_dirs") or ["."])
            jq_flags = [str(f) for f in (run_config.get("jq_flags") or ["-c"])]
            entry = str(run_config.get("entry") or "driver.jq")
            jq_expr = run_config.get("jq_expr")
            input_file = run_config.get("input_file")
            cmd = ["jq"]
            for d in lib_dirs:
                cmd.extend(["-L", str(wdir / d)])
            cmd.extend(jq_flags)
            if jq_expr is not None:
                cmd.append(str(jq_expr))
            else:
                cmd.extend(["-f", str(wdir / entry)])
            if input_file:
                cmd.append(str(wdir / str(input_file)))

        elif language == "haskell":
            entry = str(run_config.get("entry") or "Main.hs")
            inc_dirs = list(run_config.get("include_dirs") or ["."])
            ghc_flags = [str(f) for f in (run_config.get("ghc_flags") or [])]
            cmd = [
                "runghc",
                "--ghc-arg=-fno-warn-missed-extra-shared-lib",
                *[f"-i{d}" for d in inc_dirs],
                *ghc_flags,
                entry,
                *args,
            ]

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

        if language == "verilog":
            stdout = _clean_vvp_stdout(stdout)

        stderr_low = stderr.lower()
        if language == "prolog":
            if (
                rc != 0
                and "ERROR:" in stderr
                and any(
                    tok in stderr
                    for tok in (
                        "Syntax error",
                        "source_sink",
                        "No permission",
                        "Undefined procedure",
                    )
                )
                and not stdout.strip()
            ):
                compile_ok = False
                compile_err = stderr.strip()[:400]
        elif language == "forth":
            if (
                rc != 0
                and ("Undefined word" in stderr or "syntax" in stderr_low)
                and not stdout.strip()
            ):
                compile_ok = False
                compile_err = stderr.strip()[:400]
        elif language == "ocaml" and str(run_config.get("ocaml_mode") or "ocamlc") != "ocamlc":
            if rc != 0 and ("Error:" in stderr or rc == 125) and "Exception:" not in stderr:
                compile_ok = False
                compile_err = stderr.strip()[:400]
        elif language == "jq":
            if rc != 0 and ("jq: error: syntax error" in stderr_low or "compile error" in stderr_low):
                compile_ok = False
                compile_err = stderr.strip()[:400]
        elif language == "haskell":
            if rc != 0 and ("error:" in stderr_low or "parse error" in stderr_low) and not stdout.strip():
                compile_ok = False
                compile_err = stderr.strip()[:400]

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
        ".pl": "prolog",
        ".pro": "prolog",
        ".fs": "forth",
        ".fth": "forth",
        ".4th": "forth",
        ".fr": "forth",
        ".ml": "ocaml",
        ".mli": "ocaml",
        ".erl": "erlang",
        ".hrl": "erlang",
        ".escript": "erlang",
        ".v": "verilog",
        ".sv": "verilog",
        ".vh": "verilog",
        ".svh": "verilog",
        ".jq": "jq",
        ".hs": "haskell",
        ".json": "json",
        ".jsonl": "json",
        ".csv": "csv",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".xml": "xml",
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
    language: str,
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
) -> dict[str, Any]:
    """Build a natively verified `wave38_exec_json` row with clean text-only gold."""
    assert language not in BANNED_ALIEN_LANGS, f"Banned AlienLangBench lang: {language}"
    assert language in ALL_LANGUAGES, f"Unknown Wave 38 language: {language}"
    track = LANG_TRACK[language]
    _, rmeta = ensure_oss_repo(language, oss_repo, fallback_license=fallback_license)

    res = run_native_workspace(language, workspace_files, run_config)
    if not res["compile_ok"] or res["returncode"] != 0:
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

    intro = (
        f"Execute the following {LANG_DISPLAY[language]} program built verbatim "
        f"on real open-source repository `{oss_repo}` (license: {rmeta['oss_license']}). "
        f"Trace every computation, state transition, and I/O side effect precisely."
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
        "family": f"wave38_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{track}::{language}::{oss_repo.lower()}",
        "messages": [
            {"role": "system", "content": LANG_EXEC_SYSTEM_PROMPTS[language]},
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
    language: str,
    oss_repo: str,
    oss_files: list[str],
    clean_workspace_files: dict[str, str],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    run_config: dict[str, Any],
    pass_marker: str = "WAVE38_PASS",
    initial_input_files: list[str] | None = None,
    subtopic: str = "",
    fallback_license: str | None = None,
    require_buggy_compile_ok: bool = True,
    repair_mode: str = "auto",
) -> dict[str, Any]:
    """Build a natively verified `wave38_native_bugfix` row with clean text-only gold."""
    assert language not in BANNED_ALIEN_LANGS, f"Banned AlienLangBench lang: {language}"
    assert language in ALL_LANGUAGES, f"Unknown Wave 38 language: {language}"
    track = LANG_TRACK[language]
    _, rmeta = ensure_oss_repo(language, oss_repo, fallback_license=fallback_license)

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
            f"stdout={clean_res['stdout'][:400]}\nstderr={clean_res['stderr'][:400]}\nerr={clean_res['error']}"
        )

    # 2. Verify buggy workspace FAILS native test suite
    buggy_res = run_native_workspace(language, buggy_workspace, run_config)
    if require_buggy_compile_ok and not buggy_res["compile_ok"]:
        raise RuntimeError(
            f"[{task_id}] Buggy workspace failed to compile/parse (want semantic bug): "
            f"{buggy_res['error']}"
        )
    if (
        buggy_res["returncode"] == 0
        and pass_marker in buggy_res["stdout"]
        and buggy_res["final_files"] == clean_res["final_files"]
    ):
        raise RuntimeError(f"[{task_id}] Buggy workspace unexpectedly PASSED tests!")

    failing_output = (buggy_res["stdout"] + "\n" + buggy_res["stderr"]).strip()
    if len(failing_output) > 1600:
        failing_output = failing_output[:1600] + "\n...[truncated]"

    fence = LANG_FENCE[language]
    if mode == "full_file":
        clean_body = clean_src.rstrip("\n")
        ticks = _fence_ticks(clean_body)
        assistant_text = f"{ticks}{fence}\n{clean_body}\n{ticks}"
        repair_instruction = (
            f"Repair the semantic defect in `{bug_file}` so that all native tests pass "
            f"(printing `{pass_marker}` and exiting with code 0). "
            f"Return ONLY the complete repaired source code of `{bug_file}` inside a "
            f"```{fence} ... ``` code block (or a JSON patch `{{\"edits\": [...]}}` targeting `{bug_file}`)."
        )
    elif mode == "json_patch":
        patch_obj = {"edits": [{"file": bug_file, "old": bug_new, "new": bug_old}]}
        patch_json = json_compact(patch_obj)
        ticks = _fence_ticks(patch_json)
        assistant_text = f"{ticks}json\n{patch_json}\n{ticks}"
        repair_instruction = (
            f"Repair the semantic defect in `{bug_file}` so that all native tests pass "
            f"(printing `{pass_marker}` and exiting with code 0). "
            f"Return ONLY a valid JSON patch inside a ```json ... ``` code block with schema "
            f"`{{\"edits\": [{{\"file\": \"{bug_file}\", \"old\": \"<exact_buggy_snippet>\", "
            f"\"new\": \"<exact_fixed_snippet>\"}}]}}`. Do NOT modify test driver files."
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
        f"The following {LANG_DISPLAY[language]} module `{bug_file}` (from real open-source "
        f"repository `{oss_repo}`, license: {rmeta['oss_license']}) has a localized semantic "
        f"defect that causes the native test suite to fail.\n\n"
        f"{_format_files_block(code_files, fence, heading='### Workspace Files')}"
    ]
    if input_files:
        sections.append(
            _format_files_block(input_files, "text", heading="### Initial Workspace Input Files")
        )
    sections.append(
        f"### Failing Native Test Command & Output (exit code {buggy_res['returncode']})\n"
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
        "family": f"wave38_{language}_{oss_repo.lower().replace('/', '_')}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "split_component": f"{track}::{language}::{oss_repo.lower()}",
        "messages": [
            {"role": "system", "content": LANG_BUGFIX_SYSTEM_PROMPTS[language]},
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
            "expected_stdout": clean_res["stdout"].strip(),
            "expected_final_files": clean_res["final_files"],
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


# ---------------------------------------------------------------------------
# Unified Verifier (`verify_wave38_prediction`) — PolyglotExecLoopEnv Compatible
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


def verify_wave38_prediction(
    row: dict[str, Any], pred_text: str | None = None
) -> dict[str, Any]:
    """Verify a Wave 38 prediction (`wave38_exec_json` or `wave38_native_bugfix`)."""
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

        run_cfg = verifier.get("run_config") or {}
        res = run_native_workspace(language, ws, run_cfg)
        pass_marker = str(verifier.get("pass_marker") or "WAVE38_PASS")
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
                err_msg = res["error"] or res["stderr"].strip()[:350]
            elif res["returncode"] != 0:
                err_msg = (
                    f"Tests failed (rc={res['returncode']}): "
                    f"{(res['stdout'] + ' ' + res['stderr']).strip()[:350]}"
                )
            elif not stdout_ok:
                err_msg = (
                    f"Stdout mismatch: got={got_stdout[:180]!r} "
                    f"expected={expected_stdout[:180]!r}"
                )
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
        "error": f"Unknown Wave 38 verifier kind: {kind!r}",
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
            corrupted["__wave38_wrong__"] = True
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
                if "<thinking>" in txt.lower() or "</thinking>" in txt.lower():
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
                        raise ValueError("synthetic thinking block forbidden in Wave 38")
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
    """Collect rows across all Wave 38 per-language spec modules with fault-tolerant capture."""
    from wave38_specs_prolog import build_prolog_rows
    from wave38_specs_forth import build_forth_rows
    from wave38_specs_ocaml import build_ocaml_rows
    from wave38_specs_erlang import build_erlang_rows
    from wave38_specs_verilog import build_verilog_rows
    from wave38_specs_jq import build_jq_rows
    from wave38_specs_haskell import build_haskell_rows

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    builders: tuple[tuple[str, Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]]], ...] = (
        ("prolog", build_prolog_rows),
        ("forth", build_forth_rows),
        ("ocaml", build_ocaml_rows),
        ("erlang", build_erlang_rows),
        ("verilog", build_verilog_rows),
        ("jq", build_jq_rows),
        ("haskell", build_haskell_rows),
    )

    for label, builder in builders:
        print(f"[wave38] Building {label}...", flush=True)
        try:
            tr, ev, errs = builder()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave38]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
            for e in errs:
                print(f"[wave38]     WARN {e['task_id']}: {e['error'][:200]}", flush=True)
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave38]   ERROR {label} builder failed cleanly: {exc}", flush=True)

    return train_rows, eval_rows, errors


def cleanup_temp_clones() -> None:
    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT, ignore_errors=True)
    for p in Path("/tmp").glob("wave38*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _verify_one_row(row: dict[str, Any]) -> tuple[str, bool, str, bool]:
    g_res = verify_wave38_prediction(row)
    neg_pred = _make_negative_prediction(row)
    n_res = verify_wave38_prediction(row, neg_pred)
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
    w38_all_repos = train_repos | eval_repos

    train_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in train_rows} - {""}
    eval_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in eval_rows} - {""}
    w38_all_commits = train_commits | eval_commits

    internal_repo_overlap = sorted(train_repos & eval_repos)
    internal_commit_overlap = sorted(train_commits & eval_commits)
    ext_eval_repo_overlap = sorted(w38_all_repos & eval_runs_repos)
    ext_all_repo_overlap = sorted(w38_all_repos & all_runs_repos)
    ext_eval_commit_overlap = sorted(w38_all_commits & eval_runs_commits)
    ext_all_commit_overlap = sorted(w38_all_commits & all_runs_commits)

    # Cross-language / cross-track repo overlap check
    repos_by_lang_tmp: dict[str, set[str]] = {l: set() for l in ALL_LANGUAGES}
    for r in all_rows:
        repos_by_lang_tmp.setdefault(r["language"], set()).add(norm_repo(r["metadata"]["oss_repo"]))
    cross_lang_overlap: list[str] = []
    l_list = list(ALL_LANGUAGES)
    for i in range(len(l_list)):
        for j in range(i + 1, len(l_list)):
            inter = sorted(repos_by_lang_tmp[l_list[i]] & repos_by_lang_tmp[l_list[j]])
            for rep in inter:
                cross_lang_overlap.append(f"{rep}:{l_list[i]}<->{l_list[j]}")

    # Strict AlienLangBench exclusion check & license check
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
        f"[wave38] Auditing {len(all_rows)} rows (100% gold replay + 100% negative rejection, workers={workers})...",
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
        print("[wave38] Running TmlV0Renderer 65K tokenization dry-run (effort=0.0)...", flush=True)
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
        or cross_lang_overlap
        or ext_eval_repo_overlap
        or ext_all_repo_overlap
        or ext_eval_commit_overlap
        or ext_all_commit_overlap
        or alien_hits
    )

    passed = (
        len(train_rows) >= 164
        and len(eval_rows) >= 36
        and len(w38_all_repos) >= 40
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
            "total_unique_count": len(w38_all_repos),
            "train_count": len(train_repos),
            "eval_count": len(eval_repos),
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
            "cross_language_repo_overlap": cross_lang_overlap,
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
        f"[wave38] DONE passed={passed} zero_leaks={zero_leaks} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | "
        f"repos={len(w38_all_repos)} (tr={len(train_repos)}, ev={len(eval_repos)}) | "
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
        help="Delete /tmp/wave38_oss_repos BEFORE verification to prove 100% self-containment.",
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
