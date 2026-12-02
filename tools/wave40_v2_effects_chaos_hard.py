#!/usr/bin/env python3
"""Wave 40: Real-OSS Capture v2 Multi-Effect, Chaos Counterfactuals & Hard Bottleneck Paradigms.

Two complementary 100% real permissive-OSS tracks (MIT / Apache-2.0 / BSD-2-Clause /
BSD-3-Clause / ISC / Unlicense — ZERO GPL/LGPL/AGPL, ZERO synthetic toy programs):

  - Track A (`wave40-v2-os-effects-chaos`):
      Real unmodified OSS CLIs & libraries across Python, Go, Rust, C, Node/JS, Ruby,
      and PHP captured via `training/tinker_multilang/capture_v2.py`
      (`capture_happy_and_chaos_pair`, `capture_unmodified_program`, `UnifiedHostV2Router`,
      `grade_v2_episode`, `compile_det_shim`, `FaultInjector`, `build_causal_dag`):
        * Subprocess spawning (`proc.exec`, including parent-spawning-child-script workflows)
        * Live SQLite DB migrations, transactions, and constraint rollbacks (`db.query`/`db.exec`)
        * Atomic temp-write-then-rename (`fs.rename`), `fs.stat`, `fs.chmod`, `fs.lock`
        * Binary codecs/packing (`fs.readBytes`/`fs.writeBytes`) & deterministic
          `time.now`/`rand.bytes` via `LD_PRELOAD=tinker_det_shim.so`
        * Loopback HTTP fixture requests with HTTP 503 retry counterfactuals
        * Automatic linked Happy + Chaos counterfactual pairs (`pair_id`)
  - Track B (`wave40-hard-paradigms-scale`):
      Real unmodified OSS repositories targeting the hardest paradigms & scale regimes:
        * SWI-Prolog (`prolog`) — unification, backtracking, DCGs, schema/LSP/build/SQL logic
        * Forth (`forth`) — stack manipulation, string stacks, interpretive semantics, benchmarks
        * OCaml (`ocaml`) — algebraic types, pattern matching, interpreters, streaming codecs
        * Erlang (`erlang`) — processes/concurrency, binary bit-syntax matching, parsers
        * Verilog RTL (`verilog`) — multi-cycle FSMs, SPI/UART/QSPI pipelines (`iverilog`/`vvp`)
        * Hard multi-stage `jq` + multi-join SQLite (`jq`, `sqlite`)
      Includes both `wave40_exec_json` and `wave40_native_bugfix` (`PolyglotExecLoopEnv`-compatible).

Strict guarantees:
  - ZERO overlap with ALL existing `runs/**/*.jsonl` by BOTH repo slug AND git commit SHA
  - ZERO AlienLangBench v1 languages (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`,
    `stackflux`, `termrule`, `gridflow`)
  - Strict train/eval repo disjointness AND cross-track repo disjointness (`zero_leaks: true`)
  - Always-on native runtime tracing at harvest time: EVERY SINGLE row is born with a
    genuine, non-leaky `mechanistic_trace` captured natively during execution (ZERO boilerplate stubs)
  - Clean SFT hygiene (`[{"type": "text", "text": ...}]`, `synthetic_thinking_rows: 0`)
    audited via `TmlV0Renderer` 65K dry-run (`max_prompt_tokens <= 12,000`, `max_total_tokens <= 65,536`)
  - 100% live gold pass & 100% negative rejection AFTER deleting `/tmp/wave40*` clones

Outputs:
  - runs/wave40-v2-effects-chaos-hard/train.jsonl
  - runs/wave40-v2-effects-chaos-hard/eval.jsonl
  - runs/wave40-v2-effects-chaos-hard/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _bootstrap_toolchain_path() -> None:
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    cur = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    os.environ["PATH"] = os.pathsep.join(merged)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


_bootstrap_toolchain_path()

from tinker_multilang.capture_v2 import (  # noqa: E402
    CaptureV2Result,
    UnifiedHostV2Router,
    _FaultAwareHttpProxy,
    _apply_os_level_faults,
    _capture_native_runtime_trace,
    _load_enrich_traces_module,
    _norm_rel_path,
    _resolve_within_dir,
    capture_happy_and_chaos_pair,
    capture_unmodified_program,
    grade_v2_episode,
)
from tinker_multilang.causal_dag import (  # noqa: E402
    build_causal_dag,
    grade_causal_effect_trace,
)
from tinker_multilang.effects_v2 import (  # noqa: E402
    FaultInjector,
    SqliteDbHost,
    compile_det_shim,
)

CLONE_ROOT = Path("/tmp/wave40_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / "wave40-v2-effects-chaos-hard"
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

WAVE_NAME = "wave40-v2-effects-chaos-hard"
SCHEMA_NAME = "lm.exe/wave40-v2-effects-chaos-hard/v1"

TRACK_A = "wave40-v2-os-effects-chaos"
TRACK_B = "wave40-hard-paradigms-scale"
ALL_TRACKS = (TRACK_A, TRACK_B)

VERIFIER_V2_CAPTURE_KIND = "wave40_v2_capture"
VERIFIER_EXEC_KIND = "wave40_exec_json"
VERIFIER_BUGFIX_KIND = "wave40_native_bugfix"
ALL_VERIFIER_KINDS = (
    VERIFIER_V2_CAPTURE_KIND,
    VERIFIER_EXEC_KIND,
    VERIFIER_BUGFIX_KIND,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS = 12000
MAX_GOLD_CHARS = 8000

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

TRACK_A_LANGUAGES = ("python", "go", "rust", "c", "javascript", "ruby", "php")
TRACK_B_LANGUAGES = ("prolog", "forth", "ocaml", "erlang", "verilog", "jq", "sqlite")
ALL_LANGUAGES = TRACK_A_LANGUAGES + TRACK_B_LANGUAGES

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
})

LANG_DISPLAY: dict[str, str] = {
    "python": "Python 3",
    "go": "Go",
    "rust": "Rust (rustc)",
    "c": "C (GCC)",
    "javascript": "JavaScript (Node.js)",
    "ruby": "Ruby",
    "php": "PHP",
    "prolog": "SWI-Prolog",
    "forth": "Forth (Gforth)",
    "ocaml": "OCaml",
    "erlang": "Erlang/OTP",
    "verilog": "Verilog RTL (Icarus Verilog)",
    "jq": "jq",
    "sqlite": "SQLite 3",
}

LANG_FENCE: dict[str, str] = {
    "python": "python",
    "go": "go",
    "rust": "rust",
    "c": "c",
    "javascript": "javascript",
    "ruby": "ruby",
    "php": "php",
    "prolog": "prolog",
    "forth": "forth",
    "ocaml": "ocaml",
    "erlang": "erlang",
    "verilog": "verilog",
    "jq": "jq",
    "sqlite": "sql",
}

V2_CAPTURE_SYSTEM_PROMPT = (
    "You are a precise zero-modification OS & host-effect execution engine (lm.exe Capture v2). "
    "Carefully read the verbatim open-source repository files, initial workspace files, initial "
    "SQLite database tables (if any), HTTP fixture routes (if any), deterministic virtual clock "
    "and CSPRNG seed, command invocation, and any injected fault rules (in chaos counterfactuals). "
    "Trace every filesystem read/write/rename/chmod/stat/lock, binary byte codec transform, "
    "SQLite transaction/rollback, HTTP request/retry, child subprocess execution (`proc.exec`), "
    "and deterministic clock/RNG call accurately. Return ONLY a single JSON object inside a "
    "```json ... ``` code block containing exact `cli` (`exitCode`, `stdout`, `stderr`), "
    "`effects` (causal host-effect trace), and `worldDelta` (mutated/created/deleted workspace "
    "text files, compact binary `byteLength`/`hex` entries, changed/deleted POSIX modes and "
    "symlinks, and final SQLite tables)."
)

TRACK_B_EXEC_SYSTEM_PROMPTS: dict[str, str] = {
    "prolog": (
        "You are a precise SWI-Prolog execution engine. Carefully read all verbatim open-source "
        "Prolog modules (DCGs, unification, backtracking, meta-predicates, build/schema/protocol "
        "parsers), workspace input files, and the exact driver goal. Trace unification, choicepoints, "
        "cuts, and I/O faithfully, and return ONLY the exact flat semantic JSON object inside a "
        "```json ... ``` code block."
    ),
    "forth": (
        "You are a precise ANS Forth / Gforth stack-machine execution engine. Carefully read all "
        "verbatim open-source Forth files, input files, and the Gforth driver. Trace data-stack and "
        "return-stack transitions, DO/LOOP bounds, buffers, defining words, and string stacks "
        "accurately, and return ONLY the exact flat semantic JSON object inside a ```json ... ``` "
        "code block."
    ),
    "ocaml": (
        "You are a precise OCaml execution engine. Carefully read all verbatim open-source OCaml "
        "modules, workspace inputs, and the exact driver. Trace algebraic data types, pattern "
        "matching, closures, mutable state, and exceptions accurately, and return ONLY the exact "
        "flat semantic JSON object inside a ```json ... ``` code block."
    ),
    "erlang": (
        "You are a precise Erlang/OTP execution engine. Carefully read all verbatim open-source "
        "Erlang modules, workspace inputs, and the escript driver. Trace binary bit-syntax matching, "
        "actor/process message passing, state machines, and recursion accurately, and return ONLY "
        "the exact flat semantic JSON object inside a ```json ... ``` code block."
    ),
    "verilog": (
        "You are a precise cycle-accurate Verilog RTL simulation engine (Icarus Verilog / vvp). "
        "Carefully read all verbatim open-source synthesizable Verilog modules and the testbench "
        "stimulus. Trace every clock edge, reset, non-blocking register update, FSM transition, "
        "and SPI/UART/QSPI serial framing accurately, and return ONLY the exact flat semantic JSON "
        "object inside a ```json ... ``` code block."
    ),
    "jq": (
        "You are a precise multi-stage jq query and JSON-transformation engine. Carefully read all "
        "verbatim open-source jq library modules, driver filter, and input JSON documents. Trace "
        "generator streams, recursive algorithms, reduce/foreach accumulators, and path updates "
        "accurately, and return ONLY the exact flat semantic JSON object inside a ```json ... ``` "
        "code block."
    ),
    "sqlite": (
        "You are a precise SQLite 3 relational query and record-pipeline execution engine. "
        "Carefully read the verbatim open-source SQL schema, seed data, and multi-join / CTE / "
        "window-function / aggregation SQL pipeline. Trace joins, grouping, filtering, sorting, "
        "and NULL semantics accurately, and return ONLY the exact flat semantic JSON object inside "
        "a ```json ... ``` code block."
    ),
}

TRACK_B_BUGFIX_SYSTEM_PROMPTS: dict[str, str] = {
    "prolog": (
        "You are an expert SWI-Prolog engineer debugging real open-source Prolog modules. Analyze "
        "the buggy module, supporting files, test driver, and failing `swipl` output. Repair the "
        "localized unification, DCG, cut/backtracking, or arithmetic defect and return ONLY the "
        "requested repair (complete repaired file in ```prolog ... ``` or JSON patch in ```json ... ```)."
    ),
    "forth": (
        "You are an expert ANS Forth / Gforth engineer debugging real open-source Forth libraries. "
        "Analyze the buggy source file, driver, and failing `gforth` output. Repair the localized "
        "stack-effect, loop-bound, pointer/buffer, or defining-word defect and return ONLY the "
        "requested repair (complete repaired file in ```forth ... ``` or JSON patch in ```json ... ```)."
    ),
    "ocaml": (
        "You are an expert OCaml engineer debugging real open-source OCaml modules. Analyze the "
        "buggy module, supporting files, driver, and failing `ocamlc`/`ocaml` output. Repair the "
        "localized algebraic-type, pattern-matching, state, or recursion defect and return ONLY "
        "the requested repair (complete repaired file in ```ocaml ... ``` or JSON patch in ```json ... ```)."
    ),
    "erlang": (
        "You are an expert Erlang/OTP engineer debugging real open-source Erlang modules. Analyze "
        "the buggy module, headers, driver, and failing `erlc`/`escript` output. Repair the "
        "localized bit-syntax, pattern-matching, process/message, or state-machine defect and "
        "return ONLY the requested repair (complete repaired file in ```erlang ... ``` or JSON patch in ```json ... ```)."
    ),
    "verilog": (
        "You are an expert digital hardware and Verilog RTL engineer debugging real open-source "
        "synthesizable Verilog modules. Analyze the buggy RTL module, testbench, and failing "
        "`iverilog`/`vvp` output. Repair the localized FSM, counter, shift-register, SPI/UART/QSPI, "
        "or reset defect and return ONLY the requested repair (complete repaired file in "
        "```verilog ... ``` or JSON patch in ```json ... ```)."
    ),
    "jq": (
        "You are an expert jq engineer debugging real open-source jq library modules. Analyze the "
        "buggy `.jq` module, driver, input JSON, and failing `jq` output. Repair the localized "
        "recursion, reduce/foreach, or transform defect and return ONLY the requested repair "
        "(complete repaired file in ```jq ... ``` or JSON patch in ```json ... ```)."
    ),
    "sqlite": (
        "You are an expert SQLite 3 database engineer debugging multi-join SQL analytical and "
        "transactional pipelines on real open-source schemas. Analyze the buggy SQL query script, "
        "schema, seed data, and failing `sqlite3` output. Repair the localized join, CTE, window, "
        "or aggregation defect and return ONLY the requested repair (complete repaired SQL file in "
        "```sql ... ``` or JSON patch in ```json ... ```)."
    ),
}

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


def _venv_python() -> str:
    vp = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(vp) if vp.is_file() else sys.executable


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [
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
    env["LANG"] = "C"
    env["TZ"] = "UTC"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GOMAXPROCS"] = "1"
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
        "MIT-LICENSE",
        "MIT-LICENSE.txt",
        "mit-license",
        "mit-license.txt",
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
        txt = p.read_text(encoding="utf-8", errors="ignore")[:8000]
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
            # Allow dual-licensed Apache/MIT crates mentioning GPL only in disclaimers? No, be strict!
            if name.lower().startswith(("licen", "copying")):
                return "COPYLEFT_REJECTED"
        if "apache license" in low and ("2.0" in low or "version 2" in low):
            return "Apache-2.0"
        if "this is free and unencumbered software released into the public domain" in low or "unlicense" in low:
            return "Unlicense"
        if "permission is hereby granted, free of charge" in low or "the mit license" in low or '"license": "mit"' in low:
            return "MIT"
        if (
            "permission to use, copy, modify, and/or distribute this software" in low
            or "permission to use, copy, modify, and distribute this software" in low
            or "isc license" in low
        ):
            return "ISC"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name" in low or "nor the names of" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "bsd 3-clause" in low or "bsd-3-clause" in low:
            return "BSD-3-Clause"
        if "bsd 2-clause" in low or "bsd-2-clause" in low:
            return "BSD-2-Clause"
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
    """Shallow-clone `repo` into `/tmp/wave40_oss_repos/<bucket>/<slug>` and verify permissive license."""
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
    """Scan EVERY JSONL under `runs/` (excluding Wave 40 itself) by BOTH repo slug AND commit SHA."""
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
# Always-On Native Runtime Tracing & Anti-Leak / Anti-Boilerplate Validation
# ---------------------------------------------------------------------------

def capture_native_trace_with_context(
    *,
    files: Mapping[str, str | bytes],
    cmd: Sequence[str],
    language: str,
    env: Mapping[str, str] | None = None,
    initial_db: dict[str, Any] | None = None,
    db_filename: str = "app.db",
    http_routes: list[dict[str, Any]] | dict[tuple[str, str], Any] | None = None,
    http_canonical_origin: str = "http://api.local",
    http_base_url_env: str = "API_BASE_URL",
    fault_rules: list[dict[str, Any]] | None = None,
    compile_cmd: Sequence[str] | None = None,
    leak_strings: Sequence[str] = (),
    timeout_s: float = 15.0,
    stdin: str | None = None,
) -> tuple[str, int, str]:
    """Capture a genuine, non-leaky native runtime trace via capture_v2 + enrich-wave30-39-traces.

    Also supports active loopback HTTP proxy and OS-level fault rules (ENOENT, EACCES,
    DB triggers, proc_nonzero_exit) so chaos variants capture authentic execution traces
    along the exact chaos codepath!
    """
    mod = _load_enrich_traces_module()
    if mod is None:
        return "", 0, "enrich_module_not_found"

    # If no HTTP routes or complex OS faults, delegate directly to capture_v2._capture_native_runtime_trace
    has_dynamic_faults = bool(
        http_routes is not None
        or any(
            r.get("kind") in ("fs_eacces", "db_constraint_error", "proc_nonzero_exit", "http_status_override")
            for r in (fault_rules or [])
        )
    )
    if not has_dynamic_faults:
        trace_files = dict(files)
        for r in fault_rules or []:
            if r.get("kind") == "fs_enoent" and isinstance(r.get("path"), str):
                target = _norm_rel_path(r["path"])
                for k in list(trace_files.keys()):
                    if _norm_rel_path(str(k)) == target:
                        del trace_files[k]
        return _capture_native_runtime_trace(
            files=trace_files,
            cmd=cmd,
            language=language,
            env=env or {},
            initial_db=initial_db,
            db_filename=db_filename,
            compile_cmd=compile_cmd,
            leak_strings=leak_strings,
            timeout_s=timeout_s,
            stdin=stdin,
        )

    # Full proxy + fault-aware native trace capture
    lang = str(language or "").strip().lower()
    text_files: dict[str, str] = {}
    chmod_restore: list[Path] = []
    http_proxy: _FaultAwareHttpProxy | None = None
    try:
        with tempfile.TemporaryDirectory(prefix=f"tinker_w40_trace_{lang}_") as td:
            root = Path(td).resolve()
            wdir = root / "ws"
            meta = root / "meta"
            wdir.mkdir(parents=True, exist_ok=True)
            meta.mkdir(parents=True, exist_ok=True)

            for rel, content in files.items():
                norm = _norm_rel_path(str(rel))
                dest = _resolve_within_dir(wdir, norm)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, (bytes, bytearray)):
                    dest.write_bytes(bytes(content))
                else:
                    s = str(content)
                    dest.write_text(s, encoding="utf-8")
                    text_files[norm] = s

            db_file_path: Path | None = None
            if initial_db is not None:
                db_rel = _norm_rel_path(str(initial_db.get("path") or db_filename))
                db_file_path = _resolve_within_dir(wdir, db_rel)
                db_file_path.parent.mkdir(parents=True, exist_ok=True)
                with SqliteDbHost(initial_db, db_path=db_file_path):
                    pass

            trace_env = mod.build_base_env()
            if db_file_path is not None:
                trace_env["DB_PATH"] = _norm_rel_path(str(initial_db.get("path") or db_filename))
            for k, v in (env or {}).items():
                if k in ("LD_PRELOAD", "TINKER_DET_LOG"):
                    continue
                trace_env[str(k)] = str(v)

            validated_faults = FaultInjector(fault_rules).rules if fault_rules else []
            injector = FaultInjector(validated_faults) if validated_faults else None
            chmod_restore, _ = _apply_os_level_faults(
                wdir, meta, validated_faults, db_file_path=db_file_path, run_env=trace_env
            )
            # Remove unlinked enoent files from text_files too
            for r in validated_faults:
                if r.get("kind") == "fs_enoent" and isinstance(r.get("path"), str):
                    text_files.pop(_norm_rel_path(r["path"]), None)

            if http_routes is not None:
                http_proxy = _FaultAwareHttpProxy(
                    http_routes,
                    canonical_origin=http_canonical_origin,
                    fault_injector=injector,
                )
                for ek, ev in list(trace_env.items()):
                    if http_canonical_origin in ev:
                        trace_env[ek] = ev.replace(http_canonical_origin, http_proxy.base_url)
                if http_base_url_env not in (env or {}):
                    trace_env[http_base_url_env] = http_proxy.base_url

            cmd_list = [str(c) for c in cmd]
            inv_cmd = (
                f"{shlex.join([str(c) for c in compile_cmd])} && {shlex.join(cmd_list)}"
                if compile_cmd
                else shlex.join(cmd_list)
            )

            raw_lines: list[str] = []
            if lang == "python":
                entry = ""
                args: list[str] = []
                if len(cmd_list) >= 2 and "python" in posixpath.basename(cmd_list[0]).lower():
                    idx = 1
                    while idx < len(cmd_list) and cmd_list[idx].startswith("-"):
                        idx += 1
                    if idx < len(cmd_list):
                        entry = cmd_list[idx]
                        args = cmd_list[idx + 1 :]
                if entry:
                    raw_lines = mod._trace_python_workspace(wdir, entry, args, trace_env, timeout_s)
            elif lang == "ruby":
                args = cmd_list[1:] if cmd_list and cmd_list[0] == "ruby" else cmd_list
                raw_lines = mod._trace_ruby_workspace(wdir, args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "php":
                args = cmd_list[1:] if cmd_list and cmd_list[0] == "php" else cmd_list
                raw_lines = mod._trace_php_workspace(wdir, args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "go":
                target = "."
                run_args: list[str] = []
                if len(cmd_list) >= 3 and cmd_list[0] == "go" and cmd_list[1] == "run":
                    target = "." if cmd_list[2].endswith(".go") else cmd_list[2]
                    run_args = cmd_list[3:]
                raw_lines = mod._trace_go_workspace(wdir, target, run_args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "rust":
                raw_lines = mod._trace_rust_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang in ("c", "cpp"):
                raw_lines = mod._trace_c_cpp_workspace(wdir, lang, text_files, inv_cmd, trace_env, timeout_s)
            elif lang in ("javascript", "typescript", "js", "ts"):
                norm_lang = "typescript" if lang in ("typescript", "ts") else "javascript"
                raw_lines = mod._trace_js_ts_workspace(wdir, norm_lang, text_files, inv_cmd, trace_env, timeout_s)
            else:
                return _capture_native_runtime_trace(
                    files=files,
                    cmd=cmd,
                    language=language,
                    env=trace_env,
                    initial_db=initial_db,
                    db_filename=db_filename,
                    compile_cmd=compile_cmd,
                    leak_strings=leak_strings,
                    timeout_s=timeout_s,
                    stdin=stdin,
                )

            txt, cnt = mod.scrub_and_format_events(raw_lines, work_dir=wdir, leak_strings=leak_strings)
            return txt, cnt, ("" if txt else f"empty_proxy_native_trace:{lang}")
    except Exception as exc:
        return "", 0, f"proxy_trace_error:{type(exc).__name__}:{str(exc)[:120]}"
    finally:
        if http_proxy is not None:
            http_proxy.close()
        for p in chmod_restore:
            try:
                os.chmod(str(p), 0o600)
            except OSError:
                pass


def validate_mechanistic_trace(
    trace: str,
    *,
    leak_strings: Sequence[str] = (),
) -> tuple[bool, str]:
    """Verify a mechanistic trace is genuine, non-empty, non-boilerplate, and non-leaky."""
    mod = _load_enrich_traces_module()
    s = str(trace or "").strip()
    if len(s) < 20:
        return False, "empty_or_too_short_trace"
    if mod is not None:
        if mod.is_boilerplate_thinking_stub(s):
            return False, "boilerplate_stub_detected"
        if mod.has_repetition_loop(s):
            return False, "repetition_loop_detected"
        for tok in mod._FORBIDDEN_TRACE_TOKENS:
            if tok and tok in s:
                return False, f"forbidden_tracer_token:{tok}"
    for lk in leak_strings:
        if isinstance(lk, str) and len(lk) >= 28 and lk in s:
            return False, "answer_leak_in_trace"
    return True, ""


# ---------------------------------------------------------------------------
# Compact World Delta Helpers for `wave40_v2_capture`
# ---------------------------------------------------------------------------

def compute_world_delta(
    initial_world: Mapping[str, Any],
    final_world: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute a compact, lossless semantic delta from initial_world -> final_world.

    - Supports text FS creation/modification (`fs`) and deletion (`deletedFs`).
    - Supports compact binary FS creation/modification (`binaryFs` using `byteLength` + `hex`,
      NEVER requiring models to compute arbitrary SHA-256 hashes in-head!) and deletion (`deletedBinaryFs`).
    - Supports POSIX mode updates (`posixFs.modes`), symlink updates (`posixFs.symlinks`),
      and explicit symlink deletions (`posixFs.deletedSymlinks`).
    - Includes final SQLite DB table snapshot (`db`) when present.
    """
    init_fs = initial_world.get("fs") or {}
    fin_fs = final_world.get("fs") or {}
    changed_fs: dict[str, str] = {}
    for k, v in sorted(fin_fs.items()):
        if k not in init_fs or init_fs[k] != v:
            changed_fs[k] = v
    deleted_fs = sorted(k for k in init_fs if k not in fin_fs)

    init_bin = initial_world.get("binaryFs") or {}
    fin_bin = final_world.get("binaryFs") or {}
    changed_bin: dict[str, dict[str, Any]] = {}
    for k, v in sorted(fin_bin.items()):
        prev = init_bin.get(k)
        if not prev or prev.get("sha256") != v.get("sha256") or prev.get("byteLength") != v.get("byteLength"):
            entry: dict[str, Any] = {"byteLength": int(v["byteLength"])}
            if "base64" in v and v["base64"] is not None:
                import base64 as _b64
                raw_b = _b64.b64decode(str(v["base64"]))
                if len(raw_b) <= 256:
                    entry["hex"] = raw_b.hex()
                else:
                    entry["base64"] = str(v["base64"])
            elif "hex" in v:
                entry["hex"] = str(v["hex"])
            changed_bin[k] = entry
    deleted_bin = sorted(k for k in init_bin if k not in fin_bin)

    init_posix = initial_world.get("posixFs") or {}
    fin_posix = final_world.get("posixFs") or {}
    init_modes = init_posix.get("modes") or {}
    fin_modes = fin_posix.get("modes") or {}
    changed_modes = {
        k: v
        for k, v in sorted(fin_modes.items())
        if k not in init_modes or init_modes[k] != v
    }
    init_links = init_posix.get("symlinks") or {}
    fin_links = fin_posix.get("symlinks") or {}
    changed_links = {
        k: v
        for k, v in sorted(fin_links.items())
        if k not in init_links or init_links[k] != v
    }
    deleted_links = sorted(k for k in init_links if k not in fin_links)

    delta: dict[str, Any] = {}
    if changed_fs:
        delta["fs"] = changed_fs
    if deleted_fs:
        delta["deletedFs"] = deleted_fs
    if changed_bin:
        delta["binaryFs"] = changed_bin
    if deleted_bin:
        delta["deletedBinaryFs"] = deleted_bin
    if changed_modes or changed_links or deleted_links:
        p_out: dict[str, Any] = {}
        if changed_modes:
            p_out["modes"] = changed_modes
        if changed_links:
            p_out["symlinks"] = changed_links
        if deleted_links:
            p_out["deletedSymlinks"] = deleted_links
        delta["posixFs"] = p_out
    if final_world.get("db"):
        delta["db"] = copy.deepcopy(final_world["db"])
    return delta


def reconstruct_world_from_delta(
    initial_world: Mapping[str, Any],
    world_delta: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply a predicted `worldDelta` onto `initial_world` to obtain the full world snapshot."""
    import base64 as _b64

    def _normalize_bin_entry(v: Mapping[str, Any]) -> dict[str, Any]:
        if "hex" in v and isinstance(v["hex"], str):
            raw = bytes.fromhex(v["hex"])
            return {
                "base64": _b64.b64encode(raw).decode("ascii"),
                "byteLength": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        if "base64" in v and isinstance(v["base64"], str):
            raw = _b64.b64decode(v["base64"])
            return {
                "base64": v["base64"],
                "byteLength": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        return {
            "byteLength": int(v["byteLength"]),
            "sha256": str(v["sha256"]),
        }

    world: dict[str, Any] = {
        "fs": dict(initial_world.get("fs") or {}),
        "binaryFs": {
            k: _normalize_bin_entry(v)
            for k, v in (initial_world.get("binaryFs") or {}).items()
            if isinstance(v, Mapping)
        },
        "posixFs": {
            "modes": dict((initial_world.get("posixFs") or {}).get("modes") or {}),
            "symlinks": dict((initial_world.get("posixFs") or {}).get("symlinks") or {}),
        },
        "db": copy.deepcopy(initial_world.get("db") or {}),
        "env": dict(initial_world.get("env") or {}),
    }

    for k in world_delta.get("deletedFs") or []:
        world["fs"].pop(str(k), None)
        world["posixFs"]["modes"].pop(str(k), None)
    for k, v in (world_delta.get("fs") or {}).items():
        world["fs"][str(k)] = str(v)

    for k in world_delta.get("deletedBinaryFs") or []:
        world["binaryFs"].pop(str(k), None)
        world["posixFs"]["modes"].pop(str(k), None)
    for k, v in (world_delta.get("binaryFs") or {}).items():
        if isinstance(v, Mapping):
            world["binaryFs"][str(k)] = _normalize_bin_entry(v)

    if isinstance(world_delta.get("posixFs"), dict):
        pfs = world_delta["posixFs"]
        for k in pfs.get("deletedSymlinks") or []:
            world["posixFs"]["symlinks"].pop(str(k), None)
        for k, v in (pfs.get("modes") or {}).items():
            if v is None:
                world["posixFs"]["modes"].pop(str(k), None)
            else:
                world["posixFs"]["modes"][str(k)] = str(v)
        for k, v in (pfs.get("symlinks") or {}).items():
            if v is None:
                world["posixFs"]["symlinks"].pop(str(k), None)
            else:
                world["posixFs"]["symlinks"][str(k)] = str(v)

    if "db" in world_delta and isinstance(world_delta["db"], dict):
        world["db"] = copy.deepcopy(world_delta["db"])

    return world


_SOURCE_OR_RUNTIME_EXTS = (
    ".py",
    ".rb",
    ".php",
    ".js",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".so",
    ".pyc",
    ".pyo",
    ".gem",
)


def filter_semantic_effects(
    recorded_effects: Sequence[dict[str, Any]],
    *,
    source_paths: set[str],
    fault_paths: set[str] | None = None,
    clock_tick_ms: int = 0,
) -> list[dict[str, Any]]:
    """Filter interpreter/runtime startup probe noise while preserving every semantic OS/host effect."""
    fpaths = fault_paths or set()
    cleaned: list[dict[str, Any]] = []
    seen_time_now = False

    for eff in recorded_effects:
        op = str(eff.get("operation") or "")
        args = eff.get("arguments") or []
        arg0 = args[0] if (isinstance(args, list) and args and isinstance(args[0], dict)) else {}

        if op == "fs.stat":
            p = str(arg0.get("path") or "")
            if not p or p == "." or p.startswith((".local/", ".cache/", ".config/", ".gem/", "node_modules/")):
                continue
            if p.endswith(".so") or ".abi3" in p or ".cpython-" in p:
                continue
            if p in source_paths and p not in fpaths:
                continue
            # Also skip directory stats on package dirs containing source files
            if any(sp.startswith(p + "/") for sp in source_paths) and p not in fpaths:
                continue
            if p.endswith(_SOURCE_OR_RUNTIME_EXTS) and p not in fpaths and p in source_paths:
                continue

        elif op == "fs.readText":
            p = str(arg0.get("path") or "")
            if p in source_paths and p not in fpaths:
                continue
            if p.startswith((".local/", ".cache/", ".config/", "node_modules/")):
                continue
            if p == "package.json" and p in source_paths:
                continue

        elif op == "rand.bytes":
            n = int(arg0.get("n") or 0)
            # Filter CPython's internal Mersenne-Twister 2496-byte startup seed
            if n >= 1024:
                continue

        elif op == "time.now":
            # Collapse redundant runtime startup wall-clock probes when clock is stationary
            if clock_tick_ms == 0 and seen_time_now:
                continue
            seen_time_now = True

        cleaned.append(copy.deepcopy(eff))

    # Deduplicate consecutive identical fs.stat on the exact same path
    deduped: list[dict[str, Any]] = []
    for eff in cleaned:
        if (
            deduped
            and eff.get("operation") == "fs.stat"
            and deduped[-1].get("operation") == "fs.stat"
            and eff.get("arguments") == deduped[-1].get("arguments")
        ):
            continue
        deduped.append(eff)

    return deduped


def _compact_world_for_storage(world: Mapping[str, Any]) -> dict[str, Any]:
    """Strip bulky base64 from binaryFs while retaining lossless byteLength + sha256."""
    out = copy.deepcopy(dict(world))
    if isinstance(out.get("binaryFs"), dict):
        compact_bin: dict[str, dict[str, Any]] = {}
        for k, v in out["binaryFs"].items():
            if isinstance(v, dict):
                compact_bin[k] = {
                    "byteLength": int(v["byteLength"]),
                    "sha256": str(v["sha256"]),
                }
        out["binaryFs"] = compact_bin
    return out


# ---------------------------------------------------------------------------
# Strict JSON Parsing, Extraction & Semantic Equality
# ---------------------------------------------------------------------------

def _reject_nan_const(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant forbidden: {token!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_nan_const)


def _strip_thinking_blocks(text: str) -> str:
    return re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S | re.I).strip()


def extract_json_payload(text: str) -> tuple[Any, str | None]:
    cleaned = _strip_thinking_blocks(text)
    if not cleaned:
        return None, "Empty prediction"
    matches = list(_JSON_FENCE_RE.finditer(cleaned))
    if matches:
        for m in reversed(matches):
            body = m.group(2).strip()
            try:
                return _strict_json_loads(body), None
            except Exception:
                continue
    try:
        return _strict_json_loads(cleaned), None
    except Exception:
        pass
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        try:
            return _strict_json_loads(cleaned[first : last + 1]), None
        except Exception as exc:
            return None, f"Invalid JSON payload: {exc}"
    return None, "No valid JSON object found in prediction"


def extract_code_block(text: str, preferred_lang: str | None = None) -> tuple[str | None, str | None]:
    cleaned = _strip_thinking_blocks(text)
    matches = list(_CODE_FENCE_RE.finditer(cleaned))
    if not matches:
        return None, "No fenced code block found"
    if preferred_lang:
        pref = preferred_lang.lower()
        for m in reversed(matches):
            if m.group(2).strip().lower() == pref:
                return m.group(3), None
    return matches[-1].group(3), None


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            return False
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) <= float_tol
    if type(a) is not type(b):
        return False
    if isinstance(a, str):
        return a == b
    if isinstance(a, list):
        return len(a) == len(b) and all(semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def apply_json_edits(
    workspace_files: dict[str, str],
    patch_obj: Any,
    *,
    allowed_file: str,
) -> tuple[dict[str, str] | None, str | None]:
    """Apply `{"edits": [{"file", "old", "new"}]}` restricted strictly to `allowed_file`."""
    if not isinstance(patch_obj, dict) or not isinstance(patch_obj.get("edits"), list):
        return None, "JSON patch must be an object with an 'edits' list"
    edits = patch_obj["edits"]
    if not edits:
        return None, "JSON patch 'edits' list is empty"
    ws = dict(workspace_files)
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return None, f"Edit #{idx} must be an object"
        target_file = str(edit.get("file") or allowed_file)
        if target_file != allowed_file:
            return None, f"Edit #{idx} targets forbidden file {target_file!r} (only {allowed_file!r} allowed)"
        if "old" not in edit or "new" not in edit:
            return None, f"Edit #{idx} must contain 'old' and 'new' strings"
        old_s = edit["old"]
        new_s = edit["new"]
        if not isinstance(old_s, str) or not isinstance(new_s, str):
            return None, f"Edit #{idx} 'old' and 'new' must be strings"
        cur = ws.get(allowed_file)
        if cur is None:
            return None, f"Allowed file {allowed_file!r} missing from workspace"
        cnt = cur.count(old_s)
        if cnt != 1:
            return None, f"Edit #{idx} 'old' snippet matched {cnt} times in {allowed_file!r} (must match exactly once)"
        ws[allowed_file] = cur.replace(old_s, new_s, 1)
    return ws, None


# ---------------------------------------------------------------------------
# Native Sandbox Execution Engine (Track B: Prolog, Forth, OCaml, Erlang, Verilog, jq, SQLite)
# ---------------------------------------------------------------------------

def _run_proc(
    cmd: list[str] | str,
    *,
    cwd: Path,
    timeout_s: float = 12.0,
    stdin_text: str | None = None,
    shell: bool = False,
) -> dict[str, Any]:
    env = _base_env()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=shell,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout_s)
        return {"returncode": int(proc.returncode), "stdout": out, "stderr": err, "timed_out": False}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            out, err = proc.communicate(timeout=2.0)
        except Exception:
            out, err = "", ""
        return {"returncode": -9, "stdout": out, "stderr": err + "\nTIMEOUT", "timed_out": True}


def _materialize_workspace(tmp_dir: Path, workspace_files: dict[str, str]) -> None:
    root = tmp_dir.resolve()
    for rel, content in workspace_files.items():
        norm = _norm_rel_path(rel)
        dest = _resolve_within_dir(root, norm)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def run_native_track_b_workspace(
    language: str,
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute a Track B workspace natively and return stdout/stderr/returncode/files/inv_cmd."""
    timeout_s = float(run_config.get("timeout_s", 12.0))
    stdin_text = run_config.get("stdin")
    read_back = list(run_config.get("read_back_files") or [])

    with tempfile.TemporaryDirectory(prefix=f"w40_{language}_") as td:
        wdir = Path(td)
        _materialize_workspace(wdir, workspace_files)
        compile_ok = True
        inv_cmd = ""

        if language == "prolog":
            entry = str(run_config.get("entry") or "driver.pl")
            goal = str(run_config.get("goal") or "main")
            extra_flags = list(run_config.get("flags") or [])
            cmd = ["swipl", "-q", "-f", "none", *extra_flags, "-s", entry, "-g", goal, "-t", "halt"]
            inv_cmd = shlex.join(cmd)
            res = _run_proc(cmd, cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        elif language == "forth":
            entry = str(run_config.get("entry") or "driver.fs")
            cmd = ["gforth", entry]
            inv_cmd = shlex.join(cmd)
            res = _run_proc(cmd, cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        elif language == "ocaml":
            compile_files = list(run_config.get("compile_files") or [])
            entry = str(run_config.get("entry") or "driver.ml")
            if compile_files:
                comp_cmd = ["ocamlc", "-w", "-a", *compile_files, "-o", "bin"]
                comp = _run_proc(comp_cmd, cwd=wdir, timeout_s=max(15.0, timeout_s))
                inv_cmd = f"{shlex.join(comp_cmd)} && ./bin"
                if comp["returncode"] != 0:
                    compile_ok = False
                    res = comp
                else:
                    res = _run_proc(["./bin"], cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)
            else:
                cmd = ["ocaml", "-w", "-a", entry]
                inv_cmd = shlex.join(cmd)
                res = _run_proc(cmd, cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        elif language == "erlang":
            compile_files = list(run_config.get("compile_files") or [])
            include_dirs = list(run_config.get("include_dirs") or [])
            entry = str(run_config.get("entry") or "driver.escript")
            erlc_cmd = ["erlc"]
            for inc in include_dirs:
                erlc_cmd.extend(["-I", str(inc)])
            erlc_cmd.extend(compile_files)
            inv_cmd = f"{shlex.join(erlc_cmd)} && escript {entry}"
            if compile_files:
                comp = _run_proc(erlc_cmd, cwd=wdir, timeout_s=max(15.0, timeout_s))
                if comp["returncode"] != 0:
                    compile_ok = False
                    res = comp
                else:
                    res = _run_proc(["escript", entry], cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)
            else:
                res = _run_proc(["escript", entry], cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        elif language == "verilog":
            sources = list(run_config.get("sources") or [])
            std_flag = str(run_config.get("iverilog_std") or "-g2012")
            comp_cmd = ["iverilog", std_flag, "-o", "sim.vvp", *sources]
            inv_cmd = f"{shlex.join(comp_cmd)} && vvp sim.vvp"
            comp = _run_proc(comp_cmd, cwd=wdir, timeout_s=max(15.0, timeout_s))
            if comp["returncode"] != 0:
                compile_ok = False
                res = comp
            else:
                res = _run_proc(["vvp", "sim.vvp"], cwd=wdir, timeout_s=timeout_s)
                # Strip vvp `$finish called at ...` noise lines cleanly
                clean_lines = [
                    ln for ln in res["stdout"].splitlines()
                    if not _VVP_FINISH_LINE_RE.match(ln)
                ]
                res["stdout"] = "\n".join(clean_lines) + ("\n" if clean_lines else "")

        elif language == "jq":
            lib_dir = str(run_config.get("lib_dir") or ".")
            entry = str(run_config.get("entry") or "driver.jq")
            input_file = run_config.get("input_file")
            extra_flags = list(run_config.get("flags") or ["-c"])
            cmd = ["jq", *extra_flags, "-L", lib_dir, "-f", entry]
            if input_file:
                cmd.append(str(input_file))
            elif "-n" not in extra_flags and "--null-input" not in extra_flags:
                cmd.append("-n")
            inv_cmd = shlex.join(cmd)
            res = _run_proc(cmd, cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        elif language == "sqlite":
            entry = str(run_config.get("entry") or "solve.sql")
            cmd = ["sqlite3", "-bail", ":memory:", f".read {entry}"]
            inv_cmd = shlex.join(cmd)
            res = _run_proc(cmd, cwd=wdir, timeout_s=timeout_s, stdin_text=stdin_text)

        else:
            raise ValueError(f"Unsupported Track B language: {language!r}")

        files_out: dict[str, str] = {}
        for rb in read_back:
            fp = wdir / rb
            if fp.is_file():
                files_out[rb] = fp.read_text(encoding="utf-8", errors="replace")

        return {
            "compile_ok": compile_ok,
            "returncode": int(res["returncode"]),
            "stdout": str(res["stdout"]),
            "stderr": str(res["stderr"]),
            "timed_out": bool(res["timed_out"]),
            "files": files_out,
            "inv_cmd": inv_cmd,
        }


# ---------------------------------------------------------------------------
# Row Builders (Track A Capture v2 Pairs + Track B Hard Paradigms)
# ---------------------------------------------------------------------------

def _format_workspace_prompt_files(
    files: Mapping[str, str | bytes],
    *,
    binary_meta: Mapping[str, Any] | None = None,
) -> str:
    sections: list[str] = []
    for rel in sorted(files.keys()):
        val = files[rel]
        if isinstance(val, (bytes, bytearray)):
            raw = bytes(val)
            sections.append(
                f"### File: `{rel}` (binary, {len(raw)} bytes, hex=`{raw.hex()}`)"
            )
        else:
            body = str(val).rstrip("\n")
            ticks = _fence_ticks(body)
            ext = Path(rel).suffix.lstrip(".")
            sections.append(f"### File: `{rel}`\n{ticks}{ext}\n{body}\n{ticks}")
    if binary_meta:
        for rel, meta in sorted(binary_meta.items()):
            if rel not in files:
                sections.append(
                    f"### Binary File: `{rel}` ({meta.get('byteLength')} bytes)"
                )
    return "\n\n".join(sections)


def build_track_a_pair_rows(
    *,
    pair_id: str,
    split: str,
    language: str,
    repo: str,
    repo_meta: dict[str, str],
    title: str,
    files: dict[str, str | bytes],
    cmd: list[str],
    faults: list[dict[str, Any]],
    effect_tags: list[str],
    initial_db: dict[str, Any] | None = None,
    db_filename: str = "app.db",
    http_routes: list[dict[str, Any]] | None = None,
    http_canonical_origin: str = "http://api.local",
    http_base_url_env: str = "API_BASE_URL",
    env: dict[str, str] | None = None,
    chaos_env: dict[str, str] | None = None,
    stdin: str | None = None,
    fake_epoch_ms: int = 1_710_000_000_000,
    clock_tick_ms: int = 0,
    rng_seed: str = "wave40-det-seed",
    compile_cmd: list[str] | None = None,
    timeout_s: float = 15.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run `capture_happy_and_chaos_pair`, verify 2x determinism + distinct chaos outcome + native traces."""
    happy_res, chaos_res = capture_happy_and_chaos_pair(
        files=files,
        cmd=cmd,
        language=language,
        faults=faults,
        pair_id=pair_id,
        initial_db=initial_db,
        db_filename=db_filename,
        http_routes=http_routes,
        http_canonical_origin=http_canonical_origin,
        http_base_url_env=http_base_url_env,
        env=env,
        chaos_env=chaos_env,
        stdin=stdin,
        fake_epoch_ms=fake_epoch_ms,
        clock_tick_ms=clock_tick_ms,
        rng_seed=rng_seed,
        capture_native_trace=True,
        verify_2x_determinism=True,
        timeout_s=timeout_s,
        compile_cmd=compile_cmd,
    )

    for variant_name, cap in (("happy", happy_res), ("chaos", chaos_res)):
        if not cap.deterministic_2x:
            raise RuntimeError(
                f"{pair_id} ({variant_name}) failed 2x determinism: {cap.determinism_diffs}"
            )

    # Allow clean chaos recovery pairs (same final output/world after fault-induced retry/fallback!)
    # Only reject when BOTH final state/CLI AND recorded_effects are identical.
    happy_sig = (
        happy_res.exit_code,
        happy_res.stdout,
        happy_res.stderr,
        happy_res.final_world,
        happy_res.recorded_effects,
    )
    chaos_sig = (
        chaos_res.exit_code,
        chaos_res.stdout,
        chaos_res.stderr,
        chaos_res.final_world,
        chaos_res.recorded_effects,
    )
    if happy_sig == chaos_sig:
        raise RuntimeError(
            f"{pair_id}: chaos variant produced identical state AND effects to happy variant! faults={faults}"
        )

    rows: list[dict[str, Any]] = []
    source_paths = {
        _norm_rel_path(str(k))
        for k in files.keys()
        if str(k).endswith((".py", ".rb", ".php", ".js", ".mjs", ".cjs", ".go", ".rs", ".c", ".h"))
        or str(k) in ("go.mod", "go.sum", "package.json")
    }
    for variant_name, cap, eff_env, active_faults in (
        ("happy", happy_res, env or {}, []),
        ("chaos", chaos_res, {**(env or {}), **(chaos_env or {})}, list(chaos_res.fault_rules)),
    ):
        fault_paths = {
            _norm_rel_path(str(r["path"]))
            for r in active_faults
            if isinstance(r.get("path"), str)
        }
        semantic_effects = filter_semantic_effects(
            cap.recorded_effects,
            source_paths=source_paths,
            fault_paths=fault_paths,
            clock_tick_ms=clock_tick_ms,
        )
        _, semantic_dag_edges = build_causal_dag(semantic_effects)
        world_delta = compute_world_delta(cap.initial_world, cap.final_world)
        gold_obj = {
            "cli": cap.expected_cli,
            "effects": semantic_effects,
            "worldDelta": world_delta,
        }
        gold_json = json_compact(gold_obj)
        gold_text = f"```json\n{gold_json}\n```"
        if len(gold_text) > MAX_GOLD_CHARS:
            raise RuntimeError(
                f"{cap.task_id}: gold_text length {len(gold_text)} > MAX_GOLD_CHARS ({MAX_GOLD_CHARS})"
            )

        # Validate or re-capture genuine native runtime trace with full proxy/fault context
        leak_strings = [s for s in (cap.stdout.strip(), gold_json) if len(s) >= 28]
        trace = cap.mechanistic_trace
        trace_events = int(cap.native_trace_events)
        ok_trace, trace_err = validate_mechanistic_trace(trace, leak_strings=leak_strings)
        if not ok_trace:
            trace, trace_events, note = capture_native_trace_with_context(
                files=files,
                cmd=cmd,
                language=language,
                env=eff_env,
                initial_db=initial_db,
                db_filename=db_filename,
                http_routes=http_routes,
                http_canonical_origin=http_canonical_origin,
                http_base_url_env=http_base_url_env,
                fault_rules=active_faults,
                compile_cmd=compile_cmd,
                leak_strings=leak_strings,
                timeout_s=timeout_s,
                stdin=stdin,
            )
            ok_trace, trace_err = validate_mechanistic_trace(trace, leak_strings=leak_strings)
            if not ok_trace:
                raise RuntimeError(
                    f"{cap.task_id}: failed to capture valid non-leaky native trace ({trace_err}; note={note})"
                )

        # Build concise user prompt describing the exact unmodified workspace & world
        prompt_parts: list[str] = [
            f"Task: {title} (`{variant_name.upper()}` variant of paired counterfactual `{pair_id}`)",
            f"Repository: `{repo}` ({repo_meta['oss_license']}) | Language: {LANG_DISPLAY[language]}",
            f"Command: `{shlex.join(cmd)}`",
        ]
        if compile_cmd:
            prompt_parts.append(f"Compile step (before run): `{shlex.join(compile_cmd)}`")
        if eff_env:
            prompt_parts.append(f"Environment variables: `{json_compact(eff_env)}`")
        if stdin is not None:
            prompt_parts.append(f"Standard input: `{stdin}`")
        prompt_parts.append(
            f"Deterministic runtime shim (`LD_PRELOAD=tinker_det_shim.so`): "
            f"`fakeEpochMs={fake_epoch_ms}`, `clockTickMs={clock_tick_ms}`, `rngSeed={rng_seed!r}`"
        )
        if initial_db is not None:
            prompt_parts.append(f"Initial SQLite DB (`{initial_db.get('path') or db_filename}`):\n```json\n{json_compact(initial_db)}\n```")
        if http_routes is not None:
            prompt_parts.append(
                f"Loopback HTTP fixture (`{http_base_url_env}={http_canonical_origin}`):\n```json\n{json_compact(http_routes)}\n```"
            )
        if active_faults:
            prompt_parts.append(
                f"Injected Chaos Fault Rules (`FaultInjector`):\n```json\n{json_compact(active_faults)}\n```"
            )
        else:
            prompt_parts.append("Injected Chaos Fault Rules: none (`[]`, happy-path execution).")

        # Materialize visible files (removing static fs_enoent files in chaos so prompt matches exact world)
        vis_files = dict(files)
        for r in active_faults:
            if r.get("kind") == "fs_enoent" and isinstance(r.get("path"), str):
                tgt = _norm_rel_path(r["path"])
                for fk in list(vis_files.keys()):
                    if _norm_rel_path(str(fk)) == tgt:
                        del vis_files[fk]
        prompt_parts.append(_format_workspace_prompt_files(vis_files))
        prompt_parts.append(
            "Execute this unmodified program faithfully in the described Capture v2 world and "
            "output ONLY the exact JSON object with keys `cli`, `effects`, and `worldDelta` "
            "inside a single ```json ... ``` code block."
        )
        user_prompt = "\n\n".join(prompt_parts)

        compact_init = _compact_world_for_storage(cap.initial_world)
        compact_final = _compact_world_for_storage(cap.final_world)

        row: dict[str, Any] = {
            "schema": SCHEMA_NAME,
            "id": cap.task_id,
            "pair_id": pair_id,
            "variant": variant_name,
            "track": TRACK_A,
            "language": language,
            "split": split,
            "messages": [
                {"role": "system", "content": V2_CAPTURE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": [{"type": "text", "text": gold_text}]},
            ],
            "mechanistic_trace": trace,
            "task": {
                "id": cap.task_id,
                "pairId": pair_id,
                "variant": variant_name,
                "language": language,
                "cmd": list(cap.cmd),
                "initialWorld": compact_init,
                "faultRules": copy.deepcopy(active_faults),
                "expectedCli": cap.expected_cli,
                "expectedWorld": compact_final,
                "expectedEffects": copy.deepcopy(semantic_effects),
                "causalDagEdges": [list(e) for e in semantic_dag_edges],
            },
            "verifier": {
                "kind": VERIFIER_V2_CAPTURE_KIND,
                "language": language,
                "track": TRACK_A,
                "pair_id": pair_id,
                "variant": variant_name,
                "deterministic_2x": bool(cap.deterministic_2x),
                "initial_world": compact_init,
                "expected_capture": {
                    "recorded_effects": copy.deepcopy(semantic_effects),
                    "final_world": compact_final,
                    "expected_cli": cap.expected_cli,
                },
                "expected_world_delta": world_delta,
                "causal_dag_edges": [list(e) for e in semantic_dag_edges],
                "fault_rules": copy.deepcopy(active_faults),
                "triggered_faults": copy.deepcopy(cap.triggered_faults),
            },
            "metadata": {
                **repo_meta,
                "task_style": "v2_capture_chaos_pair",
                "pair_id": pair_id,
                "variant": variant_name,
                "effect_tags": list(effect_tags),
                "captured_effect_ops": sorted({str(e.get("operation") or "") for e in semantic_effects}),
                "effect_count": len(semantic_effects),
                "causal_edge_count": len(semantic_dag_edges),
                "strace_used": bool(cap.strace_used),
                "det_shim_used": bool(cap.det_shim_used),
                "deterministic_2x": bool(cap.deterministic_2x),
                "native_trace_events": trace_events,
                "native_trace_chars": len(trace),
                "native_trace_source": "capture_v2_native_tracer",
                "promptChars": len(user_prompt),
                "goldChars": len(gold_text),
            },
        }
        rows.append(row)

    return rows[0], rows[1]


def build_track_b_exec_row(
    *,
    task_id: str,
    split: str,
    language: str,
    repo: str,
    repo_meta: dict[str, str],
    title: str,
    workspace_files: dict[str, str],
    run_config: dict[str, Any],
    output_extractor: Callable[[dict[str, Any]], Any] | None = None,
    extra_instructions: str = "",
) -> dict[str, Any]:
    """Execute a Track B real-OSS workspace twice (2x determinism) + capture real native trace."""
    run1 = run_native_track_b_workspace(language, workspace_files, run_config)
    if not run1["compile_ok"] or run1["returncode"] != 0:
        raise RuntimeError(
            f"{task_id} failed execution (rc={run1['returncode']}): {run1['stderr'] or run1['stdout']}"
        )
    run2 = run_native_track_b_workspace(language, workspace_files, run_config)
    if run1["stdout"] != run2["stdout"] or run1["files"] != run2["files"]:
        raise RuntimeError(f"{task_id} failed 2x determinism check!")

    if output_extractor is not None:
        expected_obj = output_extractor(run1)
    else:
        raw_out = run1["stdout"].strip()
        # Parse last JSON line or full stdout as JSON
        try:
            expected_obj = _strict_json_loads(raw_out)
        except Exception:
            lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
            expected_obj = _strict_json_loads(lines[-1])

    gold_json = json_compact(expected_obj)
    gold_text = f"```json\n{gold_json}\n```"
    if len(gold_text) > MAX_GOLD_CHARS:
        raise RuntimeError(f"{task_id}: gold_text {len(gold_text)} > {MAX_GOLD_CHARS}")

    # Always-on real native runtime trace capture!
    cmd_tokens = shlex.split(run1["inv_cmd"].split("&&")[-1].strip()) if "&&" in run1["inv_cmd"] else shlex.split(run1["inv_cmd"])
    comp_tokens = shlex.split(run1["inv_cmd"].split("&&")[0].strip()) if "&&" in run1["inv_cmd"] else None
    leak_strings = [s for s in (gold_json, run1["stdout"].strip()) if len(s) >= 28]
    trace, trace_events, note = _capture_native_runtime_trace(
        files=workspace_files,
        cmd=cmd_tokens,
        language=language,
        env={},
        initial_db=None,
        db_filename="app.db",
        compile_cmd=comp_tokens,
        leak_strings=leak_strings,
        timeout_s=float(run_config.get("timeout_s", 12.0)),
        stdin=run_config.get("stdin"),
    )
    ok_trace, trace_err = validate_mechanistic_trace(trace, leak_strings=leak_strings)
    if not ok_trace:
        raise RuntimeError(
            f"{task_id}: failed native runtime trace ({trace_err}; note={note}; inv={run1['inv_cmd']})"
        )

    prompt_parts = [
        f"Task: {title}",
        f"Repository: `{repo}` ({repo_meta['oss_license']}) | Language: {LANG_DISPLAY[language]}",
        f"Invocation: `{run1['inv_cmd']}`",
        _format_workspace_prompt_files(workspace_files),
    ]
    if extra_instructions:
        prompt_parts.append(extra_instructions)
    prompt_parts.append(
        "Compute the exact flat semantic JSON output produced by executing this program and "
        "return ONLY that JSON object inside a single ```json ... ``` code block."
    )
    user_prompt = "\n\n".join(prompt_parts)

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "track": TRACK_B,
        "language": language,
        "split": split,
        "messages": [
            {"role": "system", "content": TRACK_B_EXEC_SYSTEM_PROMPTS[language]},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": [{"type": "text", "text": gold_text}]},
        ],
        "mechanistic_trace": trace,
        "verifier": {
            "kind": VERIFIER_EXEC_KIND,
            "language": language,
            "track": TRACK_B,
            "expectedOutput": expected_obj,
        },
        "metadata": {
            **repo_meta,
            "task_style": "exec_json",
            "invocation": run1["inv_cmd"],
            "native_trace_events": trace_events,
            "native_trace_chars": len(trace),
            "native_trace_source": "enrich_29lang_native_tracer",
            "promptChars": len(user_prompt),
            "goldChars": len(gold_text),
        },
    }


def build_track_b_bugfix_row(
    *,
    task_id: str,
    split: str,
    language: str,
    repo: str,
    repo_meta: dict[str, str],
    title: str,
    bug_description: str,
    gold_workspace_files: dict[str, str],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    run_config: dict[str, Any],
    repair_mode: str = "full_file",
    pass_marker: str = "WAVE40_PASS",
    expected_stdout: str | None = None,
) -> dict[str, Any]:
    """Build a live-verified `wave40_native_bugfix` row (`PolyglotExecLoopEnv`-compatible) with real native trace."""
    if bug_file not in gold_workspace_files:
        raise KeyError(f"{task_id}: bug_file {bug_file!r} not in workspace")
    gold_src = gold_workspace_files[bug_file]
    if gold_src.count(bug_old) != 1:
        raise ValueError(f"{task_id}: bug_old matched {gold_src.count(bug_old)} times in {bug_file}")
    buggy_src = gold_src.replace(bug_old, bug_new, 1)
    if buggy_src == gold_src:
        raise ValueError(f"{task_id}: buggy_src identical to gold_src")
    if buggy_src.count(bug_new) != 1:
        raise ValueError(f"{task_id}: bug_new matched {buggy_src.count(bug_new)} times in buggy_src")

    buggy_ws = dict(gold_workspace_files)
    buggy_ws[bug_file] = buggy_src

    # Verify gold passes and buggy fails natively!
    gold_run = run_native_track_b_workspace(language, gold_workspace_files, run_config)
    if not gold_run["compile_ok"] or gold_run["returncode"] != 0:
        raise RuntimeError(f"{task_id}: gold failed (rc={gold_run['returncode']}): {gold_run['stderr'] or gold_run['stdout']}")
    exp_out = expected_stdout.strip() if expected_stdout is not None else gold_run["stdout"].strip()
    if expected_stdout is None and pass_marker and pass_marker not in gold_run["stdout"]:
        raise RuntimeError(f"{task_id}: gold stdout missing pass_marker {pass_marker!r}: {gold_run['stdout']!r}")

    buggy_run = run_native_track_b_workspace(language, buggy_ws, run_config)
    buggy_passed = (
        buggy_run["compile_ok"]
        and buggy_run["returncode"] == 0
        and (
            (buggy_run["stdout"].strip() == exp_out)
            if expected_stdout is not None
            else (pass_marker in buggy_run["stdout"])
        )
    )
    if buggy_passed:
        raise RuntimeError(f"{task_id}: buggy workspace unexpectedly passed! stdout={buggy_run['stdout']!r}")

    if repair_mode == "json_patch":
        patch_obj = {"edits": [{"file": bug_file, "old": bug_new, "new": bug_old}]}
        gold_text = f"```json\n{json_compact(patch_obj)}\n```"
        repair_instr = (
            f"Return ONLY a JSON edit patch targeting `{bug_file}` inside a single ```json ... ``` "
            'code block: `{"edits": [{"file": "...", "old": "...", "new": "..."}]}`.'
        )
    else:
        fence = LANG_FENCE[language]
        body = gold_src.rstrip("\n")
        ticks = _fence_ticks(body)
        gold_text = f"{ticks}{fence}\n{body}\n{ticks}"
        repair_instr = (
            f"Return ONLY the complete repaired `{bug_file}` inside a single ```{fence} ... ``` code block."
        )

    if len(gold_text) > MAX_GOLD_CHARS:
        raise RuntimeError(f"{task_id}: bugfix gold_text {len(gold_text)} > {MAX_GOLD_CHARS}")

    # Capture real native runtime trace on the gold execution (never leaking gold patch verbatim!)
    cmd_tokens = shlex.split(gold_run["inv_cmd"].split("&&")[-1].strip()) if "&&" in gold_run["inv_cmd"] else shlex.split(gold_run["inv_cmd"])
    comp_tokens = shlex.split(gold_run["inv_cmd"].split("&&")[0].strip()) if "&&" in gold_run["inv_cmd"] else None
    leak_strings = [s for s in (gold_text, bug_old) if len(s) >= 28]
    trace, trace_events, note = _capture_native_runtime_trace(
        files=gold_workspace_files,
        cmd=cmd_tokens,
        language=language,
        env={},
        initial_db=None,
        db_filename="app.db",
        compile_cmd=comp_tokens,
        leak_strings=leak_strings,
        timeout_s=float(run_config.get("timeout_s", 12.0)),
        stdin=run_config.get("stdin"),
    )
    ok_trace, trace_err = validate_mechanistic_trace(trace, leak_strings=leak_strings)
    if not ok_trace:
        raise RuntimeError(f"{task_id}: bugfix failed native trace ({trace_err}; note={note})")

    fail_diag = (
        f"returncode={buggy_run['returncode']}\n"
        f"stdout:\n{buggy_run['stdout'][:1000]}\n"
        f"stderr:\n{buggy_run['stderr'][:1000]}"
    ).strip()

    user_prompt = "\n\n".join([
        f"Task: {title}",
        f"Repository: `{repo}` ({repo_meta['oss_license']}) | Language: {LANG_DISPLAY[language]} | Target file: `{bug_file}`",
        f"Bug report: {bug_description}",
        f"Verification command: `{gold_run['inv_cmd']}`",
        _format_workspace_prompt_files(buggy_ws),
        f"### Failing Native Output\n```text\n{fail_diag}\n```",
        repair_instr,
    ])

    return {
        "schema": SCHEMA_NAME,
        "id": task_id,
        "track": TRACK_B,
        "language": language,
        "split": split,
        "messages": [
            {"role": "system", "content": TRACK_B_BUGFIX_SYSTEM_PROMPTS[language]},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": [{"type": "text", "text": gold_text}]},
        ],
        "mechanistic_trace": trace,
        "verifier": {
            "kind": VERIFIER_BUGFIX_KIND,
            "language": language,
            "track": TRACK_B,
            "bug_file": bug_file,
            "repair_mode": repair_mode,
            "workspace_files": buggy_ws,
            "run_config": run_config,
            "pass_marker": pass_marker,
            "expected_stdout_mode": "exact" if expected_stdout is not None else "marker",
            "expected_stdout": exp_out,
        },
        "metadata": {
            **repo_meta,
            "task_style": f"native_bugfix_{repair_mode}",
            "bug_file": bug_file,
            "repair_mode": repair_mode,
            "invocation": gold_run["inv_cmd"],
            "native_trace_events": trace_events,
            "native_trace_chars": len(trace),
            "native_trace_source": "enrich_29lang_native_tracer",
            "promptChars": len(user_prompt),
            "goldChars": len(gold_text),
        },
    }


# ---------------------------------------------------------------------------
# Exported Unified Verifier: `verify_wave40_prediction(row, pred_text=None)`
# ---------------------------------------------------------------------------

def _extract_gold_text(row: dict[str, Any]) -> str:
    for msg in reversed(row.get("messages") or []):
        if msg.get("role") == "assistant":
            c = msg.get("content")
            if isinstance(c, list):
                return "".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return str(c or "")
    return ""


def verify_wave40_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Verify a Wave 40 prediction across `wave40_v2_capture`, `wave40_exec_json`, and `wave40_native_bugfix`."""
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    language = str(row.get("language") or verifier.get("language") or "")
    track = str(row.get("track") or verifier.get("track") or "")
    text = _extract_gold_text(row) if pred_text is None else str(pred_text)

    # 1. Track A: Capture v2 Causal-DAG + Semantic World State + CLI
    if kind == VERIFIER_V2_CAPTURE_KIND:
        parsed, err = extract_json_payload(text)
        if err is not None or not isinstance(parsed, dict):
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": err or "Expected JSON object with cli, effects, and worldDelta/world",
            }
        actual_cli = parsed.get("cli")
        actual_effects = parsed.get("effects")
        if not isinstance(actual_cli, dict):
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": "Missing or non-object `cli` in prediction",
            }
        if not isinstance(actual_effects, list):
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": "Missing or non-list `effects` in prediction",
            }

        if isinstance(parsed.get("world"), dict):
            actual_world = parsed["world"]
        elif isinstance(parsed.get("worldDelta"), dict):
            actual_world = reconstruct_world_from_delta(
                verifier.get("initial_world") or {},
                parsed["worldDelta"],
            )
        else:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": "Missing `worldDelta` (or `world`) object in prediction",
            }

        try:
            grade = grade_v2_episode(
                verifier["expected_capture"],
                actual_effects=actual_effects,
                actual_world=actual_world,
                actual_cli=actual_cli,
            )
        except Exception as exc:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": f"grade_v2_episode error: {type(exc).__name__}: {exc}",
            }

        return {
            "passed": bool(grade["passed"]),
            "score": float(grade["score"]),
            "verifier_kind": kind,
            "language": language,
            "track": track,
            "checks": grade.get("checks") or {},
            "error": "; ".join(grade.get("failures") or []),
        }

    # 2. Track B Exec JSON: strict semantic JSON equality
    if kind == VERIFIER_EXEC_KIND:
        parsed, err = extract_json_payload(text)
        if err is not None:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "error": err,
            }
        expected = verifier["expectedOutput"]
        ok = semantic_json_equal(parsed, expected)
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "verifier_kind": kind,
            "language": language,
            "track": track,
            "error": "" if ok else "Semantic JSON mismatch against expectedOutput",
        }

    # 3. Track B Native Bugfix (`PolyglotExecLoopEnv`-compatible: full-file OR JSON edits)
    if kind == VERIFIER_BUGFIX_KIND:
        bug_file = str(verifier["bug_file"])
        base_ws = dict(verifier["workspace_files"])
        repair_mode = str(verifier.get("repair_mode") or "full_file")

        # Support BOTH {"edits":[...]} JSON patches and full-file fenced replacement!
        ws: dict[str, str] | None = None
        parsed_json, json_err = extract_json_payload(text)
        if json_err is None and isinstance(parsed_json, dict) and "edits" in parsed_json:
            ws, patch_err = apply_json_edits(base_ws, parsed_json, allowed_file=bug_file)
            if patch_err is not None:
                return {
                    "passed": False,
                    "score": 0.0,
                    "verifier_kind": kind,
                    "language": language,
                    "track": track,
                    "compile_ok": False,
                    "error": patch_err,
                }
        else:
            if repair_mode == "json_patch":
                # Also accept full-file code block if clearly fenced with target language, else report JSON patch error
                code_str, code_err = extract_code_block(text, preferred_lang=LANG_FENCE.get(language))
                if code_err is not None or code_str is None:
                    return {
                        "passed": False,
                        "score": 0.0,
                        "verifier_kind": kind,
                        "language": language,
                        "track": track,
                        "compile_ok": False,
                        "error": json_err or code_err or "Invalid patch/code prediction",
                    }
                ws = dict(base_ws)
                ws[bug_file] = code_str + ("\n" if not code_str.endswith("\n") else "")
            else:
                code_str, code_err = extract_code_block(text, preferred_lang=LANG_FENCE.get(language))
                if code_err is not None or code_str is None:
                    return {
                        "passed": False,
                        "score": 0.0,
                        "verifier_kind": kind,
                        "language": language,
                        "track": track,
                        "compile_ok": False,
                        "error": code_err or "No fenced code block found",
                    }
                ws = dict(base_ws)
                ws[bug_file] = code_str + ("\n" if not code_str.endswith("\n") else "")

        assert ws is not None
        res = run_native_track_b_workspace(language, ws, verifier.get("run_config") or {})
        mode = str(verifier.get("expected_stdout_mode") or "marker")
        pass_marker = str(verifier.get("pass_marker") or "WAVE40_PASS")
        exp_stdout = str(verifier.get("expected_stdout") or "").strip()

        if not res["compile_ok"]:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": False,
                "returncode": int(res["returncode"]),
                "error": f"Compile failed: {res['stderr'][:400] or res['stdout'][:400]}",
            }
        if res["returncode"] != 0:
            return {
                "passed": False,
                "score": 0.0,
                "verifier_kind": kind,
                "language": language,
                "track": track,
                "compile_ok": True,
                "returncode": int(res["returncode"]),
                "error": f"Non-zero exit {res['returncode']}: {res['stderr'][:400] or res['stdout'][:400]}",
            }
        if mode == "exact":
            ok = res["stdout"].strip() == exp_stdout
            err_msg = "" if ok else f"stdout mismatch: got {res['stdout'].strip()[:200]!r}, expected {exp_stdout[:200]!r}"
        else:
            ok = pass_marker in res["stdout"]
            err_msg = "" if ok else f"Missing pass marker {pass_marker!r} in stdout: {res['stdout'][:200]!r}"
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "verifier_kind": kind,
            "language": language,
            "track": track,
            "compile_ok": True,
            "returncode": int(res["returncode"]),
            "error": err_msg,
        }

    return {
        "passed": False,
        "score": 0.0,
        "verifier_kind": kind,
        "language": language,
        "track": track,
        "error": f"Unknown Wave 40 verifier kind: {kind!r}",
    }


# ---------------------------------------------------------------------------
# Audit, Negative Rejection, Trace Quality, SFT Hygiene & TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------

def make_track_a_axis_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent single-axis negative predictions for a `wave40_v2_capture` row.

    Each negative perturbs EXACTLY ONE grading axis while keeping the other two axes 100% gold:
      - `cli_only`: perturbs `cli` only
      - `effects_only`: perturbs `effects` only
      - `world_only`: perturbs `worldDelta` only
    """
    v = row["verifier"]
    exp_cap = v["expected_capture"]
    gold_cli = copy.deepcopy(exp_cap["expected_cli"])
    gold_effects = copy.deepcopy(exp_cap["recorded_effects"])
    gold_delta = copy.deepcopy(v.get("expected_world_delta") or {})

    # 1. CLI-only perturbation
    bad_cli = copy.deepcopy(gold_cli)
    bad_cli["exitCode"] = int(bad_cli.get("exitCode", 0)) + 1
    bad_cli["stdout"] = str(bad_cli.get("stdout", "")) + "__WAVE40_CLI_WRONG__"
    cli_only = {
        "cli": bad_cli,
        "effects": copy.deepcopy(gold_effects),
        "worldDelta": copy.deepcopy(gold_delta),
    }

    # 2. Effects-only perturbation
    bad_effects = copy.deepcopy(gold_effects) + [
        {"operation": "fs.unlink", "arguments": [{"path": "__wave40_spurious_effect__"}]}
    ]
    effects_only = {
        "cli": copy.deepcopy(gold_cli),
        "effects": bad_effects,
        "worldDelta": copy.deepcopy(gold_delta),
    }

    # 3. WorldDelta-only perturbation
    bad_delta = copy.deepcopy(gold_delta)
    bad_delta.setdefault("fs", {})["__wave40_spurious_world__.txt"] = "wrong"
    world_only = {
        "cli": copy.deepcopy(gold_cli),
        "effects": copy.deepcopy(gold_effects),
        "worldDelta": bad_delta,
    }

    return {
        "cli_only": f"```json\n{json_compact(cli_only)}\n```",
        "effects_only": f"```json\n{json_compact(effects_only)}\n```",
        "world_only": f"```json\n{json_compact(world_only)}\n```",
    }


def _make_negative_prediction(row: dict[str, Any]) -> str:
    v = row["verifier"]
    kind = v["kind"]
    if kind == VERIFIER_V2_CAPTURE_KIND:
        return make_track_a_axis_negatives(row)["world_only"]

    if kind == VERIFIER_EXEC_KIND:
        exp = v["expectedOutput"]
        if isinstance(exp, dict):
            corrupted = dict(exp)
            corrupted["__wave40_wrong__"] = True
            return f"```json\n{json_compact(corrupted)}\n```"
        return '```json\n{"__wave40_wrong__": true}\n```'

    bug_file = v["bug_file"]
    buggy_code = v["workspace_files"][bug_file]
    if v.get("repair_mode") == "json_patch":
        lines = [ln for ln in buggy_code.splitlines() if ln.strip() and buggy_code.count(ln) == 1]
        if lines:
            patch = {"edits": [{"file": bug_file, "old": lines[0], "new": lines[0]}]}
            return f"```json\n{json_compact(patch)}\n```"
        return '```json\n{"edits": []}\n```'
    body = buggy_code.rstrip("\n")
    fence = LANG_FENCE.get(row["language"], "")
    ticks = _fence_ticks(body)
    return f"{ticks}{fence}\n{body}\n{ticks}"


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def audit_native_traces(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit always-on native runtime tracing across 100% of rows (zero boilerplate stubs, zero leaks)."""
    missing: list[str] = []
    boilerplate: list[str] = []
    leaks: list[str] = []
    other_bad: list[str] = []
    char_lens: list[int] = []

    for r in rows:
        rid = str(r.get("id") or "")
        trace = str(r.get("mechanistic_trace") or "")
        if not trace.strip():
            missing.append(rid)
            continue
        gold_txt = _extract_gold_text(r)
        m_f = _JSON_FENCE_RE.search(gold_txt)
        leak_cands: list[str] = []
        if m_f and len(m_f.group(2).strip()) >= 28:
            leak_cands.append(m_f.group(2).strip())
        ok, reason = validate_mechanistic_trace(trace, leak_strings=leak_cands)
        if not ok:
            if "boilerplate" in reason:
                boilerplate.append(f"{rid}:{reason}")
            elif "leak" in reason:
                leaks.append(f"{rid}:{reason}")
            else:
                other_bad.append(f"{rid}:{reason}")
        else:
            char_lens.append(len(trace))

    covered = len(char_lens)
    total = len(rows)
    return {
        "passed": covered == total and not missing and not boilerplate and not leaks and not other_bad,
        "covered_rows": covered,
        "total_rows": total,
        "coverage_rate": round(covered / max(1, total), 4),
        "boilerplate_stubs": len(boilerplate),
        "trace_leak_rows": len(leaks),
        "missing_rows": missing[:20],
        "boilerplate_samples": boilerplate[:10],
        "leak_samples": leaks[:10],
        "other_failures": other_bad[:10],
        "min_trace_chars": min(char_lens) if char_lens else 0,
        "median_trace_chars": sorted(char_lens)[len(char_lens) // 2] if char_lens else 0,
        "max_trace_chars": max(char_lens) if char_lens else 0,
    }


def _verify_v2_router_self_check() -> dict[str, Any]:
    """Exercise UnifiedHostV2Router + FaultInjector + compile_det_shim + build_causal_dag directly."""
    det_so = compile_det_shim()
    router = UnifiedHostV2Router(
        initial_files={"in.txt": "alpha\n"},
        initial_db={"schema_sql": "CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT);"},
        initial_epoch_ms=1_710_000_000_000,
        rng_seed="wave40-self-check",
        fault_rules=[{"kind": "fs_enoent", "path": "missing.cfg"}],
    )
    try:
        r1 = router.dispatch("fs.readText", [{"path": "in.txt"}])
        r2 = router.dispatch("fs.writeText", [{"path": "out.tmp", "content": "beta\n"}])
        r3 = router.dispatch("fs.rename", [{"src": "out.tmp", "dst": "out.txt"}])
        r4 = router.dispatch("fs.chmod", [{"path": "out.txt", "modeOctal": "0600"}])
        r5 = router.dispatch("db.exec", [{"sql": "INSERT INTO kv(k, v) VALUES (?, ?)", "params": ["x", "1"]}])
        r6 = router.dispatch("db.query", [{"sql": "SELECT k, v FROM kv"}])
        r7 = router.dispatch("time.now", [])
        r8 = router.dispatch("rand.bytes", [{"n": 8, "encoding": "hex"}])
        r9 = router.dispatch("fs.readText", [{"path": "missing.cfg"}])
        effects = router.recorded_effects()
        _, edges = build_causal_dag(effects)
        snap = router.snapshot_world()
        def _ok(res: Any) -> bool:
            return isinstance(res, dict) and res.get("ok") is not False and "error" not in res

        ok = (
            _ok(r1)
            and _ok(r2)
            and _ok(r3)
            and _ok(r4)
            and _ok(r5)
            and _ok(r6)
            and _ok(r7)
            and _ok(r8)
            and (r9.get("ok") is False)
            and "out.txt" in snap["fs"]
            and len(snap["db"]["kv"]) == 1
            and len(edges) >= 3
            and det_so.is_file()
        )
        return {
            "passed": bool(ok),
            "det_shim_so": str(det_so),
            "recorded_effects": len(effects),
            "causal_edges": len(edges),
            "fault_injected_error": str(r9.get("error") or ""),
        }
    finally:
        router.close()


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
                        raise ValueError("synthetic thinking block forbidden in Wave 40")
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


def cleanup_temp_clones() -> None:
    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT, ignore_errors=True)
    for p in Path("/tmp").glob("wave40*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def collect_all_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Collect Track A + Track B rows with fault-tolerant per-task error isolation."""
    from wave40_specs_track_a import build_track_a_rows
    from wave40_specs_track_b import build_track_b_rows

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, builder in ((TRACK_A, build_track_a_rows), (TRACK_B, build_track_b_rows)):
        print(f"[wave40] Building {label}...", flush=True)
        try:
            tr, ev, errs = builder()
            train_rows.extend(tr)
            eval_rows.extend(ev)
            errors.extend(errs)
            print(
                f"[wave40]   {label}: train={len(tr)} eval={len(ev)} skipped_errors={len(errs)}",
                flush=True,
            )
            for e in errs:
                print(f"[wave40]     WARN {e['task_id']}: {e['error'][:220]}", flush=True)
        except Exception as exc:
            errors.append({"task_id": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave40]   ERROR {label} builder failed cleanly: {exc}", flush=True)

    return train_rows, eval_rows, errors


def _verify_one_row(row: dict[str, Any]) -> tuple[str, bool, str, bool, dict[str, bool] | None]:
    g_res = verify_wave40_prediction(row)
    if (row.get("verifier") or {}).get("kind") == VERIFIER_V2_CAPTURE_KIND:
        axis_negs = make_track_a_axis_negatives(row)
        axis_rej: dict[str, bool] = {}
        for axis_name, neg_pred in axis_negs.items():
            r_neg = verify_wave40_prediction(row, neg_pred)
            axis_rej[axis_name] = not bool(r_neg["passed"])
        all_neg_rej = all(axis_rej.values())
        return row["id"], bool(g_res["passed"]), str(g_res.get("error") or ""), all_neg_rej, axis_rej
    neg_pred = _make_negative_prediction(row)
    n_res = verify_wave40_prediction(row, neg_pred)
    return row["id"], bool(g_res["passed"]), str(g_res.get("error") or ""), not bool(n_res["passed"]), None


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
    w40_all_repos = train_repos | eval_repos

    train_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in train_rows} - {""}
    eval_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in eval_rows} - {""}
    w40_all_commits = train_commits | eval_commits

    internal_repo_overlap = sorted(train_repos & eval_repos)
    internal_commit_overlap = sorted(train_commits & eval_commits)
    ext_eval_repo_overlap = sorted(w40_all_repos & eval_runs_repos)
    ext_all_repo_overlap = sorted(w40_all_repos & all_runs_repos)
    ext_eval_commit_overlap = sorted(w40_all_commits & eval_runs_commits)
    ext_all_commit_overlap = sorted(w40_all_commits & all_runs_commits)

    repos_by_track: dict[str, set[str]] = {t: set() for t in ALL_TRACKS}
    for r in all_rows:
        repos_by_track.setdefault(r["track"], set()).add(norm_repo(r["metadata"]["oss_repo"]))
    cross_track_overlap = sorted(repos_by_track[TRACK_A] & repos_by_track[TRACK_B])

    # AlienLangBench v1 exclusion & permissive license check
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
    trace_audit = audit_native_traces(all_rows)
    v2_self_check = _verify_v2_router_self_check()

    # Check Happy + Chaos pair integrity for Track A
    pair_variants: dict[str, set[str]] = {}
    pair_splits: dict[str, set[str]] = {}
    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            if r["track"] == TRACK_A:
                pid = str(r.get("pair_id") or "")
                pair_variants.setdefault(pid, set()).add(str(r.get("variant") or ""))
                pair_splits.setdefault(pid, set()).add(split_name)
    incomplete_pairs = sorted(
        pid for pid, vs in pair_variants.items() if vs != {"happy", "chaos"} or len(pair_splits[pid]) != 1
    )
    train_pairs = sum(1 for pid, sps in pair_splits.items() if sps == {"train"})
    eval_pairs = sum(1 for pid, sps in pair_splits.items() if sps == {"eval"})

    # Delete /tmp/wave40* clones BEFORE live gold/negative verification!
    if cleanup_clones:
        cleanup_temp_clones()

    # 100% live gold replay + 100% negative rejection (including 3 independent single-axis negatives on Track A)
    gold_pass = 0
    gold_fail: list[dict[str, Any]] = []
    neg_reject = 0
    neg_leak: list[dict[str, Any]] = []
    axis_totals = 0
    axis_rejected: dict[str, int] = {"cli_only": 0, "effects_only": 0, "world_only": 0}
    axis_leaks: dict[str, list[str]] = {"cli_only": [], "effects_only": [], "world_only": []}

    print(
        f"[wave40] Auditing {len(all_rows)} rows (100% gold replay + independent negative rejection, workers={workers})...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for rid, g_ok, g_err, n_rej, axis_res in pool.map(_verify_one_row, all_rows):
            if g_ok:
                gold_pass += 1
            else:
                gold_fail.append({"id": rid, "error": g_err})
            if n_rej:
                neg_reject += 1
            else:
                neg_leak.append({"id": rid, "error": "Negative prediction unexpectedly passed!"})
            if axis_res is not None:
                axis_totals += 1
                for ax_name, ax_ok in axis_res.items():
                    if ax_ok:
                        axis_rejected[ax_name] += 1
                    else:
                        axis_leaks[ax_name].append(rid)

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
        print("[wave40] Running TmlV0Renderer 65K tokenization dry-run (effort=0.0)...", flush=True)
        dry_run = run_tml_v0_dry_run(TRAIN_PATH, EVAL_PATH)

    by_lang_split: dict[str, dict[str, int]] = {}
    by_track_split: dict[str, dict[str, int]] = {}
    by_verifier_split: dict[str, dict[str, int]] = {}
    by_effect_tag: Counter[str] = Counter()
    by_captured_op: Counter[str] = Counter()
    repos_by_lang: dict[str, set[str]] = {l: set() for l in ALL_LANGUAGES}
    licenses: Counter[str] = Counter()
    max_gold_chars = 0
    max_prompt_chars = 0

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            lang = r["language"]
            trk = r["track"]
            vk = r["verifier"]["kind"]
            by_lang_split.setdefault(lang, {"train": 0, "eval": 0})[split_name] += 1
            by_track_split.setdefault(trk, {"train": 0, "eval": 0})[split_name] += 1
            by_verifier_split.setdefault(vk, {"train": 0, "eval": 0})[split_name] += 1
            repos_by_lang.setdefault(lang, set()).add(norm_repo(r["metadata"]["oss_repo"]))
            licenses[r["metadata"].get("oss_license", "UNKNOWN")] += 1
            max_gold_chars = max(max_gold_chars, int(r["metadata"].get("goldChars", 0)))
            max_prompt_chars = max(max_prompt_chars, int(r["metadata"].get("promptChars", 0)))
            for et in r["metadata"].get("effect_tags") or []:
                by_effect_tag[et] += 1
            for op in r["metadata"].get("captured_effect_ops") or []:
                by_captured_op[op] += 1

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

    all_axis_ok = all(axis_rejected[ax] == axis_totals for ax in ("cli_only", "effects_only", "world_only"))

    passed = (
        len(train_rows) >= 120
        and len(eval_rows) >= 30
        and len(w40_all_repos) >= 36
        and gold_pass == len(all_rows)
        and neg_reject == len(all_rows)
        and all_axis_ok
        and zero_leaks
        and not bad_licenses
        and not build_errors
        and not incomplete_pairs
        and hygiene["passed"]
        and trace_audit["passed"]
        and v2_self_check["passed"]
        and max_gold_chars <= MAX_GOLD_CHARS
        and bool(dry_run.get("passed"))
    )

    audit = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
        "boilerplate_stubs": trace_audit["boilerplate_stubs"],
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "by_track": by_track_split,
            "by_language": by_lang_split,
            "by_verifier_kind": by_verifier_split,
            "pairs": {
                "train_pairs": train_pairs,
                "eval_pairs": eval_pairs,
                "total_pairs": len(pair_variants),
                "incomplete_pairs": incomplete_pairs,
            },
            "track_a_effect_tags": dict(by_effect_tag),
            "track_a_captured_ops": dict(by_captured_op),
        },
        "repos": {
            "total_unique_count": len(w40_all_repos),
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
        "native_traces": trace_audit,
        "capture_v2_self_check": v2_self_check,
        "verification": {
            "gold_passed": gold_pass,
            "gold_total": len(all_rows),
            "gold_pass_rate": round(gold_pass / max(1, len(all_rows)), 4),
            "gold_failures": gold_fail[:10],
            "negative_rejected": neg_reject,
            "negative_total": len(all_rows),
            "negative_rejection_rate": round(neg_reject / max(1, len(all_rows)), 4),
            "negative_leaks": neg_leak[:10],
            "track_a_single_axis_negatives": {
                "total_track_a": axis_totals,
                "cli_only_rejected": axis_rejected["cli_only"],
                "cli_only_rejection_rate": round(axis_rejected["cli_only"] / max(1, axis_totals), 4),
                "effects_only_rejected": axis_rejected["effects_only"],
                "effects_only_rejection_rate": round(axis_rejected["effects_only"] / max(1, axis_totals), 4),
                "world_only_rejected": axis_rejected["world_only"],
                "world_only_rejection_rate": round(axis_rejected["world_only"] / max(1, axis_totals), 4),
                "leaks": {k: v[:10] for k, v in axis_leaks.items()},
            },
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
        f"[wave40] DONE passed={passed} zero_leaks={zero_leaks} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | "
        f"pairs={len(pair_variants)} (tr={train_pairs}, ev={eval_pairs}) | "
        f"repos={len(w40_all_repos)} (tr={len(train_repos)}, ev={len(eval_repos)}) | "
        f"traces={trace_audit['covered_rows']}/{trace_audit['total_rows']} stubs={trace_audit['boilerplate_stubs']} | "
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
        help="Delete /tmp/wave40* BEFORE gold/negative verification to prove 100% self-containment.",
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
