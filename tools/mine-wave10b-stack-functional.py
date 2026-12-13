#!/usr/bin/env python3
"""Stage 10 Wave 10B — Real-OSS Stack, Tacit-Pipeline & Stateful Functional Spec-to-Exec Stretch Pack
(`runs/stage10-wave10b-stack-functional-stretch/`, 28 tasks: 20 train / 8 dev).

Directly targets Futamura-26B's remaining Wave 31 (`forth=0%`, `ocaml exec=0%`, `erlang exec=0%`,
`prolog=50%`) and AlienLangBench (`uxntal=0%`, `uiua=0%`) weaknesses using 28 unique pinned-SHA
real OSS repositories (ZERO prior-repo overlap across ALL of `runs/`, ZERO AlienLangBench eval
languages `uxntal`/`uiua`/`icon`/`rexx`/`snobol4`):

  - Track 10B-A (`7` train / `3` dev = 10 tasks):
      Real OSS Forth (`gforth`) + PostScript (`gs -q -dNODISPLAY -dBATCH`) + `dc` stack-machine
      programs with concise language/stack-effect manuals (8 stateful exec + 2 native Forth bugfix).
  - Track 10B-B (`7` train / `3` dev = 10 tasks):
      Real OSS OCaml (`ocaml`, 3 stateful exec + 1 bugfix) + Erlang (`erlc`+`escript`, 3 stateful
      exec + 1 bugfix) + SWI-Prolog (`swipl`, 2 stateful/backtracking exec).
  - Track 10B-C (`6` train / `2` dev = 8 tasks):
      Real OSS Tcl (`tclsh`, 2) + AWK (`awk`/`mawk`, 2) + tacit `jq` (`jq`, 2) + Scheme/Racket
      (`racket`, 2) spec-to-exec programs with concise language manuals.

Hard resource guardrails:
  - Strictly sequential, `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`
  - Shallow `--depth 1 --filter=blob:none` clones deleted immediately in `try/finally`
  - Strict `stdin=DEVNULL` (or explicit string) & timeouts on all native subprocesses
  - Peak RSS < 1.5 GiB (`1536 MiB`)
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage10_wave10_common import (  # noqa: E402
    audit_global_zero_leakage,
    load_wave10_leakage_index,
    local_tempdir,
    normalize_repo_url,
    rss_mib,
    slug_id,
    write_jsonl,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from wave31_prolog_forth_ocaml_erlang import run_native_workspace  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "stage10-wave10b-stack-functional-stretch"
LINEAGE = "stage10_wave10b_stack_functional_stretch_v1"
MAX_RSS_MIB = 1536.0
FORBIDDEN_EVAL_LANGS = frozenset({"uxntal", "uiua", "icon", "rexx", "snobol4"})

TRACK_A = "stage10_w10b_stack_machines"
TRACK_B = "stage10_w10b_stateful_functional_logic"
TRACK_C = "stage10_w10b_tacit_spec_to_exec"


def _native_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [str(Path.home() / ".local" / "bin"), str(Path.home() / ".nix-profile" / "bin")]
    cur = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    env["PATH"] = os.pathsep.join(merged)
    env["LC_ALL"] = "C"
    return env


def detect_oss_license(repo_dir: Path, fallback: str) -> str:
    """Detect any real OSS license from LICENSE/COPYING/README/source headers."""
    candidates = [
        "LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE.rst", "COPYING",
        "COPYING.txt", "UNLICENSE", "README.md", "README", "license.terms",
    ]
    for name in candidates:
        p = repo_dir / name
        if not p.is_file() or p.is_symlink():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:3500].lower()
        if "gnu affero general public license" in txt or "agpl" in txt:
            return "AGPL-3.0"
        if "gnu lesser general public license" in txt or "lgpl" in txt:
            return "LGPL-3.0" if "version 3" in txt else "LGPL-2.1"
        if "gnu general public license" in txt:
            return "GPL-3.0" if "version 3" in txt else "GPL-2.0"
        if "mozilla public license" in txt:
            return "MPL-2.0"
        if "apache license" in txt:
            return "Apache-2.0"
        if "unlicense" in txt or "public domain" in txt:
            return "Unlicense"
        if "cc0 1.0" in txt or "creative commons zero" in txt:
            return "CC0-1.0"
        if "isc license" in txt or "permission to use, copy, modify, and/or distribute" in txt or "permission to use, copy, modify, and distribute this software" in txt:
            return "ISC"
        if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
            return "MIT"
        if "redistribution and use in source and binary forms" in txt:
            return "BSD-3-Clause" if ("neither the name" in txt or "endorse or promote" in txt) else "BSD-2-Clause"
        if "zlib" in txt:
            return "Zlib"
    return fallback


@contextmanager
def clone_oss_repo(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Shallow `--depth 1 --filter=blob:none` clone deleted immediately on exit."""
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
    with local_tempdir(out_dir, f"w10b_{slug_id(slug)[:16]}_") as td:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {
            **_native_env(),
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
            "GIT_HTTP_LOW_SPEED_TIME": "25",
        }
        last_err = ""
        for attempt in range(4):
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)
            cmd = [
                "git", "clone", "--depth", "1",
                *(["--filter=blob:none"] if attempt == 0 else []),
                "--no-tags", "--single-branch", url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=75)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"git clone timeout (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(["git", "-C", str(rdir), "rev-parse", "HEAD"], text=True).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid 40-char commit SHA for {slug}: {commit!r}")
        lic = detect_oss_license(rdir, fallback_lic)
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
        }
        yield rdir, prov


def _fence_ticks(content: str) -> str:
    return "````" if "```" in content else "```"


def _format_files_block(files: dict[str, str], default_fence: str, heading: str = "### Verbatim OSS & Driver Files") -> str:
    ext_map = {
        ".fs": "forth", ".fth": "forth", ".4th": "forth", ".p4": "forth",
        ".ps": "postscript", ".dc": "text",
        ".ml": "ocaml", ".mli": "ocaml",
        ".erl": "erlang", ".hrl": "erlang", ".escript": "erlang",
        ".pl": "prolog",
        ".tcl": "tcl", ".awk": "awk", ".jq": "jq",
        ".rkt": "racket", ".scm": "scheme",
        ".json": "json", ".txt": "text",
    }
    parts = [heading]
    for path, content in files.items():
        fence = ext_map.get(Path(path).suffix.lower(), default_fence)
        body = content.rstrip("\n")
        ticks = _fence_ticks(body)
        parts.append(f"\n#### `{path}`\n{ticks}{fence}\n{body}\n{ticks}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Concise Language & Stack-Effect Manuals (for 10B-A & 10B-C spec-to-exec)
# ---------------------------------------------------------------------------

MANUAL_FORTH = """### Concise Forth (Gforth / ANS Forth) Stack-Effect Manual
- **Dual-Stack Architecture**: Parameter/Data Stack `( bottom ... top )` and Return Stack `R:( ... )`. Words operate postfix (RPN).
- **Stack Manipulation**: `DUP ( a -- a a )`, `DROP ( a -- )`, `SWAP ( a b -- b a )`, `OVER ( a b -- a b a )`, `ROT ( a b c -- b c a )`, `NIP ( a b -- b )`, `2DROP ( a b -- )`, `PICK ( xu ... x0 u -- xu ... x0 xu )`.
- **Return Stack**: `>R ( a -- ) ( R: -- a )`, `R@ ( -- a ) ( R: a -- a )`, `R> ( -- a ) ( R: a -- )`.
- **Arithmetic & Logic**: `+ - * / MOD 1+ 1- 2* NEGATE = <> < > 0= AND OR XOR INVERT`; booleans are `-1` (true) and `0` (false).
- **Memory & Definitions**: `VARIABLE name` pushes address; `@ ( addr -- x )` fetch, `! ( x addr -- )` store, `+! ( n addr -- )` add-to-cell, `C@ / C!` byte fetch/store; `CELLS` multiplies by cell size; `CREATE name ... DOES>` builds defining words.
- **Control Flow**: `flag IF ... ELSE ... THEN`; `limit start DO ... LOOP` (index `I`, outer `J`, step `+LOOP`); `BEGIN ... flag WHILE ... REPEAT`; `BEGIN ... flag UNTIL`."""

MANUAL_POSTSCRIPT = """### Concise PostScript Stack & Dictionary Manual
- **Stacks**: Operand stack (RPN postfix), Dictionary stack (`dict begin ... end` scopes `def` bindings), Execution stack.
- **Literals & Names**: `/name` pushes literal name; `name` looks up and executes procedure `{ ... }` or pushes value; `(str)` is a mutable byte string; `[ ... ]` builds an array; `16#HEX` is hex integer.
- **Stack Operators**: `dup ( a -- a a )`, `pop ( a -- )`, `exch ( a b -- b a )`, `index ( an..a0 n -- an..a0 an )`, `roll ( n j -- )` rotates top `n` items by `j`, `count` pushes stack depth, `mark / counttomark`.
- **Arithmetic & Bitwise**: `add sub mul div idiv mod neg abs eq ne lt le gt ge and or xor not bitshift` (positive shift = left, negative = right).
- **Collections & Control**: `get ( coll idx -- val )`, `put ( coll idx val -- )`, `length`, `getinterval`, `search ( str seek -- post match pre true | str false )`; `cond { t } if`, `cond { t } { f } ifelse`, `init step limit { body } for`, `n { body } repeat`, `{ body } loop` (`exit` breaks). `cvn` string->name, `cvx` make executable, `exec` execute."""

MANUAL_DC = """### Concise Unix `dc` RPN Stack, Register & Macro Manual
- **Data Model**: Arbitrary-precision RPN main stack + single-character named registers `a..z`, `A..Z`, `_`, each holding a value/macro stack plus an indexed array (`:R` store, `;R` load). Negative numbers use prefix `_` (e.g., `_1`).
- **Stack & Arithmetic**: `+ - * / % ^` (pop top two, push result), `d` (duplicate top), `r` (swap top two), `c` (clear stack), `z` (push current stack depth), `k` (set decimal precision), `i` (set input radix, e.g., `16 i` reads hex), `o` (set output radix).
- **Registers & Arrays**: `sR` pops top into register `R`; `lR` pushes copy of register `R`; `SR`/`LR` push/pop register `R`'s own stack; `idx :R` pops `idx` then `val` and sets `R[idx]=val`; `idx ;R` pops `idx` and pushes `R[idx]`.
- **Macros & Conditionals**: `[...]` pushes an executable string macro; `x` pops and executes a macro; `q` quits 2 macro levels (or program); `n Q` quits `n` macro levels; `?` reads and executes one line from stdin.
- **Comparison Branches**: `=R`, `<R`, `>R`, `!=R`, `!<R`, `!>R` pop top (`a`), then next (`b`), and execute macro in register `R` if `a <op> b` (NOTE `dc`'s operand order: top-of-stack is LHS, second-from-top is RHS! E.g. `0 5 <M` tests `5 < 0` = false; `5 0 <M` tests `0 < 5` = true!).
- **Output**: `p` prints top + newline (without popping); `P` pops and prints raw ASCII character/string without newline."""

MANUAL_TCL = """### Concise Tcl 8.6 Spec-to-Exec Manual
- **Everything Is a String & Command**: Each line is `cmd arg1 arg2 ...`; `[cmd ...]` performs command substitution; `$var` substitutes variable value; `{...}` suppresses substitution (used for proc bodies, expressions, and raw lists); `"..."` allows `$` and `[...]` inside.
- **Variables & Scope**: `set var val` assigns; `incr var ?n?` increments; `upvar ?level? otherVar localVar` aliases a caller's variable by name (pass-by-reference!). `namespace eval ::ns { ... }` scopes procedures and variables.
- **Expressions & Lists**: `expr { ... }` evaluates math/logic/comparisons; lists are whitespace/brace-structured strings manipulated by `list`, `lindex`, `llength`, `lappend`, `lrange`, `lassign`, `lsort`, `foreach`.
- **Strings & Regex**: `string match/length/range/index/map/trim`, `regexp`, `regsub`, `split`, `join`, `format`, `scan`.
- **Control & Errors**: `if {cond} {...} elseif {...} else {...}`, `switch`, `while`, `for`, `proc name {args} {body}` (`args` captures variadic tail; `{param default}` defines default), `catch {script} resultVar` returns 0 on ok, 1 on error."""

MANUAL_AWK = """### Concise AWK (`mawk` / POSIX AWK) Pattern-Action Manual
- **Execution Model**: `BEGIN { ... }` runs once before input; each `pattern { action }` runs per input record (`$0` = full line, `$1..$NF` = fields split by `FS`, `NR` = record number, `NF` = field count); `END { ... }` runs after EOF. `next` skips remaining rules for current record.
- **Variables & Arrays**: Uninitialized variables default to `0` or `""` depending on context. All arrays are associative string-keyed hash maps (`arr[k]`, `k in arr`, `delete arr[k]`, `for (k in arr)`).
- **Strings & Regex**: String concatenation is juxtaposition (`a b`); `~` / `!~` regex match; `substr(s, pos, len)` is **1-indexed**; `index(s, t)` returns 1-based position or `0`; `split(s, a, sep)` returns element count; `sub/gsub(re, repl, target)` mutates `target` in place; `match(s, re)` sets `RSTART` and `RLENGTH`.
- **Functions & I/O**: User functions declare local variables as extra trailing parameters (`function f(a,    loc)`). `getline var < file` reads next line into `var`."""

MANUAL_JQ = """### Concise Tacit `jq` Filter-Pipeline Manual
- **Dataflow Model**: Every expression is a filter taking JSON input `.` and producing a stream of 0, 1, or more JSON outputs. `f | g` pipes every output of `f` into `g`; `f, g` concatenates outputs of `f` then `g` on the same input `.`.
- **Variables & Functions**: `expr as $x | body` binds `$x` without changing `.` for `body`. `def name(f; g): body;` defines a filter (arguments without `$` are lazy filter closures; `$arg` binds by value).
- **Constructors & Indexing**: `[f]` collects stream `f` into an array; `{k: f}` constructs object; `.[]` iterates array/object values; `.[i]` indexes; `.[a:b]` slices.
- **Control & Reduction**: `if c then t elif c2 then t2 else f end`, `select(cond)` emits `.` iff truthy (only `false` and `null` are falsy), `empty` emits 0 outputs; `reduce expr as $x (init; update)` folds a stream; `while(cond; update)` / `until(cond; update)` iterate; `recurse(f)` traverses recursively; `explode`/`implode` convert UTF-8 string <-> codepoint array; `floor` truncates toward `-inf`."""

MANUAL_RACKET = """### Concise Scheme / Racket (`#lang racket`) Spec-to-Exec Manual
- **Evaluation & Lists**: Prefix S-expressions `(fn arg1 arg2 ...)`, strictly evaluated left-to-right; `'datum` quotes literal symbols/lists; `cons`, `car`/`first`, `cdr`/`rest`, `null?`, `list`, `append`, `map`, `foldl`, `foldr`.
- **Bindings & Closures**: `(define (f x ...) body)` defines functions; `(let ([x e] ...) body)` binds in parallel; `(let* ([x e] ...) body)` binds sequentially; `(lambda (x ...) body)` captures lexical closures (essential for CPS continuations `k`!).
- **Structs & Pattern Matching**: `(struct name (f1 f2) #:transparent)` creates constructor `name`, predicate `name?`, and accessors `name-f1`, `name-f2`; `(cond [test expr] ... [else expr])` branches sequentially; `(eq? a b)` / `(equal? a b)` compare identity / structural equality."""

# ---------------------------------------------------------------------------
# Live Native Runners for All 10 Languages
# ---------------------------------------------------------------------------

def _run_cmd(cmd: list[str], cwd: Path, stdin_text: str | None = None, timeout_s: int = 30) -> dict[str, Any]:
    r = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_native_env(),
        input=stdin_text,
        stdin=None if stdin_text is not None else subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return {"returncode": int(r.returncode), "stdout": r.stdout, "stderr": r.stderr}


def run_exec_workspace(
    runtime: str,
    workspace_files: dict[str, str],
    cmd: list[str],
    stdin_text: str | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"w10b_run_{runtime}_") as td:
        root = Path(td)
        for rel, content in workspace_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        res = _run_cmd(cmd, root, stdin_text=stdin_text, timeout_s=timeout_s)
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Runtime {runtime} failed (rc={res['returncode']}): "
                f"cmd={cmd}\nstdout={res['stdout'][:300]}\nstderr={res['stderr'][:300]}"
            )
        return res


def _mutate_json(expected: Any) -> Any:
    """Deterministic negative JSON mutation guaranteed to fail semantic_json_equal."""
    if isinstance(expected, dict):
        bad = dict(expected)
        for k, v in list(bad.items()):
            if type(v) is int:
                bad[k] = v + 7
                return bad
            if type(v) is float:
                bad[k] = v + 1.25
                return bad
            if type(v) is bool:
                bad[k] = not v
                return bad
            if isinstance(v, str):
                bad[k] = v + "_WRONG"
                return bad
            if isinstance(v, list):
                bad[k] = list(v) + ["__WRONG__"]
                return bad
            if isinstance(v, dict):
                bad[k] = {**v, "__wrong__": 1}
                return bad
        bad["__wrong__"] = True
        return bad
    if isinstance(expected, list):
        return list(expected) + ["__WRONG__"]
    return {"__wrong__": True}


def _verify_live(row: dict[str, Any], gold_pred: str, neg_pred: str) -> tuple[dict[str, Any], dict[str, Any]]:
    g = dispatch_unified_verifier(row, gold_pred)
    if not g.get("passed"):
        raise RuntimeError(f"{row['id']}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_pred)
    if n.get("passed"):
        raise RuntimeError(f"{row['id']}: NEG unexpectedly PASSED dispatch_unified_verifier: {n}")
    return g, n


def build_exec_task(
    *,
    task_id: str,
    split: str,
    track: str,
    subtrack: str,
    language: str,
    runtime_name: str,
    slug: str,
    fallback_lic: str,
    oss_file_map: list[tuple[str, str]],
    extra_files: dict[str, str],
    cmd: list[str],
    cmd_display: str,
    stdin_text: str | None,
    manual: str,
    schema_desc: str,
    output_parser: Callable[[str], dict[str, Any]],
    out_dir: Path,
    used_repos: set[str],
    float_tol: float = 1e-6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if language.lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench eval language: {language}")

    with clone_oss_repo(slug, fallback_lic, out_dir, used_repos) as (rdir, prov):
        ws: dict[str, str] = {}
        oss_paths: list[str] = []
        for repo_rel, ws_name in oss_file_map:
            p = rdir / repo_rel
            if not p.is_file():
                raise RuntimeError(f"{task_id}: missing file {repo_rel} in {slug}")
            ws[ws_name] = p.read_text(encoding="utf-8", errors="replace")
            oss_paths.append(repo_rel)
        for k, v in extra_files.items():
            ws[k] = v

        res = run_exec_workspace(runtime_name, ws, cmd, stdin_text=stdin_text)
        expected = output_parser(res["stdout"])
        gold_json = json.dumps(expected, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), ensure_ascii=False, separators=(',', ':'))}\n```"

        sys_p = (
            f"You are an exact mental execution engine for {language} ({runtime_name}). "
            "Read the concise language manual, verbatim open-source module(s), driver, and input carefully. "
            "Trace the stateful execution step-by-step and return ONLY the exact flat semantic JSON object "
            "inside a single ```json ... ``` code block matching every requested key, type, and ordering."
        )
        sections = [
            f"Execute the following verbatim real-OSS `{language}` program from `{slug}` "
            f"(license: `{prov['license']}`, commit `{prov['revision'][:10]}`).",
        ]
        if manual:
            sections.append(manual)
        sections.append(_format_files_block(ws, language))
        if stdin_text is not None:
            sections.append(f"### Stdin Input\n```text\n{stdin_text.rstrip(chr(10))}\n```")
        sections.append(f"### Exact Native Invocation\n`{cmd_display}`")
        sections.append(
            f"### Required Output Schema\n{schema_desc}\n\n"
            "Return ONLY the exact JSON object inside a single ```json ... ``` code block."
        )
        usr_p = "\n\n".join(sections)

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": split,
            "track": track,
            "subtrack": subtrack,
            "language": language,
            "runtime": runtime_name,
            "lineage": LINEAGE,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "oss_files": oss_paths,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": gold_ans},
            ],
            "verifier": {
                "kind": "wave31_exec_json",
                "language": language,
                "expectedOutput": expected,
                "float_tol": float_tol,
            },
        }
        g, n = _verify_live(row, gold_ans, neg_ans)
        used_repos.add(normalize_repo_url(slug))
        log = {
            "id": task_id,
            "track": track,
            "subtrack": subtrack,
            "split": split,
            "mode": "exec",
            "language": language,
            "runtime": runtime_name,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "oss_files": oss_paths,
            "prompt_chars": len(usr_p),
            "gold_chars": len(gold_ans),
            "gold_passed": bool(g["passed"]),
            "neg_rejected": not bool(n["passed"]),
        }
        return row, log


def build_bugfix_task(
    *,
    task_id: str,
    split: str,
    track: str,
    subtrack: str,
    language: str,
    runtime_name: str,
    slug: str,
    fallback_lic: str,
    oss_file_map: list[tuple[str, str]],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    test_file_name: str,
    test_file_content: str,
    run_config: dict[str, Any],
    manual: str,
    goal_desc: str,
    out_dir: Path,
    used_repos: set[str],
    pass_marker: str = "WAVE10B_PASS",
) -> tuple[dict[str, Any], dict[str, Any]]:
    if language.lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench eval language: {language}")

    with clone_oss_repo(slug, fallback_lic, out_dir, used_repos) as (rdir, prov):
        clean_ws: dict[str, str] = {}
        oss_paths: list[str] = []
        for repo_rel, ws_name in oss_file_map:
            p = rdir / repo_rel
            if not p.is_file():
                raise RuntimeError(f"{task_id}: missing file {repo_rel} in {slug}")
            clean_ws[ws_name] = p.read_text(encoding="utf-8", errors="replace")
            oss_paths.append(repo_rel)
        clean_ws[test_file_name] = test_file_content

        clean_src = clean_ws[bug_file]
        if clean_src.count(bug_old) != 1:
            raise RuntimeError(f"{task_id}: bug_old occurred {clean_src.count(bug_old)} times in {bug_file}")
        buggy_src = clean_src.replace(bug_old, bug_new, 1)
        buggy_ws = dict(clean_ws)
        buggy_ws[bug_file] = buggy_src

        # 1. Verify clean upstream OSS passes native tests
        clean_res = run_native_workspace(language, clean_ws, run_config)
        if not clean_res["compile_ok"] or clean_res["returncode"] != 0 or pass_marker not in clean_res["stdout"]:
            raise RuntimeError(
                f"{task_id}: CLEAN upstream failed! compile_ok={clean_res['compile_ok']} "
                f"rc={clean_res['returncode']} out={clean_res['stdout'][:250]} err={clean_res['stderr'][:250]}"
            )
        # 2. Verify buggy workspace compiles/loads cleanly and FAILS native tests
        buggy_res = run_native_workspace(language, buggy_ws, run_config)
        if not buggy_res["compile_ok"]:
            raise RuntimeError(f"{task_id}: BUGGY workspace failed to compile/load: {buggy_res['error']}")
        if buggy_res["returncode"] == 0 and pass_marker in buggy_res["stdout"]:
            raise RuntimeError(f"{task_id}: BUGGY workspace unexpectedly PASSED tests!")

        failing_out = (buggy_res["stdout"] + "\n" + buggy_res["stderr"]).strip()[:1200]
        ticks = _fence_ticks(clean_src)
        gold_ans = f"{ticks}{language}\n{clean_src.rstrip(chr(10))}\n{ticks}"
        neg_ans = f"{ticks}{language}\n{buggy_src.rstrip(chr(10))}\n{ticks}"

        sys_p = (
            f"You are an expert {language} engineer repairing real open-source modules. "
            f"Identify the localized semantic defect in `{bug_file}` and return ONLY the complete "
            f"repaired source code for `{bug_file}` inside a single ```{language} ... ``` code block."
        )
        sections = [
            f"Repair the localized semantic defect in `{bug_file}` from real-OSS `{slug}` "
            f"(license: `{prov['license']}`, commit `{prov['revision'][:10]}`).",
        ]
        if manual:
            sections.append(manual)
        sections.append(_format_files_block(buggy_ws, language, heading="### Workspace Files"))
        sections.append(
            f"### Failing Native Test Output (exit code {buggy_res['returncode']})\n"
            f"```text\n{failing_out or '(non-zero exit, no stdout)'}\n```"
        )
        sections.append(
            f"### Repair Objective\n{goal_desc}\n"
            f"Return ONLY the complete repaired `{bug_file}` inside a single ```{language} ... ``` code block."
        )
        usr_p = "\n\n".join(sections)

        row = {
            "id": task_id,
            "task_id": task_id,
            "split": split,
            "track": track,
            "subtrack": subtrack,
            "language": language,
            "runtime": runtime_name,
            "lineage": LINEAGE,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "oss_files": oss_paths,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": gold_ans},
            ],
            "verifier": {
                "kind": "wave31_native_bugfix",
                "language": language,
                "bug_file": bug_file,
                "workspace_files": buggy_ws,
                "run_config": run_config,
                "pass_marker": pass_marker,
                "expected_stdout": clean_res["stdout"].strip(),
                "expected_final_files": clean_res["final_files"],
            },
        }
        g, n = _verify_live(row, gold_ans, neg_ans)
        used_repos.add(normalize_repo_url(slug))
        log = {
            "id": task_id,
            "track": track,
            "subtrack": subtrack,
            "split": split,
            "mode": "bugfix",
            "language": language,
            "runtime": runtime_name,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "oss_files": oss_paths,
            "prompt_chars": len(usr_p),
            "gold_chars": len(gold_ans),
            "gold_passed": bool(g["passed"]),
            "neg_rejected": not bool(n["passed"]),
        }
        return row, log


# ---------------------------------------------------------------------------
# Output Parsers
# ---------------------------------------------------------------------------

def _parse_last_json(stdout: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Empty stdout")
    obj = json.loads(lines[-1])
    if not isinstance(obj, dict):
        raise RuntimeError(f"Expected JSON object, got {type(obj).__name__}: {lines[-1][:120]}")
    return obj


def _parse_kv_lines(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ln in stdout.splitlines():
        s = ln.strip()
        if "=" in s:
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if re.fullmatch(r"-?\d+", v):
                out[k] = int(v)
            elif v in ("true", "false"):
                out[k] = (v == "true")
            else:
                out[k] = v
    if not out:
        raise RuntimeError(f"No key=val lines parsed from stdout: {stdout[:200]!r}")
    return out


# ---------------------------------------------------------------------------
# Track 10B-A (7 train / 3 dev = 10 tasks): Forth + PostScript + dc
# ---------------------------------------------------------------------------

def mine_track_10ba(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train, dev, logs = [], [], []
    print("\n=== [Track 10B-A] Stack Machines: Forth (gforth) + PostScript (gs) + dc (7 train / 3 dev) ===", flush=True)

    def _rec(row: dict[str, Any], log: dict[str, Any]) -> None:
        (train if row["split"] == "train" else dev).append(row)
        logs.append(log)
        print(f"  [10B-A {len(logs):02d}/10] {row['split']:5s} {row['language']:10s} {log['mode']:6s} {row['id']:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    # A01 (train, Forth exec): chmykh/apl-life (Conway's Game of Life in APL-in-Forth)
    def _parse_apl_life(s: str) -> dict[str, Any]:
        lines = [ln.strip() for ln in s.splitlines()]
        i1 = next(i for i, l in enumerate(lines) if l == "The glider:")
        i2 = next(i for i, l in enumerate(lines) if l == "The glider after 4 steps:")
        g0 = [[int(x) for x in lines[i1 + 1 + r].split()] for r in range(6)]
        g4 = [[int(x) for x in lines[i2 + 1 + r].split()] for r in range(6)]
        return {
            "init_grid": g0,
            "after4_grid": g4,
            "init_live": sum(sum(r) for r in g0),
            "after4_live": sum(sum(r) for r in g4),
        }

    _rec(*build_exec_task(
        task_id="w10b-a01-forth-exec-apllife",
        split="train", track=TRACK_A, subtrack="forth_exec_apl_life",
        language="forth", runtime_name="gforth",
        slug="chmykh/apl-life", fallback_lic="GPL-2.0",
        oss_file_map=[("apl-life.fs", "apl-life.fs")],
        extra_files={},
        cmd=["gforth", "apl-life.fs"],
        cmd_display="gforth apl-life.fs",
        stdin_text=None,
        manual=MANUAL_FORTH,
        schema_desc=(
            "`apl-life.fs` implements APL array operators in Forth and executes Conway's Game of Life "
            "(`life`) 4 times on the 6x6 glider `grid` (wrapping toroidally via `⊖`/`⌽`). "
            "Return JSON with keys: `init_grid` (6x6 list of 0/1 ints printed after `The glider:`), "
            "`after4_grid` (6x6 list of 0/1 ints printed after `The glider after 4 steps:`), "
            "`init_live` (int), and `after4_live` (int)."
        ),
        output_parser=_parse_apl_life,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A02 (train, Forth exec): schani/forthlisp (Lisp interpreter written in Forth)
    _rec(*build_exec_task(
        task_id="w10b-a02-forth-exec-forthlisp",
        split="train", track=TRACK_A, subtrack="forth_exec_forthlisp",
        language="forth", runtime_name="gforth",
        slug="schani/forthlisp", fallback_lic="MIT",
        oss_file_map=[("lisp.fs", "lisp.fs")],
        extra_files={
            "driver.fs": (
                "include lisp.fs\n"
                ": run\n"
                "  s\" (define a (+ (* 3 4) (- 10 3))) "
                "(define sq (lambda (x) (* x x))) "
                "(define pair (cons 7 11)) "
                "(display a) "
                "(display (sq 5)) "
                "(display (+ (car pair) (cdr pair))) "
                "(display (cond ((eq? 4 5) 100) ((eq? a 19) (* 2 a)) (t 0))) \"\n"
                "  lisp-load-from-string drop cr ;\n"
                "run bye\n"
            ),
        },
        cmd=["gforth", "driver.fs"],
        cmd_display="gforth driver.fs",
        stdin_text=None,
        manual=MANUAL_FORTH,
        schema_desc=(
            "`lisp.fs` implements a Lisp interpreter in Forth; `driver.fs` evaluates the Lisp program string via "
            "`lisp-load-from-string`, printing 4 space-separated integers via `(display ...)`. Return JSON with integer keys: "
            "`a` (1st output), `sq5` (2nd output), `sum_pair` (3rd output), and `cond_val` (4th output)."
        ),
        output_parser=lambda s: dict(zip(("a", "sq5", "sum_pair", "cond_val"), [int(x) for x in s.strip().split()[-4:]])),
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A03 (train, Forth bugfix): jacereda/fina-forth (benchmarks/sieve.fs)
    _rec(*build_bugfix_task(
        task_id="w10b-a03-forth-bugfix-finaf",
        split="train", track=TRACK_A, subtrack="forth_bugfix_sieve",
        language="forth", runtime_name="gforth",
        slug="jacereda/fina-forth", fallback_lic="BSD-3-Clause",
        oss_file_map=[("benchmarks/sieve.fs", "sieve.fs")],
        bug_file="sieve.fs",
        bug_old="DO  0 I C! DUP  +LOOP",
        bug_new="DO  0 I C! DUP 1+ +LOOP",
        test_file_name="test_sieve.fs",
        test_file_content=(
            "include sieve.fs\n"
            ": assert-eq ( actual expected -- ) <> if .\" FAIL\" cr 1 (bye) then ;\n"
            "flags 8190 + eflag !\n"
            "primes 1899 assert-eq\n"
            "flags 100 + eflag !\n"
            "primes 45 assert-eq\n"
            ".\" WAVE10B_PASS\" cr\n"
            "bye\n"
        ),
        run_config={"entry": "test_sieve.fs", "timeout_s": 20},
        manual=MANUAL_FORTH,
        goal_desc=(
            "Fix the Sieve of Eratosthenes stride bug in `PRIMES` inside `sieve.fs` so marking odd composites "
            "advances by the exact prime stride and `gforth test_sieve.fs` prints `WAVE10B_PASS`."
        ),
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A04 (train, PostScript exec): nst/bfps (Brainfuck interpreter written in PostScript)
    _rec(*build_exec_task(
        task_id="w10b-a04-ps-exec-bfps",
        split="train", track=TRACK_A, subtrack="ps_exec_bfps",
        language="postscript", runtime_name="gs",
        slug="nst/bfps", fallback_lic="MIT",
        oss_file_map=[("bf_ops.ps", "bf_ops.ps")],
        extra_files={
            "pre.ps": (
                "/buf_out 64 string def /buf_i 0 def\n"
                "/show { dup length 0 gt { 0 get buf_out exch buf_i exch put /buf_i buf_i 1 add def } { pop } ifelse } def\n"
                "/findfont { pop 1 dict } def /scalefont { pop } def /setfont { pop } def /moveto { pop pop } def\n"
            ),
            "post.ps": (
                "({\x22output\x22:\x22) print buf_out 0 buf_i getinterval print (\x22,\x22len\x22:) print buf_i =only (,\x22cell0\x22:) print M 0 get =only (,\x22ptr\x22:) print m =only (}\n) print\n"
            ),
        },
        cmd=["gs", "-q", "-dNODISPLAY", "-dBATCH", "pre.ps", "bf_ops.ps", "post.ps"],
        cmd_display="gs -q -dNODISPLAY -dBATCH pre.ps bf_ops.ps post.ps",
        stdin_text=None,
        manual=MANUAL_POSTSCRIPT,
        schema_desc=(
            "`pre.ps` intercepts `show` to capture each single-byte character emitted by the Brainfuck `.` instruction "
            "into `buf_out`, then `bf_ops.ps` executes its embedded Brainfuck program `P`, and `post.ps` prints JSON "
            "with keys: `output` (string), `len` (int), `cell0` (int value of `M[0]`), `ptr` (int final tape pointer `m`)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A05 (train, PostScript exec): nst/PSChess (Chess board & coordinate engine in PostScript)
    _rec(*build_exec_task(
        task_id="w10b-a05-ps-exec-pschess",
        split="train", track=TRACK_A, subtrack="ps_exec_pschess",
        language="postscript", runtime_name="gs",
        slug="nst/PSChess", fallback_lic="MIT",
        oss_file_map=[("logic_board.ps", "logic_board.ps")],
        extra_files={
            "driver.ps": (
                "/b CreateBoard_b_ def\n"
                "/idx_e2 (e2) _coord_Index_i_ def\n"
                "/idx_e4 (e4) _coord_Index_i_ def\n"
                "/p_e1 b (e1) _board_coord_Piece_p_ def\n"
                "/p_d8 b (d8) _board_coord_Piece_p_ def\n"
                "/wk_idx b (K) _board_piece_PieceIndex_i_ def\n"
                "/wk_coord wk_idx _index_Coord_c_ def\n"
                "/rev [10 20 30 40] _a_DupReversed_a_ def\n"
                "/w_ok p_e1 _piece_IsWhite_b_ def\n"
                "/b_ok p_d8 _piece_IsBlack_b_ def\n"
                "/e_ok b (e4) _board_coord_Piece_p_ _piece_IsEmpty_b_ def\n"
                "({\x22idx_e2\x22:) print idx_e2 =only\n"
                "(,\x22idx_e4\x22:) print idx_e4 =only\n"
                "(,\x22p_e1\x22:\x22) print p_e1 print (\x22) print\n"
                "(,\x22p_d8\x22:\x22) print p_d8 print (\x22) print\n"
                "(,\x22wk_coord\x22:\x22) print wk_coord print (\x22) print\n"
                "(,\x22rev_first\x22:) print rev 0 get =only\n"
                "(,\x22rev_last\x22:) print rev 3 get =only\n"
                "(,\x22w_ok\x22:) print w_ok {(true)}{(false)} ifelse print\n"
                "(,\x22b_ok\x22:) print b_ok {(true)}{(false)} ifelse print\n"
                "(,\x22e_ok\x22:) print e_ok {(true)}{(false)} ifelse print\n"
                "(}\n) print\n"
            )
        },
        cmd=["gs", "-q", "-dNODISPLAY", "-dBATCH", "logic_board.ps", "driver.ps"],
        cmd_display="gs -q -dNODISPLAY -dBATCH logic_board.ps driver.ps",
        stdin_text=None,
        manual=MANUAL_POSTSCRIPT,
        schema_desc=(
            "Return JSON with keys: `idx_e2` (int), `idx_e4` (int), `p_e1` (string), `p_d8` (string), "
            "`wk_coord` (string), `rev_first` (int), `rev_last` (int), `w_ok` (bool), `b_ok` (bool), `e_ok` (bool)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A06 (train, dc exec): opentechschool-zurich/30-min-exercises (boyer-moore.dc)
    _rec(*build_exec_task(
        task_id="w10b-a06-dc-exec-boyermoore",
        split="train", track=TRACK_A, subtrack="dc_exec_boyer_moore",
        language="dc", runtime_name="dc",
        slug="opentechschool-zurich/30-min-exercises", fallback_lic="BSD-3-Clause",
        oss_file_map=[("majority/cyrill/boyer-moore.dc", "boyer-moore.dc")],
        extra_files={
            "driver.dc": (
                "# Run verbatim boyer-moore.dc first, then reuse its macro `l` on a second vote stack\n"
                "c 4 7 4 4 9 4 2 0 llx lmp\n"
                "# And a third stack where majority appears at the end\n"
                "c 5 2 5 8 8 8 8 0 llx lmp\n"
            )
        },
        cmd=["dc", "-f", "boyer-moore.dc", "-f", "driver.dc"],
        cmd_display="dc -f boyer-moore.dc -f driver.dc",
        stdin_text=None,
        manual=MANUAL_DC,
        schema_desc=(
            "`boyer-moore.dc` runs Boyer-Moore majority vote on `1 1 2 1 3 1` (printing the winner), then "
            "`driver.dc` invokes the exact macro `l` stored by `boyer-moore.dc` on two more stacks. "
            "Return JSON with keys: `run1_winner` (int), `run2_winner` (int), `run3_winner` (int)."
        ),
        output_parser=lambda s: {
            "run1_winner": int(s.strip().splitlines()[0]),
            "run2_winner": int(s.strip().splitlines()[1]),
            "run3_winner": int(s.strip().splitlines()[2]),
        },
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A07 (train, dc exec): Alhadis/.files (bin/dehex)
    _rec(*build_exec_task(
        task_id="w10b-a07-dc-exec-dehex",
        split="train", track=TRACK_A, subtrack="dc_exec_dehex",
        language="dc", runtime_name="dc",
        slug="Alhadis/.files", fallback_lic="ISC",
        oss_file_map=[("bin/dehex", "dehex.dc")],
        extra_files={},
        cmd=["dc", "-f", "dehex.dc"],
        cmd_display="dc -f dehex.dc < stdin",
        stdin_text="53 54 41 43 4B 0A\n46 4F 52 54 48 0A\n",
        manual=MANUAL_DC,
        schema_desc=(
            "`dehex.dc` switches input radix to base-16, reads each line of space-separated hex bytes via `?`, "
            "stores them in array `B` via macro `S`, and emits raw ASCII via macro `P`. "
            "Return JSON with keys: `lines` (list of decoded uppercase ASCII strings) and `total_chars` (int sum of line lengths)."
        ),
        output_parser=lambda s: {
            "lines": [ln for ln in s.splitlines() if ln],
            "total_chars": sum(len(ln) for ln in s.splitlines() if ln),
        },
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A08 (dev, Forth exec): SirWumpus/post4 (examples/lifo.p4 — software dual-stack LIFO)
    _rec(*build_exec_task(
        task_id="w10b-a08-forth-exec-lifo",
        split="dev", track=TRACK_A, subtrack="forth_exec_lifo_stack",
        language="forth", runtime_name="gforth",
        slug="SirWumpus/post4", fallback_lic="BSD-2-Clause",
        oss_file_map=[("examples/lifo.p4", "lifo.p4")],
        extra_files={
            "driver.fs": (
                "1 cells constant /CELL\n"
                ": reserve ( u -- addr ) here swap allot ;\n"
                "include lifo.p4\n"
                "8 lifo st\n"
                ": st-sum ( lifo -- sum ) 0 swap pbounds ?do i @ + cell +loop ;\n"
                ": st-depth ( lifo -- n ) dup @ swap cell+ - /CELL / ;\n"
                "10 st push 25 st push 40 st push\n"
                "st pop constant p1\n"
                "17 st push 33 st push\n"
                "st st-sum constant s1\n"
                "st st-depth constant d1\n"
                "st pop constant p2\n"
                "st pclear\n"
                "99 st push\n"
                "st st-sum constant s2\n"
                "st st-depth constant d2\n"
                ": q 34 emit ;\n"
                "cr .\" {\" q .\" p1\" q .\" :\" p1 0 .r\n"
                ".\" ,\" q .\" s1\" q .\" :\" s1 0 .r\n"
                ".\" ,\" q .\" d1\" q .\" :\" d1 0 .r\n"
                ".\" ,\" q .\" p2\" q .\" :\" p2 0 .r\n"
                ".\" ,\" q .\" s2\" q .\" :\" s2 0 .r\n"
                ".\" ,\" q .\" d2\" q .\" :\" d2 0 .r .\" }\" cr\n"
                "bye\n"
            )
        },
        cmd=["gforth", "driver.fs"],
        cmd_display="gforth driver.fs",
        stdin_text=None,
        manual=MANUAL_FORTH,
        schema_desc=(
            "`lifo.p4` implements a software LIFO stack (`lifo`, `push`, `pop`, `pclear`, `pbounds`). "
            "Return JSON with integer keys: `p1` (first popped value), `s1` (sum after pushing 17 and 33), "
            "`d1` (depth at that point), `p2` (second popped value), `s2` (sum after `pclear` and pushing 99), `d2` (final depth)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A09 (dev, Forth bugfix): luginf/lugforth (examples/lessons/13_sqrt.fs)
    _rec(*build_bugfix_task(
        task_id="w10b-a09-forth-bugfix-lugforth",
        split="dev", track=TRACK_A, subtrack="forth_bugfix_isqrt",
        language="forth", runtime_name="gforth",
        slug="luginf/lugforth", fallback_lic="Apache-2.0",
        oss_file_map=[("examples/lessons/13_sqrt.fs", "isqrt.fs")],
        bug_file="isqrt.fs",
        bug_old="dup 2* 1+ rot + swap 1+",
        bug_new="dup 2* rot + swap 1+",
        test_file_name="test_isqrt.fs",
        test_file_content=(
            "include isqrt.fs\n"
            ": assert-eq ( actual expected -- ) <> if .\" FAIL\" cr 1 (bye) then ;\n"
            "0 isqrt 0 assert-eq\n"
            "1 isqrt 1 assert-eq\n"
            "16 isqrt 4 assert-eq\n"
            "99 isqrt 9 assert-eq\n"
            "100 isqrt 10 assert-eq\n"
            "625 isqrt 25 assert-eq\n"
            "10000 isqrt 100 assert-eq\n"
            ".\" WAVE10B_PASS\" cr\n"
            "bye\n"
        ),
        run_config={"entry": "test_isqrt.fs", "timeout_s": 20},
        manual=MANUAL_FORTH,
        goal_desc=(
            "Fix the odd-number step calculation in `isqrt` inside `isqrt.fs` (remember `(k+1)^2 - k^2 = 2k + 1`) "
            "so all integer square root assertions pass and `gforth test_isqrt.fs` prints `WAVE10B_PASS`."
        ),
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # A10 (dev, PostScript exec): bwipp/postscriptbarcode (contrib/development/lcg64_temper.ps)
    _rec(*build_exec_task(
        task_id="w10b-a10-ps-exec-bwipp",
        split="dev", track=TRACK_A, subtrack="ps_exec_bwipp_lcg64",
        language="postscript", runtime_name="gs",
        slug="bwipp/postscriptbarcode", fallback_lic="MIT",
        oss_file_map=[("contrib/development/lcg64_temper.ps", "lcg64_temper.ps")],
        extra_files={
            "pre.ps": "/loop { 3 exch repeat } def\n",
        },
        cmd=["gs", "-q", "-dNODISPLAY", "-dBATCH", "pre.ps", "lcg64_temper.ps"],
        cmd_display="gs -q -dNODISPLAY -dBATCH pre.ps lcg64_temper.ps",
        stdin_text=None,
        manual=MANUAL_POSTSCRIPT,
        schema_desc=(
            "`pre.ps` overrides `/loop` to run exactly 3 iterations of the main `{ ... } loop` in `lcg64_temper.ps` "
            "(each iteration updates the 64-bit split-limb LCG seed `s0..s3`, applies 32-bit Mersenne-Twister tempering, "
            "scales to `[0, 50000)`, and prints an integer via `==`). Return JSON with key `values` (list of 3 integers)."
        ),
        output_parser=lambda s: {"values": [int(x.strip()) for x in s.splitlines() if x.strip()]},
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    return train, dev, logs


# ---------------------------------------------------------------------------
# Track 10B-B (7 train / 3 dev = 10 tasks): OCaml + Erlang + SWI-Prolog
# ---------------------------------------------------------------------------

def mine_track_10bb(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train, dev, logs = [], [], []
    print("\n=== [Track 10B-B] Stateful Functional/Concurrent/Logic: OCaml + Erlang + Prolog (7 train / 3 dev) ===", flush=True)

    def _rec(row: dict[str, Any], log: dict[str, Any]) -> None:
        (train if row["split"] == "train" else dev).append(row)
        logs.append(log)
        print(f"  [10B-B {len(logs):02d}/10] {row['split']:5s} {row['language']:10s} {log['mode']:6s} {row['id']:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    # B01 (train, OCaml stateful exec): ocaml-multicore/effects-examples (transaction.ml — OCaml 5 Effect.Deep)
    _rec(*build_exec_task(
        task_id="w10b-b01-ocaml-exec-effects",
        split="train", track=TRACK_B, subtrack="ocaml_exec_algebraic_effects",
        language="ocaml", runtime_name="ocaml",
        slug="ocaml-multicore/effects-examples", fallback_lic="ISC",
        oss_file_map=[("transaction.ml", "transaction.ml")],
        extra_files={
            "driver.ml": (
                "#mod_use \"transaction.ml\";;\n"
                "open Transaction.Txn\n"
                "exception Rollback of int\n"
                "let () =\n"
                "  let log = ref [] in\n"
                "  let emit x = log := !log @ [x] in\n"
                "  atomically (fun () ->\n"
                "    let a = ref 100 in\n"
                "    let b = ref 5 in\n"
                "    a := !a + 15;\n"
                "    emit !a;\n"
                "    (try\n"
                "       atomically (fun () ->\n"
                "         a := !a + 50;\n"
                "         b := !b * 4;\n"
                "         emit !a;\n"
                "         raise (Rollback (!a + !b)))\n"
                "     with Rollback v -> emit v);\n"
                "    b := !b + 2;\n"
                "    Printf.printf \"{\\\"final_a\\\":%d,\\\"final_b\\\":%d,\\\"trace\\\":[%s]}\\n\"\n"
                "      !a !b (String.concat \",\" (List.map string_of_int !log))\n"
                "  )\n"
            )
        },
        cmd=["ocaml", "-w", "-a", "driver.ml"],
        cmd_display="ocaml -w -a driver.ml",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`transaction.ml` implements nested transactional rollback via OCaml 5 algebraic effects (`Effect.Deep`). "
            "Trace `driver.ml` (note `transaction.ml` also prints its own top-level lines first, then `driver.ml` prints "
            "the final JSON line). Return JSON with keys: `final_a` (int), `final_b` (int), `trace` (list of 3 ints)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B02 (train, OCaml stateful exec): anuragsoni/routes (src/routes.ml — typed bidirectional URL router)
    _rec(*build_exec_task(
        task_id="w10b-b02-ocaml-exec-routes",
        split="train", track=TRACK_B, subtrack="ocaml_exec_routes",
        language="ocaml", runtime_name="ocaml",
        slug="anuragsoni/routes", fallback_lic="BSD-3-Clause",
        oss_file_map=[("src/routes.ml", "routes.ml")],
        extra_files={
            "driver.ml": (
                "#mod_use \"routes.ml\";;\n"
                "open Routes\n"
                "let r1 = s \"users\" / int / s \"posts\" / str /? nil\n"
                "let r2 = s \"sum\" / int / int /? nil\n"
                "let r3 = s \"health\" /? nil\n"
                "let router = one_of [\n"
                "  r1 @--> (fun uid slug -> Printf.sprintf \"user:%d:%s\" uid slug);\n"
                "  r2 @--> (fun a b -> Printf.sprintf \"sum:%d\" (a + b));\n"
                "  r3 @--> \"ok\";\n"
                "]\n"
                "let run p = match match' router ~target:p with\n"
                "  | FullMatch v -> v | MatchWithTrailingSlash v -> v ^ \"/\" | NoMatch -> \"none\"\n"
                "let () =\n"
                "  let m1 = run \"/users/42/posts/hello?draft=1\" in\n"
                "  let m2 = run \"/sum/17/25/\" in\n"
                "  let m3 = run \"/users/notint/posts/x\" in\n"
                "  let m4 = run \"/health\" in\n"
                "  let printed = sprintf r1 9 \"ocaml\" in\n"
                "  Printf.printf \"{\\\"m1\\\":\\\"%s\\\",\\\"m2\\\":\\\"%s\\\",\\\"m3\\\":\\\"%s\\\",\\\"m4\\\":\\\"%s\\\",\\\"printed\\\":\\\"%s\\\"}\\n\"\n"
                "    m1 m2 m3 m4 printed\n"
            )
        },
        cmd=["ocaml", "-w", "-a", "driver.ml"],
        cmd_display="ocaml -w -a driver.ml",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`routes.ml` implements a pattern-trie URL router (`one_of`, `match'`, `sprintf`). "
            "Return JSON with string keys: `m1`, `m2`, `m3`, `m4`, and `printed`."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B03 (train, OCaml bugfix): odis-labs/streaming (streaming/Types.ml + streaming/Flow.ml)
    _rec(*build_bugfix_task(
        task_id="w10b-b03-ocaml-bugfix-streaming",
        split="train", track=TRACK_B, subtrack="ocaml_bugfix_streaming_flow",
        language="ocaml", runtime_name="ocaml",
        slug="odis-labs/streaming", fallback_lic="ISC",
        oss_file_map=[("streaming/Types.ml", "types.ml"), ("streaming/Flow.ml", "flow.ml")],
        bug_file="flow.ml",
        bug_old="let push (acc, i) x = if i < n then (acc, i + 1) else (k.push acc x, i) in",
        bug_new="let push (acc, i) x = if i <= n then (acc, i + 1) else (k.push acc x, i) in",
        test_file_name="test_flow.ml",
        test_file_content=(
            "#mod_use \"types.ml\";;\n"
            "#mod_use \"flow.ml\";;\n"
            "open Types\n"
            "let list_sink () =\n"
            "  Sink { init = (fun () -> []); push = (fun acc x -> x :: acc); full = (fun _ -> false); stop = List.rev }\n"
            "let run_list flow xs =\n"
            "  let Sink s = Flow.run flow (list_sink ()) in\n"
            "  let rec go st = function\n"
            "    | [] -> s.stop st\n"
            "    | x :: tl -> if s.full st then s.stop st else go (s.push st x) tl\n"
            "  in go (s.init ()) xs\n"
            "let () =\n"
            "  let pipeline = Flow.(drop 2 << filter (fun x -> x mod 2 = 0) << map (fun x -> x * 10)) in\n"
            "  let res = run_list pipeline [1; 2; 3; 4; 5; 6; 7] in\n"
            "  assert (res = [40; 60]);\n"
            "  assert (run_list (Flow.drop 0) [10; 20; 30] = [10; 20; 30]);\n"
            "  assert (run_list (Flow.drop 3) [10; 20; 30; 40] = [40]);\n"
            "  print_endline \"WAVE10B_PASS\"\n"
        ),
        run_config={"mode": "ocaml", "entry": "test_flow.ml", "timeout_s": 20},
        manual="",
        goal_desc=(
            "Fix the off-by-one boundary defect in `Flow.drop` inside `flow.ml` so `drop n` skips exactly `n` elements "
            "and `ocaml -w -a test_flow.ml` prints `WAVE10B_PASS`."
        ),
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B04 (train, Erlang stateful exec): wooga/eredis (src/eredis_parser.erl + include/eredis.hrl)
    _rec(*build_exec_task(
        task_id="w10b-b04-erlang-exec-eredis",
        split="train", track=TRACK_B, subtrack="erlang_exec_eredis_resp",
        language="erlang", runtime_name="escript",
        slug="wooga/eredis", fallback_lic="MIT",
        oss_file_map=[("src/eredis_parser.erl", "eredis_parser.erl"), ("include/eredis.hrl", "eredis.hrl")],
        extra_files={
            "driver.escript": (
                "#!/usr/bin/env escript\n"
                "main(_) ->\n"
                "    P0 = eredis_parser:init(),\n"
                "    {ok, R1, Rest1, P1} = eredis_parser:parse(P0, <<\"+PONG\\r\\n:42\\r\\n\">>),\n"
                "    {ok, R2, P2} = eredis_parser:parse(P1, Rest1),\n"
                "    {continue, P3} = eredis_parser:parse(P2, <<\"*2\\r\\n$5\\r\\nhel\">>),\n"
                "    {ok, [B1, B2], P4} = eredis_parser:parse(P3, <<\"lo\\r\\n$3\\r\\nbar\\r\\n\">>),\n"
                "    {error, ErrMsg, _P5} = eredis_parser:parse(P4, <<\"-ERR bad\\r\\n\">>),\n"
                "    io:format(\"{\\\"r1\\\":\\\"~s\\\",\\\"r2\\\":\\\"~s\\\",\\\"bulk\\\":[\\\"~s\\\",\\\"~s\\\"],\\\"err\\\":\\\"~s\\\"}\\n\",\n"
                "              [R1, R2, B1, B2, ErrMsg]).\n"
            )
        },
        cmd=["bash", "-c", "erlc -Dnamespaced_types -I . -o . eredis_parser.erl && escript driver.escript"],
        cmd_display="erlc -Dnamespaced_types -I . -o . eredis_parser.erl && escript driver.escript",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`eredis_parser.erl` is a stateful streaming Redis RESP parser handling inline replies, split/chunked "
            "multibulk continuations (`{continue, State}`), and error frames. Return JSON with keys: "
            "`r1` (string), `r2` (string), `bulk` (list of 2 strings), `err` (string)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B05 (train, Erlang stateful exec): wg/epgsql (src/pgsql_idatetime.erl)
    _rec(*build_exec_task(
        task_id="w10b-b05-erlang-exec-epgsql",
        split="train", track=TRACK_B, subtrack="erlang_exec_epgsql_datetime",
        language="erlang", runtime_name="escript",
        slug="wg/epgsql", fallback_lic="BSD-3-Clause",
        oss_file_map=[("src/pgsql_idatetime.erl", "pgsql_idatetime.erl")],
        extra_files={
            "driver.escript": (
                "#!/usr/bin/env escript\n"
                "main(_) ->\n"
                "    <<4:32/signed, Days1:32/signed>> = pgsql_idatetime:encode(date, {2000, 1, 1}),\n"
                "    <<4:32/signed, Days2:32/signed>> = pgsql_idatetime:encode(date, {2024, 3, 1}),\n"
                "    {Y, M, D} = pgsql_idatetime:decode(date, <<(Days2 + 31):32/signed>>),\n"
                "    <<8:32/signed, Us:64/signed>> = pgsql_idatetime:encode(time, {1, 2, 3}),\n"
                "    {H, Min, Sec} = pgsql_idatetime:decode(time, <<(Us + 5000000):64/signed>>),\n"
                "    io:format(\"{\\\"days_epoch\\\":~p,\\\"days_20240301\\\":~p,\\\"plus31\\\":[~p,~p,~p],\\\"time_us\\\":~p,\\\"plus5s\\\":[~p,~p,~p]}\\n\",\n"
                "              [Days1, Days2, Y, M, D, Us, H, Min, Sec]).\n"
            )
        },
        cmd=["bash", "-c", "erlc -o . pgsql_idatetime.erl && escript driver.escript"],
        cmd_display="erlc -o . pgsql_idatetime.erl && escript driver.escript",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`pgsql_idatetime.erl` encodes/decodes PostgreSQL binary dates (days since 2000-01-01 via Julian calendar) "
            "and microsecond times. Return JSON with keys: `days_epoch` (int), `days_20240301` (int), `plus31` "
            "(list `[Y, M, D]`), `time_us` (int), `plus5s` (list `[H, Min, Sec]`)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B06 (train, Erlang bugfix): msantos/pkt (src/pkt_udp.erl + include/pkt_udp.hrl)
    _rec(*build_bugfix_task(
        task_id="w10b-b06-erlang-bugfix-pkt",
        split="train", track=TRACK_B, subtrack="erlang_bugfix_pkt_udp",
        language="erlang", runtime_name="escript",
        slug="msantos/pkt", fallback_lic="BSD-3-Clause",
        oss_file_map=[("src/pkt_udp.erl", "pkt_udp.erl"), ("include/pkt_udp.hrl", "pkt_udp.hrl")],
        bug_file="pkt_udp.erl",
        bug_old="<<SPort:16, DPort:16, ULen:16, Sum:16, Payload/binary>>",
        bug_new="<<DPort:16, SPort:16, ULen:16, Sum:16, Payload/binary>>",
        test_file_name="test_udp.escript",
        test_file_content=(
            "#!/usr/bin/env escript\n"
            "-include(\"pkt_udp.hrl\").\n"
            "main(_) ->\n"
            "    Raw = <<5353:16, 8080:16, 12:16, 16#1234:16, \"PING\">>,\n"
            "    {#udp{sport = 5353, dport = 8080, ulen = 12, sum = 16#1234}, <<\"PING\">>} = pkt_udp:codec(Raw),\n"
            "    Encoded = pkt_udp:codec(#udp{sport = 5353, dport = 8080, ulen = 12, sum = 16#1234}),\n"
            "    <<5353:16, 8080:16, 12:16, 16#1234:16>> = Encoded,\n"
            "    io:format(\"WAVE10B_PASS~n\").\n"
        ),
        run_config={"entry": "test_udp.escript", "compile_erls": ["pkt_udp.erl"], "include_dirs": ["."], "timeout_s": 30},
        manual="",
        goal_desc=(
            "Fix the binary pattern-matching field swap in `pkt_udp:codec/1` inside `pkt_udp.erl` so `sport` and `dport` "
            "decode in RFC 768 wire order and `test_udp.escript` prints `WAVE10B_PASS`."
        ),
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B07 (train, SWI-Prolog exec): wouterbeek/prolog_library_collection (prolog/graph_ext.pl)
    _rec(*build_exec_task(
        task_id="w10b-b07-prolog-exec-graph",
        split="train", track=TRACK_B, subtrack="prolog_exec_graph_ext",
        language="prolog", runtime_name="swipl",
        slug="wouterbeek/prolog_library_collection", fallback_lic="MIT",
        oss_file_map=[("prolog/graph_ext.pl", "graph_ext.pl")],
        extra_files={
            "driver.pl": (
                ":- use_module('graph_ext.pl').\n"
                ":- use_module(library(http/json)).\n"
                "path(Arcs, X, Y, Vis, [X, Y]) :- member(arc(X, _, Y), Arcs), \\+ member(Y, Vis).\n"
                "path(Arcs, X, Y, Vis, [X | Rest]) :-\n"
                "    member(arc(X, _, Z), Arcs),\n"
                "    \\+ member(Z, Vis),\n"
                "    path(Arcs, Z, Y, [Z | Vis], Rest).\n"
                "main :-\n"
                "    Arcs = [arc(n1,e1,n2), arc(n2,e2,n4), arc(n1,e3,n3), arc(n3,e4,n4), arc(n4,e5,n2)],\n"
                "    graph_ext:arcs_to_vertices(Arcs, Verts),\n"
                "    Edges = [edge(x,1,z), edge(y,2,x), edge(z,3,w)],\n"
                "    graph_ext:edges_to_vertices(Edges, EVerts),\n"
                "    findall(P, path(Arcs, n1, n4, [n1], P), Paths),\n"
                "    length(Paths, NumPaths),\n"
                "    json_write_dict(current_output, _{arc_verts: Verts, edge_verts: EVerts, paths: Paths, num_paths: NumPaths}, [width(0)]),\n"
                "    nl, halt.\n"
            )
        },
        cmd=["swipl", "-q", "-s", "driver.pl", "-g", "main"],
        cmd_display="swipl -q -s driver.pl -g main",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`graph_ext.pl` extracts ordered vertex sets via `aggregate_all(set(...))`, and `driver.pl` enumerates all "
            "simple paths from `n1` to `n4` via Prolog backtracking. Return JSON with keys: `arc_verts` (sorted list of strings), "
            "`edge_verts` (sorted list of strings), `paths` (list of path lists in clause-order backtracking), `num_paths` (int)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B08 (dev, OCaml stateful exec): ocaml-community/omd (ast_inline.ml + ast_block.ml + ast.ml + sexp.ml)
    _rec(*build_exec_task(
        task_id="w10b-b08-ocaml-exec-omd",
        split="dev", track=TRACK_B, subtrack="ocaml_exec_omd_sexp",
        language="ocaml", runtime_name="ocaml",
        slug="ocaml-community/omd", fallback_lic="ISC",
        oss_file_map=[
            ("src/ast_inline.ml", "ast_inline.ml"),
            ("src/ast_block.ml", "ast_block.ml"),
            ("src/ast.ml", "ast.ml"),
            ("src/sexp.ml", "sexp.ml"),
        ],
        extra_files={
            "driver.ml": (
                "#mod_use \"ast_inline.ml\";;\n"
                "#mod_use \"ast_block.ml\";;\n"
                "#mod_use \"ast.ml\";;\n"
                "#mod_use \"sexp.ml\";;\n"
                "open Ast.Impl\n"
                "let rec sexp_to_str = function\n"
                "  | Sexp.Atom s -> s\n"
                "  | Sexp.List xs -> \"(\" ^ String.concat \" \" (List.map sexp_to_str xs) ^ \")\"\n"
                "let rec count_atoms = function\n"
                "  | Sexp.Atom _ -> 1\n"
                "  | Sexp.List xs -> List.fold_left (fun a x -> a + count_atoms x) 0 xs\n"
                "let doc = [\n"
                "  Heading ([], 2, Concat ([], [Text ([], \"Intro\"); Strong ([], Text ([], \"Now\"))]));\n"
                "  Paragraph ([], Link ([], { label = Emph ([], Text ([], \"docs\")); destination = \"/api\"; title = Some \"API\" }));\n"
                "  Thematic_break [];\n"
                "]\n"
                "let () =\n"
                "  let tree = Sexp.create doc in\n"
                "  let rendered = sexp_to_str tree in\n"
                "  let atoms = count_atoms tree in\n"
                "  Printf.printf \"{\\\"sexp\\\":\\\"%s\\\",\\\"atom_count\\\":%d,\\\"block_count\\\":%d}\\n\" rendered atoms (List.length doc)\n"
            )
        },
        cmd=["ocaml", "-w", "-a", "driver.ml"],
        cmd_display="ocaml -w -a driver.ml",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`omd`'s `Sexp.create` transforms a Markdown AST into a nested `Sexp.t` tree. "
            "Return JSON with keys: `sexp` (string), `atom_count` (int), `block_count` (int)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B09 (dev, Erlang stateful exec): joearms/crypto_tutorial (src/challenge.erl)
    _rec(*build_exec_task(
        task_id="w10b-b09-erlang-exec-crypto",
        split="dev", track=TRACK_B, subtrack="erlang_exec_actor_challenge",
        language="erlang", runtime_name="escript",
        slug="joearms/crypto_tutorial", fallback_lic="MIT",
        oss_file_map=[("src/challenge.erl", "challenge.erl")],
        extra_files={
            "driver.escript": (
                "#!/usr/bin/env escript\n"
                "main(_) ->\n"
                "    OkRes = challenge:test(),\n"
                "    %% Also exercise challenge:client/3 against a deterministic verifier actor\n"
                "    Self = self(),\n"
                "    MockServer = spawn(fun() ->\n"
                "        receive\n"
                "            {Pid, {login, Who}} ->\n"
                "                Pid ! {self(), {challenge, \"SALT42\"}},\n"
                "                receive\n"
                "                    {Pid, {response, Digest}} ->\n"
                "                        Match = (Digest =:= erlang:md5(\"SALT42\" ++ challenge:secret(Who))),\n"
                "                        Status = case Match of true -> verified; false -> denied end,\n"
                "                        Pid ! {self(), {Status, Who, byte_size(Digest)}}\n"
                "                end\n"
                "        end\n"
                "    end),\n"
                "    _C = spawn(challenge, client, [MockServer, \"joe\", Self]),\n"
                "    {Status2, Who2, DigestBytes} = receive M -> M end,\n"
                "    io:format(\"{\\\"test_res\\\":\\\"~p\\\",\\\"mock_status\\\":\\\"~p\\\",\\\"who\\\":\\\"~s\\\",\\\"digest_bytes\\\":~p}\\n\",\n"
                "              [OkRes, Status2, Who2, DigestBytes]).\n"
            )
        },
        cmd=["bash", "-c", "erlc -o . challenge.erl && escript driver.escript"],
        cmd_display="erlc -o . challenge.erl && escript driver.escript",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`challenge.erl` spawns stateful Erlang actors performing an MD5 challenge-response handshake (`spawn`, `!`, `receive`). "
            "Return JSON with keys: `test_res` (string), `mock_status` (string), `who` (string), `digest_bytes` (int)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # B10 (dev, SWI-Prolog stateful/backtracking exec): pchampio/othello-prolog (game/representation.pl + utils/list.pl)
    _rec(*build_exec_task(
        task_id="w10b-b10-prolog-exec-othello",
        split="dev", track=TRACK_B, subtrack="prolog_exec_othello_state",
        language="prolog", runtime_name="swipl",
        slug="pchampio/othello-prolog", fallback_lic="BSD-3-Clause",
        oss_file_map=[("game/representation.pl", "representation.pl"), ("utils/list.pl", "list.pl")],
        extra_files={
            "driver.pl": (
                ":- consult('representation.pl').\n"
                ":- consult('list.pl').\n"
                ":- use_module(library(http/json)).\n"
                "count_piece(Grid, P, N) :-\n"
                "    findall(1, (member(Row, Grid), member(P, Row)), Ones),\n"
                "    length(Ones, N).\n"
                "main :-\n"
                "    grilleDeDepart(G0),\n"
                "    count_piece(G0, x, InitX),\n"
                "    count_piece(G0, o, InitO),\n"
                "    opposite(x, OppX),\n"
                "    findall(Col, succAlpha(b, Col), NextCols),\n"
                "    findall([R, C], (nth1(R, G0, Row), nth1(C, Row, x)), XCoords),\n"
                "    replace_second_elem(7, [[a, 1], [b, 2], [c, 3]], RepList),\n"
                "    json_write_dict(current_output, _{init_x: InitX, init_o: InitO, opp_x: OppX, next_cols: NextCols, x_coords: XCoords, rep_list: RepList}, [width(0)]),\n"
                "    nl, halt.\n"
            )
        },
        cmd=["swipl", "-q", "-s", "driver.pl", "-g", "main"],
        cmd_display="swipl -q -s driver.pl -g main",
        stdin_text=None,
        manual="",
        schema_desc=(
            "`representation.pl` defines the initial 8x8 Othello board (`grilleDeDepart/1`), player inversion (`opposite/2`), "
            "and column adjacency (`succAlpha/2`); `list.pl` provides `replace_second_elem/3`. Return JSON with keys: "
            "`init_x` (int), `init_o` (int), `opp_x` (string), `next_cols` (list of strings), `x_coords` (list of `[row, col]` 1-based coords), "
            "`rep_list` (list of 2-element lists)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    return train, dev, logs


# ---------------------------------------------------------------------------
# Track 10B-C (6 train / 2 dev = 8 tasks): Tcl + AWK + tacit jq + Scheme/Racket
# ---------------------------------------------------------------------------

def mine_track_10bc(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train, dev, logs = [], [], []
    print("\n=== [Track 10B-C] Spec-to-Exec Manuals: Tcl + AWK + tacit jq + Scheme/Racket (6 train / 2 dev) ===", flush=True)

    def _rec(row: dict[str, Any], log: dict[str, Any]) -> None:
        (train if row["split"] == "train" else dev).append(row)
        logs.append(log)
        print(f"  [10B-C {len(logs):02d}/08] {row['split']:5s} {row['language']:10s} {log['mode']:6s} {row['id']:34s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)

    # C01 (train, Tcl exec): efrecon/til (timestamp/timestamp.tcl)
    _rec(*build_exec_task(
        task_id="w10b-c01-tcl-exec-til",
        split="train", track=TRACK_C, subtrack="tcl_exec_timestamp",
        language="tcl", runtime_name="tclsh",
        slug="efrecon/til", fallback_lic="BSD-2-Clause",
        oss_file_map=[("timestamp/timestamp.tcl", "timestamp.tcl")],
        extra_files={
            "driver.tcl": (
                "source timestamp.tcl\n"
                "set r1 [::timestamp::scan \"2024-01-15T10:30:00Z\"]\n"
                "set r2 [::timestamp::scan \"2024-06-01 08:15:45.125\" sec2 ms2]\n"
                "set r3 [::timestamp::scan \"1700000000.042\" sec3 ms3]\n"
                "puts \"{\\\"r1\\\":\\\"$r1\\\",\\\"r2\\\":\\\"$r2\\\",\\\"sec2\\\":\\\"$sec2\\\",\\\"ms2\\\":$ms2,\\\"r3\\\":\\\"$r3\\\",\\\"sec3\\\":\\\"$sec3\\\",\\\"ms3\\\":$ms3}\"\n"
            )
        },
        cmd=["tclsh", "driver.tcl"],
        cmd_display="tclsh driver.tcl",
        stdin_text=None,
        manual=MANUAL_TCL,
        schema_desc=(
            "`timestamp.tcl` parses timestamp strings via `::timestamp::scan` and uses Tcl `upvar` pass-by-reference "
            "to write optional `secs` and `msecs` variables. Return JSON with keys: `r1`, `r2`, `sec2`, `ms2` (int), `r3`, `sec3`, `ms3` (int)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C02 (train, Tcl exec): apnadkarni/ruff (src/getopt.tcl)
    _rec(*build_exec_task(
        task_id="w10b-c02-tcl-exec-ruff",
        split="train", track=TRACK_C, subtrack="tcl_exec_getopt",
        language="tcl", runtime_name="tclsh",
        slug="apnadkarni/ruff", fallback_lic="BSD-2-Clause",
        oss_file_map=[("src/getopt.tcl", "getopt.tcl")],
        extra_files={
            "driver.tcl": (
                "source getopt.tcl\n"
                "set verbose 0\n"
                "set mode \"fast\"\n"
                "set count 0\n"
                "set rest {}\n"
                "set args_in {-v --mode=strict -n 4 -- alpha beta}\n"
                "::getopt::getopt arg $args_in {\n"
                "    -v { set verbose 1 }\n"
                "    --mode:val { set mode $arg }\n"
                "    -n: { set count [expr {$arg * 3}] }\n"
                "    arglist { set rest $arg }\n"
                "}\n"
                "set rj [join $rest {\",\"}]\n"
                "puts \"{\\\"verbose\\\":$verbose,\\\"mode\\\":\\\"$mode\\\",\\\"count\\\":$count,\\\"rest\\\":\\[\\\"$rj\\\"\\]}\"\n"
            )
        },
        cmd=["tclsh", "driver.tcl"],
        cmd_display="tclsh driver.tcl",
        stdin_text=None,
        manual=MANUAL_TCL,
        schema_desc=(
            "`getopt.tcl` dispatches short/long options, `--key=val`, and `--` positional arguments in caller scope via `uplevel`. "
            "Return JSON with keys: `verbose` (int), `mode` (string), `count` (int), `rest` (list of 2 strings)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C03 (train, AWK exec): archan937/jsonv.sh (utils/json.awk)
    _rec(*build_exec_task(
        task_id="w10b-c03-awk-exec-jsonawk",
        split="train", track=TRACK_C, subtrack="awk_exec_json_parser",
        language="awk", runtime_name="awk",
        slug="archan937/jsonv.sh", fallback_lic="MIT",
        oss_file_map=[("utils/json.awk", "json.awk")],
        extra_files={
            "sample.json": "{\"nums\":[10,20,30],\"meta\":{\"ver\":2,\"port\":8080}}\n",
        },
        cmd=["awk", "-f", "json.awk"],
        cmd_display="awk -f json.awk < stdin  (stdin supplies 'sample.json\\n\\n')",
        stdin_text="sample.json\n\n",
        manual=MANUAL_AWK,
        schema_desc=(
            "`json.awk` reads filenames from stdin, slurps `sample.json`, tokenizes it, and emits tab-separated "
            "`<jpath>\\t<value>` leaf lines (with `BRIEF=1, STREAM=1`). Return JSON with keys: "
            "`lines` (list of raw output lines in order) and `leaf_count` (int)."
        ),
        output_parser=lambda s: {
            "lines": [ln for ln in s.splitlines() if ln.strip()],
            "leaf_count": len([ln for ln in s.splitlines() if ln.strip()]),
        },
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C04 (train, tacit jq exec): values-conflict/jq-unhinged (bits.jq)
    _rec(*build_exec_task(
        task_id="w10b-c04-jq-exec-bits",
        split="train", track=TRACK_C, subtrack="jq_exec_bitwise_lut",
        language="jq", runtime_name="jq",
        slug="values-conflict/jq-unhinged", fallback_lic="Apache-2.0",
        oss_file_map=[("bits.jq", "bits.jq")],
        extra_files={
            "query.jq": (
                "include \"bits\";\n"
                "{\n"
                "  and1: band(4660; 255),\n"
                "  xor1: bxor(240; 170),\n"
                "  chain: (reduce ([15, 240, 85][]) as $x (170; bxor(.; $x))),\n"
                "  hex1: (3735928559 | word_to_hex),\n"
                "  hex2: (band(305419896; 65535) | word_to_hex)\n"
                "}\n"
            )
        },
        cmd=["jq", "-c", "-n", "-L", ".", "-f", "query.jq"],
        cmd_display="jq -c -n -L . -f query.jq",
        stdin_text=None,
        manual=MANUAL_JQ,
        schema_desc=(
            "`bits.jq` implements 32-bit `band`, `bxor` (`a + b - 2*band(a,b)`), and `word_to_hex` via a 256-entry "
            "nibble lookup table `_nat`. Return JSON with keys: `and1` (int), `xor1` (int), `chain` (int), `hex1` (8-char hex), `hex2` (8-char hex)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C05 (train, Scheme/Racket exec): namin/inc (src/cps.scm)
    _rec(*build_exec_task(
        task_id="w10b-c05-racket-exec-inc",
        split="train", track=TRACK_C, subtrack="racket_exec_cps_transform",
        language="racket", runtime_name="racket",
        slug="namin/inc", fallback_lic="MIT",
        oss_file_map=[("src/cps.scm", "cps.scm")],
        extra_files={
            "driver.rkt": (
                "#lang racket\n"
                "(require json)\n"
                ";; Minimal AST predicates/constructors required by verbatim cps.scm\n"
                "(define ctr 0)\n"
                "(define (unique-name pfx) (set! ctr (+ ctr 1)) (string->symbol (format \"~a_~a\" pfx ctr)))\n"
                "(define (tagged? tag e) (and (pair? e) (eq? (car e) tag)))\n"
                "(define (lambda? e) (tagged? 'lambda e))\n"
                "(define (lambda-formals e) (cadr e))\n"
                "(define (lambda-body e) (caddr e))\n"
                "(define (immediate? e) (or (number? e) (boolean? e)))\n"
                "(define (aexpr-primcall? e) (and (pair? e) (memq (car e) '(+ - *)) #t))\n"
                "(define (begin? e) (tagged? 'begin e))\n"
                "(define (begin-seq e) (cdr e))\n"
                "(define (if? e) (tagged? 'if e))\n"
                "(define (if-test e) (cadr e))\n"
                "(define (if-conseq e) (caddr e))\n"
                "(define (if-altern e) (cadddr e))\n"
                "(define (let? e) (tagged? 'let e))\n"
                "(define (let-bindings e) (cadr e))\n"
                "(define (let-body e) (caddr e))\n"
                "(define (lhs b) (car b))\n"
                "(define (rhs b) (cadr b))\n"
                "(define (bind v e) (list v e))\n"
                "(define (make-let tag bs body) (list tag bs body))\n"
                "(define (app? e) (and (pair? e) (not (memq (car e) '(lambda begin if let + - *)))))\n"
                "(define (call-target e) (car e))\n"
                "(define (call-args e) (cdr e))\n"
                "(define (call-apply? e) #f)\n"
                "(define cps-conversion #f)\n"
                "(set! cps-conversion #f)\n"
                "(define ns (variable-reference->namespace (#%variable-reference)))\n"
                "(parameterize ([current-namespace ns]) (load \"cps.scm\"))\n"
                "(define cps-top (namespace-variable-value 'cps-top #t #f ns))\n"
                "(define r1 (cps-top '(f (g 1) 2)))\n"
                "(define r2 (cps-top '(if (p x) (f 1) 2)))\n"
                "(define r3 (cps-top '(let ((a (h 3))) (+ a 1))))\n"
                "(displayln (jsexpr->string (hasheq 'r1 (format \"~s\" r1) 'r2 (format \"~s\" r2) 'r3 (format \"~s\" r3) 'fresh_count ctr)))\n"
            )
        },
        cmd=["racket", "driver.rkt"],
        cmd_display="racket driver.rkt",
        stdin_text=None,
        manual=MANUAL_RACKET,
        schema_desc=(
            "`cps.scm` performs a higher-order Continuation-Passing Style (CPS) transformation (`cps-top`, `T-k`, `T-c`, `M`). "
            "With deterministic `unique-name` (`$rv_1`, `$rv_2`, ...), trace `r1`, `r2`, `r3` and `ctr`. "
            "Return JSON with keys: `r1` (string), `r2` (string), `r3` (string), `fresh_count` (int)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C06 (train, Scheme/Racket exec): rain-1/racket-peg (peg-result.rkt)
    _rec(*build_exec_task(
        task_id="w10b-c06-racket-exec-peg",
        split="train", track=TRACK_C, subtrack="racket_exec_peg_result",
        language="racket", runtime_name="racket",
        slug="rain-1/racket-peg", fallback_lic="GPL-3.0",
        oss_file_map=[("peg-result.rkt", "peg-result.rkt")],
        extra_files={
            "driver.rkt": (
                "#lang racket\n"
                "(require json \"peg-result.rkt\")\n"
                "(define s1 (seq-cat (list (seq-elt \"he\") empty-sequence (seq-cat (list (seq-elt \"ll\") (seq-elt \"o\"))))))\n"
                "(define j1 (peg-result-join (peg-result-join (peg-result \"foo\") (peg-result \"-\")) (peg-result \"bar\")))\n"
                "(define j2 (peg-result-join (peg-result-join (peg-result \"alpha\") 42) (peg-result \"beta\")))\n"
                "(define j3 (peg-result-join (peg-result-join (peg-result \"x\") (peg-result \"y\")) (peg-result-join 'tag (peg-result \"z\"))))\n"
                "(define r1 (peg-result->object j1))\n"
                "(define r2 (peg-result->object j2))\n"
                "(define r3 (peg-result->object j3))\n"
                "(displayln (jsexpr->string (hasheq\n"
                "  'flat_s1 (seq->list s1)\n"
                "  'r1 r1\n"
                "  'r2 (format \"~s\" r2)\n"
                "  'r3 (format \"~s\" r3))))\n"
            )
        },
        cmd=["racket", "driver.rkt"],
        cmd_display="racket driver.rkt",
        stdin_text=None,
        manual=MANUAL_RACKET,
        schema_desc=(
            "`peg-result.rkt` flattens difference-list sequence trees (`seq->list`) and coalesces adjacent strings "
            "while preserving non-string semantic tokens (`peg-result->object`, `peg-result-join`). "
            "Return JSON with keys: `flat_s1` (list of strings), `r1` (string), `r2` (formatted Racket datum string), `r3` (formatted Racket datum string)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C07 (dev, AWK exec): cljoly/readme-in-static-site (riss.awk)
    _rec(*build_exec_task(
        task_id="w10b-c07-awk-exec-riss",
        split="dev", track=TRACK_C, subtrack="awk_exec_riss_fsm",
        language="awk", runtime_name="awk",
        slug="cljoly/readme-in-static-site", fallback_lic="Apache-2.0",
        oss_file_map=[("riss.awk", "riss.awk")],
        extra_files={},
        cmd=["awk", "-f", "riss.awk"],
        cmd_display="awk -f riss.awk < stdin",
        stdin_text=(
            "# Title\n"
            "<!-- remove -->\n"
            "secret badge\n"
            "hidden line\n"
            "<!-- end_remove -->\n"
            "keep A\n"
            "<!-- insert\n"
            "injected B\n"
            "end_insert -->\n"
            "<!-- remove --->\n"
            "drop C\n"
            "<!-- end_remove --->\n"
            "keep D\n"
        ),
        manual=MANUAL_AWK,
        schema_desc=(
            "`riss.awk` is a stateful line-filtering FSM toggling `removing` on special HTML comment markers and "
            "suppressing marker lines via `next`. Return JSON with keys: `kept_lines` (list of emitted lines in order) "
            "and `kept_count` (int)."
        ),
        output_parser=lambda s: {
            "kept_lines": s.splitlines(),
            "kept_count": len(s.splitlines()),
        },
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    # C08 (dev, tacit jq exec): A4-Tacks/my-bash-utils (quick.jq)
    _rec(*build_exec_task(
        task_id="w10b-c08-jq-exec-quickjq",
        split="dev", track=TRACK_C, subtrack="jq_exec_quick_combinators",
        language="jq", runtime_name="jq",
        slug="A4-Tacks/my-bash-utils", fallback_lic="MIT",
        oss_file_map=[("quick.jq", "quick.jq")],
        extra_files={
            "query.jq": (
                "include \"quick\";\n"
                "{\n"
                "  piped: (2 | pipe(4; . * 2 + 1)),\n"
                "  folded: (1 | fold(. < 40; . * 3)),\n"
                "  found: (1 | find(. * . > 50; . + 1)),\n"
                "  euclid_mod: [-7, -1, 13] | map(mod(5)),\n"
                "  caesar: ([ord(\"ACE\") | . + 2 | chr] | add)\n"
                "}\n"
            )
        },
        cmd=["jq", "-c", "-n", "-L", ".", "-f", "query.jq"],
        cmd_display="jq -c -n -L . -f query.jq",
        stdin_text=None,
        manual=MANUAL_JQ,
        schema_desc=(
            "`quick.jq` defines tacit `jq` combinators (`pipe`, `fold`, `find`, Euclidean `mod`, `ord`, `chr`). "
            "Trace each expression carefully (note `fold(cond; update)` returns the LAST value where `cond` held "
            "before `update` broke `cond`, and `mod($n)` computes `($n + . % $n) % $n`). Return JSON with keys: "
            "`piped` (int), `folded` (int), `found` (int), `euclid_mod` (list of 3 ints), `caesar` (string)."
        ),
        output_parser=_parse_last_json,
        out_dir=out_dir, used_repos=used_repos,
    ))
    gc.collect()

    return train, dev, logs


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def _audit_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage10_wave10b_global_leak_index.pkl"))
    ap.add_argument("--rebuild-index", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    t0 = time.time()
    print(f"[1/5] Loading global 5-axis zero-leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_wave10_leakage_index(out_dir, args.index_cache, args.rebuild_index)
    used_repos: set[str] = {u for b in global_index.values() for u in b.get("repo_urls", set())}
    used_ids: set[str] = {i for b in global_index.values() for i in b.get("ids", set())}
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos, {len(used_ids)} excluded IDs (RSS={rss_mib():.0f} MiB)", flush=True)

    print("[2/5] Mining and 100%-verifying all 3 Wave 10B tracks (28 tasks: 20 train / 8 dev)...", flush=True)
    tr_a, dv_a, log_a = mine_track_10ba(used_repos, out_dir)
    gc.collect()
    tr_b, dv_b, log_b = mine_track_10bb(used_repos, out_dir)
    gc.collect()
    tr_c, dv_c, log_c = mine_track_10bc(used_repos, out_dir)
    gc.collect()

    single_train = tr_a + tr_b + tr_c
    single_dev = dv_a + dv_b + dv_c
    all_logs = log_a + log_b + log_c

    assert len(tr_a) == 7 and len(dv_a) == 3, f"10B-A mismatch: {len(tr_a)}/{len(dv_a)}"
    assert len(tr_b) == 7 and len(dv_b) == 3, f"10B-B mismatch: {len(tr_b)}/{len(dv_b)}"
    assert len(tr_c) == 6 and len(dv_c) == 2, f"10B-C mismatch: {len(tr_c)}/{len(dv_c)}"
    assert len(single_train) == 20 and len(single_dev) == 8, f"Total mismatch: {len(single_train)}/{len(single_dev)}"

    # Verify strict language constraints (0 AlienLangBench eval languages)
    langs_present = {r["language"].lower() for r in single_train + single_dev}
    forbidden_hit = langs_present & FORBIDDEN_EVAL_LANGS
    if forbidden_hit:
        raise RuntimeError(f"AlienLangBench eval language contamination detected: {forbidden_hit}")

    print("\n[3/5] Running global 5-axis zero-leakage & uniqueness audits...", flush=True)
    leak_audit = audit_global_zero_leakage(
        _audit_view(single_train),
        _audit_view(single_dev),
        [],
        global_index=global_index,
    )
    if not leak_audit["passed"]:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(leak_audit, indent=2)}")

    repo_set = {normalize_repo_url(x["oss_repo"]) for x in all_logs}
    id_set = {x["id"] for x in all_logs}
    assert len(repo_set) == 28, f"Expected 28 unique OSS repos, got {len(repo_set)}"
    assert len(id_set) == 28, f"Expected 28 unique task IDs, got {len(id_set)}"
    assert not (id_set & used_ids), f"Task ID overlap with prior pools: {id_set & used_ids}"
    for x in all_logs:
        assert len(x["oss_commit"]) == 40, f"Invalid SHA: {x}"
        assert x["gold_passed"] and x["neg_rejected"], f"Incomplete verification: {x}"

    print("[4/5] Writing JSONL deliverables & manifest.json...", flush=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    file_hashes = {
        "single_train.jsonl": write_jsonl(out_dir / "single_train.jsonl", single_train),
        "single_dev.jsonl": write_jsonl(out_dir / "single_dev.jsonl", single_dev),
    }

    peak_rss = round(rss_mib(), 1)
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded strict guardrail {MAX_RSS_MIB} MiB")

    manifest = {
        "suite": "stage10-wave10b-stack-functional-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mib": peak_rss,
        "max_rss_guardrail_mib": MAX_RSS_MIB,
        "counts": {
            "total_tasks": 28,
            "train_total": len(single_train),
            "dev_total": len(single_dev),
            "unique_oss_repos": len(repo_set),
            "by_track": {
                "10B-A_stack_machines": {"train": len(tr_a), "dev": len(dv_a), "total": len(tr_a) + len(dv_a)},
                "10B-B_stateful_functional_logic": {"train": len(tr_b), "dev": len(dv_b), "total": len(tr_b) + len(dv_b)},
                "10B-C_tacit_spec_to_exec": {"train": len(tr_c), "dev": len(dv_c), "total": len(tr_c) + len(dv_c)},
            },
            "by_language": dict(Counter(x["language"] for x in all_logs)),
            "by_mode": dict(Counter(x["mode"] for x in all_logs)),
            "by_runtime": dict(Counter(x["runtime"] for x in all_logs)),
        },
        "verification": {
            "gold_passed": sum(1 for x in all_logs if x["gold_passed"]),
            "gold_total": len(all_logs),
            "neg_rejected": sum(1 for x in all_logs if x["neg_rejected"]),
            "neg_total": len(all_logs),
        },
        "leak_check": {
            "passed": leak_audit["passed"],
            "pools_checked": leak_audit["pools_checked"],
            "excluded_repos_checked": len(used_repos) - len(repo_set),
            "excluded_ids_checked": len(used_ids),
            "total_overlaps": sum(leak_audit["global_overlaps"].values()) + sum(leak_audit["train_dev_overlaps"].values()),
            "global_overlaps": leak_audit["global_overlaps"],
            "train_dev_overlaps": leak_audit["train_dev_overlaps"],
            "alien_eval_lang_overlaps": 0,
        },
        "licenses": dict(Counter(x["oss_license"] for x in all_logs)),
        "repos": [
            {
                "id": x["id"],
                "track": x["track"],
                "split": x["split"],
                "language": x["language"],
                "mode": x["mode"],
                "runtime": x["runtime"],
                "oss_repo": x["oss_repo"],
                "oss_commit": x["oss_commit"],
                "oss_license": x["oss_license"],
                "oss_files": x["oss_files"],
            }
            for x in all_logs
        ],
        "file_sha256": file_hashes,
        "tasks": all_logs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n[5/5] DONE! 28/28 tasks verified (gold=28/28 PASS, neg=28/28 REJECT, leaks=0, "
        f"peak_rss={peak_rss:.1f} MiB < {MAX_RSS_MIB:.0f} MiB, elapsed={manifest['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
