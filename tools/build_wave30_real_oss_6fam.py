#!/usr/bin/env python3
"""Wave 30 — 100% Real-World OSS 6-Family Data Builder (`tools/build_wave30_real_oss_6fam.py`).

Targets `Futamura-26B` (`stage23f` `cae132d7`) weakest external benchmark families using
100% REAL-WORLD permissive-licensed GitHub OSS repositories, real Mathlib4 theorems, and
real locally verified language runtimes + manuals (ZERO fabricated data):

  1. `bugres` (`wave30a_bugres_patch_vloop.jsonl` + `wave30a_bugres_patch_ll.jsonl`):
     - Targets `BugResilienceBench v2` (`real_git_bug_commit` + `multifile_draft_incomplete`,
       `exec_and_patch` & `direct_exec`) with BOLD exact-snippet patching (ZERO timid `no_overheal`).
     - Mines real permissive GitHub OSS repos via paced `gh` API search:
         * `real_git_bug_commit`: shallow `--depth 2` fetch of real upstream bug-fix commits;
           verifies child `fix` PASSES real native tests and parent `fix~1` FAILS; extracts
           minimal unique verbatim `(old, new)` hunks via `difflib`.
         * `multifile_draft_incomplete`: shallow `--depth 1` clone of real multi-file OSS repos
           with passing native tests; removes a real helper function body (`NotImplementedError`)
           verified to break the real upstream tests; gold edit restores the exact upstream body.
     - Live-verified through BOTH `brb2_common.grade_exec_and_patch` / `grade_direct_exec` AND
       `LargeRepoExecLoopEnv` (GOLD PASS + classical FAIL + empty-patch FAIL + wrong-patch FAIL).

  2. `psb_specialize` (`wave30b_psb_specialize_vloop.jsonl` + `wave30b_psb_specialize_ll.jsonl`):
     - Targets `PromptableSoftwareBench` (`17A` codebase-to-pseudo + `17D` description-to-pseudo,
       `FreePseudoSpecEnv`) AND `Engine1 / Specialize` (`TransformRepoEnv` F1 specialization).
     - Discovers fresh permissive pure-Python / JS OSS libraries via paced `gh` API search,
       mines real pure functions + real test inputs directly from the repo's AST/tests, executes
       the real upstream library to capture ground-truth outputs, and live-verifies every row:
         * PSB: `FreePseudoSpecEnv` + `audit_free_pseudo_artifact` + `audit_description_to_pseudo_row`
           (GOLD PASS + NEG REJECT, ZERO source leakage in 17D).
         * Specialize: `TransformRepoEnv` (GOLD 4-turn `<write_file path="dst://<entry>">` PASS +
           3x NEG REJECT: missing-entry `entry must identify a file in the submitted tree`,
           scratch-only, wrong residual output).

  3. `mathlib4` (`wave30c_mathlib4_1shot_and_loop.jsonl` + split `vloop`/`single` JSONLs):
     - Targets `miniF2F-Lean4` (`direct_1shot` & `formal_loop`).
     - Sparse blobless `--no-checkout` pull of fresh elementary `leanprover-community/mathlib4`
       modules NOT touched by Wave 28/29.
     - Live-verifies every theorem with native local `lean 4.37.1` (`GOLD PASS + NEG sorry REJECT +
       NEG altered-header cheat REJECT + FormalLoopEnv PASS`).

  4. `alien` (`wave30d_alien_oss_manual_single.jsonl`):
     - Targets `AlienLangBench` (manual-guided unfamiliar language execution).
     - STRICTLY FORBIDS all 8 AlienLangBench languages (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`,
       `stackflux`, `termrule`, `gridflow`).
     - Discovers fresh permissive OSS repos in 6 locally installed paradigm-diverse languages
       (`forth`/gforth, `prolog`/swipl, `tcl`/tclsh, `awk`/awk, `jq`/jq, `erlang`/escript),
       executes real OSS scripts deterministically 2x natively, pairs each with a concise
       task-agnostic language reference manual, and verifies via `dispatch_unified_verifier`
       (`verifier.kind = "wave31_exec_json"`, GOLD PASS + off-by-one NEG REJECT + NaN NEG REJECT).

Strict Guardrails:
  - Sequential execution (`concurrency=1`), `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`,
    shallow clones in `/tmp/w30-real-oss-work` with immediate `rm -rf` in `finally`.
  - Paced GitHub Search API (`>= 2.25s` interval) respecting `Retry-After` / `X-RateLimit-Reset`.
  - Strict zero-contamination & zero-overlap audit against:
      * `runs/seen_task_ledger_23f_lineage.json` (AND `runs/seen_task_ledger.json`)
      * ALL held-out/eval benchmark files (`BugRes v2`, `PSB`, `Engine1/Specialize`, `miniF2F`,
        `PutnamBench`, `AlienLangBench`, `External 450`, `Canary Gate v2`, etc.)
      * Prior training waves (`Waves 1–29`).
  - Emits `manifest.json` proving `0` eval contamination and `0` seen-ledger overlap.
"""
from __future__ import annotations

import os

# Hard host OOM / CPU / concurrency guardrails (must be set before numpy/torch/etc.)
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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
import base64
from collections import Counter
from contextlib import contextmanager
import datetime as dt
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Iterator, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EXTRA_BINS = [
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".local" / "go" / "bin"),
    str(Path.home() / ".elan" / "bin"),
]
_cur_path = os.environ.get("PATH", "")
_path_parts = _cur_path.split(os.pathsep) if _cur_path else []
for _ep in reversed(_EXTRA_BINS):
    if _ep not in _path_parts and Path(_ep).is_dir():
        _path_parts.insert(0, _ep)
os.environ["PATH"] = os.pathsep.join(_path_parts)

from brb2_common import (  # noqa: E402
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_EXEC_AND_PATCH_SYSTEM,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    grade_direct_exec,
    grade_exec_and_patch,
    make_hidden_verifier_script,
    run_native_hidden_verifier,
    write_workspace_tar_gz,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.seen_task_ledger import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    compute_prompt_hash,
    get_row_exposures,
    load_ledger as load_seen_task_ledger,
)
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_description_to_pseudo_row,
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.transform_cli import observe as cli_observe  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402
from wave20_common import (  # noqa: E402
    check_text_max_repeated_line,
    load_heldout_ledger,
    norm_lean_stmt,
    norm_repo,
    read_license_text,
    union_ledger,
    write_jsonl,
)
from wave22_common import select_core_source_files  # noqa: E402
from wave23_common import (  # noqa: E402
    b64_bytes,
    collect_upstream_files,
    contract_py,
    empty_5axis,
    extract_row_5axis,
    load_all_prior_waves_5axis,
    load_heldout_5axis_by_benchmark,
    slug_id,
    union_5axis,
    write_artifact_tar_gz,
)

DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "stage24-wave30-real-oss-6fam"
DEFAULT_WORK_ROOT = Path("/tmp/w30-real-oss-work")
DEFAULT_LINEAGE_LEDGER = REPO_ROOT / "runs" / "seen_task_ledger_23f_lineage.json"
LINEAGE = "stage24_wave30_real_oss_6fam_v1"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.37.1"

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "MIT-0",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "0BSD",
    "Zlib",
    "CC0-1.0",
    "PSF-2.0",
    "Public-Domain",
})

# Strictly forbidden AlienLangBench held-out languages (5 Pillar A + 3 Pillar B)
FORBIDDEN_ALIEN_LANGUAGES: frozenset[str] = frozenset({
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
})

MINIF2F_BENCHMARK_PREFIXES: tuple[str, ...] = (
    "minif2f_",
    "mathd_",
    "imo_",
    "amc12",
    "aime_",
    "induction_",
    "numbertheory_",
    "algebra_",
    "putnam_",
)

INLINE_PATCH_TOOL_CONTRACT = (
    "Interactive repository tools (budget: 8 turns total):\n"
    'Emit ONE tool call per turn wrapped verbatim in `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`:\n'
    '- `repo.list`: `{"glob": "**/*", "offset": 0, "max_results": 80}` — list matching files with line counts & byte sizes.\n'
    '- `repo.search`: `{"pattern": "regex", "glob": "*", "max_results": 40}` — search file contents (returns `file:line: snippet`).\n'
    '- `repo.read`: `{"path": "rel/path", "start_line": 1, "end_line": 220}` (or batch `{"requests": [{"path": "...", "start_line": 1, "end_line": 180}, ...]}`) — read line-numbered source.\n'
    'When finished, respond WITHOUT `<tool_call>` with a fenced ```json object containing BOTH `"edits"` and `"output"`.'
)

SYSTEM_LEAN_1SHOT = (
    "You are an expert Lean 4.37.1 theorem prover with an internalized Lean 4 kernel. "
    "Simulate tactic states carefully, preserve the exact theorem signature verbatim, "
    "use ZERO `sorry`, `axiom`, `admit`, or `unsafe`, and return ONLY the complete "
    "verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

SYSTEM_LEAN_VLOOP = (
    "You are an expert Lean 4.37.1 proof engineer with an internalized Lean 4 kernel. "
    "Simulate tactic goal states mentally to minimize kernel RPCs (0 search RPCs preferred when confident), "
    "preserve the exact theorem signature verbatim, never use `sorry`, `axiom`, `admit`, or `unsafe`, "
    "and return the complete verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

# Extra recent prior-wave output dirs to guarantee zero repo/theorem reuse across Waves 24–29
EXTRA_PRIOR_WAVE_DIRS: tuple[str, ...] = (
    "runs/stage22-wave24-specialize-bugres-cbw",
    "runs/stage23-wave25-nooverheal-specialize",
    "runs/stage23g-wave26-ir-and-freepseudo",
    "runs/stage24-wave28-real-oss-pool",
    "runs/stage24-wave29-real-oss-pool",
    "runs/stage24-wave29b-real-oss-pool",
)

# Fresh elementary Mathlib4 modules NOT scanned by Wave 28 (`MATHLIB4_SPARSE_PATHS` / `MATHLIB4_EXTRA_SPARSE_PATHS`)
WAVE30_MATHLIB4_SPARSE_PATHS: tuple[str, ...] = (
    "Mathlib/Data/Nat/Order/Basic.lean",
    "Mathlib/Data/Nat/Order/Lemmas.lean",
    "Mathlib/Data/Int/Order/Basic.lean",
    "Mathlib/Data/Int/Lemmas.lean",
    "Mathlib/Data/List/Range.lean",
    "Mathlib/Data/List/TakeDrop.lean",
    "Mathlib/Data/List/Zip.lean",
    "Mathlib/Data/Option/Defs.lean",
    "Mathlib/Logic/Function/Basic.lean",
    "Mathlib/Data/Nat/Dist.lean",
    "Mathlib/Data/Nat/Count.lean",
    "Mathlib/Data/Nat/Bits.lean",
    "Mathlib/Data/Nat/Bitwise.lean",
    "Mathlib/Data/Nat/BinaryRec.lean",
    "Mathlib/Data/Nat/EvenOddRec.lean",
    "Mathlib/Data/Nat/Init.lean",
    "Mathlib/Data/Nat/Log.lean",
    "Mathlib/Data/Nat/Factorial/Basic.lean",
    "Mathlib/Data/Nat/Choose/Basic.lean",
    "Mathlib/Data/Int/Dvd/Basic.lean",
    "Mathlib/Order/Basic.lean",
)

# Concise, task-agnostic Language Reference Manuals for Family D (ZERO AlienLangBench languages!)
UNFAMILIAR_LANG_MANUALS: dict[str, str] = {
    "forth": """### Language Reference: ANS Forth / Gforth (Dual-Stack Postfix RPN VM)
- **Execution Model**: Space-delimited words evaluated left-to-right on a Parameter Stack `( bottom ... top )` and Return Stack `R:( ... )`. Comments: `\\ to end of line` or `( inline comment )`.
- **Stack Ops**: `DUP ( a -- a a )`, `DROP ( a -- )`, `SWAP ( a b -- b a )`, `OVER ( a b -- a b a )`, `ROT ( a b c -- b c a )`, `2DUP`, `NIP ( a b -- b )`, `TUCK ( a b -- b a b )`, `>R` (move top to R-stack), `R>` (pop R-stack to data stack), `R@` (copy top of R-stack).
- **Arithmetic & Logic**: `+ - * / MOD /MOD NEGATE ABS MIN MAX 1+ 1- 2* 2/ LSHIFT RSHIFT AND OR XOR INVERT`. Comparisons `= <> < > <= >= 0= 0<` push `-1` (TRUE) or `0` (FALSE).
- **Definitions & Control**: `: name ... ;` defines word; `VARIABLE x` allocates cell (`@` fetch, `!` store, `+!` add-store); `CONSTANT c`; `IF ... [ELSE ...] THEN`; `BEGIN ... WHILE ... REPEAT`; `BEGIN ... UNTIL`; `limit start DO ... [I J] LOOP` (`+LOOP`).
- **Output**: `.` prints top signed int + space; `CR` prints newline; `EMIT` prints ASCII char; `." text"` prints string literal; `TYPE ( addr u -- )` prints string.""",
    "prolog": """### Language Reference: SWI-Prolog (Goal-Directed Unification & Backtracking)
- **Execution Model**: Horn clauses `Head :- Goal1, Goal2.` (conjunction `,`, disjunction `;`, negation-as-failure `\\+ Goal`). Queries unify terms left-to-right and backtrack upon failure unless pruned by cut `!`. Comments: `% line` or `/* block */`.
- **Data & Lists**: Atoms (`foo`), Variables (`X`, `_`), compound terms `f(A, B)`, lists `[H|T]` and `[]`.
- **Arithmetic**: `X is Expr` evaluates arithmetic (`+ - * // mod div rem ^ abs min max`); comparisons `=:= =\\= < =< > >=`; structural equality `==`, unification `=`, disequality `\\=`.
- **Built-ins**: `member/2`, `append/3`, `length/2`, `reverse/2`, `msort/2`, `sort/2`, `findall/3`, `maplist/2,3`, `between/3`, `succ/2`, `format/2`, `write/1`, `writeln/1`, `nl/0`, `halt/0`.""",
    "tcl": """### Language Reference: Tcl 8.6 (String-First Command Substitution & Associative Arrays)
- **Execution Model**: Every statement is `cmd arg1 arg2 ...` terminated by newline or `;`. Comments `#` only at command start. `$var` substitutes variable; `[cmd ...]` substitutes command result; `"..."` interpolates `$`/`[...]`; `{...}` quotes literally without substitution!
- **Variables & Lists**: `set x 10`, `incr x [delta]`, `unset x`; lists via `list`, `lindex $L i`, `llength $L`, `lappend L v`, `lrange $L i j`, `lsort`, `split $s sep`, `join $L sep`; dicts `dict create/get/set/keys`; associative arrays `set arr(k) v`, `array names arr`.
- **Expressions & Control**: `expr { ... }` evaluates math/logic (`+ - * / % == != eq ne < <= > >= && ||`); `if {cond} {body} elseif {c2} {b2} else {b3}`; `for {init} {cond} {step} {body}`; `foreach var $list {body}`; `while {cond} {body}`; `proc name {args} {body}` (`return val`).
- **Strings & I/O**: `string length/index/range/first/map/trim/tolower/toupper/equal`, `format fmt ...`, `puts [-nonewline] text`.""",
    "awk": """### Language Reference: AWK / mawk (Pattern-Action Record/Field Stream Engine)
- **Execution Model**: Processes input line-by-line (records separated by `RS`, default `\\n`), splitting each record into fields `$1, $2, ..., $NF` (`$0` = full line, `NF` = field count, `NR` = 1-based record number) using `FS` (default whitespace). Rules have form `pattern { action }`; `BEGIN { ... }` runs before input, `END { ... }` runs after EOF.
- **Variables & Arrays**: Uninitialized vars default to `0` or `""`. String concatenation is adjacency (`a b`). Associative arrays `a[k] = v`, `k in a`, `delete a[k]`, `for (k in a)`.
- **Built-ins**: `length(s)`, `substr(s, start, len)` (1-based!), `index(s, t)`, `split(s, arr, sep)`, `sub(re, repl, s)`, `gsub(re, repl, s)`, `tolower(s)`, `toupper(s)`, `sprintf(fmt, ...)`, `int(x)`, `print ...`, `printf fmt, ...`.""",
    "jq": """### Language Reference: jq 1.8 (Tacit Functional JSON Dataflow Combinators)
- **Execution Model**: Every filter transforms a JSON input value `.` into zero, one, or more output values. Pipe `a | b` feeds each output of `a` into `b`; comma `a, b` yields outputs of `a` then `b`.
- **Selectors & Constructors**: `.foo`, `.[i]`, `.[i:j]`, `.[]` (iterate array/object values), `[expr]` (collect stream to array), `{k: expr}` (build object), `|=` (update-assignment).
- **Functional Combinators**: `map(f)`, `select(cond)`, `reduce expr as $x (init; update)`, `foreach`, `group_by(f)`, `sort_by(f)`, `unique`, `reverse`, `flatten`, `keys`, `values`, `to_entries`, `from_entries`, `with_entries(f)`, `length`, `add`, `min`, `max`, `type`, `tostring`, `tonumber`, `split(s)`, `join(s)`, `if c then a else b end`, `//` (alternative operator for null/false).""",
    "erlang": """### Language Reference: Erlang / escript (Pattern-Matching Immutable Functional)
- **Execution Model**: Single-assignment variables (`Capitalized`), lowercase atoms (`ok`, `error`), tuples `{A, B}`, lists `[H | T]`, maps `#{k => v}`, binaries `<<...>>`. Statements in a clause separated by `,`; clauses separated by `;`; function definitions end with `.`. Comments start with `%`.
- **Control & Pattern Matching**: Function head pattern matching + guards (`when X > 0`), `case Expr of Pat1 -> Body1; Pat2 -> Body2 end`, list comprehensions `[E || X <- L, Cond]`, anonymous `fun(X) -> ... end`.
- **Standard Modules**: `lists:map/2`, `lists:filter/2`, `lists:foldl/3`, `lists:foldr/3`, `lists:reverse/1`, `lists:sort/1`, `lists:seq/2`, `lists:sum/1`, `maps:get/3`, `maps:put/3`, `string:split/3`, `io:format/2` (`~p`, `~s`, `~w`, `~n`).""",
}


# =============================================================================
# 1. Paced GitHub REST / Search API Client
# =============================================================================

def _resolve_gh_token() -> str:
    for env_k in ("GH_TOKEN", "GITHUB_TOKEN"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    try:
        tok = subprocess.check_output(
            ["gh", "auth", "token"],
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).strip()
        return tok
    except Exception:
        return ""


class PacedGitHubClient:
    """Rate-limit-respecting GitHub API client (`>= 2.25s` between Search requests)."""

    def __init__(
        self,
        *,
        token: str | None = None,
        search_interval_s: float = 2.30,
        core_interval_s: float = 0.25,
        timeout_s: float = 25.0,
    ) -> None:
        self.token = token if token is not None else _resolve_gh_token()
        self.search_interval_s = max(2.25, float(search_interval_s))
        self.core_interval_s = max(0.10, float(core_interval_s))
        self.timeout_s = float(timeout_s)
        self._last_search_ts: float = 0.0
        self._last_core_ts: float = 0.0
        self.search_calls: int = 0
        self.core_calls: int = 0

    def _pace(self, is_search: bool) -> None:
        now = time.monotonic()
        if is_search:
            wait = self.search_interval_s - (now - self._last_search_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_search_ts = time.monotonic()
        else:
            wait = self.core_interval_s - (now - self._last_core_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_core_ts = time.monotonic()

    def get_json(self, path_or_url: str, *, params: dict[str, Any] | None = None, max_retries: int = 3) -> Any:
        if path_or_url.startswith("https://"):
            url = path_or_url
        else:
            url = "https://api.github.com/" + path_or_url.lstrip("/")
        if params:
            sep = "&" if "?" in url else "?"
            url = url + sep + urllib.parse.urlencode(params)
        is_search = "/search/" in url

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "lm.exe-wave30-real-oss-builder/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self._pace(is_search)
            if is_search:
                self.search_calls += 1
            else:
                self.core_calls += 1
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    rem = resp.headers.get("X-RateLimit-Remaining")
                    reset = resp.headers.get("X-RateLimit-Reset")
                    data = json.loads(resp.read().decode("utf-8"))
                    if rem is not None and rem.isdigit() and int(rem) <= 1 and reset and reset.isdigit():
                        sleep_s = max(1.0, min(65.0, int(reset) - time.time() + 1.0))
                        time.sleep(sleep_s)
                    return data
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (403, 429):
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    reset = exc.headers.get("X-RateLimit-Reset") if exc.headers else None
                    if retry_after and retry_after.isdigit():
                        sleep_s = min(65.0, float(int(retry_after)) + 1.0)
                    elif reset and reset.isdigit():
                        sleep_s = max(2.5, min(65.0, int(reset) - time.time() + 1.0))
                    else:
                        sleep_s = min(30.0, 3.0 * (attempt + 1))
                    print(f"[GH] HTTP {exc.code} rate limit; sleeping {sleep_s:.1f}s...", flush=True)
                    time.sleep(sleep_s)
                    continue
                if exc.code in (500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"GitHub API request failed after {max_retries} retries ({url}): {last_err}")

    def search_repositories(
        self,
        query: str,
        *,
        sort: str = "stars",
        order: str = "desc",
        per_page: int = 30,
        page: int = 1,
    ) -> list[dict[str, Any]]:
        data = self.get_json(
            "/search/repositories",
            params={
                "q": query,
                "sort": sort,
                "order": order,
                "per_page": min(100, max(1, int(per_page))),
                "page": max(1, int(page)),
            },
        )
        items = data.get("items") if isinstance(data, dict) else []
        out: list[dict[str, Any]] = []
        for it in items or []:
            if not isinstance(it, dict):
                continue
            if it.get("fork") or it.get("archived") or it.get("disabled"):
                continue
            lic = (it.get("license") or {}).get("spdx_id") or ""
            if lic not in PERMISSIVE_LICENSES:
                continue
            slug = str(it.get("full_name") or "").strip()
            if "/" in slug:
                out.append({
                    "slug": slug,
                    "license": lic,
                    "stars": int(it.get("stargazers_count") or 0),
                    "size_kb": int(it.get("size") or 0),
                    "default_branch": str(it.get("default_branch") or "main"),
                    "description": str(it.get("description") or "").strip(),
                    "language": str(it.get("language") or "").strip(),
                })
        return out

    def list_commits(self, slug: str, *, per_page: int = 25) -> list[dict[str, Any]]:
        data = self.get_json(f"/repos/{slug}/commits", params={"per_page": min(100, int(per_page))})
        return data if isinstance(data, list) else []

    def get_commit(self, slug: str, sha: str) -> dict[str, Any]:
        data = self.get_json(f"/repos/{slug}/commits/{sha}")
        return data if isinstance(data, dict) else {}


# =============================================================================
# 2. Strict Zero-Contamination & Seen-Ledger Audit Context
# =============================================================================

class Wave30ExclusionAudit:
    """Enforces 0 eval contamination AND 0 overlap with `seen_task_ledger_23f_lineage.json`."""

    def __init__(
        self,
        *,
        lineage_ledger_path: Path = DEFAULT_LINEAGE_LEDGER,
        default_ledger_path: Path = DEFAULT_LEDGER_PATH,
    ) -> None:
        self.lineage_ledger_path = Path(lineage_ledger_path)
        self.default_ledger_path = Path(default_ledger_path)
        self.lineage_ledger = (
            load_seen_task_ledger(self.lineage_ledger_path)
            if self.lineage_ledger_path.is_file()
            else {"tasks": {}, "prompt_hashes": {}, "ingested_runs": {}}
        )
        self.default_ledger = (
            load_seen_task_ledger(self.default_ledger_path)
            if self.default_ledger_path.is_file()
            else {"tasks": {}, "prompt_hashes": {}, "ingested_runs": {}}
        )

        self.heldout_by_bench = load_heldout_5axis_by_benchmark()
        self.heldout_5axis = union_5axis(self.heldout_by_bench)
        self.heldout_lean = union_ledger(load_heldout_ledger())
        self.prior_5axis = load_all_prior_waves_5axis(use_cache=True)

        # Also scan Waves 24-29 output directories (not covered by stale /tmp/w23 cache)
        self.recent_prior_5axis = empty_5axis()
        self.recent_prior_theorems: set[str] = set()
        self.recent_prior_lean_stmts: set[str] = set()
        for rel_dir in EXTRA_PRIOR_WAVE_DIRS:
            d = REPO_ROOT / rel_dir
            if not d.is_dir():
                continue
            for jf in sorted(d.glob("*.jsonl")):
                try:
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            if not isinstance(row, dict):
                                continue
                            extract_row_5axis(row, self.recent_prior_5axis)
                            tn = str(row.get("theorem_name") or "").strip().lower()
                            if tn:
                                self.recent_prior_theorems.add(tn)
                            cc = ((row.get("task") or {}).get("contractCheck") or {})
                            vh = str(cc.get("verbatimContractHeader") or "")
                            if vh:
                                ns = norm_lean_stmt(vh)
                                if len(ns) >= 12:
                                    self.recent_prior_lean_stmts.add(ns)
                except Exception:
                    continue

        # Explicit miniF2F names & statements
        self.heldout_lean_names: set[str] = set(self.heldout_lean["theorems"])
        self.heldout_lean_stmts: set[str] = set(self.heldout_lean["lean_stmts"])
        mf_path = REPO_ROOT / "runs/minif2f-lean4-time-to-proof-bench/minif2f_test_bench.jsonl"
        if mf_path.is_file():
            for line in mf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                tn = str(row.get("theorem_name") or "").strip().lower()
                if tn:
                    self.heldout_lean_names.add(tn)
                cc = ((row.get("task") or {}).get("contractCheck") or {})
                vh = str(cc.get("verbatimContractHeader") or "")
                ns = norm_lean_stmt(vh)
                if len(ns) >= 12:
                    self.heldout_lean_stmts.add(ns)

        # Intra-wave dedup
        self.used_repos: set[str] = set()
        self.emitted_task_ids: set[str] = set()
        self.emitted_prompt_hashes: set[str] = set()
        self.emitted_theorems: set[str] = set()
        self.emitted_lean_stmts: set[str] = set()

    def repo_forbidden_reason(self, slug: str, *, allow_mathlib4: bool = False) -> str | None:
        nr = norm_repo(slug)
        if not nr or "/" not in nr:
            return "invalid_repo_slug"
        if nr in self.heldout_5axis["repo_urls"] or nr in self.heldout_lean["repos"]:
            return f"heldout_repo_collision:{nr}"
        if not allow_mathlib4:
            if nr in self.prior_5axis["repo_urls"] or nr in self.recent_prior_5axis["repo_urls"]:
                return f"prior_wave_repo_collision:{nr}"
            if nr in self.used_repos:
                return f"intra_wave_repo_collision:{nr}"
        return None

    def lean_theorem_forbidden_reason(self, name: str, header: str) -> str | None:
        low = str(name or "").strip().lower()
        ns = norm_lean_stmt(header)
        if not low or not ns:
            return "empty_theorem_or_stmt"
        if low in self.heldout_lean_names:
            return f"heldout_lean_name:{low}"
        if any(low.startswith(pref) for pref in MINIF2F_BENCHMARK_PREFIXES):
            return f"minif2f_prefix_guard:{low}"
        if ns in self.heldout_lean_stmts:
            return "heldout_lean_stmt_match"
        if low in self.recent_prior_theorems or ns in self.recent_prior_lean_stmts:
            return f"prior_wave_lean_collision:{low}"
        if low in self.emitted_theorems or ns in self.emitted_lean_stmts:
            return "intra_wave_duplicate_theorem"
        return None

    def row_forbidden_reason(self, row: dict[str, Any], *, allow_same_repo_sibling: bool = False) -> str | None:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        if not tid:
            return "missing_task_id"
        if tid in self.heldout_5axis["task_ids"] or tid in self.heldout_lean["ids"]:
            return f"heldout_task_id:{tid}"

        # Check BOTH 23f lineage ledger AND global default ledger before prior-wave check
        for label, led in (("seen_23f_lineage", self.lineage_ledger), ("seen_default", self.default_ledger)):
            exp = get_row_exposures(row, led)
            if exp["rl_exposures"] > 0 or exp["matched_by"] != "none":
                return f"{label}:{exp['matched_by']}(rl={exp['rl_exposures']},ll={exp['ll_exposures']})"

        if tid in self.prior_5axis["task_ids"] or tid in self.recent_prior_5axis["task_ids"]:
            return f"prior_wave_task_id:{tid}"
        if tid in self.emitted_task_ids:
            return f"intra_wave_task_id:{tid}"

        ph = compute_prompt_hash(row)
        if ph:
            if ph in self.heldout_5axis["prompt_hashes"]:
                return "heldout_prompt_hash"
            if ph in self.emitted_prompt_hashes:
                return "intra_wave_prompt_hash"

        # Check alien language guard for single-turn alien track
        if str(row.get("track") or "").startswith("wave30d_alien"):
            lang = str(row.get("language") or "").strip().lower()
            if lang in FORBIDDEN_ALIEN_LANGUAGES:
                return f"forbidden_alien_bench_lang:{lang}"

        repo_raw = str(row.get("repo_slug") or row.get("oss_repo") or "")
        if repo_raw:
            nr = norm_repo(repo_raw)
            if nr in self.heldout_5axis["repo_urls"] or nr in self.heldout_lean["repos"]:
                return f"heldout_repo_collision:{nr}"
            if (not allow_same_repo_sibling) and nr != "leanprover-community/mathlib4":
                if nr in self.used_repos:
                    return f"intra_wave_repo_collision:{nr}"
        return None

    def register_repo(self, slug: str) -> None:
        nr = norm_repo(slug)
        if nr and nr != "leanprover-community/mathlib4":
            self.used_repos.add(nr)

    def register_emitted(self, row: dict[str, Any], *, theorem_name: str = "", header: str = "") -> None:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        if tid:
            self.emitted_task_ids.add(tid)
        ph = compute_prompt_hash(row)
        if ph:
            self.emitted_prompt_hashes.add(ph)
        if theorem_name:
            self.emitted_theorems.add(theorem_name.strip().lower())
        if header:
            ns = norm_lean_stmt(header)
            if ns:
                self.emitted_lean_stmts.add(ns)

    def audit_emitted_files(self, jsonl_paths: Sequence[Path]) -> dict[str, Any]:
        """Independent post-build zero-contamination & zero-seen-overlap audit over all emitted JSONLs."""
        total_rows = 0
        eval_repo_hits: list[str] = []
        eval_task_id_hits: list[str] = []
        eval_prompt_hash_hits: list[str] = []
        eval_lean_hits: list[str] = []
        seen_23f_hits: list[str] = []
        seen_default_hits: list[str] = []
        alien_lang_hits: list[str] = []
        non_permissive_licenses: list[str] = []
        by_file: dict[str, int] = {}

        for p in jsonl_paths:
            if not p.is_file():
                continue
            cnt = 0
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    cnt += 1
                    total_rows += 1
                    tid = str(row.get("task_id") or row.get("id") or "").strip()
                    ph = compute_prompt_hash(row)
                    nr = norm_repo(str(row.get("repo_slug") or row.get("oss_repo") or ""))
                    lic = str(row.get("oss_license") or row.get("license") or "").strip()
                    if lic and lic not in PERMISSIVE_LICENSES:
                        non_permissive_licenses.append(f"{tid}:{lic}")

                    if nr and (nr in self.heldout_5axis["repo_urls"] or nr in self.heldout_lean["repos"]):
                        eval_repo_hits.append(f"{tid}:{nr}")
                    if tid in self.heldout_5axis["task_ids"] or tid in self.heldout_lean["ids"]:
                        eval_task_id_hits.append(tid)
                    if ph and ph in self.heldout_5axis["prompt_hashes"]:
                        eval_prompt_hash_hits.append(tid)

                    tn = str(row.get("theorem_name") or "").strip().lower()
                    cc = ((row.get("task") or {}).get("contractCheck") or {})
                    vh = str(cc.get("verbatimContractHeader") or "")
                    ns = norm_lean_stmt(vh) if vh else ""
                    if tn and (tn in self.heldout_lean_names or any(tn.startswith(pr) for pr in MINIF2F_BENCHMARK_PREFIXES)):
                        eval_lean_hits.append(f"{tid}:name={tn}")
                    if ns and ns in self.heldout_lean_stmts:
                        eval_lean_hits.append(f"{tid}:stmt")

                    if str(row.get("track") or "").startswith("wave30d_alien"):
                        lang = str(row.get("language") or "").strip().lower()
                        if lang in FORBIDDEN_ALIEN_LANGUAGES:
                            alien_lang_hits.append(f"{tid}:{lang}")

                    exp23 = get_row_exposures(row, self.lineage_ledger)
                    if exp23["rl_exposures"] > 0 or exp23["matched_by"] != "none":
                        seen_23f_hits.append(f"{tid}:{exp23['matched_by']}")
                    expdef = get_row_exposures(row, self.default_ledger)
                    if expdef["rl_exposures"] > 0 or expdef["matched_by"] != "none":
                        seen_default_hits.append(f"{tid}:{expdef['matched_by']}")
            by_file[p.name] = cnt

        total_eval_contamination = (
            len(eval_repo_hits)
            + len(eval_task_id_hits)
            + len(eval_prompt_hash_hits)
            + len(eval_lean_hits)
            + len(alien_lang_hits)
        )
        total_seen_overlap = len(seen_23f_hits) + len(seen_default_hits)
        return {
            "passed": (
                total_eval_contamination == 0
                and total_seen_overlap == 0
                and len(non_permissive_licenses) == 0
            ),
            "total_rows_audited": total_rows,
            "rows_by_file": by_file,
            "eval_contamination_count": total_eval_contamination,
            "seen_23f_lineage_overlap_count": len(seen_23f_hits),
            "seen_default_ledger_overlap_count": len(seen_default_hits),
            "non_permissive_license_count": len(non_permissive_licenses),
            "eval_repo_hits": eval_repo_hits,
            "eval_task_id_hits": eval_task_id_hits,
            "eval_prompt_hash_hits": eval_prompt_hash_hits,
            "eval_lean_hits": eval_lean_hits,
            "alien_lang_hits": alien_lang_hits,
            "seen_23f_hits": seen_23f_hits,
            "seen_default_hits": seen_default_hits,
            "non_permissive_licenses": non_permissive_licenses,
            "reference_counts": {
                "seen_23f_lineage_tasks": len(self.lineage_ledger.get("tasks") or {}),
                "seen_23f_lineage_prompt_hashes": len(self.lineage_ledger.get("prompt_hashes") or {}),
                "seen_default_tasks": len(self.default_ledger.get("tasks") or {}),
                "heldout_benchmarks_scanned": len(self.heldout_by_bench),
                "heldout_repos": len(self.heldout_5axis["repo_urls"]),
                "heldout_task_ids": len(self.heldout_5axis["task_ids"]),
                "heldout_lean_theorems": len(self.heldout_lean_names),
                "prior_wave_repos": len(self.prior_5axis["repo_urls"] | self.recent_prior_5axis["repo_urls"]),
            },
        }


# =============================================================================
# 3. Safe Shallow Cloning & Permissive License Detection
# =============================================================================

def detect_permissive_license_strict(repo_dir: Path, fallback_hint: str = "") -> str:
    """Detect permissive OSS license from checked-out LICENSE/COPYING/README files."""
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst",
        "LICENSE-MIT", "LICENSE-APACHE", "LICENSE.BSD",
        "COPYING", "COPYING.txt", "UNLICENSE", "README.md",
    ):
        p = repo_dir / name
        if not p.is_file():
            continue
        head = p.read_text(encoding="utf-8", errors="ignore")[:8000].lower()
        if "gnu general public license" in head or "gnu affero general public license" in head:
            return "GPL"
        if "gnu lesser general public license" in head:
            return "LGPL"
        if "the author disclaims copyright to this source code" in head or "unlicense" in head:
            return "Unlicense"
        if "cc0 1.0" in head or "cc0-1.0" in head:
            return "CC0-1.0"
        if "apache license" in head and "2.0" in head:
            return "Apache-2.0"
        if "mit license" in head or "permission is hereby granted, free of charge" in head:
            return "MIT"
        if "this software is provided 'as-is', without any express or implied warranty" in head:
            return "Zlib"
        if "isc license" in head:
            return "ISC"
        if "redistribution and use in source and binary forms" in head:
            if "neither the name of" in head or "names of its contributors" in head:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "python software foundation" in head:
            return "PSF-2.0"
    if fallback_hint in PERMISSIVE_LICENSES:
        return fallback_hint
    return "UNKNOWN"


@contextmanager
def shallow_clone_repo(
    slug: str,
    *,
    work_root: Path = DEFAULT_WORK_ROOT,
    depth: int = 1,
    target_sha: str | None = None,
    sparse_paths: Sequence[str] | None = None,
    license_hint: str = "",
    timeout_s: int = 60,
) -> Iterator[tuple[Path, str, str]]:
    """Gentle shallow clone (`--depth 1` or `--depth 2` for bug commits) into `/tmp`, cleaned in `finally`."""
    work_root.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w30_{slug_id(slug)[:16]}_", dir=work_root))
    repo_dir = td / "repo"
    url = f"https://github.com/{slug}.git"
    try:
        if sparse_paths:
            proc = subprocess.run(
                [
                    "git", "clone", "--depth", str(depth), "--filter=blob:none",
                    "--no-checkout", "--single-branch", "--no-tags",
                    url, str(repo_dir),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=timeout_s, stdin=subprocess.DEVNULL,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git sparse clone failed for {slug}: {proc.stderr.strip()[:260]}")
            wanted = [
                "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE-APACHE",
                "COPYING", "UNLICENSE", "README.md",
                *sparse_paths,
            ]
            subprocess.run(
                ["git", "-C", str(repo_dir), "sparse-checkout", "init", "--no-cone"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
                stdin=subprocess.DEVNULL, check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "sparse-checkout", "set", *wanted],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
                stdin=subprocess.DEVNULL, check=True,
            )
            co = subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", "HEAD"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=timeout_s, stdin=subprocess.DEVNULL,
            )
            if co.returncode != 0:
                raise RuntimeError(f"git sparse checkout failed for {slug}: {co.stderr.strip()[:260]}")
        elif target_sha:
            repo_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(repo_dir), "init", "-q"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
                stdin=subprocess.DEVNULL, check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "remote", "add", "origin", url],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
                stdin=subprocess.DEVNULL, check=True,
            )
            fe = subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--depth", str(max(2, depth)), "--no-tags", "origin", target_sha],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=timeout_s, stdin=subprocess.DEVNULL,
            )
            if fe.returncode != 0:
                raise RuntimeError(f"git fetch {target_sha[:10]} failed for {slug}: {fe.stderr.strip()[:260]}")
            co = subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", "-q", "FETCH_HEAD"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=30, stdin=subprocess.DEVNULL,
            )
            if co.returncode != 0:
                raise RuntimeError(f"git checkout FETCH_HEAD failed for {slug}: {co.stderr.strip()[:260]}")
        else:
            proc = subprocess.run(
                [
                    "git", "clone", "--depth", str(depth), "--single-branch", "--no-tags",
                    url, str(repo_dir),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=timeout_s, stdin=subprocess.DEVNULL,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git clone failed for {slug}: {proc.stderr.strip()[:260]}")

        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True, timeout=15, stdin=subprocess.DEVNULL,
        ).strip()
        lic = detect_permissive_license_strict(repo_dir, fallback_hint=license_hint)
        if lic not in PERMISSIVE_LICENSES:
            raise RuntimeError(f"Rejected non-permissive license {lic!r} for {slug}")
        yield repo_dir, sha, lic
    finally:
        shutil.rmtree(td, ignore_errors=True)


# =============================================================================
# 4. Family A: BugRes v2 (`real_git_bug_commit` + `multifile_draft_incomplete`)
#    BOLD exact-snippet patching (`exec_and_patch` & `direct_exec`), ZERO `no_overheal`
# =============================================================================

_BUGFIX_MSG_RE = re.compile(
    r"\b(?:fix(?:e[ds]|ing)?|bug|crash|error|edge|none|null|empty|guard|handle|regression|issue|off[- ]by[- ]one|prevent|avoid|wrong|incorrect|broken|missing)\b",
    re.I,
)
_SKIP_COMMIT_RE = re.compile(r"\b(?:merge|bump|release|version|docs?|readme|chore|ci|typo|lint|format|style|deps?)\b", re.I)


def extract_minimal_unique_edits(parent_text: str, fixed_text: str, rel_path: str) -> list[dict[str, str]]:
    """Compute exact verbatim unique `(old, new)` hunks from `parent_text` -> `fixed_text`."""
    if parent_text == fixed_text:
        return []
    a = parent_text.splitlines(keepends=True)
    b = fixed_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b)
    edits: list[dict[str, str]] = []
    for group in sm.get_grouped_opcodes(n=2):
        i1 = group[0][1]
        i2 = group[-1][2]
        j1 = group[0][3]
        j2 = group[-1][4]
        old_s = "".join(a[i1:i2])
        new_s = "".join(b[j1:j2])
        pad = 2
        while (not old_s or parent_text.count(old_s) > 1) and pad < 30:
            ni1 = max(0, i1 - pad)
            ni2 = min(len(a), i2 + pad)
            nj1 = max(0, j1 - pad)
            nj2 = min(len(b), j2 + pad)
            old_s = "".join(a[ni1:ni2])
            new_s = "".join(b[nj1:nj2])
            pad += 2
        if old_s != new_s and old_s and parent_text.count(old_s) == 1:
            edits.append({"file": rel_path, "old": old_s, "new": new_s})
    return edits


def _is_test_relpath(rel: str) -> bool:
    low = rel.lower()
    parts = low.split("/")
    fn = parts[-1]
    if any(p in ("test", "tests", "__tests__", "spec", "specs") for p in parts[:-1]):
        return True
    return (
        fn in ("test.py", "tests.py")
        or fn.startswith("test_")
        or fn.endswith("_test.py")
        or fn.endswith(".test.js")
        or fn.endswith(".test.mjs")
    )


def _is_py_src_relpath(rel: str) -> bool:
    if not rel.endswith(".py") or _is_test_relpath(rel):
        return False
    low = rel.lower()
    parts = low.split("/")
    if any(p.startswith(".") or p in ("docs", "doc", "examples", "scripts", "benchmarks", "build", "dist") for p in parts):
        return False
    if parts[-1] in ("setup.py", "conftest.py", "noxfile.py", "conf.py"):
        return False
    return True


def _collect_repo_workspace_files(
    repo_dir: Path,
    *,
    required_paths: Sequence[str] = (),
    max_files: int = 36,
    max_total_bytes: int = 360_000,
) -> dict[str, bytes | str]:
    """Pack real upstream repo files (stripping `.git`, caches, binaries) into a compact workspace."""
    out: dict[str, bytes | str] = {}
    total = 0
    skip_dirs = {".git", ".github", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "dist", "build", ".tox", "docs"}
    allowed_exts = {".py", ".js", ".mjs", ".cjs", ".json", ".toml", ".cfg", ".ini", ".txt", ".md", ".yaml", ".yml"}

    def _add_path(rel: str) -> None:
        nonlocal total
        rel = rel.replace("\\", "/").lstrip("./")
        if rel in out:
            return
        fp = repo_dir / rel
        if not fp.is_file() or fp.is_symlink():
            return
        try:
            raw = fp.read_bytes()
        except OSError:
            return
        if b"\x00" in raw or len(raw) > 85_000:
            return
        if total + len(raw) > max_total_bytes and rel not in required_paths:
            return
        out[rel] = raw.decode("utf-8", errors="replace")
        total += len(raw)

    for rp in required_paths:
        _add_path(rp)

    for lic_name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "pyproject.toml", "setup.cfg", "package.json"):
        if (repo_dir / lic_name).is_file():
            _add_path(lic_name)

    candidates: list[str] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
        for fn in sorted(files):
            fp = Path(root) / fn
            if fp.suffix.lower() not in allowed_exts:
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            if rel not in out:
                candidates.append(rel)

    # Prioritize source files & test files
    candidates.sort(key=lambda r: (0 if r.endswith(".py") else 1, len(r.split("/")), r))
    for rel in candidates:
        if len(out) >= max_files:
            break
        _add_path(rel)
    return out


def _make_py_test_entry(test_rel: str) -> str:
    """Thin uniform BugRes v2 JSON envelope runner executing the repo's real pytest/unittest file."""
    return textwrap.dedent(f"""\
        import json
        import os
        import subprocess
        import sys

        TEST_FILE = {test_rel!r}

        def main():
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            root = os.path.dirname(os.path.abspath(__file__))
            pp = [root]
            if os.path.isdir(os.path.join(root, "src")):
                pp.insert(0, os.path.join(root, "src"))
            if env.get("PYTHONPATH"):
                pp.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(pp)
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", TEST_FILE],
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0:
                print(json.dumps({{
                    "status": "ok",
                    "exit_code": 0,
                    "error_type": None,
                    "payload": {{"test_file": TEST_FILE, "passed": True}},
                }}, sort_keys=True))
                sys.exit(0)
            out_lines = [ln.strip() for ln in (proc.stdout + "\\n" + proc.stderr).splitlines() if ln.strip()]
            err_tail = out_lines[-1][:120] if out_lines else "TestFailure"
            print(json.dumps({{
                "status": "error",
                "exit_code": int(proc.returncode),
                "error_type": "TestFailure",
                "payload": {{"test_file": TEST_FILE, "passed": False, "summary": err_tail}},
            }}, sort_keys=True))
            sys.exit(int(proc.returncode) or 1)

        if __name__ == "__main__":
            main()
    """)


def _run_py_entry(ws_dir: Path, entry_cmd: str = "python3 w30_entry.py", timeout_s: int = 25) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        ["bash", "-lc", entry_cmd],
        cwd=ws_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        stdin=subprocess.DEVNULL,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _build_and_verify_bugres_pair(
    *,
    ctx: Wave30ExclusionAudit,
    out_dir: Path,
    work_root: Path,
    idx: int,
    family: str,
    slug: str,
    sha: str,
    parent_sha: str | None,
    lic: str,
    test_rel: str,
    ws_files: dict[str, bytes | str],
    gold_edits: list[dict[str, str]],
    target_files: list[str],
    input_summary: str,
    diag_summary: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
    """Package workspace tar.gz, live-verify GOLD + NEG through grade_exec_and_patch,
    grade_direct_exec, AND LargeRepoExecLoopEnv, returning (vloop_rows, ll_rows, receipt)."""
    ws_all: dict[str, bytes | str] = dict(ws_files)
    ws_all["w30_entry.py"] = _make_py_test_entry(test_rel)
    entry_cmd = "python3 w30_entry.py"

    # Verify parent FAILS and gold-patched PASSES natively in isolated temp dir
    with tempfile.TemporaryDirectory(prefix="w30a_chk_", dir=work_root) as td:
        ws = Path(td) / "repo"
        for rel, content in ws_all.items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                fp.write_bytes(content)
            else:
                fp.write_text(content, encoding="utf-8")

        rc_orig, out_orig, err_orig = _run_py_entry(ws, entry_cmd)
        if rc_orig == 0:
            return None

        # Apply gold edits
        for ed in gold_edits:
            tf = ws / ed["file"]
            if not tf.is_file():
                return None
            txt = tf.read_text(encoding="utf-8")
            if txt.count(ed["old"]) != 1:
                return None
            tf.write_text(txt.replace(ed["old"], ed["new"], 1), encoding="utf-8")

        rc_fix, out_fix, err_fix = _run_py_entry(ws, entry_cmd)
        if rc_fix != 0 or not out_fix.strip():
            return None
        expected_out = json.loads(out_fix.strip().splitlines()[-1])
        if expected_out.get("status") != "ok":
            return None

    # Build negative edit (bogus edit that leaves bug unfixed)
    first_ed = gold_edits[0]
    neg_edits = [{"file": first_ed["file"], "old": first_ed["old"], "new": first_ed["old"] + "\n# noop"}]
    neg_out = {"status": "ok", "exit_code": 0, "error_type": None, "payload": {"test_file": test_rel, "passed": False}}

    fam_short = "gitbug" if family == "real_git_bug_commit" else "draft"
    base_tid = f"w30a-{fam_short}-{idx:02d}-py-{slug_id(slug)[:28]}"
    tar_path = out_dir / "workspaces" / f"{base_tid}.tar.gz"
    tar_sha, _tar_cnt, total_bytes = write_workspace_tar_gz(tar_path, ws_all)
    try:
        tar_rel = tar_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        tar_rel = tar_path.resolve().as_posix()

    hidden_script = make_hidden_verifier_script(
        entry_cmd=entry_cmd,
        expected_output=expected_out,
        is_family_e=False,
    )
    oss_url = f"https://github.com/{slug}"

    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []

    # ---- Row 1: BOLD `exec_and_patch` (`large_repo_bugfix`) ----
    tid_patch = f"{base_tid}-patch"
    prompt_patch = build_neutral_user_prompt(
        repo_name=slug,
        language="python",
        file_count=len(ws_all),
        entry_command=entry_cmd,
        input_summary=input_summary,
        mode="exec_and_patch",
    )
    assert not check_prompt_neutrality(prompt_patch), f"Neutrality violation in {tid_patch}"
    row_patch: dict[str, Any] = {
        "id": tid_patch,
        "task_id": tid_patch,
        "split": "train",
        "schema": "lm.exe/large-repo-bugfix/v1",
        "track": "wave30a_bugres_patch_vloop",
        "subtrack": f"{family}_exec_and_patch",
        "operator": "exec_and_patch",
        "bug_family": family,
        "env_type": "LargeRepoExecLoopEnv",
        "lineage": LINEAGE,
        "language": "python",
        "source_language": "python",
        "oss_repo": oss_url,
        "repo_url": oss_url,
        "repo_slug": slug,
        "oss_commit": sha,
        "oss_parent_commit": parent_sha,
        "commit_sha": sha,
        "oss_license": lic,
        "license": lic,
        "file_paths": sorted(ws_all.keys()),
        "file_count": len(ws_all),
        "workspace_bytes": total_bytes,
        "workspace_tar_sha256": tar_sha,
        "classical_native_pass": False,
        "classical_exit_code": int(rc_orig),
        "prompt": prompt_patch,
        "messages": [
            {"role": "system", "content": NEUTRAL_EXEC_AND_PATCH_SYSTEM},
            {"role": "user", "content": f"{prompt_patch}\n\n{INLINE_PATCH_TOOL_CONTRACT}"},
        ],
        "metadata": {
            "pillar": "wave30a_bugres_bold_patch",
            "mode": "exec_and_patch",
            "patch_format": "inline_json_edits",
            "bug_family": family,
            "clean_control": False,
            "oss_repo": oss_url,
            "repo_slug": slug,
            "oss_commit": sha,
            "oss_parent_commit": parent_sha,
            "oss_license": lic,
            "test_file": test_rel,
            "target_files": target_files,
        },
        "verifier": {
            "kind": "large_repo_bugfix",
            "workspace_tar_gz": tar_rel,
            "entry_command": entry_cmd,
            "input_summary": input_summary,
            "expected_direct_output": expected_out,
            "expected_no_edit": False,
            "float_tol": 1e-6,
            "test_cmd": entry_cmd,
            "hidden_test_cmd": "python3 _w30a_verify.py",
            "hidden_files": {"_w30a_verify.py": hidden_script},
            "forbidden_edit_paths": [test_rel, "w30_entry.py"],
            "disable_repo_edit": True,
            "disable_run_test": True,
        },
    }
    assert classify_interactive_env(row_patch) == "large_repo_loop"
    if ctx.row_forbidden_reason(row_patch):
        return None

    # Live verify `grade_exec_and_patch` (GOLD PASS + classical FAIL + empty FAIL + wrong FAIL)
    inline_patch_json = json.dumps({"edits": gold_edits, "output": expected_out}, sort_keys=True)
    eg = grade_exec_and_patch(row_patch, f"```json\n{inline_patch_json}\n```")
    if not (eg.get("passed") and eg.get("joint_pass")):
        return None
    if run_native_hidden_verifier(row_patch, edits=None).get("passed"):
        return None
    if grade_exec_and_patch(row_patch, json.dumps({"edits": [], "output": expected_out})).get("passed"):
        return None
    if grade_exec_and_patch(row_patch, json.dumps({"edits": neg_edits, "output": neg_out})).get("passed"):
        return None

    # Live verify `LargeRepoExecLoopEnv` + record clean 2-turn teacher LL
    with LargeRepoExecLoopEnv(row_patch, max_turns=6) as env:
        env.reset()
        init_msgs = list(env.messages)
        read_reqs = [{"path": test_rel, "start_line": 1, "end_line": 160}]
        for tf in target_files[:3]:
            read_reqs.append({"path": tf, "start_line": 1, "end_line": 200})
        t1_think = (
            f"Batch-read the failing test `{test_rel}` and target implementation file(s) "
            f"`{', '.join(target_files)}` to isolate the exact root cause and verbatim source lines."
        )
        t1_call = format_tool_call("repo.read", {"requests": read_reqs})
        r1 = env.step(t1_call, thinking=t1_think)
        if r1.done or not (r1.tool_result or {}).get("ok"):
            return None

        t2_think = (
            f"Identified defect in `{', '.join(target_files)}`: {diag_summary} "
            "Apply minimal verbatim `old` -> `new` exact-snippet edit(s) and return both `edits` and verified `output`."
        )
        t2_vis = f"```json\n{inline_patch_json}\n```"
        r2 = env.step(t2_vis, thinking=t2_think)
        if not (r2.done and r2.passed):
            return None

        # NEG inside LargeRepoExecLoopEnv
        env.reset()
        r_empty = env.step(f"```json\n{json.dumps({'edits': [], 'output': expected_out})}\n```")
        if not (r_empty.done and not r_empty.passed):
            return None

        ll_patch = {
            "id": f"w30a_ll_{tid_patch}",
            "task_id": tid_patch,
            "split": "train",
            "track": "wave30a_bugres_patch_ll",
            "subtrack": f"{family}_exec_and_patch",
            "operator": "exec_and_patch",
            "bug_family": family,
            "env_type": "LargeRepoExecLoopEnv",
            "lineage": LINEAGE,
            "language": "python",
            "oss_repo": oss_url,
            "repo_url": oss_url,
            "repo_slug": slug,
            "oss_commit": sha,
            "commit_sha": sha,
            "oss_license": lic,
            "turns": 2,
            "passed": True,
            "score": 1.0,
            "messages": [
                *init_msgs,
                {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                r1.observation_message,
                {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_vis}]},
            ],
        }
        for m in ll_patch["messages"]:
            if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                for part in m["content"]:
                    txt = part.get("thinking") or part.get("text") or ""
                    if check_text_max_repeated_line(txt) > 1:
                        return None

    # ---- Row 2: BOLD `direct_exec` (`large_repo_direct_exec`) ----
    tid_direct = f"{base_tid}-direct"
    prompt_direct = build_neutral_user_prompt(
        repo_name=slug,
        language="python",
        file_count=len(ws_all),
        entry_command=entry_cmd,
        input_summary=input_summary,
        mode="direct_exec",
    )
    row_direct: dict[str, Any] = {
        "id": tid_direct,
        "task_id": tid_direct,
        "split": "train",
        "schema": "lm.exe/large-repo-bugfix/v1",
        "track": "wave30a_bugres_patch_vloop",
        "subtrack": f"{family}_direct_exec",
        "operator": "direct_exec",
        "bug_family": family,
        "env_type": "LargeRepoExecLoopEnv",
        "lineage": LINEAGE,
        "language": "python",
        "source_language": "python",
        "oss_repo": oss_url,
        "repo_url": oss_url,
        "repo_slug": slug,
        "oss_commit": sha,
        "oss_parent_commit": parent_sha,
        "commit_sha": sha,
        "oss_license": lic,
        "license": lic,
        "file_paths": sorted(ws_all.keys()),
        "file_count": len(ws_all),
        "workspace_bytes": total_bytes,
        "workspace_tar_sha256": tar_sha,
        "classical_native_pass": False,
        "classical_exit_code": int(rc_orig),
        "prompt": prompt_direct,
        "messages": [
            {"role": "system", "content": NEUTRAL_DIRECT_EXEC_SYSTEM},
            {"role": "user", "content": prompt_direct},
        ],
        "metadata": {
            "pillar": "wave30a_bugres_bold_direct",
            "mode": "direct_exec",
            "bug_family": family,
            "clean_control": False,
            "oss_repo": oss_url,
            "repo_slug": slug,
            "oss_commit": sha,
            "oss_parent_commit": parent_sha,
            "oss_license": lic,
            "test_file": test_rel,
        },
        "verifier": {
            "kind": "large_repo_direct_exec",
            "workspace_tar_gz": tar_rel,
            "entry_command": entry_cmd,
            "input_summary": input_summary,
            "expected_direct_output": expected_out,
            "expected_no_edit": False,
            "float_tol": 1e-6,
            "test_cmd": entry_cmd,
            "disable_repo_edit": True,
            "disable_run_test": True,
        },
    }
    assert classify_interactive_env(row_direct) == "large_repo_loop"
    if ctx.row_forbidden_reason(row_direct, allow_same_repo_sibling=True):
        return None

    direct_gold = f"```json\n{json.dumps(expected_out, sort_keys=True)}\n```"
    if not grade_direct_exec(row_direct, direct_gold).get("passed"):
        return None
    if grade_direct_exec(row_direct, json.dumps(neg_out)).get("passed"):
        return None
    with LargeRepoExecLoopEnv(row_direct, max_turns=4) as denv:
        denv.reset()
        dr = denv.step(direct_gold)
        if not (dr.done and dr.passed):
            return None

    ctx.register_repo(slug)
    ctx.register_emitted(row_patch)
    ctx.register_emitted(row_direct)
    vloop_rows.extend([row_patch, row_direct])
    ll_rows.append(ll_patch)

    receipt = {
        "repo": slug,
        "family": family,
        "commit_sha": sha,
        "parent_sha": parent_sha,
        "license": lic,
        "test_file": test_rel,
        "target_files": target_files,
        "edits_count": len(gold_edits),
        "ids": [tid_patch, tid_direct],
    }
    return vloop_rows, ll_rows, receipt


_PLUGIN_REPO_PREFIXES: tuple[str, ...] = (
    "pytest-", "django-", "flask-", "fastapi-", "torch-", "tensorflow-",
    "scikit-", "pandas-", "sphinx-", "mkdocs-", "airflow-", "celery-",
    "scrapy-", "ansible-", "salt-", "odoo-", "homeassistant-",
)


def _is_framework_plugin_slug(slug: str) -> bool:
    repo_name = slug.split("/")[-1].lower()
    return any(repo_name.startswith(pref) for pref in _PLUGIN_REPO_PREFIXES)


def _mine_real_git_bug_commit(
    gh: PacedGitHubClient,
    ctx: Wave30ExclusionAudit,
    repo_info: dict[str, Any],
    *,
    out_dir: Path,
    work_root: Path,
    idx: int,
    max_commit_details: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
    slug = repo_info["slug"]
    lic_hint = repo_info["license"]
    try:
        commits = gh.list_commits(slug, per_page=25)
    except Exception:
        return None

    inspected = 0
    for c in commits:
        if inspected >= max_commit_details:
            break
        sha = str(c.get("sha") or "").strip()
        msg = str((c.get("commit") or {}).get("message") or "").splitlines()[0].strip()
        parents = c.get("parents") or []
        if not sha or len(parents) != 1:
            continue
        if not _BUGFIX_MSG_RE.search(msg) or _SKIP_COMMIT_RE.search(msg):
            continue
        inspected += 1
        try:
            detail = gh.get_commit(slug, sha)
        except Exception:
            continue
        files = detail.get("files") or []
        if not (1 <= len(files) <= 8):
            continue
        src_files = [
            f for f in files
            if f.get("status") == "modified"
            and _is_py_src_relpath(str(f.get("filename") or ""))
            and 1 <= int(f.get("changes") or 0) <= 50
        ]
        test_files = [
            f for f in files
            if str(f.get("filename") or "").endswith(".py")
            and _is_test_relpath(str(f.get("filename") or ""))
        ]
        if not (1 <= len(src_files) <= 2):
            continue

        target_rels = [str(f["filename"]) for f in src_files]
        commit_test_rels = [str(f["filename"]) for f in test_files]
        try:
            with shallow_clone_repo(
                slug, work_root=work_root, depth=2, target_sha=sha, license_hint=lic_hint, timeout_s=45
            ) as (rdir, head_sha, lic):
                parent_sha = subprocess.check_output(
                    ["git", "-C", str(rdir), "rev-parse", "HEAD~1"],
                    text=True, timeout=15, stdin=subprocess.DEVNULL,
                ).strip()
                child_env = os.environ.copy()
                pp = [str(rdir)]
                if (rdir / "src").is_dir():
                    pp.insert(0, str(rdir / "src"))
                child_env["PYTHONPATH"] = os.pathsep.join(pp)

                candidate_tests = list(commit_test_rels)
                if not candidate_tests:
                    candidate_tests = [
                        p.relative_to(rdir).as_posix()
                        for p in sorted(rdir.rglob("*.py"))
                        if _is_test_relpath(p.relative_to(rdir).as_posix())
                    ][:3]
                test_rel = ""
                for ct in candidate_tests:
                    if not (rdir / ct).is_file():
                        continue
                    cp = subprocess.run(
                        [sys.executable, "-m", "pytest", "-q", ct],
                        cwd=rdir, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, timeout=15, stdin=subprocess.DEVNULL,
                    )
                    if cp.returncode == 0 and "passed" in cp.stdout:
                        test_rel = ct
                        break
                if not test_rel:
                    continue

                # Read fixed source texts and parent source texts via git show
                gold_edits: list[dict[str, str]] = []
                parent_texts: dict[str, str] = {}
                ok_edits = True
                for rel in target_rels:
                    fp = rdir / rel
                    if not fp.is_file():
                        ok_edits = False
                        break
                    fixed_txt = fp.read_text(encoding="utf-8", errors="replace")
                    par_proc = subprocess.run(
                        ["git", "-C", str(rdir), "show", f"HEAD~1:{rel}"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        timeout=15, stdin=subprocess.DEVNULL,
                    )
                    if par_proc.returncode != 0:
                        ok_edits = False
                        break
                    parent_txt = par_proc.stdout
                    eds = extract_minimal_unique_edits(parent_txt, fixed_txt, rel)
                    if not eds or len(eds) > 3:
                        ok_edits = False
                        break
                    gold_edits.extend(eds)
                    parent_texts[rel] = parent_txt
                if not ok_edits or not gold_edits:
                    continue

                # Revert ONLY target source files to parent while keeping child's regression test
                for rel, ptxt in parent_texts.items():
                    (rdir / rel).write_text(ptxt, encoding="utf-8")

                # Confirm buggy parent FAILS real pytest!
                pp_fail = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", test_rel],
                    cwd=rdir, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, timeout=20, stdin=subprocess.DEVNULL,
                )
                if pp_fail.returncode == 0:
                    continue

                ws_files = _collect_repo_workspace_files(rdir, required_paths=[test_rel, *target_rels])
                res = _build_and_verify_bugres_pair(
                    ctx=ctx,
                    out_dir=out_dir,
                    work_root=work_root,
                    idx=idx,
                    family="real_git_bug_commit",
                    slug=slug,
                    sha=head_sha,
                    parent_sha=parent_sha,
                    lic=lic,
                    test_rel=test_rel,
                    ws_files=ws_files,
                    gold_edits=gold_edits,
                    target_files=target_rels,
                    input_summary=(
                        f"Runs upstream native test suite `{test_rel}` in `{slug}` "
                        f"to verify behavior across `{', '.join(target_rels)}`."
                    ),
                    diag_summary=f"Upstream fix commit ({head_sha[:10]}): {msg[:110]}.",
                )
                if res is not None:
                    return res
        except Exception:
            continue
    return None


def _mine_multifile_draft_incomplete(
    ctx: Wave30ExclusionAudit,
    repo_info: dict[str, Any],
    *,
    out_dir: Path,
    work_root: Path,
    idx: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
    slug = repo_info["slug"]
    lic_hint = repo_info["license"]
    try:
        with shallow_clone_repo(
            slug, work_root=work_root, depth=1, license_hint=lic_hint, timeout_s=45
        ) as (rdir, sha, lic):
            # Discover candidate test files & source files
            test_candidates: list[str] = []
            src_candidates: list[str] = []
            for p in sorted(rdir.rglob("*.py")):
                rel = p.relative_to(rdir).as_posix()
                if any(part.startswith(".") or part in ("venv", ".venv", "docs", "examples", "build", "dist") for part in p.parts):
                    continue
                if p.stat().st_size > 60_000:
                    continue
                if _is_test_relpath(rel):
                    test_candidates.append(rel)
                elif _is_py_src_relpath(rel):
                    src_candidates.append(rel)
            if not test_candidates or len(src_candidates) < 1:
                return None

            run_env = os.environ.copy()
            pp = [str(rdir)]
            if (rdir / "src").is_dir():
                pp.insert(0, str(rdir / "src"))
            run_env["PYTHONPATH"] = os.pathsep.join(pp)

            # Find a real passing test file
            passing_test: str | None = None
            for t_rel in test_candidates[:4]:
                cp = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", t_rel],
                    cwd=rdir, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, timeout=15, stdin=subprocess.DEVNULL,
                )
                if cp.returncode == 0 and "passed" in cp.stdout:
                    passing_test = t_rel
                    break
            if passing_test is None:
                return None

            # Find a real non-trivial function (4..28 lines) whose stubbing breaks the passing test
            for s_rel in src_candidates[:6]:
                fp = rdir / s_rel
                orig_src = fp.read_text(encoding="utf-8", errors="replace")
                try:
                    tree = ast.parse(orig_src)
                except SyntaxError:
                    continue
                lines = orig_src.splitlines(keepends=True)
                funcs: list[ast.FunctionDef] = [
                    n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef)
                    and not n.name.startswith("__")
                    and n.end_lineno is not None
                    and 4 <= (n.end_lineno - n.lineno + 1) <= 28
                    and n.body
                ]
                for fn in funcs[:5]:
                    body_start = fn.body[0].lineno
                    # Preserve docstring if present
                    if (
                        len(fn.body) >= 2
                        and isinstance(fn.body[0], ast.Expr)
                        and isinstance(fn.body[0].value, ast.Constant)
                        and isinstance(fn.body[0].value.value, str)
                    ):
                        body_start = fn.body[1].lineno
                    body_end = fn.end_lineno or body_start
                    if body_end < body_start:
                        continue
                    indent_line = lines[body_start - 1]
                    indent = indent_line[: len(indent_line) - len(indent_line.lstrip(" \t"))]
                    stub_line = f'{indent}raise NotImplementedError("TODO: implement {fn.name}")\n'
                    draft_lines = lines[: body_start - 1] + [stub_line] + lines[body_end:]
                    draft_src = "".join(draft_lines)
                    eds = extract_minimal_unique_edits(draft_src, orig_src, s_rel)
                    if not eds or len(eds) > 2:
                        continue

                    fp.write_text(draft_src, encoding="utf-8")
                    try:
                        fail_p = subprocess.run(
                            [sys.executable, "-m", "pytest", "-q", passing_test],
                            cwd=rdir, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=15, stdin=subprocess.DEVNULL,
                        )
                        if fail_p.returncode == 0:
                            fp.write_text(orig_src, encoding="utf-8")
                            continue

                        ws_files = _collect_repo_workspace_files(rdir, required_paths=[passing_test, s_rel])
                        res = _build_and_verify_bugres_pair(
                            ctx=ctx,
                            out_dir=out_dir,
                            work_root=work_root,
                            idx=idx,
                            family="multifile_draft_incomplete",
                            slug=slug,
                            sha=sha,
                            parent_sha=None,
                            lic=lic,
                            test_rel=passing_test,
                            ws_files=ws_files,
                            gold_edits=eds,
                            target_files=[s_rel],
                            input_summary=(
                                f"Runs upstream multi-file test suite `{passing_test}` in `{slug}` "
                                f"exercising `{s_rel}::{fn.name}`."
                            ),
                            diag_summary=f"Complete unimplemented `{fn.name}` in `{s_rel}` required by `{passing_test}`.",
                        )
                        if res is not None:
                            return res
                    finally:
                        fp.write_text(orig_src, encoding="utf-8")
    except Exception:
        return None
    return None


def build_part_bugres(
    gh: PacedGitHubClient,
    ctx: Wave30ExclusionAudit,
    *,
    out_dir: Path,
    work_root: Path,
    target_repos: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Family A: Real Git Bug Commits + Multi-File Draft Incomplete (BOLD exact-snippet patching)."""
    target_gitbug = max(1, target_repos // 2)
    target_draft = max(1, target_repos - target_gitbug) if target_repos >= 2 else 0
    out_vloop = out_dir / "wave30a_bugres_patch_vloop.jsonl"
    out_ll = out_dir / "wave30a_bugres_patch_ll.jsonl"

    plan = {
        "part": "bugres",
        "target_repos": target_repos,
        "target_real_git_bug_commit": target_gitbug,
        "target_multifile_draft_incomplete": target_draft,
        "outputs": [str(out_vloop), str(out_ll)],
    }
    if dry_run:
        return {**plan, "dry_run": True, "status": "DRY_RUN_OK"}

    queries = [
        'language:Python in:description "pure python" stars:50..5000 size:15..600 fork:false archived:false',
        'language:Python in:description "no dependencies" stars:30..5000 size:15..600 fork:false archived:false',
        'language:Python in:description "zero dependencies" stars:30..5000 size:15..600 fork:false archived:false',
        "language:Python topic:parser stars:40..4000 size:15..600 fork:false archived:false",
        "language:Python topic:python-library stars:40..4000 size:15..600 fork:false archived:false",
        "language:Python topic:algorithms stars:30..4000 size:15..600 fork:false archived:false",
        "language:Python topic:data-structures stars:30..4000 size:15..600 fork:false archived:false",
        "language:Python topic:utilities stars:30..4000 size:15..600 fork:false archived:false",
        "language:Python topic:math stars:30..4000 size:15..600 fork:false archived:false",
        "language:Python topic:cli stars:40..4000 size:15..600 fork:false archived:false",
    ]
    seen_slugs: set[str] = set()
    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    n_gitbug = 0
    n_draft = 0
    idx = 0
    max_pages = 1 if target_repos <= 4 else 4

    for q in queries:
        if n_gitbug >= target_gitbug and n_draft >= target_draft:
            break
        for page in range(1, max_pages + 1):
            if n_gitbug >= target_gitbug and n_draft >= target_draft:
                break
            try:
                batch = gh.search_repositories(q, sort="stars", per_page=25, page=page)
            except Exception as exc:
                print(f"[Wave30A] GitHub search error: {exc}", flush=True)
                break
            for cand in batch:
                if n_gitbug >= target_gitbug and n_draft >= target_draft:
                    break
                nr = norm_repo(cand["slug"])
                if nr in seen_slugs or _is_framework_plugin_slug(cand["slug"]) or ctx.repo_forbidden_reason(cand["slug"]):
                    continue
                seen_slugs.add(nr)

                if n_gitbug < target_gitbug:
                    print(f"[Wave30A gitbug {n_gitbug + 1}/{target_gitbug}] Probing {cand['slug']} ({cand['license']})...", flush=True)
                    res = _mine_real_git_bug_commit(
                        gh, ctx, cand, out_dir=out_dir, work_root=work_root, idx=idx + 1
                    )
                    if res is not None:
                        vrs, lrs, rec = res
                        vloop_rows.extend(vrs)
                        ll_rows.extend(lrs)
                        receipts.append(rec)
                        n_gitbug += 1
                        idx += 1
                        print(f"  -> PASS real_git_bug_commit {cand['slug']} ({rec['commit_sha'][:10]}, {rec['edits_count']} edit(s))", flush=True)
                        continue

                if n_draft < target_draft:
                    print(f"[Wave30A draft {n_draft + 1}/{target_draft}] Probing {cand['slug']} ({cand['license']})...", flush=True)
                    res = _mine_multifile_draft_incomplete(
                        ctx, cand, out_dir=out_dir, work_root=work_root, idx=idx + 1
                    )
                    if res is not None:
                        vrs, lrs, rec = res
                        vloop_rows.extend(vrs)
                        ll_rows.extend(lrs)
                        receipts.append(rec)
                        n_draft += 1
                        idx += 1
                        print(f"  -> PASS multifile_draft_incomplete {cand['slug']} ({rec['commit_sha'][:10]})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_vloop, vloop_rows)
    write_jsonl(out_ll, ll_rows)
    return {
        "part": "bugres",
        "dry_run": False,
        "vloop_rows": len(vloop_rows),
        "ll_rows": len(ll_rows),
        "real_git_bug_commit_repos": n_gitbug,
        "multifile_draft_incomplete_repos": n_draft,
        "vloop_path": str(out_vloop),
        "ll_path": str(out_ll),
        "receipts": receipts,
    }


# =============================================================================
# 5. Family B: PSB (`17A`/`17D` FreePseudoSpecEnv) + Engine1 / Specialize (`TransformRepoEnv`)
# =============================================================================

_STDLIB_NAMES: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset({
    "re", "math", "json", "string", "itertools", "functools", "collections", "typing",
    "dataclasses", "datetime", "decimal", "fractions", "hashlib", "base64", "urllib",
    "bisect", "heapq", "operator", "enum", "unicodedata", "textwrap", "html", "csv",
    "copy", "difflib", "statistics", "struct", "binascii", "codecs", "ipaddress", "pathlib",
    "posixpath", "fnmatch", "shlex", "numbers", "random", "uuid", "zlib", "__future__",
}))


def _is_pure_stdlib_py(source: str, *, local_pkgs: frozenset[str] = frozenset()) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in _STDLIB_NAMES and top not in local_pkgs:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                if not local_pkgs:
                    return False
                continue
            mod = (node.module or "").split(".")[0]
            if mod and mod not in _STDLIB_NAMES and mod not in local_pkgs:
                return False
    return True


def _is_json_primitive(val: Any, depth: int = 0) -> bool:
    if depth > 4:
        return False
    if val is None or isinstance(val, (bool, int, str)):
        return True
    if isinstance(val, float):
        return val == val and abs(val) < 1e12
    if isinstance(val, list):
        return len(val) <= 32 and all(_is_json_primitive(x, depth + 1) for x in val)
    if isinstance(val, dict):
        return len(val) <= 24 and all(isinstance(k, str) and _is_json_primitive(v, depth + 1) for k, v in val.items())
    return False


def _mine_real_pure_function_cases(
    repo_dir: Path,
    mod_rel: str,
    test_rels: Sequence[str],
    *,
    allow_local_pkg: bool = False,
) -> dict[str, Any] | None:
    """Mine real literal call arguments from the repo's tests and execute the real
    upstream stdlib-only Python module in an isolated subprocess to capture exact I/O pairs."""
    mod_path = repo_dir / mod_rel
    src = mod_path.read_text(encoding="utf-8", errors="replace")
    if len(src) < 400 or len(src) > 36_000:
        return None
    local_pkgs: set[str] = set()
    if allow_local_pkg:
        for base in (repo_dir, repo_dir / "src"):
            if base.is_dir():
                for child in base.iterdir():
                    if child.is_dir() and (child / "__init__.py").is_file():
                        local_pkgs.add(child.name)
                    elif child.is_file() and child.suffix == ".py":
                        local_pkgs.add(child.stem)
    if not _is_pure_stdlib_py(src, local_pkgs=frozenset(local_pkgs) if allow_local_pkg else frozenset()):
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None

    top_funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            if len(node.args.args) < 1 and not node.args.vararg:
                continue
            top_funcs[node.name] = node
    if not top_funcs:
        return None

    # Harvest real literal calls from test files
    calls_by_fn: dict[str, list[tuple[list[Any], dict[str, Any]]]] = {k: [] for k in top_funcs}
    for t_rel in test_rels[:12]:
        tp = repo_dir / t_rel
        if not tp.is_file() or tp.stat().st_size > 120_000:
            continue
        try:
            ttree = ast.parse(tp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(ttree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name not in calls_by_fn:
                continue
            try:
                pargs = [ast.literal_eval(a) for a in node.args]
                kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
            except Exception:
                continue
            if all(_is_json_primitive(a) for a in pargs) and all(_is_json_primitive(v) for v in kwargs.values()):
                calls_by_fn[fn_name].append((pargs, kwargs))

    # Execute mined calls in an isolated subprocess
    probe_script = textwrap.dedent("""\
        import importlib, importlib.util, json, os, sys
        repo_dir, mod_rel, calls_json = sys.argv[1], sys.argv[2], sys.argv[3]
        if os.path.isdir(os.path.join(repo_dir, "src")):
            sys.path.insert(0, os.path.join(repo_dir, "src"))
        sys.path.insert(0, repo_dir)
        mod = None
        rel_no_src = mod_rel[4:] if mod_rel.startswith("src/") else mod_rel
        dotted = rel_no_src[:-3].replace("/", ".")
        if dotted.endswith(".__init__"):
            dotted = dotted[:-9]
        try:
            mod = importlib.import_module(dotted)
        except Exception:
            spec = importlib.util.spec_from_file_location("_w30_mod", os.path.join(repo_dir, mod_rel))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        req = json.loads(calls_json)
        out = {}
        for fn_name, call_list in req.items():
            fn = getattr(mod, fn_name, None)
            if not callable(fn):
                continue
            good = []
            seen = set()
            for pargs, kwargs in call_list:
                key = json.dumps([pargs, kwargs], sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    r1 = fn(*pargs, **kwargs)
                    r2 = fn(*pargs, **kwargs)
                    if r1 != r2:
                        continue
                    json.dumps(r1, allow_nan=False)
                    good.append({"args": pargs, "kwargs": kwargs, "output": r1})
                except Exception:
                    continue
            if good:
                out[fn_name] = good
        print(json.dumps(out))
    """)

    probe_req = {fn: cs[:40] for fn, cs in calls_by_fn.items() if len(cs) >= 3}
    if not probe_req:
        return None

    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(repo_dir), mod_rel, json.dumps(probe_req)],
            cwd=repo_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        res_map = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return None

    best_fn: str | None = None
    best_cases: list[dict[str, Any]] = []
    for fn_name, cases in sorted(res_map.items(), key=lambda kv: -len(kv[1])):
        valid = [c for c in cases if _is_json_primitive(c["output"])]
        distinct_outs = {json.dumps(c["output"], sort_keys=True) for c in valid}
        if len(valid) >= 4 and len(distinct_outs) >= 2:
            best_fn = fn_name
            best_cases = valid[:8]
            break
    if best_fn is None:
        return None

    fn_node = top_funcs[best_fn]
    arg_names = [a.arg for a in fn_node.args.args]
    doc = ast.get_docstring(fn_node) or ""
    return {
        "mod_rel": mod_rel,
        "mod_source": src,
        "fn_name": best_fn,
        "arg_names": arg_names,
        "docstring": doc,
        "cases": best_cases,
        "self_contained": _is_pure_stdlib_py(src, local_pkgs=frozenset()),
    }


def _synthesize_clean_free_pseudo(
    *,
    pkg_name: str,
    fn_name: str,
    arg_names: list[str],
    docstring: str,
    contract_terms: list[str],
) -> str:
    """Produce a concise, zero-verbatim-copy `lm.pseudo/free` artifact passing strict audit."""
    mod_tag = slug_id(pkg_name) or "module"
    arg_str = ", ".join(arg_names) if arg_names else "value"
    doc_summary = re.sub(r"\s+", " ", (docstring or "").splitlines()[0] if docstring else "").strip()
    doc_summary = re.sub(r"[`'\"]", "", doc_summary)[:140]
    if not doc_summary:
        doc_summary = f"Transforms structured input through {fn_name} with deterministic semantics."
    terms_line = ", ".join(contract_terms)
    return (
        f"MODULE: {mod_tag}_spec\n"
        f"CONTRACT:\n"
        f"- Purpose: {doc_summary}\n"
        f"- Key contract identifiers: {terms_line}.\n"
        f"- Input payload schema: object with positional args list and optional kwargs map.\n"
        f"- Output schema: deterministic JSON value returned by {fn_name}({arg_str}).\n"
        f"- Invariant: pure deterministic mapping with zero external side effects.\n\n"
        f"PROCEDURE validate_payload(payload):\n"
        f"  SET args = payload.args IF present ELSE empty list\n"
        f"  SET kwargs = payload.kwargs IF present ELSE empty map\n"
        f"  VALIDATE args is sequence and kwargs is mapping\n"
        f"  RETURN pair(args, kwargs)\n\n"
        f"PROCEDURE dispatch_{slug_id(fn_name)}(args, kwargs):\n"
        f"  BIND parameters ({arg_str}) from args and kwargs\n"
        f"  APPLY core {pkg_name} transformation rules for {fn_name}\n"
        f"  FOR each element or segment in normalized input:\n"
        f"    IF boundary or empty condition holds: RETURN canonical empty or base result\n"
        f"    UPDATE intermediate accumulator according to {fn_name} contract\n"
        f"  RETURN computed result preserving exact output type\n\n"
        f"PROCEDURE run_case(payload):\n"
        f"  SET pair = validate_payload(payload)\n"
        f"  RETURN dispatch_{slug_id(fn_name)}(pair.args, pair.kwargs)\n\n"
        f"EDGE_CASES:\n"
        f"- Empty strings, empty collections, or zero numeric values return deterministic base outputs without crashing.\n"
        f"- Optional keyword arguments preserve upstream default semantics when omitted.\n"
    )


def _observe_transform_case(files: dict[str, str], contract: dict[str, Any], stdin_bytes: bytes) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w30b_obs_", dir=DEFAULT_WORK_ROOT) as td:
        root = Path(td) / "pkg"
        root.mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        cand = script_prepare(root, contract)
        case = {"argv": [], "stdin": b64_bytes(stdin_bytes), "files": {}}
        obs, _ = cli_observe(case, cand)
        if int(obs.get("exit", 1)) != 0:
            err = base64.b64decode(obs.get("stderr", "")).decode("utf-8", errors="replace")
            raise RuntimeError(f"cli_observe failed exit={obs.get('exit')}: {err[:240]}")
        case["expected"] = obs
        return case


def _probe_repo_for_psb_or_specialize(
    repo_info: dict[str, Any],
    *,
    work_root: Path,
) -> dict[str, Any] | None:
    """Clone a repo ONCE and extract pure-Python core files + mined function I/O cases."""
    from stage17_wave17_common import sanitize_readme_overview

    slug = repo_info["slug"]
    lic_hint = repo_info["license"]
    try:
        with shallow_clone_repo(slug, work_root=work_root, depth=1, license_hint=lic_hint, timeout_s=40) as (rdir, sha, lic):
            test_rels = [
                p.relative_to(rdir).as_posix()
                for p in sorted(rdir.rglob("*.py"))
                if _is_test_relpath(p.relative_to(rdir).as_posix())
            ]
            if not test_rels:
                return None
            src_rels = [
                p.relative_to(rdir).as_posix()
                for p in sorted(rdir.rglob("*.py"))
                if _is_py_src_relpath(p.relative_to(rdir).as_posix())
            ]
            if not src_rels:
                return None

            mined: dict[str, Any] | None = None
            # Prefer self-contained stdlib-only modules first
            for mr in src_rels[:8]:
                mined = _mine_real_pure_function_cases(rdir, mr, test_rels, allow_local_pkg=False)
                if mined is not None:
                    break
            if mined is None:
                return None

            try:
                src_files = select_core_source_files(rdir, "python", max_files=4, max_total_bytes=32_000, min_total_bytes=1600)
            except Exception:
                src_files = {mined["mod_rel"]: mined["mod_source"]}
            if mined["mod_rel"] not in src_files:
                src_files = {mined["mod_rel"]: mined["mod_source"], **src_files}
            up_files = collect_upstream_files(rdir, max_files=5, max_total_bytes=40_000, prefix="upstream/")
            lic_text = read_license_text(rdir, fallback_license=lic, repo_slug=slug)
            readme_raw = ""
            for rn in ("README.md", "README.rst", "README.txt"):
                rp = rdir / rn
                if rp.is_file():
                    readme_raw = rp.read_text(encoding="utf-8", errors="ignore")[:8000]
                    break
            readme_overview = sanitize_readme_overview(readme_raw, max_chars=700)
            return {
                "slug": slug,
                "sha": sha,
                "lic": lic,
                "src_files": src_files,
                "up_files": up_files,
                "lic_text": lic_text,
                "readme_overview": readme_overview,
                "mined": mined,
            }
    except Exception:
        return None


def _build_one_psb_from_probe(
    ctx: Wave30ExclusionAudit,
    probe: dict[str, Any],
    *,
    work_root: Path,
    pkg_idx: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
    """Build real-OSS PSB 17A + 17D FreePseudoSpecEnv rows from a probed GitHub repo
    with live 4-turn GOLD (`repo.read` -> `<write_file>` -> `repo.run_test {}` -> submit)
    and NEG anti-cheat verification."""
    from frontier_s2.common import build_free_pseudo_verifier_driver, make_json_cli_case
    from tinker_multimodal.free_pseudo_spec_env import (
        FREE_PSEUDO_LANGUAGE,
        audit_description_no_source_leakage,
    )

    slug = probe["slug"]
    sha = probe["sha"]
    lic = probe["lic"]
    src_files = probe["src_files"]
    lic_text = probe["lic_text"]
    readme_overview = probe["readme_overview"]
    mined = probe["mined"]
    pkg_name = slug.split("/")[-1]
    pkg_key = slug_id(slug).replace("_", "-")
    domain = f"oss-{slug_id(pkg_name)[:20]}"

    fn_name = mined["fn_name"]
    arg_names = mined["arg_names"]
    cases = mined["cases"]
    public_cases = cases[:2]
    private_cases = cases[2:4]
    public_payloads = [{"args": c["args"], "kwargs": c["kwargs"]} for c in public_cases]
    private_payloads = [{"args": c["args"], "kwargs": c["kwargs"]} for c in private_cases]
    public_outputs = [c["output"] for c in public_cases]
    private_outputs = [c["output"] for c in private_cases]

    raw_terms = [fn_name, *arg_names[:3], "run_case"]
    contract_terms = list(dict.fromkeys(t for t in raw_terms if t and len(t) >= 2))[:5]
    if len(contract_terms) < 2:
        contract_terms.append("payload")

    spec_pseudo = _synthesize_clean_free_pseudo(
        pkg_name=pkg_name,
        fn_name=fn_name,
        arg_names=arg_names,
        docstring=mined["docstring"],
        contract_terms=contract_terms,
    )
    src_fp = compute_source_fingerprints(src_files)
    strict_audit = audit_free_pseudo_artifact(
        spec_pseudo,
        src_fp,
        max_compression_ratio=0.75,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
        min_bytes=180,
        min_procedures=2,
        min_behavior_clauses=6,
        require_edge_cases=True,
        required_contract_terms=contract_terms,
        min_contract_term_coverage=1.0,
    )
    if not strict_audit["passed"]:
        return None

    roundtrip_py = (
        mined["mod_source"].rstrip()
        + "\n\n"
        + "def run_case(payload):\n"
        + f"    return {fn_name}(*payload.get('args', []), **payload.get('kwargs', {{}}))\n"
    )

    doc_clean = re.sub(r"```.*?```", "", mined["docstring"] or "", flags=re.S).strip()[:320]
    doc_clean = re.sub(r"\s+", " ", doc_clean)
    standalone_desc = (
        f"# Software Behavioral Specification: {pkg_name}\n\n"
        f"Domain: {domain}\n\n"
        + (f"## Overview\n{readme_overview}\n\n" if readme_overview else "")
        + "## Behavioral Contract\n"
        + f"Provides {pkg_name} functionality centered on {fn_name}({', '.join(arg_names)}).\n"
        + f"- Required contract terms: {', '.join(contract_terms)}.\n"
        + f"- Entry procedure run_case(payload) accepts JSON object with args list and optional kwargs map, invoking {fn_name}.\n"
        + (f"- Summary: {doc_clean}\n" if doc_clean else "")
        + "\n## Execution Invariants\n"
        + "- Deterministic pure transformation with zero external side effects.\n"
        + "- Must handle empty or boundary inputs cleanly without raising unhandled exceptions.\n"
    )
    leak_chk = audit_description_no_source_leakage(standalone_desc, src_fp)
    if not leak_chk.get("passed"):
        # Fallback to strictly sanitized spec without README text if README echoed source lines
        standalone_desc = (
            f"# Software Behavioral Specification: {pkg_name}\n\n"
            f"Domain: {domain}\n\n"
            f"## Behavioral Contract\n"
            f"- Required contract terms: {', '.join(contract_terms)}.\n"
            f"- Entry procedure run_case(payload) accepts JSON object with args list and optional kwargs map and computes {fn_name}.\n"
            f"- Must remain deterministic across all valid and boundary inputs.\n"
        )
        if not audit_description_no_source_leakage(standalone_desc, src_fp).get("passed"):
            return None

    driver_py = build_free_pseudo_verifier_driver(
        src_fp,
        max_compression_ratio=0.75,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
    )
    public_cli_cases = [make_json_cli_case(p, e) for p, e in zip(public_payloads, public_outputs)]
    private_cli_cases = [make_json_cli_case(p, e) for p, e in zip(private_payloads, private_outputs)]
    public_neural_cases = [
        {
            "fixture": {"world": [], "calls": [{"export": "run_case", "args": [p]}]},
            "observable": {"calls": [{"return": e}], "world": [], "root_mode": 448},
        }
        for p, e in zip(public_payloads, public_outputs)
    ]
    private_neural_cases = [
        {
            "fixture": {"world": [], "calls": [{"export": "run_case", "args": [p]}]},
            "observable": {"calls": [{"return": e}], "world": [], "root_mode": 448},
        }
        for p, e in zip(private_payloads, private_outputs)
    ]

    oss_url = f"https://github.com/{slug}"
    pf = {
        "package_id": pkg_key,
        "domain": domain,
        "source_language": "python",
        "oss_repo": oss_url,
        "repo_url": oss_url,
        "repo_slug": slug,
        "oss_commit": sha,
        "commit_sha": sha,
        "oss_license": lic,
    }
    free_contract = {
        "pseudo_entry": "spec.pseudo",
        "max_compression_ratio": 0.75,
        "max_line_copy_ratio": 0.25,
        "max_shingle_copy_ratio": 0.30,
        "min_bytes": 180,
        "min_procedures": 2,
        "min_behavior_clauses": 6,
        "require_edge_cases": True,
        "required_contract_terms": list(contract_terms),
        "min_contract_term_coverage": 0.75,
    }

    # ---- View 17A: codebase_to_free_pseudo ----
    ws_17a = {**src_files, "LICENSE": lic_text}
    id_17a = f"w30b-psb17a-{pkg_idx:02d}-{pkg_key[:28]}"
    row_17a: dict[str, Any] = {
        "id": id_17a,
        "task_id": id_17a,
        "split": "train",
        "view": "17A",
        "track": "wave30b_psb_17a_vloop",
        "frontier_s2_mode": "codebase_to_free_pseudo",
        "operator": "free_pseudo_distill",
        "engine_family": "wave30-distill-python",
        "lineage": LINEAGE,
        "language": FREE_PSEUDO_LANGUAGE,
        "source_entry": sorted(src_files)[0],
        "source_files": sorted(ws_17a),
        **pf,
        "metadata": {**pf, "view": "17A", "compression_ratio": strict_audit["compression_ratio"]},
        "prompt": (
            f"Distill the real open-source PYTHON package `{pkg_name}` ({slug}) in `src://` into a concise "
            f"`lm.pseudo/free` representation.\n"
            f"1. Write `dst://spec.pseudo` with `MODULE`, `CONTRACT`, >= 2 `PROCEDURE` headings (including `PROCEDURE run_case(payload)`), "
            f">= 6 behavioral clauses, `EDGE_CASES`, <= 75% compression, and >= 75% (ideally 100%) of required contract terms ({', '.join(contract_terms)}).\n"
            f"2. Write `dst://roundtrip.py` exposing `run_case(payload)` verified by locked `dst://verifier_driver.py`.\n"
            f"3. Preserve `src://LICENSE` verbatim at `dst://LICENSE`, verify with `repo.run_test {{}}`, and end with a plain final text summary (NEVER end on a tool call)."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "workspace_files": ws_17a,
            "target_starter_files": {"verifier_driver.py": driver_py},
            "target_edit_files": ["LICENSE", "roundtrip.py", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": src_fp,
            "free_pseudo_contract": dict(free_contract),
            "neural_apply_cases": [*public_neural_cases, *private_neural_cases],
            "target_contract": {
                "language": "python",
                "entry": "verifier_driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": public_cli_cases,
            "private_cases": private_cli_cases,
        },
    }
    assert classify_interactive_env(row_17a) == "large_repo_loop"
    if ctx.row_forbidden_reason(row_17a):
        return None

    # ---- View 17D: description_to_pseudo_to_exec ----
    ws_17d = {"SPEC.md": standalone_desc, "LICENSE": lic_text}
    id_17d = f"w30b-psb17d-{pkg_idx:02d}-{pkg_key[:28]}"
    row_17d: dict[str, Any] = {
        "id": id_17d,
        "task_id": id_17d,
        "split": "train",
        "view": "17D",
        "track": "wave30b_psb_17d_vloop",
        "frontier_s2_mode": "description_to_pseudo_to_exec",
        "operator": "description_to_pseudo_to_exec",
        "engine_family": "wave30-e2e-python",
        "lineage": LINEAGE,
        "language": FREE_PSEUDO_LANGUAGE,
        "source_entry": "SPEC.md",
        "source_files": sorted(ws_17d),
        "hidden_source_files": src_files,
        **pf,
        "metadata": {**pf, "view": "17D", "taskMode": "description_to_pseudo_to_exec", "compression_ratio": strict_audit["compression_ratio"]},
        "prompt": (
            f"Read `src://SPEC.md` for `{pkg_name}` ({domain}). There is NO source code in `src://`.\n"
            f"Compile the behavioral specification into a concise `lm.pseudo/free` artifact at `dst://spec.pseudo` "
            f"with `MODULE`, `CONTRACT`, >= 2 `PROCEDURE` headings (including `PROCEDURE run_case(payload)`), "
            f">= 6 behavioral clauses, `EDGE_CASES`, and >= 75% (ideally 100%) of contract terms ({', '.join(contract_terms)}).\n"
            f"Preserve `src://LICENSE` at `dst://LICENSE`, verify with `repo.run_test {{}}`, and finish with a plain final text summary (NEVER end on a tool call)."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "description_to_pseudo_to_exec",
            "workspace_files": ws_17d,
            "target_edit_files": ["LICENSE", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": src_fp,
            "free_pseudo_contract": dict(free_contract),
            "neural_apply_cases": [*public_neural_cases, *private_neural_cases],
            "target_contract": {
                "language": FREE_PSEUDO_LANGUAGE,
                "entry": "spec.pseudo",
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
            "public_cases": public_neural_cases,
            "private_cases": private_neural_cases,
        },
    }
    assert classify_interactive_env(row_17d) == "large_repo_loop"
    if ctx.row_forbidden_reason(row_17d, allow_same_repo_sibling=True):
        return None
    if not audit_description_to_pseudo_row(row_17d).get("passed"):
        return None

    ll_rows: list[dict[str, Any]] = []
    # Live 4-turn GOLD + NEG verification on BOTH 17A and 17D inside FreePseudoSpecEnv!
    with tempfile.TemporaryDirectory(prefix="w30b_psbver_", dir=work_root) as td:
        # 17A GOLD
        with FreePseudoSpecEnv(dict(row_17a), repo_store=Path(td) / "s17a", max_turns=8) as env17a:
            env17a.reset()
            read_targets = [f"src://{k}" for k in sorted(src_files.keys())[:3]]
            a1 = env17a.step(format_tool_call("repo.read", {"requests": [{"path": p, "start_line": 1, "end_line": 140} for p in read_targets]}))
            if a1.done or not (a1.tool_result or {}).get("ok"):
                return None
            a2_write = (
                f'<write_file path="dst://spec.pseudo">\n{spec_pseudo.strip()}\n</write_file>\n'
                f'<write_file path="dst://roundtrip.py">\n{roundtrip_py.rstrip()}\n</write_file>\n'
                f'<write_file path="dst://LICENSE">\n{lic_text.rstrip()}\n</write_file>'
            )
            a2 = env17a.step(a2_write)
            if a2.done or not (a2.tool_result or {}).get("ok"):
                return None
            a3 = env17a.step(format_tool_call("repo.run_test", {}))
            if a3.done or (a3.tool_result or {}).get("passed") is not True:
                return None
            a4 = env17a.step(f"Distilled `{pkg_name}` into verified `dst://spec.pseudo`, `dst://roundtrip.py`, and `dst://LICENSE`.")
            if not (a4.done and a4.passed):
                return None

        # 17A NEG (empty spec MUST FAIL)
        with FreePseudoSpecEnv(dict(row_17a), repo_store=Path(td) / "s17a_neg", max_turns=4) as nenv17a:
            nenv17a.reset()
            nenv17a.step('<write_file path="dst://spec.pseudo">\nTODO\n</write_file>')
            nenv17a.step(format_tool_call("repo.run_test", {}))
            nr = nenv17a.step("Submitting broken spec.")
            if nr.passed:
                return None

        # 17D GOLD + teacher LL
        with FreePseudoSpecEnv(dict(row_17d), repo_store=Path(td) / "s17d", max_turns=8) as env17d:
            env17d.reset()
            init_msgs = list(env17d.messages)
            t1_think = "Read `src://SPEC.md` completely to capture all contract terms, procedures, and edge cases."
            t1_call = format_tool_call("repo.read", {"path": "src://SPEC.md", "start_line": 1, "end_line": 180})
            s1 = env17d.step(t1_call, thinking=t1_think)
            if s1.done or not (s1.tool_result or {}).get("ok"):
                return None

            t2_think = (
                f"Materialize `dst://spec.pseudo` with >= 2 PROCEDURE blocks, 100% contract terms "
                f"({', '.join(contract_terms)}), and `dst://LICENSE` using `<write_file>` blocks."
            )
            t2_write = (
                f'<write_file path="dst://spec.pseudo">\n{spec_pseudo.strip()}\n</write_file>\n'
                f'<write_file path="dst://LICENSE">\n{lic_text.rstrip()}\n</write_file>'
            )
            s2 = env17d.step(t2_write, thinking=t2_think)
            if s2.done or not (s2.tool_result or {}).get("ok"):
                return None

            t3_think = "Run `repo.run_test` with `{}` to confirm free_pseudo structural and contract audit pass."
            t3_call = format_tool_call("repo.run_test", {})
            s3 = env17d.step(t3_call, thinking=t3_think)
            if s3.done or (s3.tool_result or {}).get("passed") is not True:
                return None

            t4_think = "Public verification passed cleanly. Submit final plain text summary now."
            t4_vis = f"Compiled `src://SPEC.md` for `{pkg_name}` into verified `dst://spec.pseudo` and `dst://LICENSE`."
            s4 = env17d.step(t4_vis, thinking=t4_think)
            if not (s4.done and s4.passed):
                return None

            ll_rows.append({
                "id": f"w30b_ll_{id_17d}",
                "task_id": id_17d,
                "split": "train",
                "track": "wave30b_psb_specialize_ll",
                "subtrack": "psb_17d_4turn",
                "operator": "description_to_pseudo_to_exec",
                "lineage": LINEAGE,
                "language": FREE_PSEUDO_LANGUAGE,
                "oss_repo": oss_url,
                "repo_url": oss_url,
                "oss_commit": sha,
                "commit_sha": sha,
                "oss_license": lic,
                "turns": 4,
                "passed": True,
                "score": 1.0,
                "messages": [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    s1.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_write}]},
                    s2.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                    s3.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                ],
            })

    ctx.register_repo(slug)
    ctx.register_emitted(row_17a)
    ctx.register_emitted(row_17d)
    receipt = {
        "kind": "psb_17a_17d",
        "repo": slug,
        "commit_sha": sha,
        "license": lic,
        "fn_name": fn_name,
        "ids": [id_17a, id_17d],
    }
    return [row_17a, row_17d], ll_rows, receipt


_SPECIALIZE_ENTRIES: tuple[str, ...] = (
    "main.py",
    "src/entry.py",
    "cli/spec.py",
    "lib/residual.py",
    "pkg/run.py",
)


def _build_one_specialize_from_probe(
    ctx: Wave30ExclusionAudit,
    probe: dict[str, Any],
    *,
    out_dir: Path,
    work_root: Path,
    spec_idx: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """Build a real-OSS F1 specialization (`TransformRepoEnv`) task fixing a static config/mode
    on a real upstream pure-Python library and verifying GOLD + 3x NEG live."""
    slug = probe["slug"]
    sha = probe["sha"]
    lic = probe["lic"]
    up_files = probe["up_files"]
    lic_text = probe["lic_text"]
    mined = probe["mined"]
    entry = _SPECIALIZE_ENTRIES[(spec_idx - 1) % len(_SPECIALIZE_ENTRIES)]

    fn_name = mined["fn_name"]
    cases = mined["cases"]
    # Static specialization spec: fix target function + real static kwargs (or mode/defaults) from repo tests
    static_kwargs = cases[0]["kwargs"] if cases and isinstance(cases[0]["kwargs"], dict) else {}
    same_kw_cases = [c for c in cases if c["kwargs"] == static_kwargs]
    if len(same_kw_cases) < 4:
        same_kw_cases = cases[:6]
        static_kwargs = {}

    static_spec = {
        "upstream_repo": slug,
        "upstream_module": mined["mod_rel"],
        "target_function": fn_name,
        "fixed_kwargs": static_kwargs,
        "batch_mode": True,
    }
    generic_interp = textwrap.dedent("""\
        import importlib.util
        import json
        import pathlib
        import sys

        def run_generic(spec_path, payload):
            spec = json.loads(pathlib.Path(spec_path).read_text(encoding="utf-8"))
            mod_path = pathlib.Path(spec_path).parent / "upstream" / spec["upstream_module"]
            ms = importlib.util.spec_from_file_location("upstream_mod", mod_path)
            mod = importlib.util.module_from_spec(ms)
            ms.loader.exec_module(mod)
            fn = getattr(mod, spec["target_function"])
            fixed_kw = dict(spec.get("fixed_kwargs") or {})
            results = []
            for item in payload["cases"]:
                kw = {**fixed_kw, **(item.get("kwargs") or {})}
                results.append(fn(*item.get("args", []), **kw))
            return {"results": results}

        if __name__ == "__main__":
            data = json.loads(sys.stdin.read())
            print(json.dumps(run_generic("static_spec.json", data), sort_keys=True))
    """)

    # Standalone specialized residual CLI (inlines static_kwargs & self-contained upstream module)
    gold_code = (
        "import json\nimport sys\n\n"
        + mined["mod_source"].rstrip()
        + "\n\n"
        + f"_FIXED_KWARGS = {json.dumps(static_kwargs, sort_keys=True)}\n\n"
        + "def main():\n"
        + "    data = json.loads(sys.stdin.read())\n"
        + "    out = []\n"
        + "    for item in data['cases']:\n"
        + "        kw = {**_FIXED_KWARGS, **(item.get('kwargs') or {})}\n"
        + f"        out.append({fn_name}(*item.get('args', []), **kw))\n"
        + "    print(json.dumps({'results': out}, sort_keys=True))\n\n"
        + "if __name__ == '__main__':\n"
        + "    main()\n"
    )
    neg_code = "import json\nprint(json.dumps({'results': ['__WRONG__']}, sort_keys=True))\n"

    src_files: dict[str, bytes | str] = {
        **up_files,
        f"upstream/{mined['mod_rel']}": mined["mod_source"],
        "LICENSE": lic_text,
        "static_spec.json": json.dumps(static_spec, indent=2) + "\n",
        "generic_interp.py": generic_interp,
    }
    tag = f"w30b_spec_{spec_idx:02d}_{slug_id(slug)[:24]}"
    src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tag}_src")

    contract = contract_py(entry)
    gold_bundle = {entry: gold_code, "LICENSE": lic_text}
    pub_inputs = [
        {"cases": [{"args": c["args"], "kwargs": {}} for c in same_kw_cases[:2]]},
    ]
    priv_inputs = [
        {"cases": [{"args": c["args"], "kwargs": {}} for c in same_kw_cases[2:4]]},
        {"cases": [{"args": c["args"], "kwargs": {}} for c in same_kw_cases[:4]]},
    ]
    try:
        pub_cases = [
            _observe_transform_case(gold_bundle, contract, json.dumps(inp, separators=(",", ":")).encode("utf-8"))
            for inp in pub_inputs
        ]
        priv_cases = [
            _observe_transform_case(gold_bundle, contract, json.dumps(inp, separators=(",", ":")).encode("utf-8"))
            for inp in priv_inputs
        ]
    except Exception:
        return None

    tid = f"w30b-spec-{spec_idx:02d}-{slug_id(slug)[:28]}"
    prompt = (
        f"Futamura First Projection (F1 Specialization) on real-OSS `{slug}` (`src://upstream/{mined['mod_rel']}`).\n"
        f"Read `src://static_spec.json`, `src://generic_interp.py`, and `src://upstream/{mined['mod_rel']}`.\n"
        f"Specialize the generic interpreter to the fixed static specification (`target_function={fn_name}`) "
        f"and materialize the standalone Python residual artifact at the exact contract entry `dst://{entry}` "
        f"(matching `target_contract.entry = \"{entry}\"`).\n"
        f"Required submission protocol:\n"
        f"1. Write `dst://{entry}` directly via `<write_file path=\"dst://{entry}\">...</write_file>` BEFORE calling `repo.run_test`.\n"
        f"2. Keep pre-staged `dst://LICENSE` unmodified.\n"
        f"3. Call `repo.run_test` with `{{}}` to verify public cases, then end with a concise plain-text summary "
        f"identifying `dst://{entry}` (NEVER end on `<tool_call>`)."
    )
    prov = {
        "repo": slug,
        "repo_url": f"https://github.com/{slug}",
        "commit_sha": sha,
        "revision": sha,
        "license": lic,
    }
    row: dict[str, Any] = {
        "id": tid,
        "task_id": tid,
        "split": "train",
        "track": "wave30b_specialize_vloop",
        "subtrack": f"py_f1_specialize_{slug_id(fn_name)[:20]}",
        "operator": "specialize",
        "engine_family": "futamura_f1_specialize",
        "env_type": "TransformRepoEnv",
        "lineage": LINEAGE,
        "language": "python",
        "source_language": "python",
        "source_entry": "generic_interp.py",
        "oss_repo": f"https://github.com/{slug}",
        "repo_url": f"https://github.com/{slug}",
        "oss_commit": sha,
        "commit_sha": sha,
        "oss_license": lic,
        "file_count": len(src_files),
        "workspace_bytes": src_bytes,
        "workspace_tar_sha256": src_sha,
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": src_tar,
            "target_contract": contract,
            "target_edit_files": sorted([entry, "LICENSE"]),
            "required_source_copies": {"LICENSE": "LICENSE"},
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
    }
    assert classify_interactive_env(row) == "large_repo_loop"
    if ctx.row_forbidden_reason(row):
        return None

    write_block = f'<write_file path="dst://{entry}">\n{gold_code.rstrip()}\n</write_file>'
    with tempfile.TemporaryDirectory(prefix="w30b_sver_", dir=work_root) as td:
        # GOLD 4-turn verification
        env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool")
        assert isinstance(env, TransformRepoEnv)
        with env:
            init_msgs = list(env.messages)
            t1_think = (
                f"Batch-read `src://static_spec.json`, `src://generic_interp.py`, and `src://upstream/{mined['mod_rel']}` "
                f"to specialize `{fn_name}` into `dst://{entry}`."
            )
            t1_call = format_tool_call(
                "repo.read",
                {
                    "requests": [
                        {"path": "src://static_spec.json", "start_line": 1, "end_line": 100},
                        {"path": "src://generic_interp.py", "start_line": 1, "end_line": 100},
                        {"path": f"src://upstream/{mined['mod_rel']}", "start_line": 1, "end_line": 220},
                    ]
                },
            )
            s1 = env.step(t1_call, thinking=t1_think)
            if s1.done or not (s1.tool_result or {}).get("ok"):
                return None

            t2_think = f"Materialize the standalone specialized residual at `dst://{entry}` via `<write_file>` BEFORE testing."
            s2 = env.step(write_block, thinking=t2_think)
            if s2.done or not (s2.tool_result or {}).get("ok"):
                return None

            t3_think = f"Run `repo.run_test` with `{{}}` to confirm `dst://{entry}` passes all public cases."
            t3_call = format_tool_call("repo.run_test", {})
            s3 = env.step(t3_call, thinking=t3_think)
            if s3.done or (s3.tool_result or {}).get("passed") is not True:
                return None

            t4_think = f"Public tests passed for `dst://{entry}`. Submit final plain-text summary (no `<tool_call>`)."
            t4_vis = f"Materialized specialized standalone residual `dst://{entry}` for `{slug}::{fn_name}`; public verification passed."
            s4 = env.step(t4_vis, thinking=t4_think)
            if not (s4.done and s4.passed):
                return None

            ll_row = {
                "id": f"w30b_ll_{tid}",
                "task_id": tid,
                "split": "train",
                "track": "wave30b_psb_specialize_ll",
                "subtrack": "specialize_4turn",
                "operator": "specialize",
                "lineage": LINEAGE,
                "language": "python",
                "oss_repo": f"https://github.com/{slug}",
                "repo_url": f"https://github.com/{slug}",
                "oss_commit": sha,
                "commit_sha": sha,
                "oss_license": lic,
                "turns": 4,
                "passed": True,
                "score": 1.0,
                "messages": [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    s1.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": write_block}]},
                    s2.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                    s3.observation_message,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                ],
            }

        # NEG #1: missing entry MUST fail with `entry must identify a file in the submitted tree`
        with create_interactive_env(row, artifact_dir=Path(td) / "neg1", max_turns=2, obs_role="tool") as nenv1:
            nr1 = nenv1.step("Submitting without creating dst entry.")
            while not nr1.done:
                nr1 = nenv1.step("Submitting again.")
            if nr1.passed or "entry must identify a file in the submitted tree" not in str(nr1.metrics.get("reason", "")):
                return None

        # NEG #2: wrong output MUST fail
        neg_write = f'<write_file path="dst://{entry}">\n{neg_code.rstrip()}\n</write_file>'
        with create_interactive_env(row, artifact_dir=Path(td) / "neg2", max_turns=4, obs_role="tool") as nenv2:
            nenv2.step(neg_write)
            nr2 = nenv2.step("Submitting wrong residual output.")
            if nr2.passed:
                return None

    ctx.register_repo(slug)
    ctx.register_emitted(row)
    receipt = {
        "kind": "specialize_f1",
        "repo": slug,
        "commit_sha": sha,
        "license": lic,
        "fn_name": fn_name,
        "entry": entry,
        "id": tid,
    }
    return row, ll_row, receipt


def build_part_psb_specialize(
    gh: PacedGitHubClient,
    ctx: Wave30ExclusionAudit,
    *,
    out_dir: Path,
    work_root: Path,
    target_psb: int,
    target_specialize: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Family B: PSB (`17A`/`17D` FreePseudoSpecEnv) + Engine1/Specialize (`TransformRepoEnv`)."""
    out_vloop = out_dir / "wave30b_psb_specialize_vloop.jsonl"
    out_ll = out_dir / "wave30b_psb_specialize_ll.jsonl"
    plan = {
        "part": "psb_specialize",
        "target_psb_repos": target_psb,
        "target_specialize_repos": target_specialize,
        "outputs": [str(out_vloop), str(out_ll)],
    }
    if dry_run:
        return {**plan, "dry_run": True, "status": "DRY_RUN_OK"}

    queries = [
        "language:Python topic:parsing stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:string-manipulation stars:15..4000 size:10..500 fork:false archived:false",
        "language:Python topic:text-processing stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:validation stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:serialization stars:20..4000 size:10..500 fork:false archived:false",
        'language:Python in:description "pure python" parser stars:15..4000 size:10..500 fork:false archived:false',
        'language:Python in:description "pure python" stars:25..4000 size:10..500 fork:false archived:false',
        'language:Python in:description "no dependencies" stars:20..4000 size:10..500 fork:false archived:false',
        'language:Python in:description "zero dependencies" stars:20..4000 size:10..500 fork:false archived:false',
        "language:Python topic:converter stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:algorithms stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:data-structures stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:json stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:markdown stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:datetime stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:compiler stars:20..4000 size:10..500 fork:false archived:false",
        "language:Python topic:lexer stars:15..4000 size:10..500 fork:false archived:false",
        "language:Python topic:math stars:20..4000 size:10..500 fork:false archived:false",
    ]
    seen_slugs: set[str] = set()
    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    n_psb = 0
    n_spec = 0
    max_pages = 1 if (target_psb + target_specialize) <= 4 else 4

    for q in queries:
        if n_psb >= target_psb and n_spec >= target_specialize:
            break
        for page in range(1, max_pages + 1):
            if n_psb >= target_psb and n_spec >= target_specialize:
                break
            try:
                batch = gh.search_repositories(q, sort="stars", per_page=25, page=page)
            except Exception as exc:
                print(f"[Wave30B] GitHub search error: {exc}", flush=True)
                break
            for cand in batch:
                if n_psb >= target_psb and n_spec >= target_specialize:
                    break
                nr = norm_repo(cand["slug"])
                if nr in seen_slugs or _is_framework_plugin_slug(cand["slug"]) or ctx.repo_forbidden_reason(cand["slug"]):
                    continue
                seen_slugs.add(nr)

                print(f"[Wave30B] Probing {cand['slug']} ({cand['license']})...", flush=True)
                probe = _probe_repo_for_psb_or_specialize(cand, work_root=work_root)
                if probe is None:
                    continue

                if n_psb < target_psb:
                    res = _build_one_psb_from_probe(ctx, probe, work_root=work_root, pkg_idx=n_psb + 1)
                    if res is not None:
                        vrs, lrs, rec = res
                        vloop_rows.extend(vrs)
                        ll_rows.extend(lrs)
                        receipts.append(rec)
                        n_psb += 1
                        print(f"  -> PASS PSB 17A+17D {cand['slug']} (fn={rec['fn_name']}, sha={rec['commit_sha'][:10]})", flush=True)
                        continue

                if n_spec < target_specialize:
                    res = _build_one_specialize_from_probe(ctx, probe, out_dir=out_dir, work_root=work_root, spec_idx=n_spec + 1)
                    if res is not None:
                        vr, lr, rec = res
                        vloop_rows.append(vr)
                        ll_rows.append(lr)
                        receipts.append(rec)
                        n_spec += 1
                        print(f"  -> PASS Specialize {cand['slug']} (entry=dst://{rec['entry']}, fn={rec['fn_name']})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_vloop, vloop_rows)
    write_jsonl(out_ll, ll_rows)
    return {
        "part": "psb_specialize",
        "dry_run": False,
        "vloop_rows": len(vloop_rows),
        "ll_rows": len(ll_rows),
        "psb_repos": n_psb,
        "specialize_repos": n_spec,
        "vloop_path": str(out_vloop),
        "ll_path": str(out_ll),
        "receipts": receipts,
    }


# =============================================================================
# 6. Family C: Fresh Unseen Mathlib4 Theorems (`direct_1shot` & `formal_loop`)
# =============================================================================

_MATHLIB_EXTERNAL_TOKENS: tuple[str, ...] = (
    "ℝ", "ℂ", "ℚ", "Real.", "Complex.", "Rat.", "Finset", "Multiset", "Fintype",
    "Measure", "TopSpace", "TopologicalSpace", "MetricSpace", "Normed", "Module",
    "Ring ", "CommRing", "Field ", "Group ", "Monoid ", "Semiring", "LinearOrder",
    "CategoryTheory", "Filter.", "Tendsto", "Polynomial", "Matrix", "Submodule",
    "Ideal.", "Set.Icc", "Set.Ioo", "Cardinal", "Ordinal", "ZMod", "ENNReal",
    "IsStrictOrder", "Preorder", "PartialOrder", "Lattice", "OrderIso",
)

_LEAN_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)


def _extract_mathlib4_theorems_from_file(path: Path, rel_path: str, *, max_candidates: int = 80) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[dict[str, Any]] = []
    n = len(lines)
    i = 0
    while i < n and len(out) < max_candidates:
        ln = lines[i]
        if not ln or ln[0].isspace():
            i += 1
            continue
        m = _LEAN_DECL_START_RE.match(ln)
        if not m:
            i += 1
            continue
        _kind, raw_name = m.group(1), m.group(2)
        block_lines = [ln]
        j = i + 1
        while j < n and len(block_lines) < 35:
            nxt = lines[j]
            if nxt and not nxt[0].isspace():
                break
            block_lines.append(nxt)
            j += 1
        i = j

        block = "\n".join(block_lines).strip()
        if "sorry" in block or "axiom " in block or "admit" in block or ":=" not in block:
            continue
        header_part, rhs = block.split(":=", 1)
        header_clean = re.sub(r"^(?:@\[[^\]]*\]\s*)+", "", header_part.strip())
        header_clean = re.sub(r"^(?:private|protected)\s+", "", header_clean).strip()
        if header_clean.startswith("lemma "):
            header_clean = "theorem " + header_clean[len("lemma "):]
        if ":" not in header_clean or len(header_clean) > 420:
            continue
        if any(tok in header_clean for tok in _MATHLIB_EXTERNAL_TOKENS):
            continue
        short_name = raw_name.split(".")[-1]
        header_clean = re.sub(
            r"^theorem\s+" + re.escape(raw_name) + r"\b",
            f"theorem {short_name}",
            header_clean,
            count=1,
        )
        rhs_strip = rhs.strip()
        if rhs_strip.startswith("by"):
            proof_body = rhs_strip[2:].strip("\n")
            if not proof_body.strip():
                continue
            indented_body = "\n".join(("  " + pl.strip()) if pl.strip() else "" for pl in proof_body.splitlines()).rstrip()
        else:
            indented_body = f"  exact ({rhs_strip})"

        cat = rel_path.split("/")[2].lower() if len(rel_path.split("/")) > 2 else "mathlib4"
        out.append({
            "source": "mathlib4",
            "category": f"mathlib4_{slug_id(cat)}",
            "name": short_name,
            "header": header_clean,
            "upstream_proof_body": indented_body,
            "oss_repo": "https://github.com/leanprover-community/mathlib4",
            "oss_license": "Apache-2.0",
            "upstream_file": rel_path,
        })
    return out


def _make_lean_source(idx: int, header: str, body: str) -> str:
    ns = f"W30C_{idx:03d}"
    return (
        "import Std\n\n"
        f"namespace {ns}\n\n"
        f"{header} := by\n"
        f"{body.rstrip()}\n\n"
        f"end {ns}\n"
    )


def build_part_mathlib4(
    ctx: Wave30ExclusionAudit,
    *,
    out_dir: Path,
    work_root: Path,
    target_theorems: int,
    lean_timeout_s: float,
    dry_run: bool,
) -> dict[str, Any]:
    """Family C: Fresh unseen Mathlib4 theorems verified live with native `lean 4.37.1`."""
    out_combined = out_dir / "wave30c_mathlib4_1shot_and_loop.jsonl"
    out_vloop = out_dir / "wave30c_mathlib4_vloop.jsonl"
    out_single = out_dir / "wave30c_mathlib4_single.jsonl"

    plan = {
        "part": "mathlib4",
        "target_theorems": target_theorems,
        "sparse_paths": list(WAVE30_MATHLIB4_SPARSE_PATHS),
        "outputs": [str(out_combined), str(out_vloop), str(out_single)],
    }
    if dry_run:
        return {**plan, "dry_run": True, "lean_toolchain": LEAN_TOOLCHAIN, "status": "DRY_RUN_OK"}

    import wave22c_formal_native as w22c
    from tinker_multimodal.formal_loop import FormalLoopEnv

    lean_bin = w22c.resolve_lean_bin(LEAN_TOOLCHAIN)
    lean_ver = subprocess.check_output([lean_bin, "--version"], text=True, timeout=15).strip()
    print(f"[Wave30C] Native Lean kernel: {lean_bin} ({lean_ver})", flush=True)

    candidates: list[dict[str, Any]] = []
    mathlib4_sha = ""
    sparse_paths = WAVE30_MATHLIB4_SPARSE_PATHS[:6] if target_theorems <= 4 else WAVE30_MATHLIB4_SPARSE_PATHS
    with shallow_clone_repo(
        "leanprover-community/mathlib4",
        work_root=work_root,
        depth=1,
        sparse_paths=sparse_paths,
        license_hint="Apache-2.0",
        timeout_s=120,
    ) as (rdir, sha, lic):
        mathlib4_sha = sha
        for rel in sparse_paths:
            fp = rdir / rel
            if fp.is_file():
                extracted = _extract_mathlib4_theorems_from_file(fp, rel, max_candidates=60)
                for c in extracted:
                    c["oss_commit"] = sha
                    c["oss_license"] = lic
                candidates.extend(extracted)
    print(f"[Wave30C] Extracted {len(candidates)} fresh Mathlib4 candidates (sha={mathlib4_sha[:10]}; /tmp cleaned)", flush=True)

    vloop_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    std_fallbacks: tuple[tuple[str, str], ...] = (
        ("upstream_stmt_std_grind", "  grind"),
        ("upstream_stmt_std_omega", "  omega"),
        ("upstream_stmt_std_simp", "  simp"),
        ("upstream_stmt_std_decide", "  decide"),
    )

    for cand in candidates:
        if len(vloop_rows) >= target_theorems:
            break
        name = cand["name"]
        header = cand["header"]
        reason = ctx.lean_theorem_forbidden_reason(name, header)
        if reason:
            stats[f"excluded:{reason.split(':')[0]}"] += 1
            continue

        idx = len(vloop_rows) + 1
        target_file = f"Wave30C/{name}.lean"
        sorry_src = _make_lean_source(idx, header, "  sorry")

        verified_gt: str | None = None
        proof_source = ""
        for psrc, body in [("upstream_verbatim", cand["upstream_proof_body"]), *std_fallbacks]:
            gt_src = _make_lean_source(idx, header, body)
            task_probe = {
                "language": "lean",
                "leanToolchain": LEAN_TOOLCHAIN,
                "targetFile": target_file,
                "files": {target_file: sorry_src},
                "groundTruthFile": gt_src,
                "contractCheck": {
                    "declarationName": name,
                    "verbatimContractHeader": header,
                    "contractLines": [header],
                },
            }
            try:
                res = w22c.verify_formal_repair_prediction({"task": task_probe}, f"```lean4\n{gt_src}```")
            except Exception:
                res = {"passed": False}
            if res.get("passed") and res.get("contractPreserved") and not res.get("cheatDetected"):
                verified_gt = gt_src
                proof_source = psrc
                break

        if verified_gt is None:
            stats["lean_verify_failed"] += 1
            continue

        task_obj = {
            "language": "lean",
            "leanToolchain": LEAN_TOOLCHAIN,
            "targetFile": target_file,
            "files": {target_file: sorry_src},
            "groundTruthFile": verified_gt,
            "contractCheck": {
                "declarationName": name,
                "verbatimContractHeader": header,
                "contractLines": [header],
            },
        }
        gold_pred = f"```lean4\n{verified_gt}```"
        if w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{sorry_src}```").get("passed"):
            stats["neg_sorry_failed"] += 1
            continue
        cheat_src = verified_gt.replace(header, f"theorem {name} : True")
        if w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{cheat_src}```").get("passed"):
            stats["neg_cheat_failed"] += 1
            continue

        user_1shot = (
            f"Prove the following unseen Mathlib4 theorem (`{name}`, upstream: `{cand['upstream_file']}`) "
            f"natively under Lean 4.37.1 (`import Std`, no external Mathlib tactics).\n\n"
            f"Target file: `{target_file}`\n\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Requirements:\n"
            "1. Preserve the exact theorem declaration signature verbatim.\n"
            "2. Replace `sorry` with a complete kernel-checked Lean 4.37.1 proof using ZERO `sorry`, `axiom`, `admit`, or `unsafe`.\n"
            "3. Return ONLY the complete Lean 4 source file inside a ```lean4 ... ``` block."
        )
        user_vloop = (
            f"Synthesize a complete Lean 4.37.1 proof replacing `sorry` for `{name}` "
            f"(upstream: `{cand['upstream_file']}`).\n\n"
            f"Target file: `{target_file}`\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Preserve the exact theorem signature verbatim, never use `sorry`/`axiom`/`admit`/`unsafe`, "
            "and return the complete verified file inside a ```lean4 ... ``` code block."
        )
        meta = {
            "pillar": "wave30c_mathlib4_real",
            "source": "mathlib4",
            "proof_source": proof_source,
            "category": cand["category"],
            "theorem_name": name,
            "upstream_file": cand["upstream_file"],
            "oss_repo": cand["oss_repo"],
            "oss_commit": cand["oss_commit"],
            "oss_license": cand["oss_license"],
            "lean_toolchain": LEAN_TOOLCHAIN,
            "lean_version": lean_ver,
        }
        vloop_id = f"w30c_vloop_{idx:03d}_{slug_id(name)[:36]}"
        single_id = f"w30c_1shot_{idx:03d}_{slug_id(name)[:36]}"

        vloop_row = {
            "id": vloop_id,
            "task_id": vloop_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave30c_mathlib4_vloop",
            "subtrack": f"lean4_{cand['category']}",
            "operator": "formal_loop_proof",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "oss_repo": cand["oss_repo"],
            "repo_url": cand["oss_repo"],
            "oss_commit": cand["oss_commit"],
            "commit_sha": cand["oss_commit"],
            "oss_license": cand["oss_license"],
            "upstream_file": cand["upstream_file"],
            "task": task_obj,
            "messages": [
                {"role": "system", "content": SYSTEM_LEAN_VLOOP},
                {"role": "user", "content": user_vloop},
                {"role": "assistant", "content": gold_pred},
            ],
            "metadata": meta,
        }
        single_row = {
            "id": single_id,
            "task_id": single_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave30c_mathlib4_single",
            "subtrack": f"lean4_{cand['category']}",
            "operator": "lean4_fenced_contract",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "oss_repo": cand["oss_repo"],
            "repo_url": cand["oss_repo"],
            "oss_commit": cand["oss_commit"],
            "commit_sha": cand["oss_commit"],
            "oss_license": cand["oss_license"],
            "upstream_file": cand["upstream_file"],
            "task": task_obj,
            "messages": [
                {"role": "system", "content": SYSTEM_LEAN_1SHOT},
                {"role": "user", "content": user_1shot},
                {"role": "assistant", "content": gold_pred},
            ],
            "metadata": meta,
        }
        assert classify_interactive_env(vloop_row) == "formal_loop"
        if ctx.row_forbidden_reason(vloop_row) or ctx.row_forbidden_reason(single_row):
            stats["excluded_row"] += 1
            continue

        # Live verify FormalLoopEnv AND dispatch_unified_verifier
        env = FormalLoopEnv(vloop_row, max_turns=4, obs_role="tool")
        st = env.step(gold_pred)
        if not (st.done and st.passed):
            stats["formal_loop_env_failed"] += 1
            continue
        if not dispatch_unified_verifier(single_row, gold_pred).get("passed"):
            stats["single_verifier_failed"] += 1
            continue

        ctx.register_emitted(vloop_row, theorem_name=name, header=header)
        ctx.register_emitted(single_row)
        vloop_rows.append(vloop_row)
        single_rows.append(single_row)
        stats[f"pass:{proof_source}"] += 1
        print(f"[Wave30C {idx:02d}/{target_theorems}] PASS {name} ({proof_source}, {cand['upstream_file']})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    combined_rows = [*single_rows, *vloop_rows]
    write_jsonl(out_combined, combined_rows)
    write_jsonl(out_vloop, vloop_rows)
    write_jsonl(out_single, single_rows)
    return {
        "part": "mathlib4",
        "dry_run": False,
        "lean_version": lean_ver,
        "mathlib4_commit": mathlib4_sha,
        "theorems": len(vloop_rows),
        "combined_rows": len(combined_rows),
        "vloop_rows": len(vloop_rows),
        "single_rows": len(single_rows),
        "combined_path": str(out_combined),
        "vloop_path": str(out_vloop),
        "single_path": str(out_single),
        "diagnostics": dict(sorted(stats.items())),
    }


# =============================================================================
# 7. Family D: AlienLangBench-Style Manual-Guided Real-OSS Execution (Single-Turn)
#    STRICTLY non-heldout languages (`forth`, `prolog`, `tcl`, `awk`, `jq`, `erlang`)
# =============================================================================

_UNSAFE_SCRIPT_RE = re.compile(
    r"\b(?:system|exec|popen|open_process|curl|wget|http://|https://|socket|rm\s+-rf|unlink|remove_file|shell|os:cmd|file:delete)\b",
    re.I,
)

ALIEN_LANG_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "language": "forth",
        "gh_query": "language:Forth stars:5..1500 size:5..500 fork:false archived:false",
        "exts": (".fs", ".fth", ".4th"),
        "cmd": lambda p: ["gforth", str(p), "-e", "bye"],
        "stdin": "",
        "runtime": "gforth",
    },
    {
        "language": "tcl",
        "gh_query": "language:Tcl stars:5..1500 size:5..500 fork:false archived:false",
        "exts": (".tcl",),
        "cmd": lambda p: ["tclsh", str(p)],
        "stdin": "",
        "runtime": "tclsh",
    },
    {
        "language": "awk",
        "gh_query": "language:Awk stars:5..1500 size:5..500 fork:false archived:false",
        "exts": (".awk",),
        "cmd": lambda p: ["awk", "-f", str(p)],
        "stdin": "alpha 10 20\nbeta 30 40\ngamma 50 60\n",
        "runtime": "awk",
    },
    {
        "language": "jq",
        "gh_query": "language:jq stars:5..1500 size:5..500 fork:false archived:false",
        "exts": (".jq",),
        "cmd": lambda p: ["jq", "-c", "-f", str(p)],
        "stdin": '{"items":[{"name":"a","val":3},{"name":"b","val":7}],"count":2}\n',
        "runtime": "jq",
    },
    {
        "language": "prolog",
        "gh_query": "language:Prolog stars:5..1500 size:5..500 fork:false archived:false",
        "exts": (".pl",),
        "cmd": lambda p: ["swipl", "-q", "-f", str(p), "-g", "main", "-t", "halt"],
        "stdin": "",
        "runtime": "swipl",
    },
    {
        "language": "erlang",
        "gh_query": "language:Erlang escript stars:5..1500 size:5..600 fork:false archived:false",
        "exts": (".escript", ".erl"),
        "cmd": lambda p: ["escript", str(p)],
        "stdin": "",
        "runtime": "escript",
    },
)


def _run_native_script_twice(
    cmd: list[str],
    *,
    cwd: Path,
    stdin_text: str,
    timeout_s: float = 5.0,
) -> tuple[bool, int, str]:
    """Execute a real OSS script TWICE in an isolated temp dir to prove 100% determinism."""
    outs: list[tuple[int, str]] = []
    for _ in range(2):
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                input=stdin_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
        except Exception:
            return False, -1, ""
        if proc.returncode != 0:
            return False, proc.returncode, ""
        stdout = proc.stdout
        if not stdout.strip() or len(stdout) > 800:
            return False, proc.returncode, ""
        outs.append((proc.returncode, stdout))
    if outs[0] != outs[1]:
        return False, -1, ""
    return True, outs[0][0], outs[0][1]


def build_part_alien(
    gh: PacedGitHubClient,
    ctx: Wave30ExclusionAudit,
    *,
    out_dir: Path,
    work_root: Path,
    target_tasks: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Family D: Manual-guided unfamiliar real-OSS language execution (`wave31_exec_json`)."""
    out_path = out_dir / "wave30d_alien_oss_manual_single.jsonl"
    langs_active = [c for c in ALIEN_LANG_CONFIGS if shutil.which(c["runtime"])]
    for cfg in langs_active:
        assert cfg["language"] not in FORBIDDEN_ALIEN_LANGUAGES, f"Forbidden AlienLangBench lang: {cfg['language']}"

    plan = {
        "part": "alien",
        "target_tasks": target_tasks,
        "languages": [c["language"] for c in langs_active],
        "forbidden_languages": sorted(FORBIDDEN_ALIEN_LANGUAGES),
        "output": str(out_path),
    }
    if dry_run:
        return {**plan, "dry_run": True, "status": "DRY_RUN_OK"}

    rows: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    by_lang: Counter[str] = Counter()

    per_lang_cap = max(1, (target_tasks + len(langs_active) - 1) // max(1, len(langs_active)))
    max_pages = 1 if target_tasks <= 4 else 4
    seen_slugs: set[str] = set()

    for cfg in langs_active:
        if len(rows) >= target_tasks:
            break
        lang = cfg["language"]
        manual = UNFAMILIAR_LANG_MANUALS[lang]
        lang_done = 0
        for page in range(1, max_pages + 1):
            if len(rows) >= target_tasks or lang_done >= per_lang_cap:
                break
            try:
                repos = gh.search_repositories(cfg["gh_query"], sort="stars", per_page=25, page=page)
            except Exception as exc:
                print(f"[Wave30D {lang} p{page}] GitHub search error: {exc}", flush=True)
                break
            if not repos:
                break

            for repo_info in repos:
                if len(rows) >= target_tasks or lang_done >= per_lang_cap:
                    break
                slug = repo_info["slug"]
                nr = norm_repo(slug)
                if nr in seen_slugs or ctx.repo_forbidden_reason(slug):
                    continue
                seen_slugs.add(nr)

                print(f"[Wave30D {lang} {len(rows) + 1}/{target_tasks}] Probing {slug} ({repo_info['license']})...", flush=True)
                try:
                    with shallow_clone_repo(
                        slug, work_root=work_root, depth=1, license_hint=repo_info["license"], timeout_s=45
                    ) as (rdir, sha, lic):
                        script_files: list[Path] = []
                        for ext in cfg["exts"]:
                            for fp in sorted(rdir.rglob(f"*{ext}")):
                                if fp.is_symlink() or not fp.is_file():
                                    continue
                                if any(part.startswith(".") for part in fp.relative_to(rdir).parts):
                                    continue
                                sz = fp.stat().st_size
                                if 80 <= sz <= 6000:
                                    script_files.append(fp)

                        repo_taken = 0
                        for sf in script_files[:24]:
                            if len(rows) >= target_tasks or lang_done >= per_lang_cap or repo_taken >= 3:
                                break
                            src_text = sf.read_text(encoding="utf-8", errors="ignore")
                            n_lines = len(src_text.splitlines())
                            if not (4 <= n_lines <= 160):
                                continue
                            if _UNSAFE_SCRIPT_RE.search(src_text):
                                continue
                            rel_sf = sf.relative_to(rdir).as_posix()
                            with tempfile.TemporaryDirectory(prefix=f"w30d_{lang}_", dir=work_root) as run_td:
                                run_dir = Path(run_td)
                                local_sf = run_dir / sf.name
                                local_sf.write_text(src_text, encoding="utf-8")
                                ok, exit_code, stdout = _run_native_script_twice(
                                    cfg["cmd"](local_sf),
                                    cwd=run_dir,
                                    stdin_text=cfg["stdin"],
                                    timeout_s=5.0,
                                )
                            if not ok:
                                continue

                            expected_obj = {
                                "exit_code": int(exit_code),
                                "stdout": stdout,
                            }
                            neg_obj = {
                                "exit_code": int(exit_code),
                                "stdout": stdout + "_WRONG",
                            }
                            idx = len(rows) + 1
                            tid = f"w30d-alien-{idx:03d}-{lang}-{slug_id(slug)[:24]}"
                            stdin_section = (
                                f"\n### Exact STDIN Input\n```text\n{cfg['stdin']}```\n"
                                if cfg["stdin"]
                                else "\n### Exact STDIN Input\n(empty stdin)\n"
                            )
                            user_msg = (
                                f"{manual}\n\n"
                                f"### Manual-Guided Real-OSS Execution | Language: `{lang}` (`{cfg['runtime']}`)\n"
                                f"- Source repository: `{slug}` (license: `{lic}`, commit `{sha[:10]}`)\n"
                                f"- File: `{rel_sf}`\n\n"
                                f"```{lang}\n{src_text.rstrip()}\n```\n"
                                f"{stdin_section}\n"
                                "Trace the program step-by-step strictly according to the language manual above.\n"
                                'Output ONLY the final deterministic JSON object `{"exit_code": int, "stdout": string}` '
                                "inside a single ```json ... ``` fenced block."
                            )
                            gold_ans = f"```json\n{json.dumps(expected_obj, ensure_ascii=False, sort_keys=True)}\n```"
                            row: dict[str, Any] = {
                                "id": tid,
                                "task_id": tid,
                                "split": "train",
                                "track": "wave30d_alien_oss_manual_single",
                                "subtrack": f"alien_manual_{lang}",
                                "operator": "manual_guided_exec",
                                "language": lang,
                                "runtime": cfg["runtime"],
                                "lineage": LINEAGE,
                                "oss_repo": f"https://github.com/{slug}",
                                "repo_url": f"https://github.com/{slug}",
                                "repo_slug": slug,
                                "oss_commit": sha,
                                "commit_sha": sha,
                                "oss_license": lic,
                                "oss_files": [rel_sf],
                                "messages": [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are a precise operational-semantics execution engine. "
                                            "Carefully trace the program according to the exact language manual provided, "
                                            "tracking all state, stacks/bindings, and exact output formatting. "
                                            "Output ONLY the final deterministic JSON object inside a single ```json ... ``` fenced block."
                                        ),
                                    },
                                    {"role": "user", "content": user_msg},
                                    {"role": "assistant", "content": gold_ans},
                                ],
                                "verifier": {
                                    "kind": "wave31_exec_json",
                                    "language": lang,
                                    "expectedOutput": expected_obj,
                                    "float_tol": 1e-6,
                                },
                                "metadata": {
                                    "pillar": "wave30d_alien_oss_manual",
                                    "language": lang,
                                    "runtime": cfg["runtime"],
                                    "oss_repo": f"https://github.com/{slug}",
                                    "oss_commit": sha,
                                    "oss_license": lic,
                                    "source_file": rel_sf,
                                },
                            }
                            assert classify_interactive_env(row) is None, f"{tid} must be single-turn!"
                            if ctx.row_forbidden_reason(row):
                                continue

                            # Live verify via `dispatch_unified_verifier` (GOLD PASS + NEG off-by-one + NEG NaN)
                            if not dispatch_unified_verifier(row, gold_ans).get("passed"):
                                continue
                            if dispatch_unified_verifier(row, f"```json\n{json.dumps(neg_obj)}\n```").get("passed"):
                                continue
                            if dispatch_unified_verifier(row, '```json\n{"exit_code": NaN, "stdout": ""}\n```').get("passed"):
                                continue

                            ctx.register_emitted(row)
                            rows.append(row)
                            by_lang[lang] += 1
                            lang_done += 1
                            repo_taken += 1
                            receipts.append({
                                "id": tid,
                                "language": lang,
                                "repo": slug,
                                "commit_sha": sha,
                                "license": lic,
                                "file": rel_sf,
                                "stdout_bytes": len(stdout.encode("utf-8")),
                            })
                            print(f"  -> PASS {lang} {slug}:{rel_sf} (stdout={len(stdout)} chars)", flush=True)
                        if repo_taken > 0:
                            ctx.register_repo(slug)
                except Exception:
                    continue

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, rows)
    return {
        "part": "alien",
        "dry_run": False,
        "rows": len(rows),
        "by_language": dict(sorted(by_lang.items())),
        "output_path": str(out_path),
        "receipts": receipts,
    }


# =============================================================================
# 8. Manifest Writer & Main CLI
# =============================================================================

def write_manifest(
    out_dir: Path,
    part_results: dict[str, Any],
    audit_report: dict[str, Any],
    gh: PacedGitHubClient,
    *,
    smoke: bool,
    dry_run: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    existing_parts: dict[str, Any] = {}
    if mpath.is_file() and not dry_run:
        try:
            prev = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(prev.get("parts"), dict):
                existing_parts.update(prev["parts"])
        except Exception:
            pass
    merged_parts = {**existing_parts, **part_results}
    manifest = {
        "wave": "stage24-wave30-real-oss-6fam",
        "lineage": LINEAGE,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "smoke": bool(smoke),
        "dry_run": bool(dry_run),
        "github_api_stats": {
            "search_calls": gh.search_calls,
            "core_calls": gh.core_calls,
            "search_interval_s": gh.search_interval_s,
        },
        "zero_contamination_audit": audit_report,
        "parts": merged_parts,
    }
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mpath


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("bugres", "psb_specialize", "mathlib4", "alien", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_LINEAGE_LEDGER)
    ap.add_argument("--smoke", action="store_true", help="Tiny real smoke run (1-2 real items per family, < 60s)")
    ap.add_argument("--dry-run", action="store_true", help="Validate exclusions & print build plan (zero clones/network)")
    ap.add_argument("--limit-bugres", type=int, default=20, help="Target unique OSS repos for BugRes v2 (2 rows/repo)")
    ap.add_argument("--limit-psb", type=int, default=16, help="Target unique OSS repos for PSB 17A+17D (2 rows/repo)")
    ap.add_argument("--limit-specialize", type=int, default=16, help="Target unique OSS repos for Engine1/Specialize")
    ap.add_argument("--limit-mathlib4", type=int, default=48, help="Target unique unseen Mathlib4 theorems (2 rows/theorem)")
    ap.add_argument("--limit-alien", type=int, default=36, help="Target unique non-heldout OSS manual-guided exec tasks")
    ap.add_argument("--lean-timeout", type=float, default=15.0)
    ap.add_argument("--search-interval", type=float, default=2.30, help="Min seconds between GitHub Search calls (>=2.25s)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir.resolve()
    work_root: Path = args.work_root.resolve()

    if args.smoke:
        lim_bugres = min(args.limit_bugres, 2)
        lim_psb = min(args.limit_psb, 1)
        lim_spec = min(args.limit_specialize, 1)
        lim_mathlib = min(args.limit_mathlib4, 2)
        lim_alien = min(args.limit_alien, 2)
    else:
        lim_bugres = args.limit_bugres
        lim_psb = args.limit_psb
        lim_spec = args.limit_specialize
        lim_mathlib = args.limit_mathlib4
        lim_alien = args.limit_alien

    t0 = time.monotonic()
    ctx = Wave30ExclusionAudit(lineage_ledger_path=args.ledger_path)
    gh = PacedGitHubClient(search_interval_s=max(2.25, args.search_interval))
    part_results: dict[str, Any] = {}

    try:
        if args.part in ("bugres", "all"):
            part_results["bugres"] = build_part_bugres(
                gh, ctx, out_dir=out_dir, work_root=work_root, target_repos=lim_bugres, dry_run=args.dry_run
            )
        if args.part in ("psb_specialize", "all"):
            part_results["psb_specialize"] = build_part_psb_specialize(
                gh, ctx, out_dir=out_dir, work_root=work_root,
                target_psb=lim_psb, target_specialize=lim_spec, dry_run=args.dry_run,
            )
        if args.part in ("mathlib4", "all"):
            part_results["mathlib4"] = build_part_mathlib4(
                ctx, out_dir=out_dir, work_root=work_root,
                target_theorems=lim_mathlib, lean_timeout_s=args.lean_timeout, dry_run=args.dry_run,
            )
        if args.part in ("alien", "all"):
            part_results["alien"] = build_part_alien(
                gh, ctx, out_dir=out_dir, work_root=work_root, target_tasks=lim_alien, dry_run=args.dry_run
            )

        emitted_jsonls = [
            out_dir / "wave30a_bugres_patch_vloop.jsonl",
            out_dir / "wave30a_bugres_patch_ll.jsonl",
            out_dir / "wave30b_psb_specialize_vloop.jsonl",
            out_dir / "wave30b_psb_specialize_ll.jsonl",
            out_dir / "wave30c_mathlib4_1shot_and_loop.jsonl",
            out_dir / "wave30c_mathlib4_vloop.jsonl",
            out_dir / "wave30c_mathlib4_single.jsonl",
            out_dir / "wave30d_alien_oss_manual_single.jsonl",
        ]
        audit_report = ctx.audit_emitted_files(emitted_jsonls) if not args.dry_run else {"dry_run": True, "passed": True}
        mpath = write_manifest(
            out_dir, part_results, audit_report, gh, smoke=args.smoke, dry_run=args.dry_run
        )
        elapsed = round(time.monotonic() - t0, 1)
        print(f"\n[Wave30] COMPLETE in {elapsed}s -> {mpath}", flush=True)
        print(json.dumps({
            "elapsed_s": elapsed,
            "manifest": str(mpath),
            "audit_passed": audit_report.get("passed"),
            "eval_contamination_count": audit_report.get("eval_contamination_count", 0),
            "seen_23f_lineage_overlap_count": audit_report.get("seen_23f_lineage_overlap_count", 0),
            "seen_default_ledger_overlap_count": audit_report.get("seen_default_ledger_overlap_count", 0),
            "rows_by_file": audit_report.get("rows_by_file", {}),
        }, indent=2), flush=True)
        if not audit_report.get("passed"):
            return 2
    finally:
        if work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
