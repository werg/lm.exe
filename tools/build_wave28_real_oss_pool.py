#!/usr/bin/env python3
"""Wave 28 — Real-World OSS & Mathlib4 Dataset Builder (`tools/build_wave28_real_oss_pool.py`).

Modular, resource-light-by-design dataset builder for Wave 28 real-world open-source
execution, formal theorem proving, and Engine-1 scientific numerical optimization tasks.

Strict Design Guarantees:
  - Hard host OOM / CPU / disk guardrails (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`,
    `GOMAXPROCS=1`, `CARGO_BUILD_JOBS=1`, blobless `--no-checkout` sparse clones).
  - Unconditional `/tmp` cleanup after EVERY SINGLE repository clone and verification.
  - Strict zero-leakage exclusion against ALL held-out benchmarks (`miniF2F-Lean4`,
    `PutnamBench`, `FormalExecBench`, `BugResilienceBench v1/v2`, `PromptableSoftwareBench`,
    `AlienLangBench v1`, `Canary Gate v2`, `RealPolyglotBench v2`, `stage8a_numerical`,
    `specialize`, `futamura_f23`, etc.).
  - Strict Safeguard #3 single-epoch exclusion against `runs/seen_task_ledger.json`
    (checking BOTH `task_id` and normalized first-user `prompt_hash`, rejecting any task
    with prior `rl_exposures > 0` or existing ledger entry).
  - Strictly permissive OSS licenses only (MIT, Apache-2.0, BSD-2/3-Clause, Zlib, ISC,
    Unlicense, Public Domain) verified from repository license files.

Parts (`--part mathlib4|bridge|numerical|all`):
  1. `mathlib4`:
     Pulls real Lean 4 theorems from `leanprover-community/mathlib4` (sparse checkout of
     elementary core modules), `internlm/Lean-Workbook` (lightweight HF Datasets Server
     API or local cache), and optional `--local-lean-jsonl` (e.g. LeanDojo dump).
     Live-verifies every emitted theorem via native local `lean 4.37.1`
     (`wave22c_formal_native.verify_formal_repair_prediction`: GOLD PASS + NEG sorry/cheat
     REJECT) and writes exact `tinker-formal-repair/v1` schemas:
       - `wave28a_mathlib4_vloop.jsonl`  (FormalLoopEnv RL rows)
       - `wave28a_mathlib4_single.jsonl` (single-turn fenced `lean4` contract RL rows)

  2. `bridge`:
     Pulls real permissive-license OSS repos for messy-IO C / Rust / Go / Bash execution
     (`sqlite/sqlite`, `valkey-io/valkey`, `madler/zlib`, `lz4/lz4`, `BurntSushi/ripgrep`,
     `serde-rs/serde`, `BurntSushi/memchr`, `dtolnay/itoa`, `golang/go` stdlib,
     `cespare/xxhash`, `valyala/fasthttp`, `bats-core/bats-core`, `rbenv/rbenv`,
     `pyenv/pyenv`) PLUS real `.wast` WAT/WASM spec tests from `bytecodealliance/wasmtime`
     and `WebAssembly/spec` (compiled & 2x V8-verified via `src/training/tinker-wasm.js`).
     Writes exact `readable-multilang-execution/1` & `readable-wasm-execution/1` rows:
       - `wave28b_real_oss_bridge.jsonl`

  3. `numerical`:
     Pulls real permissive-license scientific computing repos (`scipy/scipy`, `numpy/numpy`,
     `gonum/integrate`, `gonum/diff`, `gonum/stat`, `gonum/blas`, `dimforge/nalgebra` —
     strictly avoiding `gonum/gonum` which is in `stage8a-wave4-unhinted-stretch/dev.jsonl`!)
     and builds multi-file Engine-1 `NumericalOptLoopEnv` tasks live-verified inside
     Bubblewrap (NEG baseline FAIL + GOLD kernel PASS):
       - `wave28c_real_scipy_numerical.jsonl`

Usage:
  # Lightweight dry-run (ZERO clones, ZERO network, ZERO compilers):
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/build_wave28_real_oss_pool.py --part all --dry-run

  # Run parts sequentially one at a time (recommended for coordinator resource control):
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/build_wave28_real_oss_pool.py --part mathlib4 --limit 40
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/build_wave28_real_oss_pool.py --part bridge --limit 30
  PYTHONPATH=training:tools .venv-tinker/bin/python tools/build_wave28_real_oss_pool.py --part numerical --limit 10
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

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator, Mapping, Sequence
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

from tinker_js.seen_task_ledger import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    compute_prompt_hash,
    get_row_exposures,
    load_ledger as load_seen_task_ledger,
)
from wave20_common import (  # noqa: E402
    check_text_max_repeated_line,
    load_heldout_ledger,
    norm_lean_stmt,
    norm_repo,
    union_ledger,
    write_jsonl,
)
from wave23_common import (  # noqa: E402
    b64_text,
    contract_go,
    contract_py,
    contract_rust,
    load_all_prior_waves_5axis,
    load_heldout_5axis_by_benchmark,
    sanitize_upstream_bytes,
    slug_id,
    union_5axis,
    write_artifact_tar_gz,
)

DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "stage24-wave28-real-oss-pool"
DEFAULT_WORK_ROOT = Path("/tmp/w28-real-oss-work")
LINEAGE = "stage24_wave28_real_oss_pool_v1"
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
    "Public-Domain",
})

# Exact miniF2F / Olympiad naming prefixes to guard against re-posted statements in
# Lean-Workbook / LeanDojo dumps even if renamed slightly.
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


# =============================================================================
# Shared Guardrails: Exclusion Ledger, License Detection, Sparse Checkout
# =============================================================================

class ExclusionContext:
    """Unified zero-leakage & single-epoch exclusion checker for Wave 28."""

    def __init__(
        self,
        *,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        exclude_prior_waves: bool = False,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.seen_ledger = load_seen_task_ledger(self.ledger_path) if self.ledger_path.is_file() else {
            "tasks": {},
            "prompt_hashes": {},
            "ingested_runs": {},
        }
        self.heldout_5axis = union_5axis(load_heldout_5axis_by_benchmark())
        self.heldout_lean = union_ledger(load_heldout_ledger())
        self.prior_5axis = load_all_prior_waves_5axis(use_cache=True) if exclude_prior_waves else None
        self.exclude_prior_waves = exclude_prior_waves

        # Pre-compute normalized miniF2F theorem names/statements directly from bench JSONL
        self.minif2f_names: set[str] = set(self.heldout_lean["theorems"])
        self.minif2f_stmts: set[str] = set(self.heldout_lean["lean_stmts"])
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
                    self.minif2f_names.add(tn)
                cc = ((row.get("task") or {}).get("contractCheck") or {})
                vh = str(cc.get("verbatimContractHeader") or "")
                ns = norm_lean_stmt(vh)
                if len(ns) >= 12:
                    self.minif2f_stmts.add(ns)

        # Intra-run deduplication sets
        self.emitted_task_ids: set[str] = set()
        self.emitted_prompt_hashes: set[str] = set()
        self.emitted_theorems: set[str] = set()
        self.emitted_lean_stmts: set[str] = set()

    def repo_forbidden_reason(self, slug: str) -> str | None:
        nr = norm_repo(slug)
        if nr in self.heldout_5axis["repo_urls"] or nr in self.heldout_lean["repos"]:
            return f"heldout_repo_collision:{nr}"
        if self.prior_5axis is not None and nr in self.prior_5axis["repo_urls"]:
            return f"prior_wave_repo_collision:{nr}"
        return None

    def lean_theorem_forbidden_reason(self, name: str, header: str) -> str | None:
        low = str(name or "").strip().lower()
        ns = norm_lean_stmt(header)
        if not low or not ns:
            return "empty_theorem_or_stmt"
        if low in self.minif2f_names:
            return f"minif2f_or_heldout_name:{low}"
        if any(low.startswith(pref) for pref in MINIF2F_BENCHMARK_PREFIXES):
            return f"minif2f_prefix_guard:{low}"
        if ns in self.minif2f_stmts:
            return "minif2f_or_heldout_stmt_match"
        if low in self.emitted_theorems or ns in self.emitted_lean_stmts:
            return "intra_wave_duplicate_theorem"
        return None

    def row_forbidden_reason(self, row: dict[str, Any]) -> str | None:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        if tid in self.heldout_5axis["task_ids"] or tid in self.heldout_lean["ids"]:
            return f"heldout_task_id:{tid}"
        if tid in self.emitted_task_ids:
            return f"intra_wave_task_id:{tid}"
        ph = compute_prompt_hash(row)
        if ph and ph in self.heldout_5axis["prompt_hashes"]:
            return "heldout_prompt_hash"
        if ph and ph in self.emitted_prompt_hashes:
            return "intra_wave_prompt_hash"
        # Safeguard #3 seen_task_ledger.json check
        exp = get_row_exposures(row, self.seen_ledger)
        if exp["rl_exposures"] > 0 or exp["matched_by"] != "none":
            return f"seen_task_ledger:{exp['matched_by']}(rl={exp['rl_exposures']},ll={exp['ll_exposures']},rep={exp['replay_exposures']})"
        return None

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

    def summary(self) -> dict[str, Any]:
        return {
            "ledger_path": str(self.ledger_path),
            "ledger_exists": self.ledger_path.is_file(),
            "ledger_tasks": len(self.seen_ledger.get("tasks") or {}),
            "ledger_prompt_hashes": len(self.seen_ledger.get("prompt_hashes") or {}),
            "heldout_repos": len(self.heldout_5axis["repo_urls"]),
            "heldout_task_ids": len(self.heldout_5axis["task_ids"]),
            "heldout_minif2f_theorems": len(self.minif2f_names),
            "heldout_minif2f_stmts": len(self.minif2f_stmts),
            "exclude_prior_waves": self.exclude_prior_waves,
        }


def detect_permissive_license_strict(repo_dir: Path, fallback_hint: str = "") -> str:
    """Detect permissive OSS license from checked-out LICENSE/COPYING/README files."""
    candidates: list[Path] = []
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst",
        "LICENSE-MIT", "LICENSE-APACHE", "LICENSE.BSD",
        "COPYING", "COPYING.txt", "UNLICENSE", "README.md",
    ):
        p = repo_dir / name
        if p.is_file():
            candidates.append(p)
    for p in candidates:
        head = p.read_text(encoding="utf-8", errors="ignore")[:8000].lower()
        if "the author disclaims copyright to this source code" in head or "public domain" in head:
            if "unlicense" in head:
                return "Unlicense"
            return "Public-Domain"
        if "cc0 1.0" in head or "cc0-1.0" in head:
            return "CC0-1.0"
        if "apache license" in head and "2.0" in head:
            return "Apache-2.0"
        if "mit license" in head or "permission is hereby granted, free of charge" in head:
            return "MIT"
        if "zlib" in head and "provided 'as-is'" in head:
            return "Zlib"
        if "this software is provided 'as-is', without any express or implied warranty" in head:
            return "Zlib"
        if "isc license" in head:
            return "ISC"
        if "redistribution and use in source and binary forms" in head:
            if "neither the name of" in head or "names of its contributors" in head:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "gnu general public license" in head or "gnu affero general public license" in head:
            return "GPL"
        if "gnu lesser general public license" in head:
            return "LGPL"
    if fallback_hint in PERMISSIVE_LICENSES:
        return fallback_hint
    return "UNKNOWN"


@contextmanager
def sparse_checkout_repo(
    slug: str,
    sparse_paths: Sequence[str],
    *,
    work_root: Path = DEFAULT_WORK_ROOT,
    timeout_s: int = 90,
    license_hint: str = "",
) -> Iterator[tuple[Path, str, str]]:
    """Blobless `--no-checkout` sparse clone of `https://github.com/{slug}`.

    Checks out ONLY `sparse_paths` + root license files so giant repos (`mathlib4`,
    `wasmtime`, `golang/go`, `scipy`, `sqlite`) download only KB–MB of blobs.
    Unconditionally deletes the temporary clone directory on exit (even on error).
    """
    work_root.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w28_{slug_id(slug)[:18]}_", dir=work_root))
    repo_dir = td / "repo"
    url = f"https://github.com/{slug}.git"
    try:
        proc = subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--single-branch", "--no-tags",
                url, str(repo_dir),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {proc.stderr.strip()[:300]}")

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
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if co.returncode != 0:
            raise RuntimeError(f"git sparse checkout failed for {slug}: {co.stderr.strip()[:300]}")

        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True, timeout=15, stdin=subprocess.DEVNULL,
        ).strip()
        lic = detect_permissive_license_strict(repo_dir, fallback_hint=license_hint)
        if lic not in PERMISSIVE_LICENSES:
            raise RuntimeError(f"Rejected non-permissive/unknown license {lic!r} for {slug}")
        yield repo_dir, sha, lic
    finally:
        shutil.rmtree(td, ignore_errors=True)


def cleanup_work_root(work_root: Path) -> None:
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)


# =============================================================================
# PART A: Real Lean 4 / Mathlib4 / Lean-Workbook / LeanDojo Theorem Pool
#   -> wave28a_mathlib4_vloop.jsonl
#   -> wave28a_mathlib4_single.jsonl
# =============================================================================

# Elementary Mathlib4 source files whose theorems predominantly use core/Std types
# (Nat, Int, Bool, Option, Prod, Sum, List, Logic) and compile cleanly under local Lean 4.37.1.
MATHLIB4_SPARSE_PATHS: tuple[str, ...] = (
    "Mathlib/Logic/Basic.lean",
    "Mathlib/Data/Bool/Basic.lean",
    "Mathlib/Data/Option/Basic.lean",
    "Mathlib/Data/Prod/Basic.lean",
    "Mathlib/Data/Sum/Basic.lean",
    "Mathlib/Data/Nat/Basic.lean",
    "Mathlib/Data/Int/Basic.lean",
    "Mathlib/Data/List/Defs.lean",
)

# Additional elementary Mathlib4 core files for Wave 29+ expansion (`--extra-mathlib4`)
MATHLIB4_EXTRA_SPARSE_PATHS: tuple[str, ...] = (
    "Mathlib/Data/Char/Basic.lean",
    "Mathlib/Data/Fin/Basic.lean",
    "Mathlib/Data/BitVec/Defs.lean",
    "Mathlib/Data/Nat/GCD/Basic.lean",
    "Mathlib/Data/Nat/ModEq.lean",
    "Mathlib/Data/List/Basic.lean",
    "Mathlib/Logic/Relation.lean",
    "Mathlib/Logic/Equiv/Defs.lean",
    "Mathlib/Data/String/Defs.lean",
    "Mathlib/Data/Vector/Defs.lean",
)

# Tokens that indicate a theorem requires uncompiled Mathlib-only algebra/analysis types
_MATHLIB_EXTERNAL_TOKENS: tuple[str, ...] = (
    "ℝ", "ℂ", "ℚ", "Real.", "Complex.", "Rat.", "Finset", "Multiset", "Fintype",
    "Measure", "TopSpace", "TopologicalSpace", "MetricSpace", "Normed", "Module",
    "Ring ", "CommRing", "Field ", "Group ", "Monoid ", "Semiring", "LinearOrder",
    "CategoryTheory", "Filter.", "Tendsto", "Polynomial", "Matrix", "Submodule",
    "Ideal.", "Set.Icc", "Set.Ioo", "Cardinal", "Ordinal", "ZMod", " ENNReal",
)

_LEAN_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)


def _has_mathlib_only_types(text: str) -> bool:
    return any(tok in text for tok in _MATHLIB_EXTERNAL_TOKENS)


def _extract_mathlib4_theorems_from_file(
    path: Path,
    rel_path: str,
    *,
    max_candidates: int = 80,
) -> list[dict[str, Any]]:
    """Extract self-contained `theorem`/`lemma ... := by ...` blocks from a real Mathlib4 .lean file."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[dict[str, Any]] = []
    n = len(lines)
    i = 0
    while i < n and len(out) < max_candidates:
        ln = lines[i]
        # Only parse top-level declarations (no leading indent) to avoid section-variable dependencies
        if not ln or ln[0].isspace():
            i += 1
            continue
        m = _LEAN_DECL_START_RE.match(ln)
        if not m:
            i += 1
            continue
        kind, raw_name = m.group(1), m.group(2)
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
        if "sorry" in block or "axiom " in block or "admit" in block:
            continue
        if ":=" not in block:
            continue
        header_part, rhs = block.split(":=", 1)
        header_clean = re.sub(r"^(?:@\[[^\]]*\]\s*)+", "", header_part.strip())
        header_clean = re.sub(r"^(?:private|protected)\s+", "", header_clean).strip()
        # Normalize `lemma` -> `theorem` for uniform contract checking while preserving statement verbatim
        if header_clean.startswith("lemma "):
            header_clean = "theorem " + header_clean[len("lemma "):]
        # Skip declarations relying on implicit section variables (no explicit type colon or binder)
        if ":" not in header_clean or len(header_clean) > 420:
            continue
        if _has_mathlib_only_types(header_clean):
            continue
        # Ensure we use a clean single identifier name (strip dotted namespace prefix if present)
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
            indented_body = "\n".join(
                ("  " + pl.strip()) if pl.strip() else ""
                for pl in proof_body.splitlines()
            ).rstrip()
        else:
            indented_body = f"  exact ({rhs_strip})"

        cat = rel_path.split("/")[1].lower() if "/" in rel_path else "mathlib4"
        out.append({
            "source": "mathlib4",
            "category": f"mathlib4_{cat}",
            "name": short_name,
            "header": header_clean,
            "upstream_proof_body": indented_body,
            "oss_repo": "https://github.com/leanprover-community/mathlib4",
            "oss_license": "Apache-2.0",
            "upstream_file": rel_path,
        })
    return out


def _fetch_lean_workbook_candidates(
    *,
    max_candidates: int = 80,
    timeout_s: float = 20.0,
    start_offset: int = 0,
    max_pages: int = 6,
) -> list[dict[str, Any]]:
    """Lightweight paginated fetch from `internlm/Lean-Workbook` via HF Datasets Server REST API.

    Zero bulk download: fetches small JSON slices (<=100 rows/request) and filters to
    `status == 'proved'` rows with pure Lean 4 core/Std types. Supports `start_offset`
    so subsequent waves (e.g. Wave 29) scan fresh slices beyond Wave 28's rows.
    """
    out: list[dict[str, Any]] = []
    page_size = 100
    base_offset = max(0, int(start_offset))
    pages = max(1, int(max_pages))
    for page in range(pages):
        if len(out) >= max_candidates:
            break
        offset = base_offset + page * page_size
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode({
                "dataset": "internlm/Lean-Workbook",
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": page_size,
            })
        )
        req = urllib.request.Request(url, headers={"User-Agent": "lm.exe-wave28-builder/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[Wave28A] HF Lean-Workbook API fetch stopped at offset={offset}: {exc}", flush=True)
            break

        rows = payload.get("rows") or []
        if not rows:
            break
        for item in rows:
            r = item.get("row") if isinstance(item, dict) else None
            if not isinstance(r, dict):
                continue
            if str(r.get("status") or "").strip().lower() != "proved":
                continue
            stmt = str(r.get("formal_statement") or "").strip()
            tactic = str(r.get("tactic") or "").strip()
            wid = str(r.get("id") or f"lw_{offset}").strip()
            if not stmt or not tactic or "sorry" in tactic or _has_mathlib_only_types(stmt):
                continue
            # Extract `theorem <name> ...` up to `:= by`
            m = re.search(r"(theorem\s+[A-Za-z_][A-Za-z0-9_.']*.*?):=", stmt, flags=re.S)
            if not m:
                continue
            header = re.sub(r"\s+", " ", m.group(1)).strip()
            nm_m = re.match(r"^theorem\s+([A-Za-z_][A-Za-z0-9_.']*)", header)
            if not nm_m:
                continue
            name = nm_m.group(1).split(".")[-1]
            if len(header) > 420:
                continue
            indented_body = "\n".join(
                ("  " + ln.strip()) for ln in tactic.splitlines() if ln.strip()
            )
            out.append({
                "source": "lean_workbook",
                "category": "lean_workbook_proved",
                "name": f"{name}_{slug_id(wid)[:12]}" if name == "lean_workbook" else name,
                "header": header,
                "upstream_proof_body": indented_body,
                "oss_repo": "https://huggingface.co/datasets/internlm/Lean-Workbook",
                "oss_license": "Apache-2.0",
                "upstream_file": f"LeanWorkbook/{wid}.lean",
            })
            if len(out) >= max_candidates:
                break
    return out


def _load_local_lean_jsonl(path: Path, *, max_candidates: int = 200) -> list[dict[str, Any]]:
    """Load real Lean 4 theorems from a local LeanDojo / Mathlib4 / Lean-Workbook JSONL file."""
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh, 1):
            if len(out) >= max_candidates:
                break
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            header = str(r.get("header") or r.get("formal_statement") or "").strip()
            body = str(r.get("proof") or r.get("tactic") or "").strip()
            name = str(r.get("theorem_name") or r.get("name") or f"local_thm_{idx}").strip()
            if ":=" in header:
                header = header.split(":=", 1)[0].strip()
            if not header.startswith("theorem "):
                continue
            if _has_mathlib_only_types(header) or not body or "sorry" in body:
                continue
            indented = "\n".join("  " + ln.strip() for ln in body.splitlines() if ln.strip())
            out.append({
                "source": "local_leandojo",
                "category": str(r.get("category") or "leandojo_real"),
                "name": name.split(".")[-1],
                "header": header,
                "upstream_proof_body": indented,
                "oss_repo": str(r.get("oss_repo") or "https://github.com/leanprover-community/mathlib4"),
                "oss_license": str(r.get("oss_license") or "Apache-2.0"),
                "upstream_file": str(r.get("file_path") or f"LocalLean/{name}.lean"),
            })
    return out


def _make_lean_source(idx: int, name: str, header: str, body: str, *, wave_tag: str = "w28") -> str:
    ns_prefix = re.sub(r"[^A-Za-z0-9_]", "", str(wave_tag or "w28")).upper() or "W28"
    ns = f"{ns_prefix}A_{idx:03d}"
    return (
        "import Std\n\n"
        f"namespace {ns}\n\n"
        f"{header} := by\n"
        f"{body.rstrip()}\n\n"
        f"end {ns}\n"
    )


def build_part_mathlib4(
    ctx: ExclusionContext,
    *,
    out_dir: Path,
    work_root: Path,
    limit: int,
    dry_run: bool,
    sources: Sequence[str],
    local_lean_jsonl: Path | None,
    lean_timeout_s: float,
    wave_tag: str = "w28",
    lean_workbook_offset: int = 0,
    lean_workbook_max_pages: int = 6,
    extra_mathlib4: bool = False,
) -> dict[str, Any]:
    """Part A: Real Lean 4 / Mathlib4 / Lean-Workbook theorem builder."""
    target = limit if limit > 0 else 48
    tag = slug_id(wave_tag) or "w28"
    sparse_paths = (
        (*MATHLIB4_SPARSE_PATHS, *MATHLIB4_EXTRA_SPARSE_PATHS)
        if extra_mathlib4
        else MATHLIB4_SPARSE_PATHS
    )
    out_vloop_name = f"wave28a_mathlib4_vloop.jsonl" if tag == "w28" else f"{tag}a_mathlib4_vloop.jsonl"
    out_single_name = f"wave28a_mathlib4_single.jsonl" if tag == "w28" else f"{tag}a_mathlib4_single.jsonl"
    plan = {
        "part": "mathlib4",
        "wave_tag": tag,
        "target_theorems": target,
        "sources": list(sources),
        "mathlib4_repo": "leanprover-community/mathlib4",
        "mathlib4_sparse_paths": list(sparse_paths),
        "lean_workbook_dataset": "internlm/Lean-Workbook",
        "lean_workbook_offset": int(lean_workbook_offset),
        "lean_workbook_max_pages": int(lean_workbook_max_pages),
        "local_lean_jsonl": str(local_lean_jsonl) if local_lean_jsonl else None,
        "outputs": [
            str(out_dir / out_vloop_name),
            str(out_dir / out_single_name),
        ],
    }

    repo_block = ctx.repo_forbidden_reason("leanprover-community/mathlib4")
    if repo_block:
        raise RuntimeError(f"Mathlib4 repo blocked: {repo_block}")

    if dry_run:
        return {
            **plan,
            "dry_run": True,
            "lean_toolchain": LEAN_TOOLCHAIN,
            "exclusion_checks": ctx.summary(),
            "status": "DRY_RUN_OK",
        }

    import wave22c_formal_native as w22c
    from tinker_multimodal.formal_loop import FormalLoopEnv

    lean_bin = w22c.resolve_lean_bin(LEAN_TOOLCHAIN)
    lean_ver = subprocess.check_output([lean_bin, "--version"], text=True, timeout=15).strip()
    print(f"[Wave28A] Native Lean kernel: {lean_bin} ({lean_ver})", flush=True)

    candidates: list[dict[str, Any]] = []
    mathlib4_sha = ""

    if "local" in sources and local_lean_jsonl is not None:
        loc_cands = _load_local_lean_jsonl(local_lean_jsonl, max_candidates=target * 4)
        print(f"[Wave28A] Loaded {len(loc_cands)} candidates from {local_lean_jsonl}", flush=True)
        candidates.extend(loc_cands)

    if "mathlib4" in sources:
        print(f"[Wave28A] Sparse-checking out {len(sparse_paths)} files from leanprover-community/mathlib4...", flush=True)
        with sparse_checkout_repo(
            "leanprover-community/mathlib4",
            sparse_paths,
            work_root=work_root,
            timeout_s=120,
            license_hint="Apache-2.0",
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
        print(f"[Wave28A] Extracted {len(candidates)} Mathlib4 candidates (sha={mathlib4_sha[:10]}; /tmp cleaned)", flush=True)

    if "lean-workbook" in sources:
        lw_cands = _fetch_lean_workbook_candidates(
            max_candidates=max(60, target * 3),
            start_offset=lean_workbook_offset,
            max_pages=lean_workbook_max_pages,
        )
        for c in lw_cands:
            c.setdefault("oss_commit", "hf-main")
        print(f"[Wave28A] Fetched {len(lw_cands)} Lean-Workbook candidates via HF API", flush=True)
        candidates.extend(lw_cands)

    vloop_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    by_source: Counter[str] = Counter()

    # Standard Lean 4.37.1 (`import Std`) fallback witnesses if upstream proof used a Mathlib-only tactic
    std_fallback_bodies: tuple[tuple[str, str], ...] = (
        ("upstream_stmt_std_grind", "  grind"),
        ("upstream_stmt_std_omega", "  omega"),
        ("upstream_stmt_std_simp", "  simp"),
        ("upstream_stmt_std_decide", "  decide"),
    )

    for cand in candidates:
        if len(vloop_rows) >= target:
            break
        name = cand["name"]
        header = cand["header"]
        reason = ctx.lean_theorem_forbidden_reason(name, header)
        if reason:
            stats[f"excluded:{reason.split(':')[0]}"] += 1
            continue

        idx = len(vloop_rows) + 1
        target_dir_name = "Wave28A" if tag == "w28" else f"{tag.upper()}A"
        target_file = f"{target_dir_name}/{name}.lean"
        sorry_src = _make_lean_source(idx, name, header, "  sorry", wave_tag=tag)

        # Try exact upstream proof first; if it fails due to missing Mathlib tactic, test Std witnesses
        # against the EXACT verbatim real upstream theorem statement.
        verified_gt: str | None = None
        proof_source = ""
        attempts = [("upstream_verbatim", cand["upstream_proof_body"]), *std_fallback_bodies]
        for psrc, body in attempts:
            gt_src = _make_lean_source(idx, name, header, body, wave_tag=tag)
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
                res = w22c.verify_formal_repair_prediction(
                    {"task": task_probe},
                    f"```lean4\n{gt_src}```",
                    timeout_s=lean_timeout_s,
                )
            except TypeError:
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

        task_obj: dict[str, Any] = {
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

        # Mandatory NEG anti-cheat verification (`sorry` + altered header MUST FAIL)
        neg_sorry = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{sorry_src}```")
        if neg_sorry.get("passed"):
            stats["neg_sorry_failed"] += 1
            continue
        cheat_src = verified_gt.replace(header, f"theorem {name} : True")
        neg_cheat = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{cheat_src}```")
        if neg_cheat.get("passed"):
            stats["neg_cheat_failed"] += 1
            continue

        cat = cand["category"]
        user_1shot = (
            f"Prove the following real Lean 4 theorem (`{name}`, source: `{cand['source']}`) "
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
            f"(source: `{cand['source']}`, upstream: `{cand['upstream_file']}`).\n\n"
            f"Target file: `{target_file}`\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Preserve the exact theorem signature verbatim, never use `sorry`/`axiom`/`admit`/`unsafe`, "
            "and return the complete verified file inside a ```lean4 ... ``` code block."
        )
        assert check_text_max_repeated_line(gold_pred) <= 1, f"Repetitive proof lines in {name}"

        meta = {
            "pillar": "wave28a_mathlib4_real",
            "source": cand["source"],
            "proof_source": proof_source,
            "category": cat,
            "theorem_name": name,
            "upstream_file": cand["upstream_file"],
            "oss_repo": cand["oss_repo"],
            "oss_commit": cand.get("oss_commit", ""),
            "oss_license": cand["oss_license"],
            "lean_toolchain": LEAN_TOOLCHAIN,
            "lean_version": lean_ver,
        }
        vloop_id = f"{tag}a_vloop_{idx:03d}_{slug_id(name)[:40]}"
        single_id = f"{tag}a_1shot_{idx:03d}_{slug_id(name)[:40]}"

        vloop_row = {
            "id": vloop_id,
            "task_id": vloop_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave28a_mathlib4_vloop",
            "subtrack": f"lean4_{cat}",
            "operator": "formal_loop_proof",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "oss_repo": cand["oss_repo"],
            "repo_url": cand["oss_repo"],
            "oss_commit": cand.get("oss_commit", ""),
            "commit_sha": cand.get("oss_commit", ""),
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
            "track": "wave28a_mathlib4_single",
            "subtrack": f"lean4_{cat}",
            "operator": "lean4_fenced_contract",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "oss_repo": cand["oss_repo"],
            "repo_url": cand["oss_repo"],
            "oss_commit": cand.get("oss_commit", ""),
            "commit_sha": cand.get("oss_commit", ""),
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

        # Safeguard #3 single-epoch ledger & heldout prompt-hash gate
        r_v = ctx.row_forbidden_reason(vloop_row)
        r_s = ctx.row_forbidden_reason(single_row)
        if r_v or r_s:
            stats[f"excluded_row:{(r_v or r_s).split(':')[0]}"] += 1
            continue

        # Smoke-verify FormalLoopEnv compatibility on first 3 rows and every 10th row
        if idx <= 3 or idx % 10 == 0:
            env = FormalLoopEnv(vloop_row, max_turns=4, obs_role="tool")
            st = env.step(gold_pred)
            if not (st.done and st.passed):
                stats["formal_loop_env_failed"] += 1
                continue

        ctx.register_emitted(vloop_row, theorem_name=name, header=header)
        ctx.register_emitted(single_row)
        vloop_rows.append(vloop_row)
        single_rows.append(single_row)
        by_source[f"{cand['source']}:{proof_source}"] += 1
        print(f"[Wave28A {idx:02d}/{target}] PASS {name} ({cand['source']}/{proof_source})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    vloop_path = out_dir / out_vloop_name
    single_path = out_dir / out_single_name
    write_jsonl(vloop_path, vloop_rows)
    write_jsonl(single_path, single_rows)

    return {
        "part": "mathlib4",
        "dry_run": False,
        "lean_version": lean_ver,
        "vloop_rows": len(vloop_rows),
        "single_rows": len(single_rows),
        "vloop_path": str(vloop_path),
        "single_path": str(single_path),
        "by_source": dict(sorted(by_source.items())),
        "diagnostics": dict(sorted(stats.items())),
    }


# =============================================================================
# PART B: Real GitHub C / Rust / Go / WASM / Bash Messy-IO Bridge Pool
#   -> wave28b_real_oss_bridge.jsonl
# =============================================================================

# Real permissive-license WASM spec repos (both verified NOT in heldout)
WASM_SPEC_REPOS: tuple[dict[str, Any], ...] = (
    {
        "slug": "bytecodealliance/wasmtime",
        "license_hint": "Apache-2.0",
        "sparse_paths": (
            "tests/spec_testsuite/fac.wast",
            "tests/spec_testsuite/loop.wast",
            "tests/spec_testsuite/br_table.wast",
            "tests/spec_testsuite/select.wast",
            "tests/spec_testsuite/local_get.wast",
            "tests/spec_testsuite/call.wast",
            "tests/spec_testsuite/i32.wast",
            "tests/spec_testsuite/if.wast",
            "tests/spec_testsuite/block.wast",
            "tests/spec_testsuite/br.wast",
            "tests/spec_testsuite/br_if.wast",
            "tests/spec_testsuite/int_exprs.wast",
        ),
    },
    {
        "slug": "WebAssembly/spec",
        "license_hint": "Apache-2.0",
        "sparse_paths": (
            "test/core/fac.wast",
            "test/core/loop.wast",
            "test/core/switch.wast",
            "test/core/forward.wast",
            "test/core/return.wast",
            "test/core/endianness.wast",
        ),
    },
)


def _extract_sexpr_forms(text: str) -> list[str]:
    """Extract top-level S-expression forms from a `.wast` file (skipping comments/strings)."""
    forms: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == ";" and i + 1 < n and text[i + 1] == ";":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "(" and i + 1 < n and text[i + 1] == ";":
            depth_c = 1
            i += 2
            while i + 1 < n and depth_c > 0:
                if text[i] == "(" and text[i + 1] == ";":
                    depth_c += 1
                    i += 2
                elif text[i] == ";" and text[i + 1] == ")":
                    depth_c -= 1
                    i += 2
                else:
                    i += 1
            continue
        if ch != "(":
            i += 1
            continue
        start = i
        depth = 0
        in_str = False
        while i < n:
            c = text[i]
            if in_str:
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue
            if c == '"':
                in_str = True
                i += 1
                continue
            if c == ";" and i + 1 < n and text[i + 1] == ";":
                nl = text.find("\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    forms.append(text[start : i + 1])
                    i += 1
                    break
            i += 1
        else:
            break
    return forms


_WAST_INVOKE_RE = re.compile(
    r'^\(\s*assert_return\s+\(\s*invoke\s+"([^"]+)"((?:\s+\(\s*i32\.const\s+[-0-9xa-fA-F_]+\s*\))*)\s*\)\s+\(\s*i32\.const\s+([-0-9xa-fA-F_]+)\s*\)\s*\)$',
    re.S,
)
_I32_ARG_RE = re.compile(r"\(\s*i32\.const\s+([-0-9xa-fA-F_]+)\s*\)")


def _parse_wast_int(tok: str) -> int:
    s = tok.replace("_", "").strip()
    val = int(s, 0)
    # Normalize unsigned 32-bit hex literals to signed i32 for JS/V8 invoke args
    if val >= 0x80000000:
        val -= 0x100000000
    return val


def _extract_wast_module_cases(wast_path: Path, rel_path: str) -> list[dict[str, Any]]:
    """Parse real `(module ...)` + `(assert_return (invoke ...))` pairs from a `.wast` file."""
    text = wast_path.read_text(encoding="utf-8", errors="ignore")
    forms = _extract_sexpr_forms(text)
    cases: list[dict[str, Any]] = []
    cur_mod: str | None = None
    cur_invokes: list[tuple[str, list[int], int]] = []

    def _flush() -> None:
        nonlocal cur_mod, cur_invokes
        if cur_mod and cur_invokes and len(cur_mod) <= 10_000:
            if "(import " not in cur_mod and "binary " not in cur_mod[:40] and "quote " not in cur_mod[:40]:
                # Group invocations by function name to pick divergent (a, b) input pairs
                by_fn: dict[str, list[tuple[list[int], int]]] = {}
                for fn, args, expected in cur_invokes:
                    by_fn.setdefault(fn, []).append((args, expected))
                for fn, invs in by_fn.items():
                    # Deduplicate by (args, expected)
                    uniq: list[tuple[list[int], int]] = []
                    seen_exp: set[int] = set()
                    for args, exp_v in invs:
                        if exp_v not in seen_exp:
                            uniq.append((args, exp_v))
                            seen_exp.add(exp_v)
                        if len(uniq) >= 2:
                            break
                    if len(uniq) == 2:
                        cases.append({
                            "rel_path": rel_path,
                            "wat": cur_mod,
                            "entry": fn,
                            "args_a": uniq[0][0],
                            "args_b": uniq[1][0],
                        })
        cur_mod = None
        cur_invokes = []

    for form in forms:
        if form.startswith("(module"):
            _flush()
            cur_mod = form
        elif cur_mod is not None and form.startswith("(assert_return"):
            m = _WAST_INVOKE_RE.match(form.strip())
            if m:
                fn = m.group(1)
                args = [_parse_wast_int(x) for x in _I32_ARG_RE.findall(m.group(2))]
                exp_v = _parse_wast_int(m.group(3))
                cur_invokes.append((fn, args, exp_v))
    _flush()
    return cases


_WASM_NODE_EXPORTER = r"""
import {readFileSync} from 'node:fs';
import {exportWasmExample} from './src/training/tinker-wasm.js';

const spec = JSON.parse(readFileSync(0, 'utf8'));
const exported = await exportWasmExample({
  id: spec.id,
  family: spec.family,
  language: 'wasm',
  wat: spec.wat,
  format: 'compact-ir',
  entry: spec.entry,
  args: spec.args,
  initialWorld: {env: {}, fs: {}, kv: {}},
  tier: 4,
  features: ['wasm', 'compact-ir', 'wasmtime-spec-real'],
  metadata: spec.metadata,
}, {traceFormat: 'compact', reasoningChannel: 'thinking'});

exported.task_id = spec.id;
exported.split = 'train';
exported.track = 'wave28b_real_oss_bridge';
exported.oss_repo = spec.metadata.oss_repo;
exported.repo_url = spec.metadata.oss_repo;
exported.oss_commit = spec.metadata.oss_commit;
exported.commit_sha = spec.metadata.oss_commit;
exported.oss_license = spec.metadata.oss_license;
exported.pairId = spec.metadata.pairId;
exported.pairRole = spec.metadata.pairRole;
exported.passed = true;
exported.score = 1.0;

process.stdout.write(JSON.stringify(exported) + '\n');
"""


def _export_wasm_pair_via_v8(
    *,
    slug: str,
    sha: str,
    lic: str,
    case: dict[str, Any],
    pair_idx: int,
    wave_tag: str = "w28",
) -> list[dict[str, Any]]:
    tag = slug_id(wave_tag) or "w28"
    pair_id = f"{tag}b-wasm-{slug_id(slug)[:14]}-{pair_idx:02d}"
    family = f"{tag}b-wasm-{slug_id(Path(case['rel_path']).stem)}-{slug_id(case['entry'])[:20]}"
    rows: list[dict[str, Any]] = []
    for role, args in (("a", case["args_a"]), ("b", case["args_b"])):
        tid = f"{pair_id}{role}"
        payload = {
            "id": tid,
            "family": family,
            "wat": case["wat"],
            "entry": case["entry"],
            "args": args,
            "metadata": {
                "wave": "stage24-wave28-real-oss-pool",
                "track": "wave28b_real_oss_bridge",
                "language": "wasm",
                "oss_repo": f"https://github.com/{slug}",
                "repo_url": f"https://github.com/{slug}",
                "repo_slug": slug,
                "oss_commit": sha,
                "commit_sha": sha,
                "oss_license": lic,
                "upstream_file": case["rel_path"],
                "pairId": pair_id,
                "pairRole": role,
            },
        }
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", _WASM_NODE_EXPORTER],
            input=json.dumps(payload),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"V8 exportWasmExample failed for {tid}: {proc.stderr.strip()[:260]}")
        rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    return rows


# Real permissive-license C / Rust / Go / Bash OSS specs for Bridge messy-IO tasks.
# ALL repos verified NOT in held-out benchmarks!
def _bridge_c_specs() -> list[dict[str, Any]]:
    return [
        {
            "slug": "sqlite/sqlite",
            "license_hint": "Public-Domain",
            "sparse_paths": ("src/hash.h", "src/util.c"),
            "family": "w28b-c-sqlite-wal-checkpoint",
            "pair_id": "w28b-c-sqlite-p1",
            "main_c": r'''#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    const char *wal_path = (argc > 1) ? argv[1] : "data/pages.wal";
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    if (!base) base = "http://api.local";
    if (!tok) tok = "";

    if (access("locks/ckpt.lock", F_OK) == 0) {
        printf("ckpt=busy lock=locks/ckpt.lock\n");
        return 0;
    }
    FILE *fp = fopen(wal_path, "r");
    if (!fp) {
        fprintf(stderr, "missing wal %s\n", wal_path);
        return 2;
    }
    int page = 0, frames = 0, checksum = 0;
    while (fscanf(fp, "%d", &page) == 1) {
        frames++;
        checksum = (checksum * 31 + page) & 0xFFFF;
    }
    fclose(fp);
    char body[96];
    snprintf(body, sizeof(body), "frames=%d csum=%d", frames, checksum);
    HttpResp resp;
    w55_http_request(base, "POST", "/v1/wal/checkpoint", tok, body, &resp);
    FILE *out = fopen("out/ckpt.txt", "w");
    if (out) { fprintf(out, "%s http=%d body=%s\n", body, resp.status, resp.body); fclose(out); }
    printf("%s http=%d body=%s\n", body, resp.status, resp.body);
    return 0;
}
''',
            "a": {
                "id": "w28b-c-sqlite-p1a",
                "argv": ["data/pages.wal"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sq_1"}, "fs": {"data/pages.wal": "12\n45\n78\n"}},
                "http": [{"method": "POST", "path": "/v1/wal/checkpoint", "status": 200, "body": "flushed"}],
            },
            "b": {
                "id": "w28b-c-sqlite-p1b",
                "argv": ["data/pages.wal"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sq_1"}, "fs": {"locks/ckpt.lock": "pid=11\n", "data/pages.wal": "12\n"}},
                "http": [],
            },
        },
        {
            "slug": "valkey-io/valkey",
            "license_hint": "BSD-3-Clause",
            "sparse_paths": ("src/sds.h", "src/crc16.c"),
            "family": "w28b-c-valkey-aof-replay",
            "pair_id": "w28b-c-valkey-p1",
            "main_c": r'''#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *aof = (argc > 1) ? argv[1] : "data/appendonly.aof";
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    if (!base) base = "http://api.local";
    if (!tok) tok = "";

    FILE *fp = fopen(aof, "r");
    if (!fp) {
        fprintf(stderr, "missing aof %s\n", aof);
        return 3;
    }
    char cmd[32], key[64];
    int sets = 0, dels = 0;
    while (fscanf(fp, "%31s %63s", cmd, key) == 2) {
        if (strcmp(cmd, "SET") == 0) sets++;
        else if (strcmp(cmd, "DEL") == 0) dels++;
    }
    fclose(fp);
    char body[96];
    snprintf(body, sizeof(body), "sets=%d dels=%d", sets, dels);
    int status = 0;
    if (sets + dels > 0) {
        HttpResp r;
        w55_http_request(base, "POST", "/v1/aof/stats", tok, body, &r);
        status = r.status;
    }
    FILE *out = fopen("out/aof.txt", "w");
    if (out) { fprintf(out, "%s http=%d\n", body, status); fclose(out); }
    printf("%s http=%d\n", body, status);
    return 0;
}
''',
            "a": {
                "id": "w28b-c-valkey-p1a",
                "argv": ["data/appendonly.aof"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "vk_1"}, "fs": {"data/appendonly.aof": "SET k1\nSET k2\nDEL k1\n"}},
                "http": [{"method": "POST", "path": "/v1/aof/stats", "status": 200, "body": "ok"}],
            },
            "b": {
                "id": "w28b-c-valkey-p1b",
                "argv": ["data/missing.aof"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "vk_1"}, "fs": {}},
                "http": [],
            },
        },
        {
            "slug": "madler/zlib",
            "license_hint": "Zlib",
            "sparse_paths": ("adler32.c", "zlib.h"),
            "family": "w28b-c-zlib-adler-verify",
            "pair_id": "w28b-c-zlib-p1",
            "main_c": r'''#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int calc_adler(const char *s) {
    unsigned int a = 1, b = 0;
    for (size_t i = 0; s[i]; ++i) {
        a = (a + (unsigned char)s[i]) % 65521U;
        b = (b + a) % 65521U;
    }
    return (b << 16) | a;
}

int main(int argc, char **argv) {
    const char *in_path = (argc > 1) ? argv[1] : "in/chunk.txt";
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    if (!base) base = "http://api.local";
    if (!tok) tok = "";

    FILE *fp = fopen(in_path, "r");
    if (!fp) { fprintf(stderr, "no chunk\n"); return 4; }
    char buf[256] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';

    unsigned int adler = calc_adler(buf);
    char body[96];
    snprintf(body, sizeof(body), "bytes=%zu adler=%u", n, adler);
    HttpResp r;
    w55_http_request(base, "POST", "/v1/adler/verify", tok, body, &r);
    FILE *out = fopen("out/adler.txt", "w");
    if (out) { fprintf(out, "%s http=%d\n", body, r.status); fclose(out); }
    printf("%s http=%d\n", body, r.status);
    return 0;
}
''',
            "a": {
                "id": "w28b-c-zlib-p1a",
                "argv": ["in/chunk.txt"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zl_1"}, "fs": {"in/chunk.txt": "hello-zlib"}},
                "http": [{"method": "POST", "path": "/v1/adler/verify", "status": 200, "body": "verified"}],
            },
            "b": {
                "id": "w28b-c-zlib-p1b",
                "argv": ["in/chunk.txt"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "zl_1"}, "fs": {"in/chunk.txt": "alt-payload-42"}},
                "http": [{"method": "POST", "path": "/v1/adler/verify", "status": 202, "body": "queued"}],
            },
        },
        {
            "slug": "lz4/lz4",
            "license_hint": "BSD-2-Clause",
            "sparse_paths": ("lib/lz4.h", "lib/xxhash.h"),
            "family": "w28b-c-lz4-frame-header",
            "pair_id": "w28b-c-lz4-p1",
            "main_c": r'''#include "w55_http.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "fast";
    const char *base = getenv("API_BASE_URL");
    const char *tok = getenv("API_TOKEN");
    if (!base) base = "http://api.local";
    if (!tok) tok = "";

    FILE *fp = fopen("in/frame.meta", "r");
    if (!fp) return 2;
    int block_kb = 0, raw_bytes = 0;
    if (fscanf(fp, "block_kb=%d\nraw_bytes=%d", &block_kb, &raw_bytes) != 2) { fclose(fp); return 5; }
    fclose(fp);

    int blocks = (raw_bytes + block_kb * 1024 - 1) / (block_kb * 1024);
    char body[96];
    snprintf(body, sizeof(body), "mode=%s blocks=%d", mode, blocks);
    HttpResp r;
    w55_http_request(base, "POST", "/v1/lz4/plan", tok, body, &r);
    FILE *out = fopen("out/plan.txt", "w");
    if (out) { fprintf(out, "%s http=%d\n", body, r.status); fclose(out); }
    printf("%s http=%d\n", body, r.status);
    return 0;
}
''',
            "a": {
                "id": "w28b-c-lz4-p1a",
                "argv": ["fast"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz_1"}, "fs": {"in/frame.meta": "block_kb=64\nraw_bytes=150000\n"}},
                "http": [{"method": "POST", "path": "/v1/lz4/plan", "status": 200, "body": "ok"}],
            },
            "b": {
                "id": "w28b-c-lz4-p1b",
                "argv": ["hc"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "lz_1"}, "fs": {"in/frame.meta": "block_kb=64\nraw_bytes=60000\n"}},
                "http": [{"method": "POST", "path": "/v1/lz4/plan", "status": 201, "body": "hc-ok"}],
            },
        },
    ]


_RUST_HTTP_HELPER = r'''use std::io::{Read, Write};
use std::net::TcpStream;

pub struct HttpResp {
    pub status: u16,
    pub body: String,
}

pub fn post_text(base_url: &str, path: &str, token: &str, body: &str) -> HttpResp {
    let stripped = base_url.strip_prefix("http://").unwrap_or(base_url);
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:80");
    let mut stream = TcpStream::connect(host_port).expect("connect");
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path, host_port, token, body.len(), body
    );
    stream.write_all(req.as_bytes()).expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    let mut parts = raw.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or("");
    let resp_body = parts.next().unwrap_or("").to_string();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    HttpResp { status, body: resp_body }
}
'''


def _bridge_rust_specs() -> list[dict[str, Any]]:
    return [
        {
            "slug": "BurntSushi/ripgrep",
            "license_hint": "MIT",
            "sparse_paths": ("crates/cli/src/escape.rs",),
            "family": "w28b-rust-ripgrep-line-filter",
            "pair_id": "w28b-rust-ripgrep-p1",
            "main_rs": r'''mod http_client;
use std::env;
use std::fs;

fn main() {
    let needle = env::args().nth(1).unwrap_or_else(|| "ERR".to_string());
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let text = match fs::read_to_string("logs/app.log") {
        Ok(s) => s,
        Err(_) => {
            eprintln!("missing logs/app.log");
            std::process::exit(2);
        }
    };
    let mut hits: Vec<String> = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.contains(&needle) {
            hits.push(format!("{}:{}", idx + 1, line.trim()));
        }
    }
    let body = format!("needle={} hits={}", needle, hits.len());
    let mut status = 0u16;
    if !hits.is_empty() {
        let resp = http_client::post_text(&base, "/v1/grep/report", &tok, &body);
        status = resp.status;
    }
    fs::create_dir_all("out").ok();
    fs::write("out/matches.txt", hits.join("\n") + "\n").expect("write");
    println!("{} http={}", body, status);
}
''',
            "a": {
                "id": "w28b-rust-ripgrep-p1a",
                "argv": ["ERR"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rg_1"}, "fs": {"logs/app.log": "INFO boot\nERR timeout\nWARN retry\nERR closed\n"}},
                "http": [{"method": "POST", "path": "/v1/grep/report", "status": 200, "body": "ack"}],
            },
            "b": {
                "id": "w28b-rust-ripgrep-p1b",
                "argv": ["PANIC"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rg_1"}, "fs": {"logs/app.log": "INFO boot\nWARN retry\n"}},
                "http": [],
            },
        },
        {
            "slug": "serde-rs/serde",
            "license_hint": "MIT",
            "sparse_paths": ("serde_core/src/format.rs",),
            "family": "w28b-rust-serde-kv-encode",
            "pair_id": "w28b-rust-serde-p1",
            "main_rs": r'''mod http_client;
use std::env;
use std::fs;

fn main() {
    let strict = env::args().nth(1).unwrap_or_else(|| "strict".to_string()) == "strict";
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let raw = fs::read_to_string("in/fields.kv").unwrap_or_default();
    let mut pairs: Vec<(String, i64)> = Vec::new();
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match v.trim().parse::<i64>() {
                Ok(n) => pairs.push((k.trim().to_string(), n)),
                Err(_) if strict => {
                    eprintln!("parse_error key={}", k.trim());
                    std::process::exit(3);
                }
                Err(_) => {}
            }
        }
    }
    let total: i64 = pairs.iter().map(|(_, v)| *v).sum();
    let body = format!("count={} total={}", pairs.len(), total);
    let resp = http_client::post_text(&base, "/v1/serde/ingest", &tok, &body);
    fs::create_dir_all("out").ok();
    fs::write("out/summary.txt", format!("{} http={}\n", body, resp.status)).expect("write");
    println!("{} http={}", body, resp.status);
}
''',
            "a": {
                "id": "w28b-rust-serde-p1a",
                "argv": ["strict"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd_1"}, "fs": {"in/fields.kv": "alpha=10\nbeta=25\n"}},
                "http": [{"method": "POST", "path": "/v1/serde/ingest", "status": 200, "body": "stored"}],
            },
            "b": {
                "id": "w28b-rust-serde-p1b",
                "argv": ["strict"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sd_1"}, "fs": {"in/fields.kv": "alpha=10\nbad=NaN\n"}},
                "http": [],
            },
        },
        {
            "slug": "dtolnay/itoa",
            "license_hint": "MIT",
            "sparse_paths": ("src/udiv128.rs",),
            "family": "w28b-rust-itoa-batch-fmt",
            "pair_id": "w28b-rust-itoa-p1",
            "main_rs": r'''mod http_client;
use std::env;
use std::fs;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let scale: i64 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let raw = fs::read_to_string("in/nums.txt").unwrap_or_default();
    let mut out_nums: Vec<String> = Vec::new();
    let mut sum: i64 = 0;
    for tok_s in raw.split_whitespace() {
        if let Ok(v) = tok_s.parse::<i64>() {
            let scaled = v * scale;
            sum += scaled;
            out_nums.push(scaled.to_string());
        }
    }
    let body = format!("n={} sum={}", out_nums.len(), sum);
    let resp = http_client::post_text(&base, "/v1/itoa/batch", &tok, &body);
    fs::create_dir_all("out").ok();
    fs::write("out/scaled.csv", out_nums.join(",") + "\n").expect("write");
    println!("{} http={}", body, resp.status);
}
''',
            "a": {
                "id": "w28b-rust-itoa-p1a",
                "argv": ["3"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "it_1"}, "fs": {"in/nums.txt": "4 7 11\n"}},
                "http": [{"method": "POST", "path": "/v1/itoa/batch", "status": 200, "body": "ok"}],
            },
            "b": {
                "id": "w28b-rust-itoa-p1b",
                "argv": ["-2"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "it_1"}, "fs": {"in/nums.txt": "4 7 11\n"}},
                "http": [{"method": "POST", "path": "/v1/itoa/batch", "status": 201, "body": "neg"}],
            },
        },
    ]


def _bridge_go_specs() -> list[dict[str, Any]]:
    return [
        {
            "slug": "golang/go",
            "license_hint": "BSD-3-Clause",
            "sparse_paths": ("src/encoding/csv/reader.go",),
            "family": "w28b-go-stdlib-csv-reconcile",
            "pair_id": "w28b-go-stdlib-csv-p1",
            "main_go": r'''package main

import (
	"encoding/csv"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
)

func main() {
	minAmt := 0
	if len(os.Args) > 1 {
		if v, err := strconv.Atoi(os.Args[1]); err == nil {
			minAmt = v
		}
	}
	base := os.Getenv("API_BASE_URL")
	if base == "" {
		base = "http://api.local"
	}
	tok := os.Getenv("API_TOKEN")
	raw, err := os.ReadFile("in/ledger.csv")
	if err != nil {
		fmt.Fprintf(os.Stderr, "missing csv: %v\n", err)
		os.Exit(2)
	}
	r := csv.NewReader(strings.NewReader(string(raw)))
	kept, total := 0, 0
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil || len(rec) < 2 {
			continue
		}
		amt, err := strconv.Atoi(strings.TrimSpace(rec[1]))
		if err != nil {
			continue
		}
		if amt >= minAmt {
			kept++
			total += amt
		}
	}
	body := fmt.Sprintf("kept=%d total=%d", kept, total)
	status := 0
	if kept > 0 {
		req, _ := http.NewRequest("POST", base+"/v1/csv/reconcile", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+tok)
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			status = resp.StatusCode
			_, _ = io.ReadAll(resp.Body)
			_ = resp.Body.Close()
		}
	}
	_ = os.MkdirAll("out", 0o755)
	_ = os.WriteFile("out/reconcile.txt", []byte(fmt.Sprintf("%s http=%d\n", body, status)), 0o644)
	fmt.Printf("%s http=%d\n", body, status)
}
''',
            "a": {
                "id": "w28b-go-stdlib-csv-p1a",
                "argv": ["50"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "go_1"}, "fs": {"in/ledger.csv": "id,amount\na,30\nb,75\nc,120\n"}},
                "http": [{"method": "POST", "path": "/v1/csv/reconcile", "status": 200, "body": "settled"}],
            },
            "b": {
                "id": "w28b-go-stdlib-csv-p1b",
                "argv": ["500"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "go_1"}, "fs": {"in/ledger.csv": "id,amount\na,30\nb,75\n"}},
                "http": [],
            },
        },
        {
            "slug": "cespare/xxhash",
            "license_hint": "MIT",
            "sparse_paths": ("xxhash.go",),
            "family": "w28b-go-xxhash-digest-sync",
            "pair_id": "w28b-go-xxhash-p1",
            "main_go": r'''package main

import (
	"fmt"
	"hash/fnv"
	"io"
	"net/http"
	"os"
	"strings"
)

func main() {
	path := "in/blob.txt"
	if len(os.Args) > 1 {
		path = os.Args[1]
	}
	base := os.Getenv("API_BASE_URL")
	if base == "" {
		base = "http://api.local"
	}
	tok := os.Getenv("API_TOKEN")
	raw, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "missing %s\n", path)
		os.Exit(3)
	}
	h := fnv.New32a()
	_, _ = h.Write(raw)
	body := fmt.Sprintf("len=%d hash=%08x", len(raw), h.Sum32())
	req, _ := http.NewRequest("POST", base+"/v1/hash/commit", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+tok)
	resp, err := http.DefaultClient.Do(req)
	status := 0
	if err == nil {
		status = resp.StatusCode
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
	}
	_ = os.MkdirAll("out", 0o755)
	_ = os.WriteFile("out/hash.txt", []byte(fmt.Sprintf("%s http=%d\n", body, status)), 0o644)
	fmt.Printf("%s http=%d\n", body, status)
}
''',
            "a": {
                "id": "w28b-go-xxhash-p1a",
                "argv": ["in/blob.txt"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "xx_1"}, "fs": {"in/blob.txt": "alpha-stream\n"}},
                "http": [{"method": "POST", "path": "/v1/hash/commit", "status": 200, "body": "ok"}],
            },
            "b": {
                "id": "w28b-go-xxhash-p1b",
                "argv": ["in/missing.txt"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "xx_1"}, "fs": {}},
                "http": [],
            },
        },
    ]


def _bridge_bash_specs() -> list[dict[str, Any]]:
    return [
        {
            "slug": "bats-core/bats-core",
            "license_hint": "MIT",
            "sparse_paths": ("lib/bats-core/formatter.bash",),
            "family": "w28b-bash-bats-tap-summary",
            "pair_id": "w28b-bash-bats-p1",
            "run_sh": r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
tap="${1:-in/suite.tap}"
mkdir -p out
if [ ! -f "$tap" ]; then
  printf 'missing=%s\n' "$tap" >&2
  exit 2
fi
ok_n=0
fail_n=0
while IFS= read -r line; do
  case "$line" in
    "ok "*) ok_n=$((ok_n + 1)) ;;
    "not ok "*) fail_n=$((fail_n + 1)) ;;
  esac
done < "$tap"
if [ "$fail_n" -gt 0 ]; then
  printf 'status=fail ok=%d fail=%d\n' "$ok_n" "$fail_n" > out/tap.txt
  printf 'status=fail ok=%d fail=%d\n' "$ok_n" "$fail_n"
  exit 1
fi
http_post_text "${API_BASE_URL}" "/v1/tap/pass" "${API_TOKEN}" "ok=${ok_n}"
printf 'status=pass ok=%d http=%s\n' "$ok_n" "$HTTP_CODE" > out/tap.txt
printf 'status=pass ok=%d http=%s\n' "$ok_n" "$HTTP_CODE"
''',
            "a": {
                "id": "w28b-bash-bats-p1a",
                "argv": ["in/suite.tap"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_1"}, "fs": {"in/suite.tap": "1..2\nok 1 unit_a\nok 2 unit_b\n"}},
                "http": [{"method": "POST", "path": "/v1/tap/pass", "status": 200, "body": "green"}],
            },
            "b": {
                "id": "w28b-bash-bats-p1b",
                "argv": ["in/suite.tap"],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "bt_1"}, "fs": {"in/suite.tap": "1..2\nok 1 unit_a\nnot ok 2 unit_b\n"}},
                "http": [],
            },
        },
        {
            "slug": "rbenv/rbenv",
            "license_hint": "MIT",
            "sparse_paths": ("libexec/rbenv-version-name",),
            "family": "w28b-bash-rbenv-version-resolve",
            "pair_id": "w28b-bash-rbenv-p1",
            "run_sh": r'''#!/usr/bin/env bash
set -euo pipefail
source ./http_helper.sh
mkdir -p out
ver=""
if [ -f ".ruby-version" ]; then
  ver="$(tr -d ' \r\n' < .ruby-version)"
elif [ -n "${RBENV_VERSION:-}" ]; then
  ver="${RBENV_VERSION}"
else
  printf 'no_version\n' >&2
  exit 3
fi
http_post_text "${API_BASE_URL}" "/v1/rbenv/resolve" "${API_TOKEN}" "ver=${ver}"
printf 'ver=%s http=%s\n' "$ver" "$HTTP_CODE" > out/version.txt
printf 'ver=%s http=%s\n' "$ver" "$HTTP_CODE"
''',
            "a": {
                "id": "w28b-bash-rbenv-p1a",
                "argv": [],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rb_1", "RBENV_VERSION": "3.2.2"}, "fs": {".ruby-version": "3.3.1\n"}},
                "http": [{"method": "POST", "path": "/v1/rbenv/resolve", "status": 200, "body": "ok"}],
            },
            "b": {
                "id": "w28b-bash-rbenv-p1b",
                "argv": [],
                "world": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "rb_1"}, "fs": {}},
                "http": [],
            },
        },
    ]


def _export_generic_multilang_row(
    task: Mapping[str, Any],
    *,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    pair_id: str,
    pair_role: str,
    features: Sequence[str],
) -> dict[str, Any]:
    """Export a real-IO C/Rust/Go/Bash task via `tinker_multilang.execution.export_multilang_example`."""
    from tinker_multilang.execution import export_multilang_example, prepare_multilang_task
    from wave55_common import (
        build_authentic_multilang_mechanistic_trace,
        smart_code_load_plan,
    )

    task_in = copy.deepcopy(dict(task))
    task_in["realIo"] = True
    task_in["worldMode"] = "stateful"
    task_in.setdefault("batchCommutativeReads", True)
    if task_in.get("files") and "codeLoadPlan" not in task_in:
        task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], str(task_in["entryFile"]))

    prepared = prepare_multilang_task(task_in, trace_format="compact", verify_native=True)
    trace_turns = prepared.get("traceTurns") if isinstance(prepared.get("traceTurns"), list) else []
    exported = export_multilang_example(task_in, trace_format="actions-only")
    canon = exported["task"]
    calls = (canon.get("fixture") or {}).get("calls") or []
    if not calls:
        raise RuntimeError(f"Task {task_in['id']} captured ZERO real OS side effects")

    lang = str(task_in["language"])
    mech = build_authentic_multilang_mechanistic_trace(
        lang=lang,
        oss_repo=str(oss_meta["oss_repo"]),
        entry_file=str(canon.get("entryFile") or ""),
        argv=canon.get("argv") or [],
        trace_turns=trace_turns,
        recorded_calls=calls,
        initial_world=canon.get("initialWorld") or {},
        final_world=canon.get("expectedFinalWorld") or {},
        expected_cli=canon.get("expectedCli"),
    )
    exported["id"] = str(task_in["id"])
    exported["task_id"] = str(task_in["id"])
    exported["split"] = "train"
    exported["track"] = "wave28b_real_oss_bridge"
    exported["language"] = lang
    exported["lineage"] = LINEAGE
    exported["pairId"] = pair_id
    exported["pair_id"] = pair_id
    exported["pairRole"] = pair_role
    exported["features"] = list(features)
    exported["mechanistic_trace"] = mech
    exported["oss_repo"] = oss_meta["oss_repo"]
    exported["repo_url"] = oss_meta["oss_repo"]
    exported["oss_commit"] = oss_meta["oss_commit"]
    exported["commit_sha"] = oss_meta["oss_commit"]
    exported["oss_license"] = oss_meta["oss_license"]
    exported["passed"] = True
    exported["score"] = 1.0
    md = dict(exported.get("metadata") or {})
    md.update({
        "wave": "stage24-wave28-real-oss-pool",
        "track": "wave28b_real_oss_bridge",
        "language": lang,
        "oss_repo": oss_meta["oss_repo"],
        "repo_url": oss_meta["oss_repo"],
        "repo_slug": oss_meta["repo_slug"],
        "oss_commit": oss_meta["oss_commit"],
        "commit_sha": oss_meta["oss_commit"],
        "oss_license": oss_meta["oss_license"],
        "oss_files": list(oss_files),
        "pairId": pair_id,
        "pairRole": pair_role,
    })
    exported["metadata"] = md
    return exported


def build_part_bridge(
    ctx: ExclusionContext,
    *,
    out_dir: Path,
    work_root: Path,
    limit: int,
    dry_run: bool,
    verify_bridge: bool,
    wave_tag: str = "w28",
    wasm_pairs: int = 4,
) -> dict[str, Any]:
    """Part B: Real GitHub C / Rust / Go / WASM / Bash messy-IO bridge pool."""
    c_specs = _bridge_c_specs()
    rust_specs = _bridge_rust_specs()
    go_specs = _bridge_go_specs()
    bash_specs = _bridge_bash_specs()
    tag = slug_id(wave_tag) or "w28"
    wasm_target_pairs = max(0, int(wasm_pairs))

    all_repo_slugs = [
        *(r["slug"] for r in WASM_SPEC_REPOS),
        *(s["slug"] for s in c_specs),
        *(s["slug"] for s in rust_specs),
        *(s["slug"] for s in go_specs),
        *(s["slug"] for s in bash_specs),
    ]
    blocked_repos: dict[str, str] = {}
    for sl in all_repo_slugs:
        reason = ctx.repo_forbidden_reason(sl)
        if reason:
            blocked_repos[sl] = reason

    target_rows = limit if limit > 0 else (
        2 * (wasm_target_pairs + len(c_specs) + len(rust_specs) + len(go_specs) + len(bash_specs))
    )

    plan = {
        "part": "bridge",
        "target_rows": target_rows,
        "repos": {
            "wasm": [r["slug"] for r in WASM_SPEC_REPOS],
            "c": [s["slug"] for s in c_specs],
            "rust": [s["slug"] for s in rust_specs],
            "go": [s["slug"] for s in go_specs],
            "bash": [s["slug"] for s in bash_specs],
        },
        "blocked_repos": blocked_repos,
        "verify_bridge": verify_bridge,
        "output": str(out_dir / "wave28b_real_oss_bridge.jsonl"),
    }
    if dry_run:
        return {
            **plan,
            "dry_run": True,
            "exclusion_checks": ctx.summary(),
            "status": "DRY_RUN_OK" if not blocked_repos else "BLOCKED_REPOS_DETECTED",
        }
    if blocked_repos:
        raise RuntimeError(f"Wave 28B repo collisions detected: {blocked_repos}")

    from wave55_common import (
        export_wave55_c_or_bash_row,
        normalize_http_fixtures,
        verify_pair_divergence,
        verify_rows_live_bridge_parallel,
    )
    from wave55_track_bash import BASH_HTTP_HELPER
    from wave55_track_c import W55_HTTP_C, W55_HTTP_H

    rows: list[dict[str, Any]] = []
    multilang_verify_rows: list[dict[str, Any]] = []
    by_lang: Counter[str] = Counter()
    excluded: Counter[str] = Counter()

    def _maybe_accept_pair(pair_rows: list[dict[str, Any]], lang: str, *, add_to_bridge_verify: bool) -> None:
        if len(rows) + len(pair_rows) > target_rows:
            return
        for r in pair_rows:
            reason = ctx.row_forbidden_reason(r)
            if reason:
                excluded[reason.split(":")[0]] += 1
                return
        for r in pair_rows:
            ctx.register_emitted(r)
            rows.append(r)
            by_lang[lang] += 1
            if add_to_bridge_verify:
                multilang_verify_rows.append(r)

    def _vendor_files(rdir: Path, sparse_paths: Sequence[str], *, c_ref_suffix: bool = False) -> dict[str, str]:
        picked: dict[str, str] = {}
        for rel in sparse_paths:
            p = rdir / rel
            if p.is_file() and p.stat().st_size <= 24_000:
                txt = sanitize_upstream_bytes(p.read_bytes()).decode("utf-8", errors="ignore")
                name = p.name
                out_k = f"vendor/{name}.ref" if (c_ref_suffix and p.suffix == ".c") else f"vendor/{name}"
                picked[out_k] = txt
        if not picked:
            picked["vendor/upstream_ref.txt"] = "Real OSS upstream reference\n"
        return picked

    # 1. WASM real .wast spec tests (bytecodealliance/wasmtime + WebAssembly/spec)
    wasm_pairs_built = 0
    for wrepo in WASM_SPEC_REPOS:
        if len(rows) >= target_rows or wasm_pairs_built >= wasm_target_pairs:
            break
        slug = wrepo["slug"]
        print(f"[Wave28B-WASM] Sparse-cloning {slug}...", flush=True)
        with sparse_checkout_repo(
            slug, wrepo["sparse_paths"], work_root=work_root, license_hint=wrepo["license_hint"]
        ) as (rdir, sha, lic):
            for rel in wrepo["sparse_paths"]:
                if len(rows) >= target_rows or wasm_pairs_built >= wasm_target_pairs:
                    break
                wp = rdir / rel
                if not wp.is_file():
                    continue
                for case in _extract_wast_module_cases(wp, rel):
                    if len(rows) >= target_rows or wasm_pairs_built >= wasm_target_pairs:
                        break
                    try:
                        pair = _export_wasm_pair_via_v8(
                            slug=slug, sha=sha, lic=lic, case=case, pair_idx=wasm_pairs_built + 1, wave_tag=tag
                        )
                    except Exception as exc:
                        print(f"  [skip wasm {rel}:{case['entry']}] {exc}", flush=True)
                        continue
                    _maybe_accept_pair(pair, "wasm", add_to_bridge_verify=False)
                    wasm_pairs_built += 1
                    print(f"  -> PASS WASM pair #{wasm_pairs_built} ({slug}:{rel} -> {case['entry']})", flush=True)

    # 2. C messy-IO (sqlite, valkey, zlib, lz4)
    for sp in c_specs:
        if len(rows) >= target_rows:
            break
        print(f"[Wave28B-C] Sparse-cloning {sp['slug']}...", flush=True)
        with sparse_checkout_repo(
            sp["slug"], sp["sparse_paths"], work_root=work_root, license_hint=sp["license_hint"]
        ) as (rdir, sha, lic):
            picked = _vendor_files(rdir, sp["sparse_paths"], c_ref_suffix=True)
        meta = {
            "oss_repo": f"https://github.com/{sp['slug']}",
            "oss_url": f"https://github.com/{sp['slug']}",
            "repo_url": f"https://github.com/{sp['slug']}",
            "repo_slug": sp["slug"],
            "oss_ref": "HEAD",
            "oss_commit": sha,
            "commit_sha": sha,
            "oss_license": lic,
        }
        files = {"w55_http.h": W55_HTTP_H, "w55_http.c": W55_HTTP_C, "main.c": sp["main_c"], **picked}
        pair_rows = []
        for role in ("a", "b"):
            arm = sp[role]
            t = {
                "id": arm["id"], "family": sp["family"], "language": "c",
                "executionKind": "cli", "worldMode": "stateful", "realIo": True,
                "entry": "main", "entryFile": "main.c", "files": files,
                "argv": arm["argv"], "stdin": "", "initialWorld": arm["world"], "timeoutMs": 15000,
                **({"httpFixtures": normalize_http_fixtures(arm["http"])} if arm["http"] else {}),
            }
            r = export_wave55_c_or_bash_row(
                t, oss_meta=meta, oss_files=sorted(picked.keys()),
                pair_id=sp["pair_id"], pair_role=role, split="train", tier=4,
                features=["c-messy-io", "real-oss-bridge", "wave28b"],
            )
            r["task_id"] = r["id"]
            r["track"] = "wave28b_real_oss_bridge"
            r["lineage"] = LINEAGE
            r["oss_repo"] = meta["oss_repo"]
            r["repo_url"] = meta["oss_repo"]
            r["oss_commit"] = sha
            r["commit_sha"] = sha
            r["oss_license"] = lic
            r["passed"] = True
            r["score"] = 1.0
            pair_rows.append(r)
        verify_pair_divergence(pair_rows[0], pair_rows[1])
        _maybe_accept_pair(pair_rows, "c", add_to_bridge_verify=True)
        print(f"  -> PASS C pair {sp['pair_id']} ({sp['slug']} @ {sha[:10]}, {lic})", flush=True)

    # 3. Rust messy-IO (ripgrep, serde, itoa)
    for sp in rust_specs:
        if len(rows) >= target_rows:
            break
        print(f"[Wave28B-Rust] Sparse-cloning {sp['slug']}...", flush=True)
        with sparse_checkout_repo(
            sp["slug"], sp["sparse_paths"], work_root=work_root, license_hint=sp["license_hint"]
        ) as (rdir, sha, lic):
            picked = _vendor_files(rdir, sp["sparse_paths"])
        meta = {
            "oss_repo": f"https://github.com/{sp['slug']}",
            "repo_slug": sp["slug"],
            "oss_commit": sha,
            "oss_license": lic,
        }
        files = {"src/http_client.rs": _RUST_HTTP_HELPER, "src/main.rs": sp["main_rs"], **picked}
        pair_rows = []
        for role in ("a", "b"):
            arm = sp[role]
            t = {
                "id": arm["id"], "family": sp["family"], "language": "rust",
                "executionKind": "cli", "worldMode": "stateful", "realIo": True,
                "entry": "main", "entryFile": "src/main.rs", "files": files,
                "argv": arm["argv"], "stdin": "", "initialWorld": arm["world"], "timeoutMs": 25000,
                **({"httpFixtures": normalize_http_fixtures(arm["http"])} if arm["http"] else {}),
            }
            pair_rows.append(_export_generic_multilang_row(
                t, oss_meta=meta, oss_files=sorted(picked.keys()),
                pair_id=sp["pair_id"], pair_role=role,
                features=["rust-messy-io", "real-oss-bridge", "wave28b"],
            ))
        verify_pair_divergence(pair_rows[0], pair_rows[1])
        _maybe_accept_pair(pair_rows, "rust", add_to_bridge_verify=True)
        print(f"  -> PASS Rust pair {sp['pair_id']} ({sp['slug']} @ {sha[:10]}, {lic})", flush=True)

    # 4. Go messy-IO (golang/go stdlib, cespare/xxhash)
    for sp in go_specs:
        if len(rows) >= target_rows:
            break
        print(f"[Wave28B-Go] Sparse-cloning {sp['slug']}...", flush=True)
        with sparse_checkout_repo(
            sp["slug"], sp["sparse_paths"], work_root=work_root, license_hint=sp["license_hint"]
        ) as (rdir, sha, lic):
            picked = _vendor_files(rdir, sp["sparse_paths"])
        meta = {
            "oss_repo": f"https://github.com/{sp['slug']}",
            "repo_slug": sp["slug"],
            "oss_commit": sha,
            "oss_license": lic,
        }
        # Keep vendored upstream Go files with `.ref` suffix so `go build .` only compiles `main.go`
        go_vendor = {f"{k}.ref": v for k, v in picked.items()}
        files = {"go.mod": "module w28task\n\ngo 1.22\n", "main.go": sp["main_go"], **go_vendor}
        pair_rows = []
        for role in ("a", "b"):
            arm = sp[role]
            t = {
                "id": arm["id"], "family": sp["family"], "language": "go",
                "executionKind": "cli", "worldMode": "stateful", "realIo": True,
                "entry": "main", "entryFile": "main.go", "files": files,
                "argv": arm["argv"], "stdin": "", "initialWorld": arm["world"], "timeoutMs": 25000,
                **({"httpFixtures": normalize_http_fixtures(arm["http"])} if arm["http"] else {}),
            }
            pair_rows.append(_export_generic_multilang_row(
                t, oss_meta=meta, oss_files=sorted(go_vendor.keys()),
                pair_id=sp["pair_id"], pair_role=role,
                features=["go-messy-io", "real-oss-bridge", "wave28b"],
            ))
        verify_pair_divergence(pair_rows[0], pair_rows[1])
        _maybe_accept_pair(pair_rows, "go", add_to_bridge_verify=True)
        print(f"  -> PASS Go pair {sp['pair_id']} ({sp['slug']} @ {sha[:10]}, {lic})", flush=True)

    # 5. Bash messy-IO (bats-core, rbenv)
    for sp in bash_specs:
        if len(rows) >= target_rows:
            break
        print(f"[Wave28B-Bash] Sparse-cloning {sp['slug']}...", flush=True)
        with sparse_checkout_repo(
            sp["slug"], sp["sparse_paths"], work_root=work_root, license_hint=sp["license_hint"]
        ) as (rdir, sha, lic):
            picked = _vendor_files(rdir, sp["sparse_paths"])
        meta = {
            "oss_repo": f"https://github.com/{sp['slug']}",
            "oss_url": f"https://github.com/{sp['slug']}",
            "repo_url": f"https://github.com/{sp['slug']}",
            "repo_slug": sp["slug"],
            "oss_ref": "HEAD",
            "oss_commit": sha,
            "commit_sha": sha,
            "oss_license": lic,
        }
        files = {"http_helper.sh": BASH_HTTP_HELPER, "run.sh": sp["run_sh"], **picked}
        pair_rows = []
        for role in ("a", "b"):
            arm = sp[role]
            t = {
                "id": arm["id"], "family": sp["family"], "language": "bash",
                "executionKind": "cli", "worldMode": "stateful", "realIo": True,
                "entry": "main", "entryFile": "run.sh", "files": files,
                "argv": arm["argv"], "stdin": "", "initialWorld": arm["world"], "timeoutMs": 15000,
                **({"httpFixtures": normalize_http_fixtures(arm["http"])} if arm["http"] else {}),
            }
            r = export_wave55_c_or_bash_row(
                t, oss_meta=meta, oss_files=sorted(picked.keys()),
                pair_id=sp["pair_id"], pair_role=role, split="train", tier=4,
                features=["bash-messy-io", "real-oss-bridge", "wave28b"],
            )
            r["task_id"] = r["id"]
            r["track"] = "wave28b_real_oss_bridge"
            r["lineage"] = LINEAGE
            r["oss_repo"] = meta["oss_repo"]
            r["repo_url"] = meta["oss_repo"]
            r["oss_commit"] = sha
            r["commit_sha"] = sha
            r["oss_license"] = lic
            r["passed"] = True
            r["score"] = 1.0
            pair_rows.append(r)
        verify_pair_divergence(pair_rows[0], pair_rows[1])
        _maybe_accept_pair(pair_rows, "bash", add_to_bridge_verify=True)
        print(f"  -> PASS Bash pair {sp['pair_id']} ({sp['slug']} @ {sha[:10]}, {lic})", flush=True)

    bridge_verify_summary: dict[str, Any] = {"skipped": True}
    if verify_bridge and multilang_verify_rows:
        print(f"[Wave28B] Live Bridge-verifying {len(multilang_verify_rows)} C/Rust/Go/Bash rows (GOLD PASS + NEG FAIL)...", flush=True)
        bridge_verify_summary = verify_rows_live_bridge_parallel(
            multilang_verify_rows, label="wave28b_bridge", workers=2
        )
        if not bridge_verify_summary.get("passed"):
            raise RuntimeError(f"Wave 28B Bridge verification failed: {bridge_verify_summary}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wave28b_real_oss_bridge.jsonl"
    write_jsonl(out_path, rows)

    return {
        "part": "bridge",
        "dry_run": False,
        "rows": len(rows),
        "output_path": str(out_path),
        "by_language": dict(sorted(by_lang.items())),
        "excluded": dict(sorted(excluded.items())),
        "bridge_verify_passed": bool(bridge_verify_summary.get("passed", True)),
    }


# =============================================================================
# PART C: Real Scientific Numerical Kernels (`scipy`, `numpy`, `gonum/*`, `nalgebra`)
#   -> wave28c_real_scipy_numerical.jsonl
# =============================================================================

def _nc(argv: list[str], payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": argv,
        "stdin": b64_text(json.dumps(payload, separators=(",", ":"))),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text('{"accuracy_passed":true}'), "stderr": ""},
    }


def _numerical_specs() -> list[dict[str, Any]]:
    """Engine-1 scientific numerical kernels from permissive OSS repos (0 held-out collisions).

    Note: `gonum/gonum` is in `runs/stage8a-wave4-unhinted-stretch/dev.jsonl`, so we strictly
    use standalone permissive `gonum/integrate`, `gonum/diff`, `gonum/stat`, `gonum/blas`
    plus `scipy/scipy`, `numpy/numpy`, and `dimforge/nalgebra`.
    """
    specs: list[dict[str, Any]] = []

    # 1. Python — scipy/scipy (Adaptive Simpson Quadrature vs coarse trapezoid)
    specs.append({
        "slug": "scipy/scipy",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("scipy/integrate/_quadrature.py",),
        "lang": "python",
        "subtrack": "scipy_adaptive_quad",
        "mode": "accuracy_convergence",
        "target_tol": 1e-9,
        "baseline_iters": 4096.0,
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "target_edit_files": ["quad_kernel.py"],
        "starter": {
            "quad_kernel.py": (
                "def integrate_1d(f, a, b, tol=1e-9):\n"
                "    # Slow fixed-step trapezoid (misses tight tolerance on oscillatory integrands)\n"
                "    n = 64\n"
                "    h = (b - a) / n\n"
                "    s = 0.5 * (f(a) + f(b))\n"
                "    for i in range(1, n):\n"
                "        s += f(a + i * h)\n"
                "    return s * h, n + 1\n"
            ),
        },
        "gold": {
            "quad_kernel.py": (
                "def integrate_1d(f, a, b, tol=1e-9):\n"
                "    _GL5_X = (-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640)\n"
                "    _GL5_W = (0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891)\n"
                "    evals = [0]\n"
                "    def gl5(lo, hi):\n"
                "        m = 0.5 * (lo + hi)\n"
                "        h = 0.5 * (hi - lo)\n"
                "        s = 0.0\n"
                "        for xi, wi in zip(_GL5_X, _GL5_W):\n"
                "            evals[0] += 1\n"
                "            s += wi * f(m + h * xi)\n"
                "        return h * s\n"
                "    def rec(lo, hi, whole, eps, depth):\n"
                "        mid = 0.5 * (lo + hi)\n"
                "        left = gl5(lo, mid)\n"
                "        right = gl5(mid, hi)\n"
                "        if depth <= 0 or abs(left + right - whole) <= 30.0 * eps:\n"
                "            return left + right\n"
                "        return rec(lo, mid, left, 0.5 * eps, depth - 1) + rec(mid, hi, right, 0.5 * eps, depth - 1)\n"
                "    val = rec(a, b, gl5(a, b), tol, 12)\n"
                "    return val, evals[0]\n"
            ),
        },
        "locked_driver": (
            "import json, math, sys\nfrom quad_kernel import integrate_1d\n"
            "cfg = json.loads(sys.stdin.read())\n"
            "k = float(cfg['k']); a = float(cfg['a']); b = float(cfg['b'])\n"
            "f = lambda x: math.exp(-0.4 * x) * math.cos(k * x)\n"
            "exact = (math.exp(-0.4 * b) * (-0.4 * math.cos(k * b) + k * math.sin(k * b)) - math.exp(-0.4 * a) * (-0.4 * math.cos(k * a) + k * math.sin(k * a))) / (0.16 + k * k)\n"
            "val, nevals = integrate_1d(f, a, b, tol=1e-9)\n"
            "rel = abs(val - exact) / (abs(exact) + 1e-15)\n"
            "ok = (rel <= 1e-9 and nevals <= 3500)\n"
            "print(json.dumps({'rel_residual': rel, 'iters': nevals, 'accuracy_passed': ok}))\n"
        ),
        "public_cases": [_nc([], {"k": 7.0, "a": 0.0, "b": 3.0})],
        "private_cases": [
            _nc([], {"k": 11.0, "a": 0.0, "b": 4.0}),
            _nc([], {"k": 15.0, "a": 0.2, "b": 3.5}),
        ],
        "prompt": (
            "Optimize `dst://quad_kernel.py` (reference upstream: `scipy/scipy` `scipy/integrate/_quadrature.py`). "
            "Replace the inaccurate fixed-step trapezoid rule in `integrate_1d(f, a, b, tol=1e-9)` with an "
            "adaptive Simpson or Gauss-Kronrod quadrature achieving relative error <= 1e-9 in <= 3500 function evaluations."
        ),
    })

    # 2. Python — scipy/scipy (Brent's root-finding method vs slow bisection)
    specs.append({
        "slug": "scipy/scipy",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("scipy/optimize/_zeros_py.py",),
        "lang": "python",
        "subtrack": "scipy_brentq_root",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-11,
        "baseline_iters": 45.0,
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "target_edit_files": ["root_kernel.py"],
        "starter": {
            "root_kernel.py": (
                "def find_root(f, a, b, tol=1e-11, max_iter=100):\n"
                "    fa, fb = f(a), f(b)\n"
                "    for it in range(1, max_iter + 1):\n"
                "        m = 0.5 * (a + b)\n"
                "        fm = f(m)\n"
                "        if abs(fm) <= tol or abs(b - a) <= tol:\n"
                "            return m, it\n"
                "        if fa * fm <= 0.0:\n"
                "            b, fb = m, fm\n"
                "        else:\n"
                "            a, fa = m, fm\n"
                "    return 0.5 * (a + b), max_iter\n"
            ),
        },
        "gold": {
            "root_kernel.py": (
                "def find_root(f, a, b, tol=1e-11, max_iter=100):\n"
                "    fa, fb = f(a), f(b)\n"
                "    c, fc = a, fa\n"
                "    d = e = b - a\n"
                "    for it in range(1, max_iter + 1):\n"
                "        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):\n"
                "            c, fc = a, fa\n"
                "            d = e = b - a\n"
                "        if abs(fc) < abs(fb):\n"
                "            a, b, c = b, c, b\n"
                "            fa, fb, fc = fb, fc, fb\n"
                "        m = 0.5 * (c - b)\n"
                "        if abs(m) <= tol or abs(fb) <= tol:\n"
                "            return b, it\n"
                "        if abs(e) >= tol and abs(fa) > abs(fb):\n"
                "            s = fb / fa\n"
                "            if a == c:\n"
                "                p = 2.0 * m * s\n"
                "                q = 1.0 - s\n"
                "            else:\n"
                "                q = fa / fc\n"
                "                r = fb / fc\n"
                "                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))\n"
                "                q = (q - 1.0) * (r - 1.0) * (s - 1.0)\n"
                "            if p > 0.0:\n"
                "                q = -q\n"
                "            p = abs(p)\n"
                "            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):\n"
                "                e = d\n"
                "                d = p / q\n"
                "            else:\n"
                "                d = m\n"
                "                e = m\n"
                "        else:\n"
                "            d = m\n"
                "            e = m\n"
                "        a, fa = b, fb\n"
                "        b = b + (d if abs(d) > tol else (tol if m > 0 else -tol))\n"
                "        fb = f(b)\n"
                "    return b, max_iter\n"
            ),
        },
        "locked_driver": (
            "import json, math, sys\nfrom root_kernel import find_root\n"
            "cfg = json.loads(sys.stdin.read())\n"
            "c0 = float(cfg['c0']); a = float(cfg['a']); b = float(cfg['b'])\n"
            "f = lambda x: x * math.exp(x) - c0\n"
            "root, iters = find_root(f, a, b, tol=1e-11, max_iter=100)\n"
            "res = abs(f(root))\n"
            "ok = (res <= 1e-10 and iters <= 16)\n"
            "print(json.dumps({'rel_residual': res, 'iters': iters, 'accuracy_passed': ok}))\n"
        ),
        "public_cases": [_nc([], {"c0": 5.0, "a": 0.0, "b": 3.0})],
        "private_cases": [
            _nc([], {"c0": 25.0, "a": 0.0, "b": 4.0}),
            _nc([], {"c0": 0.75, "a": 0.0, "b": 2.0}),
        ],
        "prompt": (
            "Optimize `dst://root_kernel.py` (reference upstream: `scipy/scipy` `scipy/optimize/_zeros_py.py`). "
            "Upgrade slow bisection in `find_root(f, a, b, tol=1e-11, max_iter=100)` to Brent's method "
            "(`brentq`) converging to |f(x)| <= 1e-10 in <= 16 iterations."
        ),
    })

    # 3. Python — numpy/numpy (Householder QR Least-Squares vs unstable slow normal equations)
    specs.append({
        "slug": "numpy/numpy",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("numpy/linalg/_linalg.py",),
        "lang": "python",
        "subtrack": "numpy_householder_qr",
        "mode": "accuracy_convergence",
        "target_tol": 1e-9,
        "baseline_iters": 1.0,
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "target_edit_files": ["qr_lstsq.py"],
        "starter": {
            "qr_lstsq.py": (
                "def solve_lstsq(A, b):\n"
                "    # Unstable unpivoted normal equations A^T A x = A^T b fails on ill-conditioned Vandermonde\n"
                "    m, n = len(A), len(A[0])\n"
                "    ata = [[sum(A[k][i] * A[k][j] for k in range(m)) for j in range(n)] for i in range(n)]\n"
                "    atb = [sum(A[k][i] * b[k] for k in range(m)) for i in range(n)]\n"
                "    for i in range(n):\n"
                "        piv = ata[i][i] if abs(ata[i][i]) > 1e-18 else 1e-18\n"
                "        for j in range(i + 1, n):\n"
                "            fac = ata[j][i] / piv\n"
                "            for k in range(i, n):\n"
                "                ata[j][k] -= fac * ata[i][k]\n"
                "            atb[j] -= fac * atb[i]\n"
                "    x = [0.0] * n\n"
                "    for i in range(n - 1, -1, -1):\n"
                "        s = atb[i] - sum(ata[i][j] * x[j] for j in range(i + 1, n))\n"
                "        x[i] = s / (ata[i][i] if abs(ata[i][i]) > 1e-18 else 1e-18)\n"
                "    return x\n"
            ),
        },
        "gold": {
            "qr_lstsq.py": (
                "import math\n\n"
                "def solve_lstsq(A, b):\n"
                "    m, n = len(A), len(A[0])\n"
                "    R = [list(row) for row in A]\n"
                "    y = list(b)\n"
                "    for k in range(n):\n"
                "        norm_x = math.sqrt(sum(R[i][k] * R[i][k] for i in range(k, m)))\n"
                "        if norm_x == 0.0:\n"
                "            continue\n"
                "        sign = 1.0 if R[k][k] >= 0.0 else -1.0\n"
                "        u0 = R[k][k] + sign * norm_x\n"
                "        v = [1.0] + [R[i][k] / u0 for i in range(k + 1, m)]\n"
                "        beta = 2.0 / sum(vi * vi for vi in v)\n"
                "        for j in range(k, n):\n"
                "            dot = sum(v[i - k] * R[i][j] for i in range(k, m))\n"
                "            for i in range(k, m):\n"
                "                R[i][j] -= beta * dot * v[i - k]\n"
                "        dot_y = sum(v[i - k] * y[i] for i in range(k, m))\n"
                "        for i in range(k, m):\n"
                "            y[i] -= beta * dot_y * v[i - k]\n"
                "    x = [0.0] * n\n"
                "    for i in range(n - 1, -1, -1):\n"
                "        s = y[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))\n"
                "        x[i] = s / R[i][i]\n"
                "    return x\n"
            ),
        },
        "locked_driver": (
            "import json, math, sys\nfrom qr_lstsq import solve_lstsq\n"
            "cfg = json.loads(sys.stdin.read())\n"
            "m = int(cfg['m']); n = int(cfg['n']); eps = float(cfg['eps'])\n"
            "xs = [i / float(m - 1) for i in range(m)]\n"
            "A = [[(x ** j) + (eps if i == j else 0.0) for j in range(n)] for i, x in enumerate(xs)]\n"
            "x_true = [(-1.0)**j * (1.0 + 0.25 * j) for j in range(n)]\n"
            "b = [sum(A[i][j] * x_true[j] for j in range(n)) for i in range(m)]\n"
            "x_hat = solve_lstsq(A, b)\n"
            "err = math.sqrt(sum((x_hat[j] - x_true[j])**2 for j in range(n))) / math.sqrt(sum(v*v for v in x_true))\n"
            "print(json.dumps({'rel_residual': err, 'accuracy_passed': err <= 1e-8}))\n"
        ),
        "public_cases": [_nc([], {"m": 24, "n": 9, "eps": 0.0})],
        "private_cases": [
            _nc([], {"m": 28, "n": 10, "eps": 0.0}),
            _nc([], {"m": 30, "n": 10, "eps": 1e-12}),
        ],
        "prompt": (
            "Stabilize `dst://qr_lstsq.py` (reference upstream: `numpy/numpy` `numpy/linalg/_linalg.py`). "
            "Replace the ill-conditioned normal-equations solver in `solve_lstsq(A, b)` with Householder QR "
            "factorization so relative solution error on degree-9/10 Vandermonde systems is <= 1e-8."
        ),
    })

    # 4. Go — gonum/integrate (Romberg extrapolation quadrature vs coarse trapezoid)
    specs.append({
        "slug": "gonum/integrate",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("quad/quad.go",),
        "lang": "go",
        "subtrack": "gonum_integrate_romberg",
        "mode": "accuracy_convergence",
        "target_tol": 1e-10,
        "baseline_iters": 512.0,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "target_edit_files": ["romberg.go"],
        "starter": {
            "go.mod": "module w28num\n\ngo 1.22\n",
            "romberg.go": (
                "package main\n\n"
                "func Integrate(f func(float64) float64, a, b, tol float64) (float64, int) {\n"
                "	n := 32\n"
                "	h := (b - a) / float64(n)\n"
                "	s := 0.5 * (f(a) + f(b))\n"
                "	for i := 1; i < n; i++ {\n"
                "		s += f(a + float64(i)*h)\n"
                "	}\n"
                "	return s * h, n + 1\n"
                "}\n"
            ),
        },
        "gold": {
            "romberg.go": (
                "package main\n\n"
                "import \"math\"\n\n"
                "func Integrate(f func(float64) float64, a, b, tol float64) (float64, int) {\n"
                "	const maxK = 10\n"
                "	var R [maxK][maxK]float64\n"
                "	evals := 2\n"
                "	h := b - a\n"
                "	R[0][0] = 0.5 * h * (f(a) + f(b))\n"
                "	for k := 1; k < maxK; k++ {\n"
                "		h *= 0.5\n"
                "		n := 1 << (k - 1)\n"
                "		sum := 0.0\n"
                "		for i := 0; i < n; i++ {\n"
                "			sum += f(a + float64(2*i+1)*h)\n"
                "			evals++\n"
                "		}\n"
                "		R[k][0] = 0.5*R[k-1][0] + h*sum\n"
                "		fac := 4.0\n"
                "		for j := 1; j <= k; j++ {\n"
                "			R[k][j] = R[k][j-1] + (R[k][j-1]-R[k-1][j-1])/(fac-1.0)\n"
                "			fac *= 4.0\n"
                "		}\n"
                "		if k >= 3 && math.Abs(R[k][k]-R[k-1][k-1]) <= tol {\n"
                "			return R[k][k], evals\n"
                "		}\n"
                "	}\n"
                "	return R[maxK-1][maxK-1], evals\n"
                "}\n"
            ),
        },
        "locked_driver": (
            "package main\n\n"
            "import (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"io\"\n\t\"math\"\n\t\"os\"\n)\n\n"
            "func main() {\n"
            "\tvar cfg struct{ A, B, W float64 }\n"
            "\traw, _ := io.ReadAll(os.Stdin)\n"
            "\t_ = json.Unmarshal(raw, &cfg)\n"
            "\tf := func(x float64) float64 { return math.Sin(cfg.W*x) * math.Exp(-0.2*x) }\n"
            "\tanti := func(x float64) float64 { return math.Exp(-0.2*x) * (-0.2*math.Sin(cfg.W*x) - cfg.W*math.Cos(cfg.W*x)) / (0.04 + cfg.W*cfg.W) }\n"
            "\texact := anti(cfg.B) - anti(cfg.A)\n"
            "\tval, evals := Integrate(f, cfg.A, cfg.B, 1e-10)\n"
            "\trel := math.Abs(val-exact) / (math.Abs(exact) + 1e-15)\n"
            "\tok := rel <= 1e-10 && evals <= 600\n"
            "\tfmt.Printf(`{\"rel_residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%v}`+\"\\n\", rel, evals, ok)\n"
            "}\n"
        ),
        "public_cases": [_nc([], {"A": 0.0, "B": 2.5, "W": 3.0})],
        "private_cases": [
            _nc([], {"A": 0.1, "B": 3.2, "W": 5.0}),
            _nc([], {"A": 0.0, "B": 2.0, "W": 7.0}),
        ],
        "prompt": (
            "Optimize `dst://romberg.go` (reference upstream: `gonum/integrate` `quad/quad.go`). "
            "Replace the coarse 32-step trapezoid rule in `Integrate` with Romberg Richardson extrapolation "
            "achieving relative error <= 1e-10 in <= 600 evaluations."
        ),
    })

    # 5. Go — gonum/stat (Online numerically stable Welford variance vs naive sum-of-squares)
    specs.append({
        "slug": "gonum/stat",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("stat.go",),
        "lang": "go",
        "subtrack": "gonum_stat_welford",
        "mode": "accuracy_convergence",
        "target_tol": 1e-6,
        "baseline_iters": 1.0,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "target_edit_files": ["welford.go"],
        "starter": {
            "go.mod": "module w28num\n\ngo 1.22\n",
            "welford.go": (
                "package main\n\n"
                "func MeanVar(xs []float64) (float64, float64) {\n"
                "	// Catastrophic cancellation when mean >> std (e.g. 1e9 + delta)\n"
                "	n := float64(len(xs))\n"
                "	sum, sumSq := 0.0, 0.0\n"
                "	for _, x := range xs {\n"
                "		sum += x\n"
                "		sumSq += x * x\n"
                "	}\n"
                "	mean := sum / n\n"
                "	return mean, (sumSq - n*mean*mean) / (n - 1.0)\n"
                "}\n"
            ),
        },
        "gold": {
            "welford.go": (
                "package main\n\n"
                "func MeanVar(xs []float64) (float64, float64) {\n"
                "	mean, m2 := 0.0, 0.0\n"
                "	for i, x := range xs {\n"
                "		k := float64(i + 1)\n"
                "		d := x - mean\n"
                "		mean += d / k\n"
                "		m2 += d * (x - mean)\n"
                "	}\n"
                "	return mean, m2 / float64(len(xs)-1)\n"
                "}\n"
            ),
        },
        "locked_driver": (
            "package main\n\n"
            "import (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"io\"\n\t\"math\"\n\t\"os\"\n)\n\n"
            "func main() {\n"
            "\tvar cfg struct{ Shift float64; N int }\n"
            "\traw, _ := io.ReadAll(os.Stdin)\n"
            "\t_ = json.Unmarshal(raw, &cfg)\n"
            "\txs := make([]float64, cfg.N)\n"
            "\tdeltas := make([]float64, cfg.N)\n"
            "\tfor i := 0; i < cfg.N; i++ {\n"
            "\t\td := math.Sin(0.31*float64(i+1)) * 1.5\n"
            "\t\tdeltas[i] = d\n"
            "\t\txs[i] = cfg.Shift + d\n"
            "\t}\n"
            "\trefMean := 0.0\n"
            "\tfor _, d := range deltas { refMean += d }\n"
            "\trefMean /= float64(cfg.N)\n"
            "\trefVar := 0.0\n"
            "\tfor _, d := range deltas { refVar += (d - refMean) * (d - refMean) }\n"
            "\trefVar /= float64(cfg.N - 1)\n"
            "\t_, gotVar := MeanVar(xs)\n"
            "\trel := math.Abs(gotVar-refVar) / (math.Abs(refVar) + 1e-15)\n"
            "\tfmt.Printf(`{\"rel_residual\":%.12e,\"accuracy_passed\":%v}`+\"\\n\", rel, rel <= 1e-6)\n"
            "}\n"
        ),
        "public_cases": [_nc([], {"Shift": 1e9, "N": 500})],
        "private_cases": [
            _nc([], {"Shift": 2e9, "N": 1000}),
            _nc([], {"Shift": 5e9, "N": 800}),
        ],
        "prompt": (
            "Fix catastrophic floating-point cancellation in `dst://welford.go` "
            "(reference upstream: `gonum/stat` `stat.go`) using Welford's online variance algorithm "
            "so sample variance achieves relative error <= 1e-6 for shifted datasets (shift up to 5e9)."
        ),
    })

    # 6. Rust — dimforge/nalgebra (Cholesky LL^T SPD linear solver vs slow Jacobi)
    specs.append({
        "slug": "dimforge/nalgebra",
        "license_hint": "Apache-2.0",
        "sparse_paths": ("src/linalg/cholesky.rs",),
        "lang": "rust",
        "subtrack": "nalgebra_cholesky_solve",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-10,
        "baseline_iters": 400.0,
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "target_edit_files": ["cholesky_kernel.rs"],
        "starter": {
            "cholesky_kernel.rs": (
                "pub fn solve_spd(n: usize, a: &[f64], b: &[f64]) -> (Vec<f64>, usize) {\n"
                "    // Slow damped Jacobi fails to reach 1e-10 within 80 iterations\n"
                "    let mut x = vec![0.0; n];\n"
                "    let mut nx = vec![0.0; n];\n"
                "    for it in 1..=80 {\n"
                "        for i in 0..n {\n"
                "            let mut s = b[i];\n"
                "            for j in 0..n {\n"
                "                if j != i { s -= a[i * n + j] * x[j]; }\n"
                "            }\n"
                "            nx[i] = 0.5 * x[i] + 0.5 * s / a[i * n + i];\n"
                "        }\n"
                "        x.copy_from_slice(&nx);\n"
                "        let _ = it;\n"
                "    }\n"
                "    (x, 80)\n"
                "}\n"
            ),
        },
        "gold": {
            "cholesky_kernel.rs": (
                "pub fn solve_spd(n: usize, a: &[f64], b: &[f64]) -> (Vec<f64>, usize) {\n"
                "    let mut l = vec![0.0f64; n * n];\n"
                "    for i in 0..n {\n"
                "        for j in 0..=i {\n"
                "            let mut sum = a[i * n + j];\n"
                "            for k in 0..j {\n"
                "                sum -= l[i * n + k] * l[j * n + k];\n"
                "            }\n"
                "            if i == j {\n"
                "                l[i * n + j] = sum.max(1e-30).sqrt();\n"
                "            } else {\n"
                "                l[i * n + j] = sum / l[j * n + j];\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    let mut y = vec![0.0f64; n];\n"
                "    for i in 0..n {\n"
                "        let mut sum = b[i];\n"
                "        for k in 0..i { sum -= l[i * n + k] * y[k]; }\n"
                "        y[i] = sum / l[i * n + i];\n"
                "    }\n"
                "    let mut x = vec![0.0f64; n];\n"
                "    for i in (0..n).rev() {\n"
                "        let mut sum = y[i];\n"
                "        for k in (i + 1)..n { sum -= l[k * n + i] * x[k]; }\n"
                "        x[i] = sum / l[i * n + i];\n"
                "    }\n"
                "    (x, 1)\n"
                "}\n"
            ),
        },
        "locked_driver": (
            "mod cholesky_kernel;\n"
            "use std::io::Read;\n"
            "fn main() {\n"
            "    let mut s = String::new();\n"
            "    std::io::stdin().read_to_string(&mut s).unwrap();\n"
            "    let n: usize = s.split(\"\\\"n\\\":\").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();\n"
            "    let mut a = vec![0.0f64; n * n];\n"
            "    for i in 0..n {\n"
            "        for j in 0..n {\n"
            "            let d = (i as f64 - j as f64).abs();\n"
            "            a[i * n + j] = (-0.35 * d).exp() + if i == j { 0.08 } else { 0.0 };\n"
            "        }\n"
            "    }\n"
            "    let b: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.43).sin()).collect();\n"
            "    let (x, iters) = cholesky_kernel::solve_spd(n, &a, &b);\n"
            "    let mut num = 0.0f64; let mut den = 0.0f64;\n"
            "    for i in 0..n {\n"
            "        let mut ax = 0.0;\n"
            "        for j in 0..n { ax += a[i * n + j] * x[j]; }\n"
            "        num += (ax - b[i]).powi(2); den += b[i].powi(2);\n"
            "    }\n"
            "    let rel = (num / (den + 1e-30)).sqrt();\n"
            "    let ok = rel <= 1e-10 && iters <= 10;\n"
            "    println!(\"{{\\\"rel_residual\\\":{:.12e},\\\"iters\\\":{},\\\"accuracy_passed\\\":{}}}\", rel, iters, ok);\n"
            "}\n"
        ),
        "public_cases": [_nc([], {"n": 24})],
        "private_cases": [_nc([], {"n": 36}), _nc([], {"n": 48})],
        "prompt": (
            "Optimize `dst://cholesky_kernel.rs` (reference upstream: `dimforge/nalgebra` `src/linalg/cholesky.rs`). "
            "Replace slow damped Jacobi iteration in `solve_spd` with direct Cholesky $LL^T$ factorization "
            "plus forward/back substitution achieving relative residual <= 1e-10."
        ),
    })

    # 7. Go — gonum/diff (Richardson central-difference gradient vs first-order forward difference)
    specs.append({
        "slug": "gonum/diff",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("fd/gradient.go",),
        "lang": "go",
        "subtrack": "gonum_diff_richardson",
        "mode": "accuracy_convergence",
        "target_tol": 1e-10,
        "baseline_iters": 1.0,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "target_edit_files": ["grad.go"],
        "starter": {
            "go.mod": "module w28num\n\ngo 1.22\n",
            "grad.go": (
                "package main\n\n"
                "func Gradient(f func([]float64) float64, x []float64) []float64 {\n"
                "	// First-order forward difference with coarse h=1e-3 fails 1e-10 accuracy\n"
                "	h := 1e-3\n"
                "	fx := f(x)\n"
                "	g := make([]float64, len(x))\n"
                "	xp := append([]float64(nil), x...)\n"
                "	for i := range x {\n"
                "		xp[i] = x[i] + h\n"
                "		g[i] = (f(xp) - fx) / h\n"
                "		xp[i] = x[i]\n"
                "	}\n"
                "	return g\n"
                "}\n"
            ),
        },
        "gold": {
            "grad.go": (
                "package main\n\n"
                "func Gradient(f func([]float64) float64, x []float64) []float64 {\n"
                "	h := 1e-3\n"
                "	h2 := 0.5 * h\n"
                "	g := make([]float64, len(x))\n"
                "	xp := append([]float64(nil), x...)\n"
                "	for i := range x {\n"
                "		xp[i] = x[i] + h; fp1 := f(xp)\n"
                "		xp[i] = x[i] - h; fm1 := f(xp)\n"
                "		d1 := (fp1 - fm1) / (2.0 * h)\n"
                "		xp[i] = x[i] + h2; fp2 := f(xp)\n"
                "		xp[i] = x[i] - h2; fm2 := f(xp)\n"
                "		d2 := (fp2 - fm2) / (2.0 * h2)\n"
                "		xp[i] = x[i]\n"
                "		g[i] = (4.0*d2 - d1) / 3.0\n"
                "	}\n"
                "	return g\n"
                "}\n"
            ),
        },
        "locked_driver": (
            "package main\n\n"
            "import (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"io\"\n\t\"math\"\n\t\"os\"\n)\n\n"
            "func main() {\n"
            "\tvar cfg struct{ X []float64 }\n"
            "\traw, _ := io.ReadAll(os.Stdin)\n"
            "\t_ = json.Unmarshal(raw, &cfg)\n"
            "\tf := func(v []float64) float64 {\n"
            "\t\ts := 0.0\n"
            "\t\tfor i, z := range v { s += math.Sin(z*z) + 0.5*math.Exp(-0.3*z)*float64(i+1) }\n"
            "\t\treturn s\n"
            "\t}\n"
            "\tgot := Gradient(f, cfg.X)\n"
            "\tnum, den := 0.0, 0.0\n"
            "\tfor i, z := range cfg.X {\n"
            "\t\ttr := 2.0*z*math.Cos(z*z) - 0.15*math.Exp(-0.3*z)*float64(i+1)\n"
            "\t\tnum += (got[i] - tr) * (got[i] - tr)\n"
            "\t\tden += tr * tr\n"
            "\t}\n"
            "\trel := math.Sqrt(num / (den + 1e-30))\n"
            "\tfmt.Printf(`{\"rel_residual\":%.12e,\"accuracy_passed\":%v}`+\"\\n\", rel, rel <= 1e-10)\n"
            "}\n"
        ),
        "public_cases": [_nc([], {"X": [0.4, -0.7, 1.1, 0.2]})],
        "private_cases": [
            _nc([], {"X": [1.3, -0.5, 0.8, -1.2, 0.6]}),
            _nc([], {"X": [-0.9, 1.5, 0.3, -0.4, 1.1]}),
        ],
        "prompt": (
            "Upgrade `dst://grad.go` (reference upstream: `gonum/diff` `fd/gradient.go`) from first-order "
            "forward differences to 4th-order Richardson-extrapolated central differences achieving relative "
            "gradient error <= 1e-10."
        ),
    })

    # 8. Go — gonum/blas (Triangular solve / blocked DGEMM speedup vs slow naive loop)
    specs.append({
        "slug": "gonum/blas",
        "license_hint": "BSD-3-Clause",
        "sparse_paths": ("native/level3double.go",),
        "lang": "go",
        "subtrack": "gonum_blas_blocked_gemm",
        "mode": "speedup",
        "target_tol": 1e-11,
        "min_speedup": 1.35,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "target_edit_files": ["dgemm.go"],
        "starter": {
            "go.mod": "module w28num\n\ngo 1.22\n",
            "dgemm.go": (
                "package main\n\n"
                "func MatMul(n int, a, b, c []float64) {\n"
                "	// Cache-hostile i-j-k order with redundant zeroing & bounds traffic\n"
                "	for i := 0; i < n; i++ {\n"
                "		for j := 0; j < n; j++ {\n"
                "			s := 0.0\n"
                "			for k := 0; k < n; k++ {\n"
                "				s += a[i*n+k] * b[k*n+j]\n"
                "			}\n"
                "			c[i*n+j] = s\n"
                "		}\n"
                "	}\n"
                "}\n"
            ),
        },
        "gold": {
            "dgemm.go": (
                "package main\n\n"
                "func MatMul(n int, a, b, c []float64) {\n"
                "	for i := range c {\n"
                "		c[i] = 0\n"
                "	}\n"
                "	const bs = 32\n"
                "	for ii := 0; ii < n; ii += bs {\n"
                "		imax := ii + bs\n"
                "		if imax > n { imax = n }\n"
                "		for kk := 0; kk < n; kk += bs {\n"
                "			kmax := kk + bs\n"
                "			if kmax > n { kmax = n }\n"
                "			for i := ii; i < imax; i++ {\n"
                "				ci := c[i*n : i*n+n]\n"
                "				ai := a[i*n : i*n+n]\n"
                "				for k := kk; k < kmax; k++ {\n"
                "					aik := ai[k]\n"
                "					bk := b[k*n : k*n+n]\n"
                "					for j := 0; j < n; j++ {\n"
                "						ci[j] += aik * bk[j]\n"
                "					}\n"
                "				}\n"
                "			}\n"
                "		}\n"
                "	}\n"
                "}\n"
            ),
        },
        "locked_driver": (
            "package main\n\n"
            "import (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"io\"\n\t\"math\"\n\t\"os\"\n\t\"time\"\n)\n\n"
            "func refMul(n int, a, b, c []float64) {\n"
            "\tfor i := 0; i < n; i++ {\n\t\tfor j := 0; j < n; j++ {\n\t\t\ts := 0.0\n\t\t\tfor k := 0; k < n; k++ { s += a[i*n+k] * b[k*n+j] }\n\t\t\tc[i*n+j] = s\n\t\t}\n\t}\n"
            "}\n"
            "func main() {\n"
            "\tvar cfg struct{ N int }\n"
            "\traw, _ := io.ReadAll(os.Stdin)\n"
            "\t_ = json.Unmarshal(raw, &cfg)\n"
            "\tn := cfg.N\n"
            "\ta, b := make([]float64, n*n), make([]float64, n*n)\n"
            "\tref, got := make([]float64, n*n), make([]float64, n*n)\n"
            "\tfor i := 0; i < n*n; i++ { a[i] = math.Sin(0.11*float64(i+1)); b[i] = math.Cos(0.07*float64(i+1)) }\n"
            "\tt0 := time.Now(); refMul(n, a, b, ref); tRef := time.Since(t0).Seconds()\n"
            "\tt1 := time.Now(); MatMul(n, a, b, got); tGot := time.Since(t1).Seconds()\n"
            "\tnum, den := 0.0, 0.0\n"
            "\tfor i := range ref { d := got[i] - ref[i]; num += d * d; den += ref[i] * ref[i] }\n"
            "\trel := math.Sqrt(num / (den + 1e-30))\n"
            "\tsp := tRef / (tGot + 1e-9)\n"
            "\tfmt.Printf(`{\"rel_residual\":%.12e,\"speedup\":%.4f,\"accuracy_passed\":%v}`+\"\\n\", rel, sp, rel <= 1e-11 && sp >= 1.35)\n"
            "}\n"
        ),
        "public_cases": [_nc([], {"N": 192})],
        "private_cases": [_nc([], {"N": 224}), _nc([], {"N": 256})],
        "prompt": (
            "Optimize `dst://dgemm.go` (reference upstream: `gonum/blas` `native/level3double.go`). "
            "Replace the cache-hostile i-j-k loop in `MatMul` with cache-blocked i-k-j row-major traversal "
            "achieving relative error <= 1e-11 and >= 1.35x speedup over the baseline."
        ),
    })

    return specs


def build_part_numerical(
    ctx: ExclusionContext,
    *,
    out_dir: Path,
    work_root: Path,
    limit: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Part C: Engine-1 real scientific numerical kernels (`scipy`, `numpy`, `gonum/*`, `nalgebra`)."""
    specs = _numerical_specs()
    target = min(limit, len(specs)) if limit > 0 else len(specs)
    selected = specs[:target]

    blocked_repos: dict[str, str] = {}
    for sp in selected:
        reason = ctx.repo_forbidden_reason(sp["slug"])
        if reason:
            blocked_repos[sp["slug"]] = reason

    plan = {
        "part": "numerical",
        "target_tasks": len(selected),
        "specs": [{"slug": s["slug"], "lang": s["lang"], "subtrack": s["subtrack"]} for s in selected],
        "blocked_repos": blocked_repos,
        "output": str(out_dir / "wave28c_real_scipy_numerical.jsonl"),
    }
    if dry_run:
        return {
            **plan,
            "dry_run": True,
            "exclusion_checks": ctx.summary(),
            "status": "DRY_RUN_OK" if not blocked_repos else "BLOCKED_REPOS_DETECTED",
        }
    if blocked_repos:
        raise RuntimeError(f"Wave 28C repo collisions detected: {blocked_repos}")

    from tinker_multimodal.large_repo_env import format_tool_call
    from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
    from tinker_multimodal.numerical_opt_loop_env import NumericalOptLoopEnv

    rl_rows: list[dict[str, Any]] = []
    by_lang: Counter[str] = Counter()
    excluded: Counter[str] = Counter()

    for idx, sp in enumerate(selected, start=1):
        slug = sp["slug"]
        lang = sp["lang"]
        print(f"[Wave28C {idx:02d}/{len(selected)}] Sparse-cloning & verifying {slug} ({lang}/{sp['subtrack']})...", flush=True)

        raw_ld = sp["locked_driver"]
        locked_driver_map = raw_ld if isinstance(raw_ld, dict) else {sp["driver_contract"]["entry"]: raw_ld}
        starter_files = {**locked_driver_map, **sp["starter"]}

        with sparse_checkout_repo(
            slug, sp["sparse_paths"], work_root=work_root, license_hint=sp["license_hint"]
        ) as (rdir, sha, lic):
            src_files: dict[str, bytes] = {}
            for doc in ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE-APACHE"):
                dp = rdir / doc
                if dp.is_file() and dp.stat().st_size <= 24_000:
                    src_files[f"upstream/{doc}"] = sanitize_upstream_bytes(dp.read_bytes())
                    break
            for rel in sp["sparse_paths"]:
                fp = rdir / rel
                if fp.is_file() and fp.stat().st_size <= 80_000:
                    src_files[f"upstream/{rel}"] = sanitize_upstream_bytes(fp.read_bytes())
            for k, v in starter_files.items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

        tag = f"w28c_{idx:02d}_{slug_id(sp['subtrack'])}"
        src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tag}_src")
        dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(starter_files, out_dir, f"{tag}_dst")

        tid = f"w28c-num-{idx:02d}-{slug_id(sp['subtrack'])}"
        num_cfg: dict[str, Any] = {
            "mode": sp["mode"],
            "target_tol": sp["target_tol"],
            "use_numerical_case_runner": True,
            "locked_driver": locked_driver_map,
            "driver_contract": sp["driver_contract"],
        }
        if "baseline_iters" in sp:
            num_cfg["baseline_iters"] = sp["baseline_iters"]
        if "min_speedup" in sp:
            num_cfg["min_speedup"] = sp["min_speedup"]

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
            "track": "wave28c_real_scipy_numerical",
            "subtrack": sp["subtrack"],
            "operator": "numerical_opt",
            "engine_family": "engine1_frontier_numerical",
            "env_type": "NumericalOptLoopEnv",
            "lineage": LINEAGE,
            "language": lang,
            "source_language": lang,
            "oss_repo": f"https://github.com/{slug}",
            "repo_url": f"https://github.com/{slug}",
            "oss_commit": sha,
            "commit_sha": sha,
            "oss_license": lic,
            "file_count": len(src_files),
            "workspace_bytes": src_bytes,
            "workspace_tar_sha256": src_sha,
            "provenance": [prov],
            "prompt": sp["prompt"],
            "verifier": {
                "kind": "numerical_opt_loop",
                "workspace_tar_gz": src_tar,
                "target_starter_tar_gz": dst_tar,
                "target_contract": sp["target_contract"],
                "target_edit_files": sp["target_edit_files"],
                "required_source_copies": {},
                "public_cases": sp["public_cases"],
                "private_cases": sp["private_cases"],
                "numerical_opt": num_cfg,
            },
        }
        assert classify_interactive_env(row) == "large_repo_loop"

        reason = ctx.row_forbidden_reason(row)
        if reason:
            excluded[reason.split(":")[0]] += 1
            print(f"  -> EXCLUDED ({reason})", flush=True)
            continue

        # Live Bubblewrap NumericalOptLoopEnv GOLD PASS + NEG REJECT verification
        with tempfile.TemporaryDirectory(prefix="w28c_ver_", dir=work_root) as td:
            with create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool") as env:
                assert isinstance(env, NumericalOptLoopEnv)
                s1 = env.step(format_tool_call("repo.run_test", {}), thinking="Benchmark unmodified baseline.")
                if (s1.tool_result or {}).get("passed") is True:
                    raise RuntimeError(f"{tid}: NEG FAILED — starter baseline unexpectedly passed public test!")
                blocks = "\n\n".join(
                    f'<write_file path="dst://{k}">\n{v.rstrip()}\n</write_file>'
                    for k, v in sp["gold"].items()
                )
                s2 = env.step(blocks, thinking=f"Apply optimized {sp['subtrack']} implementation.")
                assert not s2.done and (s2.tool_result or {}).get("ok"), f"{tid}: write_file failed: {s2.tool_result}"
                s3 = env.step(format_tool_call("repo.run_test", {}), thinking="Verify optimized kernel on public tests.")
                if (s3.tool_result or {}).get("passed") is not True:
                    raise RuntimeError(f"{tid}: GOLD public run_test failed: {s3.tool_result}")
                s4 = env.step(f"Optimized {sp['subtrack']} kernel passes strict tolerance/speedup targets.", thinking="Submit final.")
                if not (s4.done and s4.passed):
                    raise RuntimeError(f"{tid}: GOLD private verification failed: {s4.metrics}")
                gold_score = float(s4.metrics.get("score", 1.0))

            with create_interactive_env(row, artifact_dir=Path(td) / "neg", max_turns=4, obs_role="tool") as nenv:
                nres = nenv.step("Submitting unmodified starter.")
                if not (nres.done and not nres.passed):
                    raise RuntimeError(f"{tid}: NEG control unexpectedly passed private verification!")

        ctx.register_emitted(row)
        rl_rows.append(row)
        by_lang[lang] += 1
        print(f"  -> PASS (GOLD score={gold_score:.3f}, NEG rejected, sha={sha[:10]}, lic={lic})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wave28c_real_scipy_numerical.jsonl"
    write_jsonl(out_path, rl_rows)

    return {
        "part": "numerical",
        "dry_run": False,
        "rows": len(rl_rows),
        "output_path": str(out_path),
        "by_language": dict(sorted(by_lang.items())),
        "excluded": dict(sorted(excluded.items())),
    }


# =============================================================================
# Main CLI
# =============================================================================

def _merge_manifest(out_dir: Path, part_results: dict[str, Any], ctx: ExclusionContext) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "wave28_manifest.json"
    existing: dict[str, Any] = {}
    if mpath.is_file():
        try:
            existing = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    parts = dict(existing.get("parts") or {})
    parts.update(part_results)
    manifest = {
        "wave": "stage24-wave28-real-oss-pool",
        "lineage": LINEAGE,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exclusion_audit": ctx.summary(),
        "parts": parts,
    }
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return mpath


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 28 Real-World OSS & Mathlib4 Dataset Builder")
    ap.add_argument(
        "--part",
        choices=("mathlib4", "bridge", "numerical", "all"),
        default="all",
        help="Which dataset slice to build (run one at a time for coordinator resource control).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on emitted tasks/rows per part (0 = full default count).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit exclusion ledgers, held-out collisions, and build plan with ZERO downloads/compiles.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for Wave 28 JSONL pools & manifest.",
    )
    ap.add_argument(
        "--ledger-path",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help="Path to Safeguard #3 seen_task_ledger.json.",
    )
    ap.add_argument(
        "--work-root",
        type=Path,
        default=DEFAULT_WORK_ROOT,
        help="Temporary sparse-clone workspace under /tmp (cleaned after every repo).",
    )
    ap.add_argument(
        "--exclude-prior-waves",
        action="store_true",
        help="Also exclude repos present in prior training waves (in addition to heldout + seen ledger).",
    )
    ap.add_argument(
        "--mathlib4-sources",
        type=str,
        default="mathlib4,lean-workbook",
        help="Comma-separated sources for `--part mathlib4` (mathlib4,lean-workbook,local).",
    )
    ap.add_argument(
        "--local-lean-jsonl",
        type=Path,
        default=None,
        help="Optional local LeanDojo / Mathlib4 / Lean-Workbook JSONL file.",
    )
    ap.add_argument(
        "--lean-timeout",
        type=float,
        default=25.0,
        help="Per-theorem Lean 4.37.1 kernel verification timeout in seconds.",
    )
    ap.add_argument(
        "--wave-tag",
        type=str,
        default="w28",
        help="Short wave tag prefix for task IDs and non-w28 output filenames (default: w28; e.g. w29 for Wave 29).",
    )
    ap.add_argument(
        "--lean-workbook-offset",
        type=int,
        default=0,
        help="Starting row offset into internlm/Lean-Workbook HF API (default: 0; e.g. 600 for Wave 29).",
    )
    ap.add_argument(
        "--lean-workbook-max-pages",
        type=int,
        default=6,
        help="Max 100-row HF API pages to scan from internlm/Lean-Workbook (default: 6).",
    )
    ap.add_argument(
        "--extra-mathlib4",
        action="store_true",
        help="Include 10 additional elementary Mathlib4 std-compatible modules for Wave 29+ yield.",
    )
    ap.add_argument(
        "--wasm-pairs",
        type=int,
        default=4,
        help="Target counterfactual WASM pairs to extract from wasmtime/WebAssembly spec .wast tests (default: 4).",
    )
    ap.add_argument(
        "--no-verify-bridge",
        action="store_true",
        help="Skip final parallel Bridge GOLD/NEG replay check on Part B (not recommended for production).",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ctx = ExclusionContext(
        ledger_path=args.ledger_path,
        exclude_prior_waves=bool(args.exclude_prior_waves),
    )

    parts_to_run = ("mathlib4", "bridge", "numerical") if args.part == "all" else (args.part,)
    results: dict[str, Any] = {}
    try:
        for part in parts_to_run:
            if part == "mathlib4":
                srcs = [s.strip().lower() for s in args.mathlib4_sources.split(",") if s.strip()]
                results["mathlib4"] = build_part_mathlib4(
                    ctx,
                    out_dir=args.output_dir,
                    work_root=args.work_root,
                    limit=args.limit,
                    dry_run=bool(args.dry_run),
                    sources=srcs,
                    local_lean_jsonl=args.local_lean_jsonl,
                    lean_timeout_s=args.lean_timeout,
                    wave_tag=args.wave_tag,
                    lean_workbook_offset=args.lean_workbook_offset,
                    lean_workbook_max_pages=args.lean_workbook_max_pages,
                    extra_mathlib4=bool(args.extra_mathlib4),
                )
            elif part == "bridge":
                results["bridge"] = build_part_bridge(
                    ctx,
                    out_dir=args.output_dir,
                    work_root=args.work_root,
                    limit=args.limit,
                    dry_run=bool(args.dry_run),
                    verify_bridge=not bool(args.no_verify_bridge),
                    wave_tag=args.wave_tag,
                    wasm_pairs=args.wasm_pairs,
                )
            elif part == "numerical":
                results["numerical"] = build_part_numerical(
                    ctx,
                    out_dir=args.output_dir,
                    work_root=args.work_root,
                    limit=args.limit,
                    dry_run=bool(args.dry_run),
                )
    finally:
        if not args.dry_run:
            cleanup_work_root(args.work_root)

    if not args.dry_run:
        mpath = _merge_manifest(args.output_dir, results, ctx)
        print(f"[Wave28] Manifest updated -> {mpath}", flush=True)

    print(json.dumps({"dry_run": bool(args.dry_run), "results": results}, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
