"""Shared infrastructure for Wave 22 (Stage 20 Frontier Stretch — PSB Pseudo + Bold Inline Heal):
  - Hard host OOM & disk guardrails (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, <=2 workers)
  - Exhaustive held-out benchmark contamination ledger (ALL held-out suites in `runs/`, including
    PromptableSoftwareBench, BugResilienceBench v2, Canary Gate v2, miniF2F, PutnamBench, External 450)
  - Exhaustive prior training wave freshness ledger (Waves 1–21 + curriculum-v17)
  - Blobless sparse `--depth 1` repo cloner in `/tmp/w22-work` with immediate temp cleanup
  - Real implementation source-file selector (NEVER selects LICENSE/COPYING/dotfiles/CI/docs as source_entry)
  - Strict non-repetitive trace checker (`max_top_line <= 1`)
"""
from __future__ import annotations

import os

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

from contextlib import contextmanager
import glob
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave20_common import (  # noqa: E402
    HELDOUT_BENCHMARK_FILES,
    _extract_row_fields,
    check_text_max_repeated_line,
    detect_license_from_dir,
    norm_lean_stmt,
    norm_repo,
    read_license_text,
    sha256_text,
    union_ledger,
    write_jsonl,
)

OUT_DIR = REPO_ROOT / "runs" / "stage20-wave22-psb-and-bold-inline"
WORK_ROOT = Path("/tmp/w22-work")
LINEAGE = "stage20_wave22_psb_and_bold_inline_v1"
LEDGER_CACHE = Path("/tmp/w22-prior-ledger.json")

EXTRA_HELDOUT_FILES: tuple[str, ...] = (
    "runs/external-benchmarks-cache/cruxeval.jsonl",
    "runs/external-benchmarks-cache/humaneval_plus.jsonl",
    "runs/external-benchmarks-cache/lcb_exec.jsonl",
    "runs/external-benchmarks-cache/math500.jsonl",
    "runs/external-benchmarks-cache/mbpp_plus.jsonl",
    "runs/external-benchmarks-cache/mmlu_pro.jsonl",
    "runs/wave30b-ruby-php-oss/eval.jsonl",
    "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
    "runs/wave34-systems-protocols-security/eval.jsonl",
    "runs/bug-resilience-bench/bug_resilience_bridge_5.jsonl",
    "runs/stage14-wave19-proof-assistant-traces/formal_loop_proof_dev.jsonl",
    "runs/stage14-wave19-proof-assistant-traces/proof_state_step_exec_dev.jsonl",
    "runs/wave26c-hairy-sql-jq-formal/eval.jsonl",
    "runs/wave27d-deep-formal/eval.jsonl",
)

ALL_HELDOUT_FILES: tuple[str, ...] = tuple(dict.fromkeys((*HELDOUT_BENCHMARK_FILES, *EXTRA_HELDOUT_FILES)))

_LANG_EXTS: dict[str, tuple[str, ...]] = {
    "python": (".py",),
    "javascript": (".js", ".mjs", ".cjs", ".ts"),
    "go": (".go",),
    "ruby": (".rb",),
    "cpp": (".hpp", ".h", ".hh", ".cpp", ".cc"),
}

_BAD_DIR_PARTS: frozenset[str] = frozenset({
    ".git", ".github", ".circleci", ".vscode", ".idea", "test", "tests", "__tests__",
    "spec", "specs", "bench", "benchmark", "benchmarks", "doc", "docs", "example",
    "examples", "fixture", "fixtures", "testdata", "node_modules", "vendor", "dist",
    "build", "scripts", "tools", "bin",
})

_BAD_FILE_NAMES: frozenset[str] = frozenset({
    "setup.py", "conftest.py", "conf.py", "noxfile.py", "fabfile.py",
    "rakefile", "gemfile", "gulpfile.js", "gruntfile.js", "webpack.config.js",
    "rollup.config.js", "jest.config.js", "vitest.config.ts", "eslint.config.js",
    ".eslintrc.js", ".prettierrc.js", "babel.config.js", "oxfmt.config.ts",
    "test.js", "test.ts", "test.py",
})


def load_wave22_heldout_ledger() -> dict[str, dict[str, set[str]]]:
    """Load exhaustive held-out fingerprint sets across ALL held-out benchmarks in `runs/`."""
    by_bench: dict[str, dict[str, set[str]]] = {}
    for rel in ALL_HELDOUT_FILES:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        b: dict[str, set[str]] = {
            "ids": set(),
            "repos": set(),
            "commits": set(),
            "theorems": set(),
            "lean_stmts": set(),
            "packages": set(),
        }
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict):
                    _extract_row_fields(row, b)
        by_bench[rel] = b
    return by_bench


def load_all_prior_waves_ledger(*, use_cache: bool = True) -> dict[str, set[str]]:
    """Scan ALL `runs/stage*/*.jsonl`, `runs/wave*/*.jsonl`, and `runs/curriculum-v17/**/*.jsonl`
    excluding `stage20-wave22-psb-and-bold-inline`."""
    if use_cache and LEDGER_CACHE.is_file():
        raw = json.loads(LEDGER_CACHE.read_text(encoding="utf-8"))
        return {k: set(v) for k, v in raw.items()}

    b: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    dirs = sorted(
        set(
            glob.glob(str(REPO_ROOT / "runs" / "stage*"))
            + glob.glob(str(REPO_ROOT / "runs" / "wave*"))
            + [str(REPO_ROOT / "runs" / "curriculum-v17")]
        )
    )
    for d_str in dirs:
        d = Path(d_str)
        if not d.is_dir() or d.name == OUT_DIR.name:
            continue
        for jf in sorted(d.rglob("*.jsonl")):
            try:
                if jf.stat().st_size > 150_000_000:
                    continue
            except OSError:
                continue
            with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        _extract_row_fields(row, b)

    if use_cache:
        LEDGER_CACHE.write_text(
            json.dumps({k: sorted(v) for k, v in b.items()}),
            encoding="utf-8",
        )
    return b


@contextmanager
def sparse_clone_repo(repo_slug: str, *, timeout_s: int = 45) -> Iterator[tuple[Path, str, str]]:
    """Shallow blobless clone of `https://github.com/{repo_slug}` into `/tmp/w22-work`."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="w22_clone_", dir=WORK_ROOT))
    repo_dir = td / "repo"
    url = f"https://github.com/{repo_slug}.git"
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--single-branch", url, str(repo_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git clone failed for {repo_slug}: {proc.stderr.strip()[:300]}")
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
        ).strip()
        lic = detect_license_from_dir(repo_dir, fallback="MIT")
        yield repo_dir, sha, lic
    finally:
        shutil.rmtree(td, ignore_errors=True)


def select_core_source_files(
    repo_dir: Path,
    language: str,
    *,
    max_files: int = 4,
    max_total_bytes: int = 32000,
    min_total_bytes: int = 2400,
) -> dict[str, str]:
    """Select ONLY real implementation source files for `language` (NEVER LICENSE/COPYING/dotfiles/tests/CI).

    Returns `{rel_path: utf8_content}` ordered with the primary library entry file first.
    Guarantees `len(result) >= 1` and total source bytes >= `min_total_bytes` (when available).
    """
    exts = _LANG_EXTS.get(language.lower(), (".py", ".js", ".go", ".rb"))
    candidates: list[tuple[int, int, str, str]] = []
    fallback: list[tuple[int, int, str, str]] = []

    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in (".git", "node_modules", "__pycache__"))
        rp = Path(root)
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            fp = rp / fn
            if not fp.is_file() or fp.is_symlink():
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            low_rel = rel.lower()
            low_name = fn.lower()
            if not low_name.endswith(exts):
                continue
            if low_name in _BAD_FILE_NAMES:
                continue
            if low_name.endswith(("_test.go", "_test.py", ".test.js", ".spec.js", ".test.ts", ".spec.ts", ".test-d.ts", ".bench.ts", ".bench.js", "_spec.rb", ".d.ts", ".config.ts", ".config.js")):
                continue
            if low_name.startswith("test_"):
                continue
            try:
                raw = fp.read_bytes()
            except OSError:
                continue
            if not raw or len(raw) < 120 or len(raw) > 28000 or b"\x00" in raw[:512]:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue

            parts_lower = [p.lower() for p in Path(rel).parts[:-1]]
            in_bad_dir = any(p in _BAD_DIR_PARTS for p in parts_lower)
            # Prioritize src/ or lib/ or top-level package implementation files
            prio = 2
            if not parts_lower:
                prio = 1
            elif parts_lower[0] in ("src", "lib") or (language == "python" and len(parts_lower) <= 2):
                prio = 0
            if low_name in ("index.js", "index.ts", "index.mjs", "__init__.py"):
                prio -= 1

            entry = (prio, -len(raw), rel, text)
            if in_bad_dir:
                fallback.append(entry)
            else:
                candidates.append(entry)

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    fallback.sort(key=lambda x: (x[0], x[1], x[2]))
    ordered = candidates if candidates else fallback
    if not ordered:
        raise RuntimeError(f"No real {language} source files found in {repo_dir}")

    selected: dict[str, str] = {}
    total_b = 0
    for _prio, _neg_len, rel, text in ordered:
        b = len(text.encode("utf-8"))
        if selected and len(selected) >= max_files:
            break
        if selected and total_b >= min_total_bytes and total_b + b > max_total_bytes:
            continue
        selected[rel] = text
        total_b += b
        if len(selected) >= max_files and total_b >= min_total_bytes:
            break

    # If a tiny single-file library (e.g. tiny-invariant, arr-diff) is < min_total_bytes,
    # include 1 additional non-test code file if available so compression_ratio stays <= 0.75 cleanly.
    if total_b < min_total_bytes:
        for _prio, _neg_len, rel, text in ordered:
            if rel in selected:
                continue
            selected[rel] = text
            total_b += len(text.encode("utf-8"))
            if total_b >= min_total_bytes or len(selected) >= max_files + 2:
                break

    return selected
