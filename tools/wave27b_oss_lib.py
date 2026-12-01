"""Shared real-OSS repo manager, strict benchmark-disjointness enforcer, upgraded Rust crate sanitizer,
and chronological `strace -f` real-I/O pair builder for Wave 27B (Compiled Systems & Low-Level Execution).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave17a_oss_lib import detect_license, json_compact, read_oss_files, sha256_text  # noqa: E402
from wave19_oss_lib import (  # noqa: E402
    export_real_io_pair,
    export_real_io_task,
    extract_oss_repo,
    read_shard,
    write_shard,
)

WAVE27B_NAME = "wave27b-compiled-systems"
CLONE_CACHE_ROOT = Path("/tmp/wave27b_oss_repos")
DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / WAVE27B_NAME
DEFAULT_SHARDS_DIR = DEFAULT_OUT_DIR / "shards"

HELD_OUT_BENCHMARK_REFS = [
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-fp" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v2" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "formal-spec-bench.jsonl",
    _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "formal-repair-eval.jsonl",
]

PRIOR_WAVE_REFS = [
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl",
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot.jsonl",
    _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl",
    _REPO_ROOT / "runs" / "wave19-bottleneck-oss" / "wave19-bottleneck-oss.jsonl",
    _REPO_ROOT / "runs" / "wave20-spec-and-deep-handover" / "wave20b-deep-oss-handover.jsonl",
    _REPO_ROOT / "runs" / "wave21-targeted-oss" / "wave21-targeted-oss.jsonl",
]

_CACHED_BENCH_REPOS: set[str] | None = None
_CACHED_PRIOR_REPOS: set[str] | None = None


def _collect_repos_from_refs(refs: list[Path]) -> set[str]:
    repos: set[str] = set()
    for rp in refs:
        if not rp.is_file():
            continue
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                rr = extract_oss_repo(rec)
                if rr:
                    repos.add(rr)
    return repos


def get_held_out_benchmark_repos() -> set[str]:
    global _CACHED_BENCH_REPOS
    if _CACHED_BENCH_REPOS is None:
        _CACHED_BENCH_REPOS = _collect_repos_from_refs(HELD_OUT_BENCHMARK_REFS)
    return _CACHED_BENCH_REPOS


def get_prior_wave_repos() -> set[str]:
    global _CACHED_PRIOR_REPOS
    if _CACHED_PRIOR_REPOS is None:
        _CACHED_PRIOR_REPOS = _collect_repos_from_refs(PRIOR_WAVE_REFS)
    return _CACHED_PRIOR_REPOS


@contextmanager
def open_oss_repo(
    repo: str,
    *,
    lang: str,
    ref: str | None = None,
    timeout_s: int = 60,
    forbid_prior_waves: bool = True,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Use cached shallow clone under `/tmp/wave27b_oss_repos/<lang>/<slug>` (cloning if absent).

    Enforces strict 0-overlap against ALL held-out eval benchmarks (and optionally prior training waves).
    """
    low = repo.strip().lower()
    if low in get_held_out_benchmark_repos():
        raise RuntimeError(f"Wave 27B HELD-OUT BENCHMARK OVERLAP violation: {repo}!")
    if forbid_prior_waves and low in get_prior_wave_repos():
        raise RuntimeError(f"Wave 27B prior-wave overlap violation: {repo}!")

    slug = repo.replace("/", "__")
    dest = CLONE_CACHE_ROOT / lang / slug
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        url = f"https://github.com/{repo}.git"
        last_err = ""
        for attempt in range(3):
            cmd = ["git", "clone", "--depth", "1", "--quiet"]
            if ref:
                cmd.extend(["--branch", ref])
            cmd.extend([url, str(dest)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if proc.returncode == 0:
                break
            last_err = proc.stderr.strip()[:400]
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"git clone {repo} failed: {last_err}")

    commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    lic = detect_license(dest)
    meta = {
        "oss_repo": repo,
        "oss_url": f"https://github.com/{repo}",
        "oss_ref": ref or "HEAD",
        "oss_commit": commit,
        "oss_license": lic,
    }
    yield dest, meta


def strip_rust_cfg_test_blocks(text: str) -> str:
    """Remove `#[cfg(test)]` items/modules (both `mod tests { ... }` and `mod tests;`) so real OSS
    crates compile cleanly with bare `rustc` without pulling dev-dependencies or bloating token budgets."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if re.match(r"^#\[cfg\([^)]*\btest\b[^)]*\)\]", s):
            # Look ahead past stacked attributes/docs to the item being gated
            j = i + 1
            while j < n and (
                lines[j].strip() == ""
                or lines[j].strip().startswith(("#[", "//"))
            ):
                j += 1
            if j >= n:
                break
            target_line = lines[j].strip()
            # Case 1: `mod tests;` (single-line declaration)
            if target_line.endswith(";") and "{" not in target_line:
                i = j + 1
                continue
            # Case 2: braced item (`mod tests { ... }` or `fn test_foo() { ... }`)
            brace_depth = 0
            found_brace = False
            k = j
            while k < n:
                ln = lines[k]
                # Simple brace count ignoring line comments
                code_part = ln.split("//", 1)[0]
                for ch in code_part:
                    if ch == "{":
                        brace_depth += 1
                        found_brace = True
                    elif ch == "}":
                        brace_depth -= 1
                k += 1
                if found_brace and brace_depth <= 0:
                    break
            i = k
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) + "\n"


def sanitize_rust_crate_file_v2(
    text: str,
    *,
    crate_mod: str = "vendor",
    strip_tests: bool = True,
    extra_replacements: list[tuple[str, str]] | None = None,
) -> str:
    """Broadened Rust OSS crate sanitizer for multi-file bare `rustc --edition=2021` compilation.

    Upgrades over Wave 17A/19:
      - Strips `#[cfg(test)]` modules/items (avoids dev-deps & slashes token bloat).
      - Re-roots BOTH `crate::` AND `$crate::` (inside `macro_rules!`) to `crate::vendor::`.
      - Strips inner crate attributes (`#![...]`), `extern crate alloc/core/std;`, and inner docs (`//!`).
      - Enables `std`/`alloc` feature-gated items and disables `not(feature = "std")`.
    """
    src = strip_rust_cfg_test_blocks(text) if strip_tests else text
    if extra_replacements:
        for old, new in extra_replacements:
            src = src.replace(old, new)

    lines = src.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        s = lines[i].lstrip()
        if s.startswith("#!["):
            depth = lines[i].count("[") - lines[i].count("]")
            out.append("// " + lines[i])
            while depth > 0 and i + 1 < len(lines):
                i += 1
                depth += lines[i].count("[") - lines[i].count("]")
                out.append("// " + lines[i])
            i += 1
            continue
        if re.match(r"^\s*extern\s+crate\s+(?:alloc|core|std)\s*;", lines[i]):
            out.append("// " + lines[i])
            i += 1
            continue
        line = lines[i]
        if s.startswith("//!"):
            line = line.replace("//!", "//", 1)
        elif s.startswith("/*!"):
            line = line.replace("/*!", "/*", 1)
        line = re.sub(r'#\[cfg\(feature\s*=\s*"(?:std|alloc)"\)\]', "", line)
        line = re.sub(r'#\[cfg\(any\(feature\s*=\s*"std"\s*,\s*feature\s*=\s*"alloc"\)\)\]', "", line)
        line = line.replace('#[cfg(not(feature = "std"))]', "#[cfg(any())]")
        line = line.replace('#[cfg(not(feature = "alloc"))]', "#[cfg(any())]")
        line = line.replace('#[cfg(not(any(feature = "std", feature = "alloc")))]', "#[cfg(any())]")
        line = re.sub(r"\balloc::", "std::", line)
        line = re.sub(rf"\$crate::(?!{re.escape(crate_mod)}::)", f"crate::{crate_mod}::", line)
        line = re.sub(rf"(?<!\$)\bcrate::(?!{re.escape(crate_mod)}::|__tinker_trace::)", f"crate::{crate_mod}::", line)
        out.append(line)
        i += 1
    return "\n".join(out) + "\n"


def read_rust_crate_files_v2(
    repo_dir: Path,
    src_rels: list[str],
    *,
    crate_mod: str = "vendor",
    strip_tests: bool = True,
    extra_replacements: dict[str, list[tuple[str, str]]] | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in src_rels:
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Rust OSS file: {rel}")
        raw = p.read_text(encoding="utf-8", errors="replace")
        sub = rel[4:] if rel.startswith("src/") else rel
        dest = f"src/{crate_mod}/mod.rs" if sub == "lib.rs" else f"src/{crate_mod}/{sub}"
        out[dest] = sanitize_rust_crate_file_v2(
            raw,
            crate_mod=crate_mod,
            strip_tests=strip_tests,
            extra_replacements=(extra_replacements or {}).get(rel),
        )
    return out


__all__ = [
    "CLONE_CACHE_ROOT",
    "DEFAULT_OUT_DIR",
    "DEFAULT_SHARDS_DIR",
    "HELD_OUT_BENCHMARK_REFS",
    "PRIOR_WAVE_REFS",
    "WAVE27B_NAME",
    "export_real_io_pair",
    "export_real_io_task",
    "extract_oss_repo",
    "get_held_out_benchmark_repos",
    "get_prior_wave_repos",
    "json_compact",
    "open_oss_repo",
    "read_oss_files",
    "read_rust_crate_files_v2",
    "read_shard",
    "sanitize_rust_crate_file_v2",
    "sha256_text",
    "strip_rust_cfg_test_blocks",
    "write_shard",
]
