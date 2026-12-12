"""Shared helpers, strict permissive license enforcement, stripped `-O3 -flto` ELF/WASM builders,
zero-leakage auditor, and live verifiers for Stage 11 Wave 11 — Extreme Stretch, Zero-Shot Unseen
Languages, Adversarial Chaotic I/O & Ill-Conditioned Numerical Pack
(`runs/stage11-wave11-extreme-stretch/`, 42 tasks: 30 train / 12 dev).

Locked JSONL deliverables (42 unique pinned-SHA permissive real OSS repos, ZERO overlap across runs/*):
  - `single_train.jsonl`:  7 | `single_dev.jsonl`: 4  (Track 11A unseen-lang spec-to-exec + repair + FS-delta)
  - `bridge_train.jsonl`:  9 | `bridge_dev.jsonl`: 4  (Track 11A: 2/1 unseen-lang VM bridges + Track 11B: 7/3 chaotic I/O & stripped binary/WASM bridges)
  - `vloop_train.jsonl`:  14 | `vloop_dev.jsonl`:  4  (Track 11B: 3/1 stripped ELF/WASM TransformRepoEnv + Track 11C: 11/3 unhinted ill-conditioned NumericalOptLoopEnv)
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS (strictly sequential, low-RAM, < 1.5 GiB RSS)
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

import base64
from contextlib import contextmanager
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage8a_wave6_common import (  # noqa: E402
    BUG_COMMENT_RE,
    FORBIDDEN_HINT_PATTERNS,
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    b64_bytes,
    b64_text,
    collect_upstream_files,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    detect_license_from_text,
    has_bug_comment,
    load_global_leakage_index,
    local_tempdir,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    sanitize_upstream_bytes,
    sanitize_upstream_text,
    sha256_text,
    slug_id,
    write_artifact_tar_gz,
)
from stage9_wave9_common import (  # noqa: E402
    collect_text_snippets,
    collect_upstream_repo_files,
    compile_and_strip_wat,
    contract_js,
    detect_strict_permissive_license,
    write_jsonl,
)
from stage10_wave10_common import (  # noqa: E402
    EXTRA_TRACK10C_HINT_PATTERNS,
    SOURCE_CODE_EXTS as _W10_SOURCE_EXTS,
    dir_size_mib,
)

OUT_DIR = REPO_ROOT / "runs" / "stage11-wave11-extreme-stretch"
LINEAGE = "stage11_wave11_extreme_stretch_v1"
MAX_RSS_MIB = 1536.0  # < 1.5 GiB hard guardrail
MAX_DISK_MIB = 15.0   # < 15 MiB total output directory guardrail

WAVE11_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "Zlib",
})

SOURCE_CODE_EXTS = frozenset({
    *_W10_SOURCE_EXTS,
    ".gleam", ".nim", ".pony", ".prql", ".ex", ".exs", ".odin",
    ".rn", ".rhai", ".gravity", ".jl", ".scm", ".lisp",
})

TRACK11A_SINGLE_NAME = "stage11_w11_unseen_lang_spec_statenote_single"
TRACK11A_BRIDGE_NAME = "stage11_w11_unseen_lang_vm_coro_bridge"
TRACK11B_BRIDGE_NAME = "stage11_w11_chaotic_multifault_io_binary_bridge"
TRACK11B_VLOOP_NAME = "stage11_w11_stripped_elf_wasm_reverse_vloop"
TRACK11C_VLOOP_NAME = "stage11_w11_illcond_ulp_highdof_numopt_vloop"

# Comprehensive zero-hint regexes for Track 11C unhinted ill-conditioned / ULP-extreme numerical tasks
EXTRA_TRACK11C_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *EXTRA_TRACK10C_HINT_PATTERNS,
    ("compensated_sum_hint", re.compile(r"\b(?:kahan|neumaier|ogita[\s-]*rump|oishi|twosum|two[\s-]*prod|dekker\s+split|double[\s-]*double|priest\s+sum|shewchuk|compensated\s+sum|error[\s-]*free\s+transform|fma\s+split)\b", re.I)),
    ("qr_svd_hint", re.compile(r"\b(?:householder|givens|gram[\s-]*schmidt|modified\s+gram[\s-]*schmidt|column\s+pivoting|bidiagonal|golub[\s-]*reinsch|singular\s+value\s+decomp|\bsvd\b|qr\s+factorization|qr\s+decomp)\b", re.I)),
    ("stiff_ode_hint", re.compile(r"\b(?:rosenbrock|rodas|radau|sdirk|esdirk|tr[\s-]*bdf2|bdf-?[1-6]|gear'?s?\s+method|implicit\s+midpoint|implicit\s+runge[\s-]*kutta|crank[\s-]*nicolson|backward\s+differentiation)\b", re.I)),
    ("qp_constrained_hint", re.compile(r"\b(?:augmented\s+lagrangian|interior[\s-]*point|primal[\s-]*dual|mehrotra|projected\s+gradient|l-?bfgs-?b|sqp\b|sequential\s+quadratic|kkt\s+system|frank[\s-]*wolfe|barrier\s+method)\b", re.I)),
    ("matrix_exp_hint", re.compile(r"\b(?:scaling\s+and\s+squaring|pad[eé]\s+approximant|higham|log[\s-]*sum[\s-]*exp\s+trick|subtract\s+max|shift\s+by\s+max)\b", re.I)),
    ("krylov_precond_hint", re.compile(r"\b(?:conjugate\s+gradient|\bpcg\b|\bgmres\b|\bminres\b|\bbicgstab\b|incomplete\s+cholesky|ssor\s+precond|jacobi\s+precond|chebyshev\s+basis|orthogonal\s+polynomials?)\b", re.I)),
)


@contextmanager
def clone_strict_oss_repo_w11(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Shallow `--depth 1 --filter=blob:none` clone in temp dir (deleted immediately on exit)."""
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
    with local_tempdir(out_dir, f"w11clone_{slug_id(slug)[:16]}_") as td:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {
            **os.environ,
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
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=75)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"git clone timed out after 75s (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid commit SHA for {slug}: {commit!r}")

        lic, lic_txt = detect_strict_permissive_license(rdir, fallback_lic)
        if lic not in WAVE11_PERMISSIVE_LICENSES:
            raise RuntimeError(
                f"License {lic!r} for {slug} not in strict permissive set {sorted(WAVE11_PERMISSIVE_LICENSES)}"
            )

        src_count = sum(
            1 for p in rdir.rglob("*")
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts
            and p.suffix.lower() in SOURCE_CODE_EXTS
        )
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
            "upstream_source_files": src_count,
        }
        yield rdir, prov, lic_txt


def compile_and_strip_c_elf(
    c_source: str,
    *,
    extra_flags: tuple[str, ...] = (),
) -> tuple[bytes, str, str]:
    """Compile real C source with `gcc -O3 -flto -s` and strip all symbols; return (elf_bytes, b64, disasm)."""
    gcc = shutil.which("gcc") or "/usr/bin/gcc"
    strip_bin = shutil.which("strip") or "/usr/bin/strip"
    objdump = shutil.which("objdump") or "/usr/bin/objdump"
    with tempfile.TemporaryDirectory(prefix="w11_elf_") as td:
        src_p = Path(td) / "prog.c"
        out_p = Path(td) / "prog.elf"
        src_p.write_text(c_source, encoding="utf-8")
        cmd = [
            gcc, "-O3", "-flto", "-s", "-fno-asynchronous-unwind-tables",
            "-fno-ident", "-Wall", "-Wextra",
            *extra_flags, str(src_p), "-o", str(out_p),
        ]
        r1 = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r1.returncode != 0:
            raise RuntimeError(f"gcc -O3 -flto -s failed: {r1.stderr.strip()}")
        r2 = subprocess.run([strip_bin, "--strip-all", str(out_p)], capture_output=True, text=True, timeout=15)
        if r2.returncode != 0:
            raise RuntimeError(f"strip --strip-all failed: {r2.stderr.strip()}")
        r3 = subprocess.run(
            [objdump, "-d", "-j", ".text", "--no-show-raw-insn", str(out_p)],
            capture_output=True, text=True, timeout=15,
        )
        if r3.returncode != 0:
            raise RuntimeError(f"objdump -d failed: {r3.stderr.strip()}")
        raw = out_p.read_bytes()
        if not raw.startswith(b"\x7fELF"):
            raise RuntimeError("Compiled binary missing ELF magic header")
        # Keep compact .text disassembly bounded cleanly
        disasm = r3.stdout
        if len(disasm) > 12000:
            disasm = disasm[:12000] + "\n# ... (truncated) ...\n"
        return raw, base64.b64encode(raw).decode("ascii"), disasm


def audit_track11c_zero_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO algorithmic/formula hints in unhinted numerical prompts and ZERO BUG: comments anywhere."""
    hint_hits: list[str] = []
    bug_hits: list[str] = []
    for r in rows:
        tid = str(r.get("id", ""))
        prompt = str(r.get("prompt") or "")
        if has_bug_comment(prompt):
            bug_hits.append(f"{tid}:prompt")
        for msg in r.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") in ("system", "user"):
                if has_bug_comment(str(msg.get("content") or "")):
                    bug_hits.append(f"{tid}:msg_{msg.get('role')}")
        if r.get("env_type") == "NumericalOptLoopEnv":
            for hname, hre in EXTRA_TRACK11C_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_hits.append(f"{tid}:{hname}")
    return {
        "passed": len(hint_hits) == 0 and len(bug_hits) == 0,
        "hint_matches": len(hint_hits),
        "hint_samples": hint_hits[:12],
        "bug_matches": len(bug_hits),
        "bug_samples": bug_hits[:12],
    }


def load_wave11_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, incrementally updating from Wave 10 cache."""
    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage10_wave10_global_leak_index.pkl"),
            Path("/tmp/stage9_wave9_global_leak_index.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        runs_dir = REPO_ROOT / "runs"
        mtime = base_cache.stat().st_mtime
        self_res = out_dir.resolve()
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() == self_res:
                continue
            if sub.stat().st_mtime >= mtime - 60 or sub.name not in idx:
                b = idx.setdefault(sub.name, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                                    b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                            b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                        except Exception:
                            continue
        idx.pop(out_dir.name, None)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(idx, fh)
        return idx

    idx = load_global_leakage_index(exclude_self_dir=out_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    return idx


__all__ = [
    "BUG_COMMENT_RE",
    "EXTRA_TRACK11C_HINT_PATTERNS",
    "LINEAGE",
    "MAX_DISK_MIB",
    "MAX_RSS_MIB",
    "OUT_DIR",
    "REPO_ROOT",
    "SOURCE_CODE_EXTS",
    "TRACK11A_BRIDGE_NAME",
    "TRACK11A_SINGLE_NAME",
    "TRACK11B_BRIDGE_NAME",
    "TRACK11B_VLOOP_NAME",
    "TRACK11C_VLOOP_NAME",
    "WAVE11_PERMISSIVE_LICENSES",
    "audit_global_zero_leakage",
    "audit_track11c_zero_hints",
    "b64_bytes",
    "b64_text",
    "clone_strict_oss_repo_w11",
    "collect_text_snippets",
    "collect_upstream_repo_files",
    "compile_and_strip_c_elf",
    "compile_and_strip_wat",
    "contract_c",
    "contract_cpp",
    "contract_go",
    "contract_js",
    "contract_py",
    "contract_rust",
    "detect_strict_permissive_license",
    "dir_size_mib",
    "has_bug_comment",
    "load_wave11_leakage_index",
    "local_tempdir",
    "make_gold_and_neg_plans",
    "normalize_repo_url",
    "num_case",
    "observe_cli_case_live",
    "rss_mib",
    "run_live_plan_episode",
    "sanitize_upstream_bytes",
    "sanitize_upstream_text",
    "sha256_text",
    "slug_id",
    "write_artifact_tar_gz",
    "write_jsonl",
]
