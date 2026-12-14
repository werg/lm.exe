"""Shared helpers, OSS license detection, blobless sparse-checkout extractor,
multi-module stripped ELF+SO compiler, zero-leakage auditor, zero-hint auditor,
and live verifiers for Stage 13 Wave 13 — Real-OSS Extreme Stretch Pack
(`runs/stage13-wave13-extreme-stretch/`, 28 tasks: 20 train / 8 dev).

Hard host disk & RAM guardrails (shared 30 GB host running live Stage 10 RL):
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, single-threaded builds)
  - Blobless sparse checkout (`git clone --depth 1 --filter=blob:none --no-checkout --sparse`)
    fetching ONLY targeted license + real source blobs, deleted immediately in `try/finally`
    so peak temp disk stays well below 190 MiB
  - Peak RSS strictly < 1200 MiB (`< 1.2 GB`), final output directory < 25 MiB
  - Every native probe runs with explicit timeout + `stdin=DEVNULL` so nothing hangs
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

import base64
from contextlib import contextmanager
import hashlib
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
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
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
    compile_and_strip_wat,
    contract_js,
    write_jsonl,
)
from stage10_wave10_common import dir_size_mib  # noqa: E402
from stage11_wave11_common import compile_and_strip_c_elf  # noqa: E402
from stage12_wave12_part1_common import (  # noqa: E402
    EXTRA_TRACK12A_HINT_PATTERNS,
    SOURCE_CODE_EXTS as _W12_SOURCE_EXTS,
    _classify_copyleft_header,
    _select_tree_files,
)

OUT_DIR = REPO_ROOT / "runs" / "stage13-wave13-extreme-stretch"
LINEAGE = "stage13_wave13_extreme_stretch_v1"
MAX_RSS_MIB = 1200.0       # < 1.2 GB hard guardrail
MAX_TEMP_DISK_MIB = 190.0  # < 200 MB hard guardrail
MAX_OUT_DISK_MIB = 25.0    # < 25 MiB output directory guardrail

TRACK13A_NAME = "stage13_w13_coro_fanout_cancel_bridge"
TRACK13B_NAME = "stage13_w13_deep_10w_statenote_notool"
TRACK13C_NAME = "stage13_w13_megarepo_port_multibin_vloop"
TRACK13D_NAME = "stage13_w13_coupled_pde_opt_vloop"

FORBIDDEN_EVAL_LANGS = frozenset({"uxntal", "uiua", "icon", "rexx", "snobol4"})

OSS_LICENSES = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib",
    "0BSD", "FTL", "BSL-1.0", "Unlicense", "Artistic-2.0", "MPL-2.0",
    "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0", "EPL-2.0",
    "CPL-1.0", "EUPL-1.2",
})

SOURCE_CODE_EXTS = frozenset({
    *_W12_SOURCE_EXTS,
    ".lgt", ".pl", ".pro", ".erl", ".hrl", ".fs", ".4th", ".fth", ".mjs", ".cjs", ".ts", ".tsx",
})

# Strict zero-hint regexes for Track 13D unhinted coupled PDE/optimization tasks
EXTRA_TRACK13D_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *EXTRA_TRACK12A_HINT_PATTERNS,
    ("precond_algo_hint", re.compile(r"\b(?:ssor|sor|ilu\s*\(?0?\)?|ic\s*\(0\)|cholesky|incomplete\s+lu|block\s+jacobi|gauss[\s-]*seidel|red[\s-]*black|multigrid|v[\s-]*cycle|amg|schur\s+complement)\b", re.I)),
    ("krylov_algo_hint", re.compile(r"\b(?:conjugate\s+gradient|pcg|bicgstab|gmres|minres|chebyshev\s+iteration|lanczos|arnoldi)\b", re.I)),
    ("quasi_newton_hint", re.compile(r"\b(?:l[\s-]*bfgs|bfgs|broyden|aitken|anderson\s+acceleration|steepest\s+descent|barzilai[\s-]*borwein|armijo|wolfe\s+line)\b", re.I)),
)

_PEAK_TEMP_DISK_MIB: float = 0.0
_PEAK_RSS_MIB: float = 0.0


def track_peak_rss() -> float:
    global _PEAK_RSS_MIB
    cur = rss_mib()
    if cur > _PEAK_RSS_MIB:
        _PEAK_RSS_MIB = cur
    return cur


def get_peak_rss_mib() -> float:
    track_peak_rss()
    return round(_PEAK_RSS_MIB, 1)


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _classify_any_oss_license(raw_text: str) -> str | None:
    """Classify permissive OR copyleft OSS license strictly from license text."""
    copyleft = _classify_copyleft_header(raw_text)
    if copyleft:
        return copyleft
    head = " ".join(raw_text[:2500].split()).lower()
    if "apache license" in head and "2.0" in head:
        return "Apache-2.0"
    if "permission is hereby granted, free of charge" in head or "mit license" in head:
        return "MIT"
    if "permission to use, copy, modify, and/or distribute" in head or "isc license" in head:
        return "ISC"
    if "zero-clause bsd" in head or "0bsd" in head:
        return "0BSD"
    if "freetype project license" in head:
        return "FTL"
    if "boost software license" in head:
        return "BSL-1.0"
    if "zlib license" in head:
        return "Zlib"
    if "redistribution and use in source and binary forms" in head:
        if "neither the name of" in head or "endorse or promote products" in head:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_oss_license(repo_dir: Path, lic_files: list[str], fallback: str) -> tuple[str, str]:
    priority = [
        "LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE.rst", "LICENSE.APACHE",
        "COPYING", "COPYING.txt", "COPYING.md", "COPYRIGHT", "LICENCE",
    ]
    prio_map = {name.lower(): i for i, name in enumerate(priority)}
    ordered = sorted(
        lic_files,
        key=lambda f: (prio_map.get(Path(f).name.lower(), 50), len(f.split("/")), f),
    )
    first_txt = ""
    for rel in ordered:
        p = repo_dir / rel
        if not p.is_file() or p.is_symlink():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if not first_txt:
            first_txt = sanitize_upstream_text(raw[:8000])
        det = _classify_any_oss_license(raw)
        if det in OSS_LICENSES:
            return det, sanitize_upstream_text(raw[:8000])
    if fallback in OSS_LICENSES:
        return fallback, first_txt or f"License: {fallback}"
    raise RuntimeError(f"Failed to verify OSS license in {repo_dir} from {ordered}")


@contextmanager
def sparse_clone_oss_repo(
    slug: str,
    expected_lic: str,
    *,
    exts: tuple[str, ...],
    preferred_prefixes: tuple[str, ...] = (),
    min_files: int = 3,
    max_files: int = 6,
    max_file_bytes: int = 8_000,
    max_total_bytes: int = 75_000,
    out_dir: Path,
    used_repos: set[str],
    prefix: str = "upstream/",
    require_min_upstream_files: int = 0,
) -> Iterator[tuple[dict[str, bytes], dict[str, Any]]]:
    """Blobless sparse checkout of ANY real OSS repo; extracts real files and deletes temp dir immediately."""
    global _PEAK_TEMP_DISK_MIB
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")

    with local_tempdir(out_dir, f"w13sparse_{slug_id(slug)[:16]}_") as td:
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
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--sparse", "--no-tags", "--single-branch",
                url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"sparse git clone timed out (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"sparse git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid 40-char commit SHA for {slug}: {commit!r}")

        all_paths = subprocess.check_output(
            ["git", "-C", str(rdir), "ls-tree", "-r", "--name-only", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=30,
        ).splitlines()

        lic_files, picked_srcs, src_count = _select_tree_files(
            all_paths,
            exts=exts,
            preferred_prefixes=preferred_prefixes,
            min_files=min_files,
            max_files=max_files,
        )
        if require_min_upstream_files > 0 and src_count < require_min_upstream_files:
            raise RuntimeError(
                f"{slug}: upstream source count {src_count} < required {require_min_upstream_files}"
            )
        checkout_list = lic_files + picked_srcs
        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "set", "--no-cone", *checkout_list],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=45,
        )
        subprocess.run(
            ["git", "-C", str(rdir), "checkout"],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
        )

        tmp_mib = dir_size_mib(td)
        if tmp_mib > _PEAK_TEMP_DISK_MIB:
            _PEAK_TEMP_DISK_MIB = tmp_mib
        if tmp_mib >= MAX_TEMP_DISK_MIB:
            raise RuntimeError(
                f"Temp disk footprint for {slug} reached {tmp_mib:.2f} MiB >= {MAX_TEMP_DISK_MIB} MiB limit!"
            )

        lic, _lic_txt = detect_oss_license(rdir, lic_files, expected_lic)
        collected: dict[str, bytes] = {}
        total_bytes = 0

        for rel in lic_files:
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()[:4_000]
            if b"\x00" in raw:
                continue
            clean = sanitize_upstream_bytes(raw)
            if clean.strip():
                collected[f"{prefix}{rel}"] = clean
                total_bytes += len(clean)

        src_packed = 0
        for rel in picked_srcs:
            if src_packed >= max_files:
                break
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            if len(raw) < 40 or b"\x00" in raw[:4096]:
                continue
            rem = max_total_bytes - total_bytes
            if rem < 250:
                break
            cap = min(max_file_bytes, rem)
            if len(raw) > cap:
                cut = raw[:cap]
                nl = cut.rfind(b"\n")
                if nl > 180:
                    cut = cut[: nl + 1]
                raw = cut
            clean = sanitize_upstream_bytes(raw)
            if not clean.strip():
                continue
            collected[f"{prefix}{rel}"] = clean
            total_bytes += len(clean)
            src_packed += 1

        if src_packed < min_files:
            raise RuntimeError(f"{slug}: only packed {src_packed} source files (min={min_files})")

        track_peak_rss()
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
            "upstream_source_files": src_count,
            "temp_clone_mib": round(tmp_mib, 2),
        }
        yield collected, prov


def compile_and_strip_c_elf_and_so(
    lib_c_source: str,
    main_c_source: str,
    *,
    lib_name: str = "core",
    probe_inputs: list[str] | None = None,
) -> dict[str, Any]:
    """Compile a multi-module stripped `-O3 -flto -s` ELF binary + shared `.so` library,
    strip both, disassemble `.text`, and verify live native execution against `probe_inputs`.
    """
    gcc = shutil.which("gcc") or "/usr/bin/gcc"
    strip_bin = shutil.which("strip") or "/usr/bin/strip"
    objdump = shutil.which("objdump") or "/usr/bin/objdump"
    with tempfile.TemporaryDirectory(prefix="w13_elfso_") as td:
        td_p = Path(td)
        lib_src = td_p / f"lib{lib_name}.c"
        main_src = td_p / "main.c"
        so_path = td_p / f"lib{lib_name}.so"
        elf_path = td_p / "main.elf"
        lib_src.write_text(lib_c_source, encoding="utf-8")
        main_src.write_text(main_c_source, encoding="utf-8")

        # 1. Build stripped shared library with -O3 -flto -fPIC -shared -s
        r1 = subprocess.run(
            [
                gcc, "-O3", "-flto", "-fPIC", "-shared", "-s",
                "-fno-asynchronous-unwind-tables", "-fno-ident", "-Wall", "-Wextra",
                str(lib_src), "-o", str(so_path),
            ],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=20,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"gcc .so failed: {r1.stderr.strip()}")
        subprocess.run(
            [strip_bin, "--strip-unneeded", str(so_path)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15,
        )

        # 2. Build stripped main ELF linked dynamically against lib{lib_name}.so
        r2 = subprocess.run(
            [
                gcc, "-O3", "-flto", "-s",
                "-fno-asynchronous-unwind-tables", "-fno-ident", "-Wall", "-Wextra",
                str(main_src), f"-L{td_p}", f"-l{lib_name}", "-Wl,-rpath,$ORIGIN",
                "-o", str(elf_path),
            ],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=20,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"gcc main.elf failed: {r2.stderr.strip()}")
        subprocess.run(
            [strip_bin, "--strip-all", str(elf_path)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15,
        )

        # 3. Disassemble .text of both stripped artifacts
        d_so = subprocess.check_output(
            [objdump, "-d", "-j", ".text", "--no-show-raw-insn", str(so_path)],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        )[:9000]
        d_elf = subprocess.check_output(
            [objdump, "-d", "-j", ".text", "--no-show-raw-insn", str(elf_path)],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        )[:9000]

        so_bytes = so_path.read_bytes()
        elf_bytes = elf_path.read_bytes()
        assert so_bytes.startswith(b"\x7fELF") and elf_bytes.startswith(b"\x7fELF")

        # 4. Live native oracle execution against probe_inputs
        oracle_outputs: list[str] = []
        for inp in (probe_inputs or []):
            rr = subprocess.run(
                ["timeout", "-k", "2", "15", str(elf_path)],
                input=inp, capture_output=True, text=True, timeout=18,
                env={**os.environ, "LD_LIBRARY_PATH": str(td_p)},
            )
            if rr.returncode != 0:
                raise RuntimeError(f"Stripped ELF+SO probe failed (rc={rr.returncode}): {rr.stderr}")
            oracle_outputs.append(rr.stdout.strip())

        return {
            "so_bytes": so_bytes,
            "elf_bytes": elf_bytes,
            "so_b64": base64.b64encode(so_bytes).decode("ascii"),
            "elf_b64": base64.b64encode(elf_bytes).decode("ascii"),
            "so_disasm": d_so,
            "elf_disasm": d_elf,
            "oracle_outputs": oracle_outputs,
        }


def audit_track13d_zero_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO algorithmic/formula hints in Track 13D numerical prompts and ZERO BUG: comments anywhere."""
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
            for hname, hre in EXTRA_TRACK13D_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_hits.append(f"{tid}:{hname}")
    return {
        "passed": len(hint_hits) == 0 and len(bug_hits) == 0,
        "hint_matches": len(hint_hits),
        "hint_samples": hint_hits[:12],
        "bug_matches": len(bug_hits),
        "bug_samples": bug_hits[:12],
    }


def load_wave13_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, incrementally updating from cached index."""
    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage13_wave13_leak_check.pkl"),
            Path("/tmp/stage12_wave12_leak_check.pkl"),
            Path("/tmp/stage11_wave11_global_leak_index.pkl"),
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
                for mf in (sub / "manifest.json", sub / "manifest_part1.json", sub / "audit_report.json", sub / "report.json"):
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
        track_peak_rss()
        return idx

    idx = load_global_leakage_index(exclude_self_dir=out_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


def upstream_text_map(collected: dict[str, bytes], max_files: int = 2, max_chars: int = 1000) -> dict[str, str]:
    """Select compact real upstream source snippets from sparse-cloned bytes."""
    out: dict[str, str] = {}
    for k, raw in sorted(collected.items()):
        name_up = Path(k).name.upper()
        if any(tok in name_up for tok in ("COPYING", "LICENSE", "LICENCE", "COPYRIGHT", "README")):
            continue
        txt = raw.decode("utf-8", errors="replace").strip()
        if len(txt) < 40:
            continue
        out[k] = txt[:max_chars] + ("\n" if not txt[:max_chars].endswith("\n") else "")
        if len(out) >= max_files:
            break
    if not out:
        for k, raw in sorted(collected.items()):
            txt = raw.decode("utf-8", errors="replace").strip()
            if txt:
                out[k] = txt[:max_chars] + "\n"
                if len(out) >= max_files:
                    break
    return out
